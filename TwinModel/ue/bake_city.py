"""Bake a city-sized twin into one World Partition level, chunk by chunk (outside the editor; drives it).

    python ue/bake_city.py --manifest build/ehv_city/ue/manifest.json --name EhvCity --work build/ehv_city/city_bake \\
        --editor <engine>/Engine/Binaries/Win64/UnrealEditor-Cmd.exe --uproject <carla>/Unreal/CarlaUnreal/CarlaUnreal.uproject \\
        --python-bin <python with the carla 1.0 wheel> --chunk-tiles 6

One editor bakes about 1 km2 of twin in 7.5-17 GB; a city does not fit one run. The manifest's assets carry the
250 m tile they belong to (``twinmodel bake-export``), so the city is cut into square blocks of --chunk-tiles x
--chunk-tiles tiles and each block is baked by its own editor run (ue/bake_level.py):

  chunk 0     ``--level-mode new``: creates the level, the materials, the sky, every spawn point and the
              PlayerStart, and the first block's meshes
  chunk 1..n  ``--level-mode append``: opens the level, imports and places one block's meshes and saves; the
              editor exits, so its memory is given back before the next block
  finish      ``--level-mode finish``: the OpenDRIVE, credits, Traffic Manager cache, map weather and the
              navigation volume over the whole city
  nav         CarlaCrosswalkNavBuilder and WorldPartitionNavigationDataBuilder, each in its own editor

Every editor run is watched (the RSS of its whole process tree, and the machine's free memory): over the limit it
is killed and its block is split in two and baked again. The state is kept in <work>/city_bake.json, so a run that
stopped (a reboot, a kill) goes on where it was: blocks done are not baked again. Before each editor run
--busy-cmd is run, and while it exits 0 (the machine is busy: a package build, a rendering window) the bake waits.
--min-start-gb waits for free memory the same way.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time

try:
    import psutil
except ImportError:   # Linux without psutil: /proc
    psutil = None

HERE = os.path.dirname(os.path.abspath(__file__))
NAV_BUILDERS = ("CarlaCrosswalkNavBuilder", "WorldPartitionNavigationDataBuilder")
CHUNK_DROP_KEYS = ("buildings", "buildings_osm", "junctions")
WIN = sys.platform == "win32"


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


# --------------------------------------------------------------------------- memory

def avail_gb():
    if psutil:
        return psutil.virtual_memory().available / 2 ** 30
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    return float("inf")


def tree_rss_gb(pid):
    """Resident memory of a process and everything it started (shader compilers too), GB."""
    if psutil:
        try:
            p = psutil.Process(pid)
            procs = [p] + p.children(recursive=True)
        except psutil.Error:
            return 0.0
        total = 0
        for q in procs:
            try:
                total += q.memory_info().rss
            except psutil.Error:
                pass
        return total / 2 ** 30
    kids = {}
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open("/proc/%s/stat" % d) as f:
                    st = f.read()
                kids.setdefault(int(st[st.rindex(")") + 2:].split()[1]), []).append(int(d))
            except (OSError, ValueError):
                pass
    todo, total = [pid], 0
    while todo:
        q = todo.pop()
        todo += kids.get(q, [])
        try:
            with open("/proc/%d/status" % q) as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1])
        except OSError:
            pass
    return total / 2 ** 20


def kill_tree(pid):
    if psutil:
        try:
            p = psutil.Process(pid)
            for q in p.children(recursive=True) + [p]:
                try:
                    q.kill()
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
    else:
        import signal
        try:
            os.killpg(pid, signal.SIGKILL)
        except OSError:
            pass


def run_watched(cmd, log_path, max_rss_gb, min_avail_gb):
    """Run one editor; returns {rc, seconds, peak_rss_gb, killed}. ``cmd`` is a string on Windows (the editor reads
    its raw command line: -script="..." must keep its quotes) and a list elsewhere."""
    t0 = time.time()
    with open(log_path, "a", encoding="utf-8", errors="replace") as lf:
        lf.write("\n=== %s %s\n" % (time.strftime("%Y-%m-%d %H:%M:%S"), cmd if isinstance(cmd, str) else " ".join(cmd)))
        lf.flush()
        kw = {}
        if WIN:
            kw["creationflags"] = 0x00004000   # BELOW_NORMAL_PRIORITY_CLASS
        else:
            kw["start_new_session"] = True
            kw["preexec_fn"] = lambda: os.nice(10)
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kw)
        peak, killed = 0.0, None
        while proc.poll() is None:
            time.sleep(5)
            rss, av = tree_rss_gb(proc.pid), avail_gb()
            peak = max(peak, rss)
            if rss > max_rss_gb or av < min_avail_gb:
                killed = "watchdog: RSS %.1f GB, %.1f GB available" % (rss, av)
                lf.write(killed + "\n")
                lf.flush()
                kill_tree(proc.pid)
                break
        rc = proc.wait()
    return {"rc": rc, "seconds": round(time.time() - t0, 1), "peak_rss_gb": round(peak, 2), "killed": killed}


def wait_until_free(args):
    """Wait while --busy-cmd says busy (exit 0) or while less than --min-start-gb is free."""
    said = None
    while True:
        why = None
        if args.busy_cmd:
            r = subprocess.run(args.busy_cmd, shell=True, capture_output=True, text=True)
            if r.returncode == 0:
                why = "busy: " + ((r.stdout or "").strip().splitlines() or ["--busy-cmd"])[-1]
        if why is None and avail_gb() < args.min_start_gb:
            why = "waiting for %.0f GB free memory (%.1f GB now)" % (args.min_start_gb, avail_gb())
        if why is None:
            if said:
                log("free again")
            return
        if why != said:
            log(why)
            said = why
        time.sleep(args.poll_s)


# --------------------------------------------------------------------------- chunks

def tile_of(a):
    t = a.get("tile")
    return tuple(t) if t else None


def make_chunks(manifest, k):
    """Square blocks of k x k tiles, row by row; assets without a tile join the first block. Returns
    [{"id", "tiles": [[x, y], ...]}]."""
    tiles = sorted({tile_of(a) for a in manifest["assets"] if tile_of(a)})
    blocks = {}
    for x, y in tiles:
        blocks.setdefault((math.floor(x / k), math.floor(y / k)), []).append([x, y])
    out = []
    for i, key in enumerate(sorted(blocks, key=lambda b: (b[1], b[0]))):
        out.append({"id": "c%03d" % i, "block": list(key), "tiles": sorted(blocks[key])})
    return out


def split(chunk):
    """Two halves of a chunk's tiles (along its longer side)."""
    t = sorted(chunk["tiles"])
    xs, ys = {x for x, _ in t}, {y for _, y in t}
    if len(xs) >= len(ys):
        t.sort()
    else:
        t.sort(key=lambda p: (p[1], p[0]))
    h = len(t) // 2
    return ({"id": chunk["id"] + "a", "block": chunk.get("block"), "tiles": t[:h]},
            {"id": chunk["id"] + "b", "block": chunk.get("block"), "tiles": t[h:]})


def chunk_manifest(manifest, chunk, first, path):
    """The manifest of one chunk: its tiles' assets (the first chunk also the tile-less ones and every spawn
    point), the textures they use, without the big lists bake_level.py does not read."""
    tiles = {tuple(t) for t in chunk["tiles"]}
    assets = [a for a in manifest["assets"] if (tile_of(a) in tiles) or (first and tile_of(a) is None)]
    keys = {a.get("texture") for a in assets if a.get("texture")}
    m = {k: v for k, v in manifest.items() if k not in CHUNK_DROP_KEYS and not k.startswith("_")}
    m["assets"] = assets
    m["textures"] = {k: v for k, v in (manifest.get("textures") or {}).items() if k in keys}
    m["spawn_points"] = manifest["spawn_points"] if first else []
    m["chunk"] = {"id": chunk["id"], "tiles": chunk["tiles"]}
    with open(path, "w") as f:
        json.dump(m, f)
    return len(assets), len(m["textures"])


def finish_manifest(manifest, path):
    m = {k: v for k, v in manifest.items() if k not in CHUNK_DROP_KEYS and not k.startswith("_")}
    m["assets"] = [{k: a[k] for k in ("asset", "kind", "semantic", "tile", "bbox_ue") if k in a}
                   for a in manifest["assets"]]
    m["textures"] = {}
    with open(path, "w") as f:
        json.dump(m, f)


# --------------------------------------------------------------------------- editor command lines

def editor_cmd(args, script_args):
    """UnrealEditor-Cmd running bake_level.py with ``script_args`` (a list)."""
    # forward slashes: the editor's -script= string goes through an unescaping that eats "\t", "\n" ...
    script = " ".join(str(s).replace("\\", "/") for s in [args.bake_script] + list(script_args))
    tail = ["-unattended", "-nosplash", "-nullrhi", "-nosound", "-stdout", "-FullStdOutLogOutput"]
    if WIN:
        return '"%s" "%s" -run=pythonscript -script="%s" %s' % (args.editor, args.uproject, script, " ".join(tail))
    return [args.editor, args.uproject, "-run=pythonscript", "-script=" + script] + tail


def builder_cmd(args, builder):
    full = args.editor.replace("UnrealEditor-Cmd", "UnrealEditor")
    if not os.path.exists(full):
        full = args.editor
    level = "%s/%s/%s" % (args.map_root, args.name, args.name)
    tail = ["-run=WorldPartitionBuilderCommandlet", "-Builder=" + builder, "-SCCProvider=None", "-nullrhi",
            "-unattended", "-stdout", "-FullStdOutLogOutput"]
    if WIN:
        return '"%s" "%s" %s %s' % (full, args.uproject, level, " ".join(tail))
    return [full, args.uproject, level] + tail


def tail_has(path, text, n=400):
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return any(text in line for line in f.readlines()[-n:])
    except OSError:
        return False


# --------------------------------------------------------------------------- main

def save_state(path, state):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1)
    os.replace(tmp, path)


def absolute_paths(manifest, man_dir):
    """Every file a chunk manifest names made absolute (chunk manifests live in <work>, not beside the export): the
    assets' glb files, the texture entries, the lawn master's grass maps, the attribution, the place record and the far ring. Until 2026-11-29 the
    lawn maps stayed relative, so every chunk of bake45 logged "lawn master unavailable (lawn_material.albedo
    missing in the export)" and all eight twins' lawns kept the aerial photo (turquoise and blocky in
    twin_salamanca.mp4). Changes ``manifest`` in place."""
    def ab(rel):
        return os.path.join(man_dir, rel).replace("\\", "/")
    img = (".png", ".jpg", ".jpeg", ".tga")
    for a in manifest.get("assets") or []:
        a["file"] = ab(a["file"])
    for entry in (manifest.get("textures") or {}).values():
        for slot, rel in list(entry.items()):
            if isinstance(rel, str) and rel.lower().endswith(img):
                entry[slot] = ab(rel)
    lm = manifest.get("lawn_material") or {}
    for slot, rel in list(lm.items()):
        if isinstance(rel, str) and rel.lower().endswith(img):
            lm[slot] = ab(rel)
    for key in ("attribution", "place", "far_ring"):     # place.json and far_ring.json: campus-landmarks' bake_level
        if manifest.get(key):
            manifest[key] = ab(manifest[key])
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0], fromfile_prefix_chars="@")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--work", required=True, help="folder for the chunk manifests, logs, reports and the state")
    ap.add_argument("--editor", required=True, help="UnrealEditor-Cmd(.exe)")
    ap.add_argument("--uproject", required=True)
    ap.add_argument("--bake-script", default=os.path.join(HERE, "bake_level.py"))
    ap.add_argument("--python-bin", default=None, help="python with the carla wheel (Traffic Manager cache)")
    ap.add_argument("--xodr", default=None, help="the OpenDRIVE (default: the manifest's)")
    ap.add_argument("--map-root", default="/Game/Carla/Maps/Twins")
    ap.add_argument("--chunk-tiles", type=int, default=6, help="block side in tiles (6 x 250 m: 2.25 km2)")
    ap.add_argument("--max-rss-gb", type=float, default=22.0)
    ap.add_argument("--min-avail-gb", type=float, default=4.0)
    ap.add_argument("--min-start-gb", type=float, default=16.0)
    ap.add_argument("--busy-cmd", default=None, help="shell command: exit 0 = the machine is busy, wait")
    ap.add_argument("--poll-s", type=float, default=120.0)
    ap.add_argument("--stages", default="chunks,finish,nav", help="comma list of chunks, finish, nav")
    ap.add_argument("--max-chunks", type=int, default=0, help="stop after baking this many chunks (0: all)")
    ap.add_argument("--extra", default="", help="more bake_level.py arguments for every chunk")
    ap.add_argument("--restart", action="store_true", help="forget the state: bake from chunk 0 (a new level)")
    args = ap.parse_args(argv)

    os.makedirs(os.path.join(args.work, "logs"), exist_ok=True)
    state_path = os.path.join(args.work, "city_bake.json")
    with open(args.manifest) as f:
        manifest = json.load(f)
    absolute_paths(manifest, os.path.dirname(os.path.abspath(args.manifest)))
    xodr = args.xodr or manifest.get("xodr")

    state = None
    if os.path.exists(state_path) and not args.restart:
        with open(state_path) as f:
            state = json.load(f)
        if state.get("chunk_tiles") != args.chunk_tiles or state.get("manifest") != os.path.abspath(args.manifest):
            log("state %s is of another manifest or chunk size; give --restart to begin again" % state_path)
            return 2
    if state is None:
        state = {"name": args.name, "manifest": os.path.abspath(args.manifest), "chunk_tiles": args.chunk_tiles,
                 "started": time.strftime("%Y-%m-%d %H:%M:%S"), "chunks": make_chunks(manifest, args.chunk_tiles),
                 "finish": None, "nav": {}}
        save_state(state_path, state)
    stages = set(args.stages.split(","))
    n_assets = len(manifest["assets"])
    log("%s: %d assets in %d tiles, %d chunks of up to %d x %d tiles; %d spawn points" % (
        args.name, n_assets, len({tile_of(a) for a in manifest["assets"]}), len(state["chunks"]), args.chunk_tiles,
        args.chunk_tiles, len(manifest["spawn_points"])))

    baked = 0
    if "chunks" in stages:
        i = 0
        while i < len(state["chunks"]):
            ch = state["chunks"][i]
            if ch.get("done"):
                i += 1
                continue
            if args.max_chunks and baked >= args.max_chunks:
                log("stopping after %d chunks (--max-chunks)" % baked)
                return 0
            first = i == 0
            cm = os.path.join(args.work, "%s.json" % ch["id"])
            na, nt = chunk_manifest(manifest, ch, first, cm)
            rep = os.path.join(args.work, "%s_report.json" % ch["id"])
            if os.path.exists(rep):
                os.remove(rep)
            sargs = ["--manifest", cm, "--name", args.name, "--report", rep, "--map-root", args.map_root,
                     "--level-mode", "new" if first else "append", "--no-navmesh", "--no-tm-cache",
                     "--far-ring", "none"]     # the manifest's far ring goes in once, at the finish
            if xodr:
                sargs += ["--xodr", xodr]
            sargs += args.extra.split()
            wait_until_free(args)
            log("chunk %s (%d/%d): %d tiles, %d assets, %d textures, %s" % (
                ch["id"], i + 1, len(state["chunks"]), len(ch["tiles"]), na, nt, "new level" if first else "append"))
            res = run_watched(editor_cmd(args, sargs), os.path.join(args.work, "logs", ch["id"] + ".log"),
                              args.max_rss_gb, args.min_avail_gb)
            report = None
            if os.path.exists(rep):
                with open(rep) as f:
                    report = json.load(f)
            ok = not res["killed"] and report is not None and report.get("level_saved")
            ch.update(res, assets=na, textures=nt, attempts=ch.get("attempts", 0) + 1)
            if ok:
                ch.update(done=True, actors=report.get("actors_placed"), spawn_points=report.get("spawn_points_placed"),
                          textured_materials=report.get("textured_materials"), editor_seconds=report.get("seconds"))
                log("chunk %s done: %d actors, %.0f s, peak %.1f GB" % (ch["id"], report.get("actors_placed") or 0,
                                                                         res["seconds"], res["peak_rss_gb"]))
                for w in report.get("warnings") or []:     # e.g. the lawn master missing: say it in the city log
                    log("chunk %s WARNING %s" % (ch["id"], w))
                baked += 1
                i += 1
            elif res["killed"] and len(ch["tiles"]) > 1 and not first:
                a, b = split(ch)
                log("chunk %s killed (%s): split into %s (%d tiles) and %s (%d tiles)" % (
                    ch["id"], res["killed"], a["id"], len(a["tiles"]), b["id"], len(b["tiles"])))
                ch["split"] = True
                state.setdefault("splits", []).append(dict(ch))
                state["chunks"][i:i + 1] = [a, b]
            else:
                save_state(state_path, state)
                log("chunk %s failed (%s); see %s" % (ch["id"], res["killed"] or "rc %s, report %s" % (
                    res["rc"], "missing" if report is None else "level not saved"),
                    os.path.join(args.work, "logs", ch["id"] + ".log")))
                return 1
            save_state(state_path, state)

    if "finish" in stages and not (state.get("finish") or {}).get("done"):
        fm = os.path.join(args.work, "finish.json")
        finish_manifest(manifest, fm)
        rep = os.path.join(args.work, "finish_report.json")
        sargs = ["--manifest", fm, "--name", args.name, "--report", rep, "--map-root", args.map_root,
                 "--level-mode", "finish", "--no-nav-build"]
        if xodr:
            sargs += ["--xodr", xodr]
        if args.python_bin:
            sargs += ["--python-bin", args.python_bin]
        wait_until_free(args)
        log("finish: OpenDRIVE, TM cache, navigation volume")
        res = run_watched(editor_cmd(args, sargs), os.path.join(args.work, "logs", "finish.log"),
                          args.max_rss_gb, args.min_avail_gb)
        report = json.load(open(rep)) if os.path.exists(rep) else None
        state["finish"] = dict(res, done=bool(report and report.get("level_saved") and not res["killed"]),
                               tm_cache=report and report.get("tm_cache"), tm_seconds=report and report.get("tm_seconds"),
                               content_total_mb=report and report.get("content_total_mb"),
                               content_bytes=report and report.get("content_bytes"),
                               navigation=report and report.get("navigation"))
        save_state(state_path, state)
        if not state["finish"]["done"]:
            log("finish failed; see %s" % os.path.join(args.work, "logs", "finish.log"))
            return 1
        log("finish done in %.0f s (TM cache %s s), %s MB of content" % (
            res["seconds"], state["finish"]["tm_seconds"], state["finish"]["content_total_mb"]))

    if "nav" in stages:
        for b in NAV_BUILDERS:
            if (state["nav"].get(b) or {}).get("ok"):
                continue
            wait_until_free(args)
            log("navigation builder %s" % b)
            lp = os.path.join(args.work, "logs", "nav_%s.log" % b)
            res = run_watched(builder_cmd(args, b), lp, args.max_rss_gb, args.min_avail_gb)
            # the editor can exit non-zero in its shutdown handler after the builder saved: trust its result line
            res["ok"] = not res["killed"] and (res["rc"] == 0 or tail_has(lp, "finished execution (result 0)"))
            state["nav"][b] = res
            save_state(state_path, state)
            log("%s: %s in %.0f s, peak %.1f GB" % (b, "ok" if res["ok"] else "FAILED", res["seconds"],
                                                     res["peak_rss_gb"]))
            if not res["ok"]:
                return 1
    state["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    save_state(state_path, state)
    done = [c for c in state["chunks"] if c.get("done")]
    log("%s baked: %d chunks, %d actors, chunk peak %.1f GB, chunk time %.0f min" % (
        args.name, len(done), sum(c.get("actors") or 0 for c in done),
        max([c.get("peak_rss_gb") or 0 for c in done] or [0]), sum(c.get("seconds") or 0 for c in done) / 60))
    return 0


if __name__ == "__main__":
    sys.exit(main())
