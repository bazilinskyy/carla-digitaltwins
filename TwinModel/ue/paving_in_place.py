"""Red cycle paths, the concrete edge band and the footway paving into an already baked twin level, in place.

A level baked before tools/cycle_paths.py ran on its export (EhvCity, TUeCampusWin: their red came from
coupled-carla's run-time overlay strips) gets the cycle step without a re-bake, which would drop the edits made in
the editor content since (building cells, lawns, grass, facade detail):

  cycle    the cycle step on a copy of the level's own export (hard links for the meshes it never writes in place),
           with the level's own OpenDRIVE; optionally split into tile blocks run side by side (--blocks, the same
           result: each block cuts only its own meshes against the same regions). Writes, in --work:
           x/ (the export after the step), changed.txt (re-cut meshes), pieces.json (a manifest of the new pieces
           only), marked.xodr (the level's OpenDRIVE with red_asphalt in its twinPaving mark) and cycle_done.json.
  pack     the files another machine needs for the editor step (pack/: manifest, changed and new meshes, textures).
  editor   on the machine with the tree, nothing else running in it: backup (a file list and a tar of the level
           folder, its World Partition actors and the meshes to be re-imported; never overwritten), a dry run that
           checks the level was baked from this export (triangle counts), ue/reimport_meshes.py over the re-cut
           meshes, ue/bake_level.py --level-mode append with the new pieces, then the marked OpenDRIVE into the
           level, then ue/match_streaming.py (the new actors stream like the level's own meshes). Any failure
           restores the backup at once (files the step added are deleted, the tar put back). The cycle step
           itself checks per re-cut mesh that its area before = after + its pieces (area_check, exit 8).
  ground   the gate of the editor step: a server with the changed level (started by --server-start, or running),
           downward rays at points on every re-cut mesh and new piece; a point the ray finds nothing at (or only
           something far below) is a hole: any hole -> restore, else editor_state.json gets "done". The editor
           step itself only writes "editor_done" (tiles80 2026-12-23: TUeCampusWin's pieces were placed but
           streamed only near the spectator: void in two of six stills). --tag before on the level as it was.
  restore  the same restore by hand.
  mapdir   a coupled-carla map folder of the level gets the same twinPaving mark in its map.xodr; its signature
           cache and SUMO net stamp follow (the mark is no road: the net stays valid), so levelxodr.check passes and
           scenery.red_in_surface() sees the red is in the level (no run-time red strips on top).

Host Python (the TwinModel venv), not editor Python. Usage:

  paving_in_place.py cycle  --export UE --xodr LEVEL.xodr --work W [--blocks 3] [--region NL] [--no-footway-tiles]
  paving_in_place.py pack   --work W
  paving_in_place.py editor --work W --uproject P --editor UnrealEditor-Cmd --name Level [--chunk 400] [--win]
  paving_in_place.py ground --work W --uproject P --name Level --port 2996 --server-start "CMD" [--tag before]
  paving_in_place.py restore --work W --uproject P --name Level
  paving_in_place.py mapdir --work W DIR [DIR ...]

--win: the editor is the Windows one, run from WSL: paths handed to it are written C:/... (from /mnt/c/...).
Prints "[paving_in_place] <phase> exit N"; exit 0 = done. (tiles80, 2026-12-22)
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
MAP_ROOT = "/Game/Carla/Maps/Twins"
MESH_ROOT = "/Game/Carla/Static/{semantic}/Twins/{name}"
SURFACE_KINDS = None          # from cycle_paths (TARGET_KINDS | FOOT_KINDS)


def log(*a):
    print("[paving_in_place]", *a, flush=True)


def cp_module():
    sys.path.insert(0, str(TOOLS))
    sys.path.insert(0, str(TOOLS.parent))
    import cycle_paths
    return cycle_paths


def md5(path, n=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- copies

def link_copy(src: Path, dst: Path):
    """dst = src with the mesh files (meshes/**/*.glb, which the cycle step only ever replaces, never writes into)
    and the textures it never writes (all but *_paving_*: paving_textures saves those in place) hard-linked, and
    every other file copied (manifest, ATTRIBUTION.md is appended to, caches)."""
    if dst.exists():
        shutil.rmtree(dst)
    for root, dirs, files in os.walk(src):
        r = Path(root)
        rel = r.relative_to(src)
        if rel.parts and rel.parts[0] in ("cycle_backup",):
            continue
        (dst / rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            s, d = r / f, dst / rel / f
            if rel.parts and ((rel.parts[0] == "meshes" and f.endswith(".glb"))
                              or (rel.parts[0] == "textures" and "_paving_" not in f)):
                os.link(s, d)
            else:
                shutil.copy2(s, d)


# --------------------------------------------------------------------------- cycle

def cut_kinds(cp):
    """Every mesh kind the cycle step may cut or change (cycle_paths.CUT_KINDS): each such mesh goes to one block."""
    return set(getattr(cp, "CUT_KINDS", ())) | set(cp.TARGET_KINDS) | set(cp.FOOT_KINDS)


def block_manifest(man, kinds, cols):
    """A block's manifest: its tile columns' meshes of the kinds the step changes, and every other asset (read only)."""
    return dict(man, assets=[a for a in man["assets"]
                             if a["kind"] not in kinds or int(a.get("tile", [0, 0])[0]) in cols])


def tile_blocks(assets, kinds, n):
    """n groups of the surface assets' tiles, by tile column, about equal in asset count."""
    from collections import Counter
    cols = Counter(int(a.get("tile", [0, 0])[0]) for a in assets if a["kind"] in kinds)
    order = sorted(cols)
    total, per, out, cur, acc = sum(cols.values()), None, [], [], 0
    per = max(1, total / max(1, n))
    for c in order:
        cur.append(c)
        acc += cols[c]
        if acc >= per * (len(out) + 1) and len(out) < n - 1:
            out.append(set(cur))
            cur = []
    if cur:
        out.append(set(cur))
    return out


def run_cycle(py, ue, args, logf):
    cmd = ["nice", "-n", str(args.nice), py, str(TOOLS / "cycle_paths.py"), str(ue), "--region", args.region,
           "--xodr", str(args.xodr)]
    if args.no_footway_tiles:
        cmd.append("--no-footway-tiles")
    return subprocess.Popen(cmd, stdout=open(logf, "w"), stderr=subprocess.STDOUT)


def avail_gb():
    try:
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable:"):
                return int(ln.split()[1]) / 1e6
    except OSError:
        pass
    return 1e9


def rss_gb(pid):
    tot = 0
    try:
        out = subprocess.run(["ps", "-o", "rss=", "--ppid", str(pid), "-p", str(pid)], capture_output=True,
                             text=True).stdout
        tot = sum(int(x) for x in out.split())
    except Exception:  # noqa: BLE001
        pass
    return tot / 1e6


def phase_cycle(args):
    cp = cp_module()
    kinds = cut_kinds(cp)
    W = Path(args.work)
    W.mkdir(parents=True, exist_ok=True)
    src = Path(args.export)
    if (src / "cycle_backup").exists() or (json.loads((src / "manifest.json").read_text()).get("cycle_paths")):
        log("the export already went through the cycle step: give the export the level was baked from")
        return 2
    x = W / "x"
    log("copy %s -> %s" % (src, x))
    link_copy(src, x)
    man = json.loads((x / "manifest.json").read_text())
    region = (args.region or man.get("country") or "NL").upper()
    args.region = region
    if region == "NL":       # the BGT once, for every block
        cp.fetch_bgt(man, x / "bgt_cycle.json", log)
        cp.fetch_bgt(man, x / "bgt_footway.json", log, functie="voetpad", surface=cp.FOOT_SURFACE, with_plus=True)
    py = sys.executable
    t0 = time.time()
    if args.blocks <= 1:
        p = run_cycle(py, x, args, W / "cycle.log")
        rc = p.wait()
        if rc != 0:
            log("cycle step failed (exit %d), see %s" % (rc, W / "cycle.log"))
            return 3
    else:
        blocks = tile_blocks(man["assets"], kinds, args.blocks)
        dirs = []
        for k, cols in enumerate(blocks):
            d = W / ("b%d" % k)
            link_copy(x, d)
            bm = block_manifest(man, kinds, cols)
            (d / "manifest.json").write_text(json.dumps(bm, indent=1))
            dirs.append(d)
            log("block %d: tile columns %d..%d, %d surface meshes" % (
                k, min(cols), max(cols), sum(1 for a in bm["assets"] if a["kind"] in kinds)))
        todo, running, done = list(range(len(dirs))), {}, set()
        while todo or running:
            while todo and (not running or avail_gb() > args.start_gb):
                k = todo.pop(0)
                running[k] = run_cycle(py, dirs[k], args, W / ("cycle_b%d.log" % k))
                log("block %d started (pid %d), %.1f GB available" % (k, running[k].pid, avail_gb()))
                time.sleep(60)          # the OpenDRIVE read comes first: let it settle before the next
            time.sleep(15)
            if avail_gb() < args.min_avail_gb / 2:      # never squeeze the machine's other jobs: stop all of ours
                for q in running.values():
                    q.terminate()
                log("under %.1f GB available: every block stopped; run the cycle phase again later" % (
                    args.min_avail_gb / 2))
                return 3
            for k, p in list(running.items()):
                rc = p.poll()
                if rc is None:
                    if avail_gb() < args.min_avail_gb and len(running) > 1 and k == max(running):
                        p.terminate()
                        p.wait()
                        del running[k]
                        todo.insert(0, k)
                        log("block %d stopped (%.1f GB available): it runs again after the others" % (k, avail_gb()))
                        time.sleep(120)
                    continue
                del running[k]
                if rc != 0:
                    log("block %d failed (exit %d), see cycle_b%d.log" % (k, rc, k))
                    for q in running.values():
                        q.terminate()
                    return 3
                done.add(k)
                log("block %d done (%.0f min so far)" % (k, (time.time() - t0) / 60))
        merge_blocks(x, dirs, man, kinds)
    out = finish_cycle(cp, W, x, Path(args.xodr))
    out.update(seconds=round(time.time() - t0), blocks=args.blocks, export=str(src))
    ab = out["area_check"]
    log("area check: %d re-cut meshes lost %.0f m2, their pieces cover %.0f m2; %d meshes off, %d pieces without "
        "their mesh" % (ab["meshes"], ab["lost_m2"], ab["pieces_m2"], len(ab["bad"]), len(ab["orphans"])))
    if ab["bad"] or ab["orphans"]:
        (W / "area_check.json").write_text(json.dumps(ab, indent=1))
        log("the cycle result does not add up (area_check.json): no cycle_done.json, nothing to put in a level")
        return 8
    (W / "cycle_done.json").write_text(json.dumps(out, indent=1))
    log("cycle done: %s" % json.dumps({k: out[k] for k in ("changed", "pieces", "painted", "seconds")}))
    return 0


def merge_blocks(x, dirs, man, kinds):
    """The blocks' results into x: re-cut meshes and new pieces hard-linked in, the manifest put together in the
    export's order, textures and the report joined."""
    by, came = {}, {}
    new, tex, reps, files, credit = [], dict(man.get("textures") or {}), [], [], []
    for d in dirs:
        bm = json.loads((d / "manifest.json").read_text())
        cyc = bm.get("cycle_paths") or {}
        mine = set(cyc.get("files") or [])
        recut = {str(p.relative_to(d / "cycle_backup")) for p in (d / "cycle_backup").rglob("*.glb")} \
            if (d / "cycle_backup").exists() else set()
        for a in bm["assets"]:
            if a["file"] in mine:
                new.append(a)
            elif a["file"] in recut:
                by[a["asset"]] = a
            else:
                continue
            if a["file"] in came:       # a mesh in two blocks: a kind the step changes is missing from cut_kinds
                raise RuntimeError("%s comes from %s and %s: its kind %r is not in the block split (cut_kinds)"
                                   % (a["asset"], came[a["file"]], d.name, a.get("kind")))
            came[a["file"]] = d.name
            dst = x / a["file"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                dst.unlink()
            os.link(d / a["file"], dst)
        for rel in recut:      # the originals, so x/cycle_backup lists the re-cut meshes as a single run would
            b = x / "cycle_backup" / rel
            b.parent.mkdir(parents=True, exist_ok=True)
            if not b.exists():
                os.link(d / "cycle_backup" / rel, b)
        for k, v in (bm.get("textures") or {}).items():
            if k not in tex:
                tex[k] = v
                for f in (v.values() if isinstance(v, dict) else []):
                    if isinstance(f, str) and (d / f).is_file() and not (x / f).exists():
                        (x / f).parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(d / f, x / f)
        if (d / "textures").is_dir():
            for f in (d / "textures").iterdir():
                if f.is_file() and not (x / "textures" / f.name).exists():
                    (x / "textures").mkdir(exist_ok=True)
                    shutil.copy2(f, x / "textures" / f.name)
        reps.append(cyc.get("report") or {})
        files += cyc.get("files") or []
        credit += [c for c in cyc.get("credit") or [] if c not in credit]
    assets = [by.get(a["asset"], a) for a in man["assets"]] + new
    painted = {}
    for r in reps:
        for k, v in (r.get("painted_m2") or {}).items():
            painted[k] = round(painted.get(k, 0.0) + v, 1)
    foot = {}
    for r in reps:
        for k, v in (r.get("footway") or {}).items():
            if isinstance(v, dict) and "assets" in v:
                f = foot.setdefault(k, {"assets": 0, "m2": 0.0})
                f["assets"] += v["assets"]
                f["m2"] = round(f["m2"] + v["m2"], 1)
            elif k in ("bgt_footways", "tiles_on", "footway_styles"):
                foot[k] = v
    rep = dict(reps[0] if reps else {}, painted_m2=painted, assets=len(new), footway=foot, blocks=len(dirs))
    out = dict(man, assets=assets, textures=tex,
               cycle_paths={"version": 1, "report": rep, "files": files, "credit": credit})
    (x / "cycle_backup").mkdir(exist_ok=True)
    shutil.copy2(x / "manifest.json", x / "cycle_backup" / "manifest.json")
    (x / "manifest.json").write_text(json.dumps(out, indent=1))
    att0 = dirs[0] / (man.get("attribution") or "ATTRIBUTION.md")
    if att0.exists():
        shutil.copy2(att0, x / att0.name)


def finish_cycle(cp, W, x, xodr):
    man = json.loads((x / "manifest.json").read_text())
    cyc = man.get("cycle_paths") or {}
    new = set(cyc.get("files") or [])
    recut = sorted(str(p.relative_to(x / "cycle_backup")) for p in (x / "cycle_backup").rglob("*.glb")) \
        if (x / "cycle_backup").exists() else []
    rset = set(recut)
    changed = [a["asset"] for a in man["assets"] if a["file"] in rset]
    pieces = [a for a in man["assets"] if a["file"] in new]
    (W / "changed.txt").write_text("".join(n + "\n" for n in changed))
    used = {a.get("texture") for a in pieces}
    pm = dict(man, assets=pieces, textures={k: v for k, v in (man.get("textures") or {}).items() if k in used})
    pm.pop("far_ring", None)
    pm.pop("window_instances", None)
    pm["_path_note"] = "tiles80 paving_in_place: the new pieces only (files relative to x/)"
    (x / "pieces.json").write_text(json.dumps(pm, indent=1))
    painted = (cyc.get("report") or {}).get("painted_m2") or {}
    mark = None
    if painted:
        mark = cp.mark_xodr(xodr, W / "marked.xodr")
    area = area_balance(x, man, set(changed), pieces)
    by_tex = {}
    for a in pieces:
        by_tex[a.get("texture")] = by_tex.get(a.get("texture"), 0) + 1
    return {"changed": len(changed), "pieces": len(pieces), "pieces_by_texture": by_tex, "painted": painted,
            "footway": (cyc.get("report") or {}).get("footway"), "twinPaving": mark, "area_check": area,
            "xodr_in": str(xodr), "xodr_in_md5": md5(xodr),
            "marked_md5": md5(W / "marked.xodr") if mark else None,
            "code": subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True,
                                   text=True).stdout.strip() or None}


# red, edge band, footway tiles / clinker / pavers, the default tiles, cycle crossings (tools/cycle_paths.py)
PIECE_SUFFIX = re.compile(r"_(cy|eb|fw|fwk|fwp|fwd|cx)$")


def source_of(piece):
    """The mesh a piece was cut from: its name without the pass suffixes (X_cy, X_eb, X_fw... of mesh X)."""
    n = piece
    while PIECE_SUFFIX.search(n):
        n = PIECE_SUFFIX.sub("", n)
    return n


def plan_area(path):
    """Area of a glb mesh seen from above (m2): the cycle step cuts in plan, so a re-cut mesh plus its pieces must
    cover what the mesh covered."""
    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    from twinmodel.export.ue import gltf_to_model, read_glb
    g = read_glb(path)
    f = g["faces"].astype(np.int64)
    if not len(f):
        return 0.0
    t = gltf_to_model(g["positions"].astype(float))[f]
    u, v = t[:, 1, :2] - t[:, 0, :2], t[:, 2, :2] - t[:, 0, :2]
    return float(0.5 * np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum())


def area_balance(x, man, changed, pieces, tol_rel=0.005, tol_m2=0.5):
    """Per re-cut mesh: area before = area after + area of its pieces (plan view, within tol). A mesh cut to
    nothing, a piece written short or a piece without its mesh shows here before anything goes into a level.
    -> {"meshes", "lost_m2", "pieces_m2", "bad": [[mesh, tile, before, after, pieces]], "orphans": [...]}"""
    by = {a["asset"]: a for a in man["assets"]}
    pcs = {}
    orphans = []
    for a in pieces:
        src = source_of(a["asset"])
        if src not in by or src not in changed:
            orphans.append(a["asset"])
            continue
        pcs[src] = pcs.get(src, 0.0) + plan_area(x / a["file"])
    bad, lost, got = [], 0.0, 0.0
    for n in changed:
        a = by[n]
        before = plan_area(x / "cycle_backup" / a["file"])
        after = plan_area(x / a["file"])
        p = pcs.get(n, 0.0)
        lost += before - after
        got += p
        if abs(before - after - p) > max(tol_m2, tol_rel * before):
            bad.append([n, a.get("tile"), round(before, 2), round(after, 2), round(p, 2)])
    return {"meshes": len(changed), "lost_m2": round(lost, 1), "pieces_m2": round(got, 1), "bad": bad,
            "orphans": orphans}


# --------------------------------------------------------------------------- pack

def phase_pack(args):
    W = Path(args.work)
    x, pk = W / "x", W / "pack"
    if pk.exists():
        shutil.rmtree(pk)
    man = json.loads((x / "manifest.json").read_text())
    changed = set((W / "changed.txt").read_text().split())
    pieces = json.loads((x / "pieces.json").read_text())
    need = {a["file"] for a in man["assets"] if a["asset"] in changed} | {a["file"] for a in pieces["assets"]}
    for v in (pieces.get("textures") or {}).values():
        for f in (v.values() if isinstance(v, dict) else []):
            if isinstance(f, str) and (x / f).is_file():
                need.add(f)
    # the re-cut meshes as they were: the editor step's dry run checks the level against them (2026-12-23: missing in
    # the copy on win5090, the step stopped there and restored)
    need |= {"cycle_backup/" + a["file"] for a in man["assets"] if a["asset"] in changed}
    need.add("cycle_backup/manifest.json")
    for f in sorted(need):
        (pk / "x" / f).parent.mkdir(parents=True, exist_ok=True)
        os.link(x / f, pk / "x" / f)
    for f in ("manifest.json", "pieces.json"):
        shutil.copy2(x / f, pk / "x" / f)
    for f in ("changed.txt", "marked.xodr", "cycle_done.json"):
        if (W / f).exists():
            shutil.copy2(W / f, pk / f)
    log("pack: %d files in %s (copy the folder as the --work of the editor step)" % (len(need) + 2, pk))
    return 0


# --------------------------------------------------------------------------- editor

def content_dirs(uproject, name):
    c = Path(uproject).parent / "Content"
    out = [c / "Carla/Maps/Twins" / name,
           c / "Carla/__ExternalActors__/Carla/Maps/Twins" / name,
           c / "Carla/__ExternalObjects__/Carla/Maps/Twins" / name]
    out += sorted(p for p in (c / "Carla/Static").glob("*/Twins/" + name) if p.is_dir())
    return c, out


def mesh_file(c, semantic, name, asset):
    return c / "Carla/Static" / semantic / "Twins" / name / (asset + ".uasset")


def winpath(p, win):
    p = str(p)
    if win:
        m = re.match(r"^/mnt/([a-z])/(.*)$", p)
        if m:
            return "%s:/%s" % (m.group(1).upper(), m.group(2))
    return p


def editor_run(args, script, sargs, logf, marker):
    script_line = " ".join([winpath(script, args.win)] + [winpath(s, args.win) if str(s).startswith("/") else str(s)
                                                          for s in sargs])
    cmd = [args.editor, winpath(args.uproject, args.win), "-run=pythonscript", "-script=" + script_line,
           "-unattended", "-nosplash", "-nullrhi", "-nosound", "-stdout", "-FullStdOutLogOutput"]
    if not args.distance_fields:
        # no mesh distance-field builds in the commandlet (zehv80, 2026-12-22: a tree whose DDC lacks a level's
        # distance fields builds one per loaded mesh, and every import waits: 0.2 instead of 32 glb/s); they are
        # built when the level is next run or cooked
        cmd.append("-ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False")
    env = dict(os.environ, COUPLED_CARLA_MUTE="1", SDL_AUDIODRIVER="dummy")
    t0 = time.time()
    with open(logf, "w") as fh:
        try:
            rc = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env,
                                timeout=args.editor_timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    text = Path(logf).read_text(errors="replace").replace("\r", "")
    m = re.findall(r"\[%s\] exit (\d+)" % re.escape(marker), text)
    log("%s: editor exit %s, script exit %s, %.0f s" % (Path(logf).name, rc, m[-1] if m else "none",
                                                       time.time() - t0))
    return int(m[-1]) if m else 99


def snapshot(dirs):
    out = {}
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                p = os.path.join(root, f)
                st = os.stat(p)
                out[p] = [st.st_size, int(st.st_mtime)]
    return out


def do_backup(args, W, c, dirs, changed_files):
    bk = W / "backup"
    if (bk / "done").exists():
        log("backup exists (%s): kept" % bk)
        return bk
    bk.mkdir(parents=True, exist_ok=True)
    snap = snapshot(dirs)
    (bk / "files.json").write_text(json.dumps(snap))
    t0 = time.time()
    with tarfile.open(bk / "before.tar", "w") as tf:
        for d in dirs[:3]:
            if d.exists():
                tf.add(d, arcname=str(d.relative_to(c)))
        for f in changed_files:
            tf.add(f, arcname=str(f.relative_to(c)))
    (bk / "done").write_text(time.strftime("%F %T"))
    log("backup: %d files listed, tar %.1f GB in %.0f s -> %s" % (
        len(snap), (bk / "before.tar").stat().st_size / 1e9, time.time() - t0, bk))
    return bk


def do_restore(W, c, dirs):
    bk = W / "backup"
    if not (bk / "done").exists():
        log("no backup to restore")
        return 1
    snap = json.loads((bk / "files.json").read_text())
    gone = 0
    for d in dirs:
        for root, _, files in os.walk(d):
            for f in files:
                p = os.path.join(root, f)
                if p not in snap:
                    os.unlink(p)
                    gone += 1
    with tarfile.open(bk / "before.tar") as tf:
        tf.extractall(c, **({"filter": "tar"} if hasattr(tarfile, "tar_filter") else {}))
    bad = [p for p, (s, _) in snap.items() if not os.path.exists(p) or os.path.getsize(p) != s]
    log("restored: %d added files deleted, tar put back, %d files differ from the list" % (gone, len(bad)))
    (W / "editor_state.json").write_text(json.dumps({"restored": time.strftime("%F %T")}))
    return 0 if not bad else 4


def tri_count(path):
    sys.path.insert(0, str(TOOLS.parent))
    from twinmodel.export.ue import read_glb
    return int(len(read_glb(path)["faces"]))


def phase_editor(args):
    W = Path(args.work)
    x = W / "x"
    c, dirs = content_dirs(args.uproject, args.name)
    if not (c / "Carla/Maps/Twins" / args.name / (args.name + ".umap")).exists():
        log("no level %s in %s" % (args.name, c))
        return 2
    man = json.loads((x / "manifest.json").read_text())
    changed = (W / "changed.txt").read_text().split()
    by = {a["asset"]: a for a in man["assets"]}
    pieces = json.loads((x / "pieces.json").read_text())
    cfiles = [mesh_file(c, by[n]["semantic"], args.name, n) for n in changed]
    miss = [str(f) for f in cfiles if not f.exists()]
    if miss:
        log("%d meshes to re-import are not in the tree (first %s): wrong level or export" % (len(miss), miss[0]))
        return 2
    have = {a["asset"] for a in pieces["assets"] if mesh_file(c, a["semantic"], args.name, a["asset"]).exists()}
    state_f = W / "editor_state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    if state.get("restored"):
        state = {}
    if have and not state.get("append"):
        log("%d new pieces already exist in the tree but no append of ours is recorded: stop" % len(have))
        return 2
    need = sum(f.stat().st_size for f in cfiles) + sum(sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
                                                     for d in dirs[:3] if d.exists())
    free = shutil.disk_usage(c).free
    est = need + 6 * sum((x / a["file"]).stat().st_size for a in pieces["assets"])
    log("disk: %.0f GB free, backup + new content about %.1f GB, floor %d GB" % (free / 1e9, est / 1e9, args.floor_gb))
    if not (W / "backup" / "done").exists() and free - est < args.floor_gb * 1e9:
        log("not enough disk")
        return 2
    do_backup(args, W, c, dirs, cfiles)

    def fail(msg, rc=5):
        log("FAILED: %s" % msg)
        if args.no_restore:
            log("--no-restore: the tree is left as it is; restore with the restore phase")
            return rc
        do_restore(W, c, dirs)
        return rc

    def save():
        state_f.write_text(json.dumps(state, indent=1))

    logs = W / "logs"
    logs.mkdir(exist_ok=True)
    rim = HERE / "reimport_meshes.py"
    if not state.get("verified"):
        lst = W / "changed_all.txt"
        lst.write_text("\n".join(changed) + "\n")
        rep = W / "dryrun_report.json"
        rc = editor_run(args, rim, ["--manifest", x / "manifest.json", "--name", args.name, "--assets", "@" + winpath(lst, args.win),
                                    "--report", rep, "--dry-run"], logs / "dryrun.log", "reimport_meshes")
        if rc != 0 or not rep.exists():
            return fail("the dry run failed (%s)" % rc)
        r = json.loads(rep.read_text())
        orig = {a["asset"]: a for a in json.loads((x / "cycle_backup" / "manifest.json").read_text())["assets"]}
        bad, tri_same = [], 0
        for n in changed:
            got = r["assets"].get(n) or {}
            want, box = (orig.get(n) or {}).get("bbox_ue"), got.get("bbox_before")
            off = None if not (want and box) else max(abs(u - v) for k in ("min", "max")
                                                       for u, v in zip(want[k], box[k]))
            if off is None or off > args.bbox_cm:
                bad.append((n, off))
            if got.get("triangles_before") == tri_count(x / "cycle_backup" / by[n]["file"]):
                tri_same += 1
        log("dry run: %d of %d meshes have the export's box (within %.0f cm); %d the same triangle count" % (
            len(changed) - len(bad), len(changed), args.bbox_cm, tri_same))
        if len(bad) > args.max_mismatch * max(1, len(changed)):
            (W / "mismatch.json").write_text(json.dumps(bad, indent=1))
            log("the level was not baked from this export (mismatch.json): nothing changed")
            return 6
        state["verified"] = len(changed) - len(bad)
        save()
    chunks = [changed[i:i + args.chunk] for i in range(0, len(changed), args.chunk)]
    for k, ch in enumerate(chunks):
        if k < state.get("reimport", 0):
            continue
        lst = W / ("changed_%03d.txt" % k)
        lst.write_text("\n".join(ch) + "\n")
        rep = W / ("reimport_%03d.json" % k)
        rc = editor_run(args, rim, ["--manifest", x / "manifest.json", "--name", args.name, "--assets", "@" + winpath(lst, args.win),
                                    "--report", rep], logs / ("reimport_%03d.log" % k), "reimport_meshes")
        if rc != 0 or not rep.exists() or json.loads(rep.read_text()).get("reimported") != len(ch):
            return fail("re-import chunk %d of %d (exit %s)" % (k + 1, len(chunks), rc))
        state["reimport"] = k + 1
        save()
    pa = pieces["assets"]
    # each append opens the level (EhvCity: 27k actors, minutes per load): bigger chunks than the re-imports; the
    # pieces are imported before the level is opened (bake_level), the fast order
    pchunks = [pa[i:i + args.append_chunk] for i in range(0, len(pa), args.append_chunk)]
    for k, ch in enumerate(pchunks):
        if k < state.get("append", 0):
            continue
        pm = x / ("pieces_%03d.json" % k)
        pm.write_text(json.dumps(dict(pieces, assets=ch)))
        rep = W / ("append_%03d.json" % k)
        if rep.exists():
            rep.unlink()
        rc = editor_run(args, HERE / "bake_level.py",
                        ["--manifest", pm, "--name", args.name, "--report", rep, "--map-root", args.map_root,
                         "--level-mode", "append", "--no-navmesh", "--no-tm-cache", "--far-ring", "none"],
                        logs / ("append_%03d.log" % k), "bake_level")
        r = json.loads(rep.read_text()) if rep.exists() else {}
        if rc != 0 or not r.get("level_saved") or r.get("actors_placed") != len(ch):
            return fail("append chunk %d of %d (exit %s, placed %s of %d)" % (
                k + 1, len(pchunks), rc, r.get("actors_placed"), len(ch)))
        state["append"] = k + 1
        save()
    if not state.get("streaming"):
        # the appended actors stream like the level's own twin meshes (a whole-twin level keeps them always
        # loaded); bake_level does so itself since 2026-12-23, this also repairs and checks it
        lab = W / "labels.txt"
        lab.write_text("".join("SM_%s\n" % a["asset"] for a in pa))
        rep = W / "streaming.json"
        rc = editor_run(args, HERE / "match_streaming.py", ["--name", args.name, "--map-root", args.map_root,
                                                            "--labels", "@" + winpath(lab, args.win), "--report", rep],
                        logs / "streaming.log", "match_streaming")
        r = json.loads(rep.read_text()) if rep.exists() else {}
        if rc != 0 or r.get("added_missing"):
            return fail("streaming check (exit %s, %s of %d pieces without an actor)" % (
                rc, r.get("added_missing"), len(pa)))
        log("streaming: whole twin %s, %d pieces switched to always loaded" % (r.get("whole_twin"), r.get("switched", 0)))
        state["streaming"] = {k: r.get(k) for k in ("whole_twin", "added_found", "switched")}
        save()
    if (W / "marked.xodr").exists():
        dst = c / "Carla/Maps/Twins" / args.name / "OpenDrive" / (args.name + ".xodr")
        shutil.copyfile(W / "marked.xodr", dst)
        state["xodr"] = md5(dst)
        log("OpenDRIVE with the twinPaving mark -> %s" % dst)
    if args.no_ground_gate:
        state["done"] = time.strftime("%F %T")
    else:
        state["editor_done"] = time.strftime("%F %T")
    save()
    log("editor step done: %d re-imported, %d pieces placed%s" % (
        len(changed), len(pa), "" if args.no_ground_gate else "; the ground phase decides (holes -> restore)"))
    return 0


# --------------------------------------------------------------------------- ground gate

def sample_points(x, assets, per_mesh=12):
    """Up to per_mesh points on each mesh, CARLA frame (m: x, -y, z of the model): the centroids of its largest
    upward-facing triangles. Where the level is right, a downward ray there hits that surface."""
    sys.path.insert(0, str(HERE.parent))
    import numpy as np
    from twinmodel.export.ue import gltf_to_model, read_glb
    out = []
    for a in assets:
        g = read_glb(x / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        t = gltf_to_model(g["positions"].astype(float))[f]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        area = 0.5 * np.abs(n[:, 2])
        up = np.nonzero(np.abs(n[:, 2]) > 0.7 * np.linalg.norm(n, axis=1) + 1e-12)[0]
        if not len(up):
            continue
        pick = up[np.argsort(-area[up])[:per_mesh]]
        for c in t[pick].mean(axis=1):
            out.append((a["asset"], float(c[0]), float(-c[1]), float(c[2])))
    return out


def classify(hit_z, z, tol=0.5):
    """ok: the ray meets the surface; covered: something above it (a roof, a bridge, the ground over a groundplane
    piece); hole: nothing there, or only something far below (the void the tiles80 stills showed)."""
    if hit_z is None or hit_z < z - tol:
        return "hole"
    return "ok" if hit_z <= z + tol else "covered"


def cells_of(points, size=250.0):
    cells = {}
    for p in points:
        cells.setdefault((int(p[1] // size), int(p[2] // size)), []).append(p)
    return cells


def cast_settled(cast, group, tol, wait, step=5.0, sleep=None, clock=None):
    """Rays at the points of one group (a cell after the spectator moved there, or the whole level), re-casting the
    holes every `step` s until none is left or `wait` s have passed. A server streams a World Partition cell in over
    several seconds after the spectator arrives (EhvCity 2026-12-23: 5-25 s per cell, a fixed 10 s wait reported
    whole cells as holes); a hole still there after `wait` is real.
    -> ([(asset, x, y, z, verdict)], seconds waited, re-cast passes)"""
    sleep, clock = sleep or time.sleep, clock or time.time
    verdict = {}
    for i, (a, px, py, pz) in enumerate(group):
        verdict[i] = classify(cast(px, py, pz), pz, tol)
    t0 = clock()
    waited, passes = 0.0, 0
    while any(v == "hole" for v in verdict.values()) and clock() - t0 < wait:
        sleep(step)
        waited, passes = clock() - t0, passes + 1
        for i in [i for i, v in verdict.items() if v == "hole"]:
            a, px, py, pz = group[i]
            verdict[i] = classify(cast(px, py, pz), pz, tol)
    return [(a, px, py, pz, verdict[i]) for i, (a, px, py, pz) in enumerate(group)], waited, passes


def ground_summary(rows, before=None):
    """rows: [(asset, x, y, z, verdict)] -> counts, per-mesh holes, and (with the before rows) the points that met
    the surface before and meet nothing now."""
    cnt = {"ok": 0, "covered": 0, "hole": 0}
    per = {}
    for r in rows:
        cnt[r[4]] += 1
        if r[4] == "hole":
            per[r[0]] = per.get(r[0], 0) + 1
    out = dict(cnt, points=len(rows), hole_meshes=len(per),
               worst=sorted(per.items(), key=lambda kv: -kv[1])[:20])
    if before is not None:
        was = {(r[0], round(r[1], 2), round(r[2], 2)): r[4] for r in before}
        out["lost_since_before"] = sum(1 for r in rows if r[4] == "hole"
                                       and was.get((r[0], round(r[1], 2), round(r[2], 2))) in ("ok", "covered"))
    return out


def port_taken(host, port):
    import socket
    with socket.socket() as so:
        so.settimeout(2)
        return so.connect_ex((host, port)) == 0


def wait_port_free(host, port, timeout=120, step=2.0, taken=port_taken, sleep=time.sleep, clock=time.time):
    """True once nothing listens on host:port. A server stopped just before may still be shutting down: the next
    one then fails to bind the RPC port and exits (2026-12-23: the second ground check got no server)."""
    t0 = clock()
    while taken(host, port):
        if clock() - t0 >= timeout:
            return False
        sleep(step)
    return True


def stop_group(srv, grace=60):
    """Stop a server started in its own session: SIGTERM its whole process group, wait until no process of the group
    is left (the shell exits long before UnrealEditor does), SIGKILL what is still there after `grace` seconds."""
    import signal
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(srv.pid, sig)
        except ProcessLookupError:
            return
        t0 = time.time()
        while time.time() - t0 < grace:
            try:
                srv.wait(timeout=1)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(srv.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(1)


def connect_world(carla, host, port, name, wait_s, alive=lambda: True, step=10.0, sleep=time.sleep,
                  clock=time.time):
    """(client, world) once the server on host:port has level `name` loaded, else (None, None) after wait_s or when
    alive() turns False. A NEW carla.Client per try: one made before the server listens never connects later
    (its rpc connection stays failed), which kept the 2026-12-23 ground check waiting on a running server."""
    t0 = clock()
    while clock() - t0 < wait_s:
        try:
            c = carla.Client(host, port)
            c.set_timeout(30)
            w = c.get_world()
            if w.get_map().name.split("/")[-1] == name:
                return c, w
        except RuntimeError:
            pass
        if not alive():
            break
        sleep(step)
    return None, None


def phase_ground(args):
    """Downward rays from a running server at points on every re-cut mesh and every new piece. Gate of the editor
    step: holes -> restore (unless --no-restore), else the step is done. --tag before: the same points on the level
    as it is (no gate), for the comparison."""
    W = Path(args.work)
    x = W / "x"
    man = json.loads((x / "manifest.json").read_text())
    changed = set((W / "changed.txt").read_text().split())
    pieces = json.loads((x / "pieces.json").read_text())["assets"]
    assets = [a for a in man["assets"] if a["asset"] in changed] + pieces
    pts = sample_points(x, assets, args.per_mesh)
    state_f = W / "editor_state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    if args.tag == "after" and not state.get("editor_done") and not state.get("done"):
        log("no finished editor step recorded: nothing to check")
        return 9
    streaming = args.streaming
    if streaming == "auto":
        sj = W / "streaming.json"
        streaming = "whole" if (sj.exists() and json.loads(sj.read_text()).get("whole_twin")) else "cells"
    log("ground check (%s): %d points on %d meshes, streaming %s" % (args.tag, len(pts), len(assets), streaming))
    srv = None
    if args.server_start:
        if not wait_port_free(args.host, args.port):
            log("port %d still taken after 120 s: not starting a server" % args.port)
            return 4
        srv = subprocess.Popen(args.server_start, shell=True, start_new_session=True, stdin=subprocess.DEVNULL,
                               stdout=open(W / ("ground_server_%s.out" % args.tag), "w"), stderr=subprocess.STDOUT)
    rows, rc, waits = [], 0, []
    try:
        import carla
        alive = (lambda: srv.poll() is None) if (srv is not None and not args.server_stop) else (lambda: True)
        c, w = connect_world(carla, args.host, args.port, args.name, args.server_wait_min * 60, alive)
        if w is None:
            log("no server with %s on %s:%d" % (args.name, args.host, args.port))
            rc = 4
        else:
            c.set_timeout(120)
            time.sleep(args.settle)
            if streaming == "whole":
                groups = [(None, pts)]        # the spectator stays where the server put it: all must be there
            else:
                cells = sorted(cells_of(pts).items())
                step = max(1, len(cells) // max(1, args.max_cells))
                groups = [(k, v) for k, v in cells[::step]]
            spec = w.get_spectator()
            for k, g in groups:
                if k is not None:
                    cx, cy = (k[0] + 0.5) * 250.0, (k[1] + 0.5) * 250.0
                    cz = max(p[3] for p in g) + 30.0
                    spec.set_transform(carla.Transform(carla.Location(cx, cy, cz), carla.Rotation(pitch=-90)))
                    time.sleep(args.cell_settle)

                def cast(px, py, pz):
                    hit = w.cast_ray(carla.Location(px, py, pz + 3.0), carla.Location(px, py, pz - 5.0))
                    return hit[0].location.z if hit else None
                got, waited, passes = cast_settled(cast, g, args.tol, args.hole_wait, args.hole_step)
                rows += got
                waits.append((round(waited, 1), passes))
    finally:
        if srv is not None:
            if args.server_stop:
                subprocess.run(args.server_stop, shell=True, stdin=subprocess.DEVNULL)
            else:
                stop_group(srv)
            wait_port_free(args.host, args.port)
    bf = W / "ground_before.json"
    before = json.loads(bf.read_text())["rows"] if (args.tag == "after" and bf.exists()) else None
    summ = ground_summary(rows, before)
    summ["hole_wait_max_s"] = max([v[0] for v in waits] or [0.0])
    summ["groups_waited"] = sum(1 for v in waits if v[1] > 0)
    (W / ("ground_%s.json" % args.tag)).write_text(json.dumps({"summary": summ, "rows": rows}))
    log("ground check (%s): %s" % (args.tag, json.dumps({k: summ[k] for k in summ if k != "worst"})))
    if args.tag != "after":
        return rc
    if rc == 0 and summ["points"] and summ["hole"] <= args.max_holes:
        state["ground"] = {k: summ[k] for k in summ if k != "worst"}
        state["done"] = time.strftime("%F %T")
        state_f.write_text(json.dumps(state, indent=1))
        log("ground check passed: the in-place step is done")
        return 0
    log("FAILED: %s" % ("no server" if rc else "%d holes on %d meshes (worst %s)" % (
        summ["hole"], summ["hole_meshes"], summ["worst"][:5])))
    if args.no_restore:
        log("--no-restore: the tree is left as it is; restore with the restore phase")
        return 7
    c_, dirs = content_dirs(args.uproject, args.name)
    do_restore(W, c_, dirs)
    return 7


def phase_restore(args):
    W = Path(args.work)
    c, dirs = content_dirs(args.uproject, args.name)
    return do_restore(W, c, dirs)


# --------------------------------------------------------------------------- coupled-carla map folders

def phase_mapdir(args):
    cp = cp_module()
    W = Path(args.work)
    marked = W / "marked.xodr"
    if not marked.exists():
        log("no marked.xodr (nothing painted red): map folders unchanged")
        return 0
    sys.path.insert(0, args.coupled_carla)
    from coupledcarla import levelxodr
    want = levelxodr.file_signature(marked)
    rc = 0
    for d in args.dirs:
        d = Path(d)
        xo = d / "map.xodr"
        if not xo.exists():
            log("%s: no map.xodr" % d)
            rc = 1
            continue
        old = levelxodr.map_signature(d)
        if old["paving"] == want["paving"] and old["hash"] == want["hash"]:
            log("%s: already marked" % d)
            continue
        if old.get("road_hashes") != want.get("road_hashes"):
            log("%s: map.xodr's roads differ from the level's: not changed (refresh it from the level first)" % d)
            rc = 1
            continue
        bk = d / ("map.xodr.before-paving-%s" % time.strftime("%Y%m%d"))
        if not bk.exists():
            shutil.copy2(xo, bk)
        st = xo.stat()
        cp.mark_xodr(xo, xo)
        os.utime(xo, (st.st_atime, st.st_mtime))
        new = levelxodr.store_signature(d)
        stamp = d / "net_source.json"
        if stamp.exists():
            s = json.loads(stamp.read_text())
            if s.get("xodr_hash") == old["hash"]:
                s["xodr_hash"] = levelxodr.map_signature(d)["hash"]
                stamp.write_text(json.dumps(s))
        log("%s: twinPaving %s (signature %s -> %s; backup %s)" % (d, ",".join(new["paving"]), old["hash"][:8],
                                                                   new["hash"][:8], bk.name))
    return rc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="phase", required=True)
    a = sub.add_parser("cycle")
    a.add_argument("--export", required=True)
    a.add_argument("--xodr", required=True, help="the level's own OpenDRIVE")
    a.add_argument("--work", required=True)
    a.add_argument("--region", default=None)
    a.add_argument("--no-footway-tiles", action="store_true")
    a.add_argument("--blocks", type=int, default=1)
    a.add_argument("--nice", type=int, default=19)
    a.add_argument("--start-gb", type=float, default=20.0, help="start another block only above this available")
    a.add_argument("--min-avail-gb", type=float, default=8.0, help="stop the last block below this available")
    a = sub.add_parser("pack")
    a.add_argument("--work", required=True)
    for nm in ("editor", "restore", "ground"):
        a = sub.add_parser(nm)
        a.add_argument("--work", required=True)
        a.add_argument("--uproject", required=True)
        a.add_argument("--name", required=True)
        a.add_argument("--editor", default=None)
        a.add_argument("--map-root", default=MAP_ROOT)
        a.add_argument("--chunk", type=int, default=400)
        a.add_argument("--append-chunk", type=int, default=2000)
        a.add_argument("--win", action="store_true")
        a.add_argument("--floor-gb", type=float, default=100.0)
        a.add_argument("--editor-timeout", type=int, default=4 * 3600)
        a.add_argument("--max-mismatch", type=float, default=0.02)
        a.add_argument("--bbox-cm", type=float, default=5.0)
        a.add_argument("--no-restore", action="store_true")
        a.add_argument("--distance-fields", action="store_true", help="let the commandlets build mesh distance fields")
        a.add_argument("--no-ground-gate", action="store_true", help="editor: done without the ground phase")
        if nm == "ground":
            a.add_argument("--tag", default="after", help="after: the gate; any other name: a record only "
                           "(before: compared with after)")
            a.add_argument("--host", default="127.0.0.1")
            a.add_argument("--port", type=int, default=2000)
            a.add_argument("--server-start", default=None, help="shell command starting a server with the level "
                           "(default: connect to a running one); stopped by its process group or --server-stop")
            a.add_argument("--server-stop", default=None)
            a.add_argument("--server-wait-min", type=float, default=60.0)
            a.add_argument("--settle", type=float, default=20.0, help="seconds after the level is up")
            a.add_argument("--per-mesh", type=int, default=12)
            a.add_argument("--tol", type=float, default=0.5, help="m between the hit and the mesh surface")
            a.add_argument("--max-holes", type=int, default=0)
            a.add_argument("--streaming", choices=("auto", "whole", "cells"), default="auto",
                           help="whole: never move the spectator (every mesh must be loaded wherever it is); cells: "
                                "move it over each 250 m cell first; auto: from the editor step's streaming.json")
            a.add_argument("--max-cells", type=int, default=80)
            a.add_argument("--cell-settle", type=float, default=10.0)
            a.add_argument("--hole-wait", type=float, default=120.0,
                           help="s a hole may take to fill (its cell still streaming in) before it counts; one "
                                "still there after this is a hole")
            a.add_argument("--hole-step", type=float, default=5.0)
    a = sub.add_parser("mapdir")
    a.add_argument("--work", required=True)
    a.add_argument("--coupled-carla", required=True, help="a coupled-carla checkout (for coupledcarla.levelxodr)")
    a.add_argument("dirs", nargs="+")
    args = ap.parse_args(argv)
    fn = {"cycle": phase_cycle, "pack": phase_pack, "editor": phase_editor, "restore": phase_restore,
          "ground": phase_ground, "mapdir": phase_mapdir}[args.phase]
    if args.phase == "editor" and not args.editor:
        ap.error("--editor is required")
    try:
        rc = fn(args)
    except Exception:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        rc = 1
        if args.phase == "editor" and not args.no_restore:
            W = Path(args.work)
            c, dirs = content_dirs(args.uproject, args.name)
            if (W / "backup" / "done").exists():
                do_restore(W, c, dirs)
    print("[paving_in_place] %s exit %d" % (args.phase, rc), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
