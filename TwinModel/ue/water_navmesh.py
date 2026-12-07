"""Take the water beds of an already baked twin level out of its walker navigation mesh (bake_level.py does it in
every bake since 2026-12-07: NAV_EXCLUDED_KINDS).

    python ue/water_navmesh.py --editor <engine>/Engine/Binaries/Linux/UnrealEditor \\
        --uproject <carla>/Unreal/CarlaUnreal/CarlaUnreal.uproject --name EhvCentre [--name AmsterdamDam ...] \\
        [--work <dir for logs and reports>] [--dry-run]

Per level, outside the editor, two editor runs:
  1. this file inside the editor (``-run=pythonscript``, ``--in-editor``): every static mesh of the twin whose kind
     (the asset name ``<Name>_L<layer>_<kind>_<tile x>_<tile y>``, twinmodel.export.ue) is in
     bake_level.NAV_EXCLUDED_KINDS gets bHasNavigationData off and is saved; the level itself is not opened;
  2. the WorldPartitionNavigationDataBuilder over the level: the navigation data chunks are built again without
     the beds (CarlaCrosswalkNavBuilder's boxes stay as they are: the crosswalks did not change).
A level without water beds is left alone (no builder run). The files that change: the bed meshes'
``.uasset`` (under Content/Carla/Static/<Semantic>/Twins/<Name>/) and the level's navigation data chunk actors
(under Content/Carla/__ExternalActors__/Carla/Maps/Twins/<Name>/<Name>/), which the builder may write under new
names and delete the old ones: list the folder before and after when a copy elsewhere has to follow.
One editor at a time per machine: wrap the call in the machine's editor lock.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
STATIC_ROOT = "/Game/Carla/Static"
MAP_ROOT = "/Game/Carla/Maps/Twins"
BUILDER = "WorldPartitionNavigationDataBuilder"
EXCLUDED_DEFAULT = ("waterbed",)


def kind_of(asset_name, name):
    """The export kind in a twin mesh's asset name (``EhvCentre_L0_waterbed_0_m1`` -> ``waterbed``), else None."""
    m = re.match(r"^%s_L\d+_(.+)_(m?\d+)_(m?\d+)$" % re.escape(name), asset_name)
    return m.group(1) if m else None


def excluded_kinds():
    """bake_level.NAV_EXCLUDED_KINDS without importing it (it needs the editor): read from its source."""
    try:
        with open(os.path.join(HERE, "bake_level.py")) as f:
            m = re.search(r"^NAV_EXCLUDED_KINDS\s*=\s*\{([^}]*)\}", f.read(), re.M)
        if m:
            return tuple(sorted(re.findall(r'"([^"]+)"', m.group(1)))) or EXCLUDED_DEFAULT
    except OSError:
        pass
    return EXCLUDED_DEFAULT


# --------------------------------------------------------------------------- inside the editor

def in_editor(name, report_path, dry_run=False):
    import unreal
    kinds = set(excluded_kinds())
    eal = unreal.EditorAssetLibrary
    out = {"name": name, "kinds": sorted(kinds), "meshes": [], "changed": [], "already": [], "failed": []}
    for path in eal.list_assets(STATIC_ROOT, recursive=True, include_folder=False):
        if "/Twins/%s/" % name not in path:
            continue
        asset = path.split("/")[-1].split(".")[0]
        if kind_of(asset, name) not in kinds:
            continue
        mesh = eal.load_asset(path)
        if mesh is None or not isinstance(mesh, unreal.StaticMesh):
            continue
        out["meshes"].append(path.split(".")[0])
        if not mesh.get_editor_property("has_navigation_data"):
            out["already"].append(asset)
            continue
        if dry_run:
            out["changed"].append(asset)
            continue
        try:
            mesh.set_editor_property("has_navigation_data", False)
            eal.save_asset(path.split(".")[0], only_if_is_dirty=False)
            if mesh.get_editor_property("has_navigation_data"):
                raise RuntimeError("still has navigation data")
            out["changed"].append(asset)
        except Exception as exc:  # noqa: BLE001 - report and go on
            out["failed"].append("%s: %s" % (asset, exc))
    unreal.log("[water_navmesh] %s: %d bed meshes, %d changed, %d already off, %d failed" % (
        name, len(out["meshes"]), len(out["changed"]), len(out["already"]), len(out["failed"])))
    with open(report_path, "w") as f:
        json.dump(out, f, indent=1)


# --------------------------------------------------------------------------- outside: drive the editor

def run(cmd, log_path, timeout):
    t0 = time.time()
    with open(log_path, "w") as log:
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    with open(log_path, errors="replace") as f:
        text = f.read()
    return proc.returncode, text, round(time.time() - t0, 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--name", action="append", required=True, help="level name (repeat for more)")
    ap.add_argument("--in-editor", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--report", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--editor", default=None, help="UnrealEditor binary (Linux/Mac) or UnrealEditor-Cmd.exe")
    ap.add_argument("--uproject", default=None)
    ap.add_argument("--work", default=os.path.join(os.getcwd(), "water_navmesh"))
    ap.add_argument("--map-root", default=MAP_ROOT)
    ap.add_argument("--dry-run", action="store_true", help="list the bed meshes; change and build nothing")
    ap.add_argument("--timeout-s", type=float, default=4 * 3600)
    args = ap.parse_args(argv)
    if args.in_editor:
        in_editor(args.name[0], args.report, args.dry_run)
        return 0
    if not (args.editor and args.uproject):
        ap.error("--editor and --uproject are needed")
    os.makedirs(args.work, exist_ok=True)
    summary = {}
    for name in args.name:
        rep = os.path.join(args.work, "%s_meshes.json" % name)
        if os.path.exists(rep):
            os.remove(rep)
        script = "%s --in-editor --name %s --report %s%s" % (os.path.abspath(__file__), name, rep,
                                                             " --dry-run" if args.dry_run else "")
        cmd = [args.editor, args.uproject, "-run=pythonscript", "-script=%s" % script.replace("\\", "/"),
               "-SCCProvider=None", "-unattended", "-nosplash", "-nullrhi", "-nosound", "-stdout", "-FullStdOutLogOutput"]
        rc, _, secs = run(cmd, os.path.join(args.work, "%s_meshes.log" % name), args.timeout_s)
        if not os.path.exists(rep):
            print("%s: the editor wrote no report (rc %s); see %s_meshes.log" % (name, rc, name), flush=True)
            summary[name] = {"ok": False, "rc": rc}
            continue
        with open(rep) as f:
            got = json.load(f)
        print("%s: %d bed meshes, %d changed, %d already off, %d failed (%.0f s)" % (
            name, len(got["meshes"]), len(got["changed"]), len(got["already"]), len(got["failed"]), secs), flush=True)
        entry = {"meshes": len(got["meshes"]), "changed": len(got["changed"]), "failed": got["failed"]}
        if args.dry_run or not got["meshes"] or got["failed"]:
            entry["ok"] = not got["failed"]
            summary[name] = entry
            continue
        level = "%s/%s/%s" % (args.map_root.rstrip("/"), name, name)
        cmd = [args.editor, args.uproject, level, "-run=WorldPartitionBuilderCommandlet", "-Builder=%s" % BUILDER,
               "-SCCProvider=None", "-nullrhi", "-unattended", "-stdout", "-FullStdOutLogOutput"]
        rc, text, secs = run(cmd, os.path.join(args.work, "%s_nav.log" % name), args.timeout_s)
        # the editor can exit non-zero in its shutdown handler after the builder saved: trust its result line
        ok = rc == 0 or "finished execution (result 0)" in text
        print("%s: %s %s in %.0f s" % (name, BUILDER, "ok" if ok else "FAILED (rc %s)" % rc, secs), flush=True)
        entry.update(ok=ok, nav_rc=rc, nav_seconds=secs)
        summary[name] = entry
    with open(os.path.join(args.work, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return 0 if all(v.get("ok") for v in summary.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
