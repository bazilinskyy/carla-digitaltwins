"""Re-import some meshes of a baked twin level in place from a newer export, keeping everything else of the level.

A fix that changes only a few export meshes (realism round 75: the ground slab under Shibuya's Route 3, nine
``groundplane`` tiles and one ``quay`` tile) need not re-bake the level, which would also drop the edits made in the
editor content since (facade detail, ground surfaces, lawn). Each named asset of the new export's manifest is
imported over the same asset path (/Game/Carla/Static/<Semantic>/Twins/<Name>/<asset>), so the level's actors keep
pointing at it; its current material slot 0 is kept and finish_mesh (Nanite, complex-as-simple collision) is
applied as in the bake. The level itself is not opened or saved. The walker navmesh is not rebuilt.

Editor Python, run headless with no other editor on the project:

    UnrealEditor-Cmd <CarlaUnreal.uproject> -run=pythonscript \\
        -script="/abs/ue/reimport_meshes.py --manifest /abs/new/ue/manifest.json --name ShibuyaCrossing \\
                 --assets ShibuyaCrossing_L0_groundplane_0_m1,... [--report /abs/report.json] [--dry-run]"

``--assets @file`` reads the names one per line. Prints ``[reimport_meshes] exit 0`` on success.
"""
import argparse
import json
import os
import sys
import traceback

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_level as B  # noqa: E402


def _names(spec):
    if spec.startswith("@"):
        with open(spec[1:]) as f:
            return [ln.strip() for ln in f if ln.strip() and not ln.startswith("#")]
    return [s.strip() for s in spec.split(",") if s.strip()]


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--assets", required=True, help="comma-separated asset names, or @file")
    ap.add_argument("--mesh-root", default=B.MESH_ROOT)
    ap.add_argument("--no-nanite", action="store_true")
    ap.add_argument("--report", default=None)
    ap.add_argument("--dry-run", action="store_true", help="check the names and the current assets only")
    args = ap.parse_args(argv)
    with open(args.manifest) as f:
        manifest = json.load(f)
    manifest["_path"] = os.path.abspath(args.manifest)
    want = _names(args.assets)
    by_asset = {a["asset"]: a for a in manifest["assets"]}
    missing = [n for n in want if n not in by_asset]
    if missing:
        B.warn("not in the manifest: %s" % ", ".join(missing))
        return 2
    sel = [by_asset[n] for n in want]
    report = {"name": args.name, "manifest": manifest["_path"], "assets": {}, "dry_run": args.dry_run}
    kept = {}
    for a in sel:
        path = "%s/%s" % (args.mesh_root.format(semantic=a["semantic"], name=args.name), a["asset"])
        if not B.asset_exists(path):
            B.warn("no such asset in the level's content: %s" % path)
            return 3
        mesh = B.load_asset(path)
        kept[a["asset"]] = mesh.get_material(0)
        if kept[a["asset"]] is None:
            B.warn("%s has no material in slot 0" % path)
            return 3
        try:
            tris = int(mesh.get_num_triangles(0))
        except Exception:
            tris = None
        try:            # the asset's box (UE cm), to check the level was baked from this export (paving_in_place)
            bb = mesh.get_bounding_box()
            box = {"min": [bb.min.x, bb.min.y, bb.min.z], "max": [bb.max.x, bb.max.y, bb.max.z]}
        except Exception:
            box = None
        report["assets"][a["asset"]] = {"path": path, "kind": a["kind"], "file": a["file"],
                                        "material": kept[a["asset"]].get_path_name(), "triangles_before": tris,
                                        "bbox_before": box}
    B.log("%d meshes to re-import%s" % (len(sel), " (dry run)" if args.dry_run else ""))
    if not args.dry_run:
        paths = B.import_meshes(dict(manifest, assets=sel), args.mesh_root, args.name, replace=True)
        for n, path in sorted(paths.items()):
            mesh = B.load_asset(path)
            info = B.finish_mesh(mesh, kept[n], by_asset[n]["kind"], nanite=not args.no_nanite)
            unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
            report["assets"][n].update({k: v for k, v in info.items() if isinstance(v, (int, float, str, bool))},
                                       reimported=True)
        report["reimported"] = len(paths)
        if len(paths) != len(sel):
            B.warn("re-imported %d of %d" % (len(paths), len(sel)))
            rc = 4
        else:
            rc = 0
    else:
        rc = 0
    with open(args.report or os.path.join(os.path.dirname(manifest["_path"]), "reimport_report.json"), "w") as f:
        json.dump(report, f, indent=1)
    return rc


if __name__ == "__main__":
    try:
        rc = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        unreal.log_error("[reimport_meshes] FAILED\n" + traceback.format_exc())
        rc = 1
    print("[reimport_meshes] exit %d" % rc, flush=True)
