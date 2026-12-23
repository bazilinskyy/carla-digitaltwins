"""Make the actors that an append added to a World Partition twin level stream the way the level's own twin meshes do.

A whole-twin level (bake_far_ring.load_whole_twin: twins up to a few km) keeps every twin mesh always loaded; the
actors that ``bake_level.py --level-mode append`` added before 2026-12-23 kept the engine default, spatially loaded,
so a server streamed them only within a few hundred metres of the spectator: everywhere else a camera saw the holes
the re-cut ground leaves for them (tiles80, TUeCampusWin after_pose1/4: blue-grey void instead of the red path and
the footway tiles). This lists the level's StaticMeshActors from their World Partition actor descriptors, decides
from the actors that were there before (``--labels``: the added ones) whether the level is whole-twin, and, unless
``--dry-run``, sets the added ones to match and saves them.

    UnrealEditor-Cmd CarlaUnreal.uproject -run=pythonscript -nullrhi -unattended \\
        -script="/abs/ue/match_streaming.py --name TUeCampusWin --labels @/abs/labels.txt --report /abs/r.json"

``--labels`` lists actor labels (SM_<asset>) or asset names, one per line. Prints ``[match_streaming] exit 0``.
"""
import argparse
import json
import os
import sys
import traceback

MAP_ROOT = "/Game/Carla/Maps/Twins"


def read_names(spec):
    if spec.startswith("@"):
        with open(spec[1:]) as f:
            names = [ln.strip() for ln in f if ln.strip()]
    else:
        names = [s for s in spec.split(",") if s]
    return {n if n.startswith("SM_") else "SM_" + n for n in names}


def plan(rows, added):
    """rows: [(label, spatially_loaded)] of the level's twin StaticMeshActors; added: labels of the appended ones.
    -> dict: whole (the level keeps its twin meshes always loaded), counts, and the added labels to switch."""
    old = [(lb, sl) for lb, sl in rows if lb not in added]
    new = [(lb, sl) for lb, sl in rows if lb in added]
    old_always = sum(1 for _, sl in old if not sl)
    whole = bool(old) and 2 * old_always > len(old)
    switch = sorted(lb for lb, sl in new if sl) if whole else []
    return {"whole_twin": whole, "old_actors": len(old), "old_always_loaded": old_always,
            "added_found": len(new), "added_missing": len(added) - len(new),
            "added_spatially_loaded": sum(1 for _, sl in new if sl), "switch": switch}


def main(argv):
    import unreal
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bake_level as B  # noqa: E402

    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--map-root", default=MAP_ROOT)
    ap.add_argument("--labels", required=True, help="the appended actors: labels or asset names, comma list or @file")
    ap.add_argument("--report", required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    added = read_names(args.labels)
    map_path = "%s/%s/%s" % (args.map_root, args.name, args.name)
    B.open_level(map_path)
    lib = unreal.WorldPartitionBlueprintLibrary
    descs = lib.get_intersecting_actor_descs(unreal.Box(unreal.Vector(-1e8, -1e8, -1e7), unreal.Vector(1e8, 1e8, 1e7)))
    sm = [d for d in descs if "StaticMeshActor" in str(d.get_editor_property("native_class"))
          and str(d.get_editor_property("label")).startswith("SM_")]
    rows = [(str(d.get_editor_property("label")), bool(d.get_editor_property("is_spatially_loaded"))) for d in sm]
    rep = plan(rows, added)
    B.log("[match_streaming] %d twin mesh actors; whole twin %s (%d of %d older ones always loaded); appended: %d "
          "found, %d missing, %d spatially loaded" % (
              len(rows), rep["whole_twin"], rep["old_always_loaded"], rep["old_actors"], rep["added_found"],
              rep["added_missing"], rep["added_spatially_loaded"]))
    rep["switched"] = 0
    if rep["switch"] and not args.dry_run:
        want = set(rep["switch"])
        guids = [d.get_editor_property("guid") for d in sm if str(d.get_editor_property("label")) in want]
        lib.load_actors(guids)
        sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
        for a in sub.get_all_level_actors():
            if a.get_actor_label() in want and a.get_editor_property("is_spatially_loaded"):
                a.set_editor_property("is_spatially_loaded", False)
                rep["switched"] += 1
        rep["level_saved"] = bool(B.save_all())
        B.log("[match_streaming] %d appended actors now always loaded; saved %s" % (rep["switched"],
                                                                                    rep["level_saved"]))
    rep["switch"] = len(rep["switch"])
    with open(args.report, "w") as f:
        json.dump(rep, f, indent=1)
    ok = rep["added_missing"] == 0 and (args.dry_run or rep["switched"] == rep["switch"])
    return 0 if ok else 3


if __name__ == "__main__":
    try:
        rc = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        rc = 1
    print("[match_streaming] exit %d" % rc, flush=True)
