"""Give a baked twin level its world bounds box (bake_level.world_bounds_marker) over its NavMeshBoundsVolume, before
the navigation builders run on a level baked before 2026-12-18. Editor Python, headless:

    UnrealEditor-Cmd <CarlaUnreal.uproject> -run=pythonscript -script="/abs/ue/nav_world_bounds.py --name EuropoortPort"

It writes --report (default nav_world_bounds_<Name>.json next to this script's folder's parent) with the box placed.
"""
import json
import argparse
import os
import sys

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_level as bl  # noqa: E402


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--map-root", default=bl.MAP_ROOT)
    ap.add_argument("--report", default=None)
    args = ap.parse_args(argv)
    level = "%s/%s/%s" % (args.map_root.rstrip("/"), args.name, args.name)
    if not unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(level):
        raise RuntimeError("cannot load " + level)
    vols = [a for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors()
            if a.get_class().get_name() == "NavMeshBoundsVolume"]
    if not vols:
        raise RuntimeError("%s has no NavMeshBoundsVolume: bake it with navigation" % args.name)
    centre, half = vols[0].get_actor_bounds(False)
    box = bl.world_bounds_marker(centre, half, args.name)
    bl.save_all()
    rep = {"name": args.name, "centre": [centre.x, centre.y, centre.z], "half": [half.x, half.y, half.z],
           "placed": bool(box)}
    out = args.report or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                      "nav_world_bounds_%s.json" % args.name)
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    unreal.log("NAV_WORLD_BOUNDS " + json.dumps(rep))
    return 0 if box else 1


# run by -run=pythonscript, which does not run it as __main__ (2026-12-18: a __main__ guard left it doing nothing)
main(sys.argv[1:])
