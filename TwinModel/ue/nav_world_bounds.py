"""Give a baked twin level its world bounds box (bake_level.world_bounds_marker) over its NavMeshBoundsVolume, before
the navigation builders run on a level baked before 2026-12-18. Editor Python, headless:

    UnrealEditor-Cmd <CarlaUnreal.uproject> -run=pythonscript -script="/abs/ue/nav_world_bounds.py --name EuropoortPort"
"""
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
    print("NAV_WORLD_BOUNDS %s centre (%.0f, %.0f, %.0f) half (%.0f, %.0f, %.0f) %s" % (
        args.name, centre.x, centre.y, centre.z, half.x, half.y, half.z, "placed" if box else "FAILED"), flush=True)
    return 0 if box else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
