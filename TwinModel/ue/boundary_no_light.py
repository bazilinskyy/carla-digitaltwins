"""Take a baked twin level's apron wall (kind boundary, hidden in game) out of the lighting (bake_level.boundary_no_light)
for levels baked before 2026-12-18. Editor Python, headless:

    UnrealEditor-Cmd <CarlaUnreal.uproject> -run=pythonscript -script="/abs/ue/boundary_no_light.py --name EuropoortPort"

Writes boundary_no_light_<Name>.json in TwinModel/.
"""
import argparse
import json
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
    walls = []
    for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors():
        smc = a.get_component_by_class(unreal.StaticMeshComponent) if isinstance(a, unreal.StaticMeshActor) else None
        mesh = smc.get_editor_property("static_mesh") if smc else None
        if mesh is not None and "_boundary_" in mesh.get_name():
            walls.append([a.get_actor_label(), bl.boundary_no_light(smc)])
    bl.save_all()
    rep = {"name": args.name, "walls": walls}
    with open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                           "boundary_no_light_%s.json" % args.name), "w") as f:
        json.dump(rep, f, indent=1)
    unreal.log("BOUNDARY_NO_LIGHT " + json.dumps(rep))
    return 0


main(sys.argv[1:])     # run by -run=pythonscript, which does not run it as __main__
