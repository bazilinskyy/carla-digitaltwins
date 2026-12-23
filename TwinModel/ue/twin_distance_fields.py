"""Give already baked twins distance fields of the engine's own resolution (no rebake), as bake_level.finish_mesh does.

    UnrealEditor-Cmd <uproject> -run=pythonscript -script="/abs/ue/twin_distance_fields.py Name [Name ...] [--dry-run]"
        -ini:Engine:[/Script/Engine.RendererSettings]:r.GenerateMeshDistanceFields=False

Twins baked before 2026-12-23 carry distance fields 8 times denser than the engine's default, a leftover of software
Lumen: about 5 s of building and 6 MB per building mesh, at the first load and in every cook. This sets the scale of
every static mesh under /Game/Carla/Static/<...>/Twins/<Name> back and saves the changed ones; geometry, materials
and collision stay as they are. The -ini switch keeps this run itself from building the fields.
"""
import os
import re
import sys

import unreal

ROOT = "/Game/Carla/Static"


def wanted_scale():
    """DISTANCE_FIELD_SCALE of bake_level.py next to this file (read, not imported: that would start a bake)."""
    src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bake_level.py")).read()
    return float(re.search(r"^DISTANCE_FIELD_SCALE = ([0-9.]+)", src, re.M).group(1))


def is_of_twin(path, names):
    """True for an asset of one of these twins: /Game/Carla/Static/<Kind>/Twins/<Name>/..."""
    m = re.match(r"^%s/[^/]+/Twins/([^/]+)/" % re.escape(ROOT), path)
    return bool(m) and m.group(1) in names


def main(argv):
    dry = "--dry-run" in argv
    names = [a for a in argv if not a.startswith("-")]
    if not names:
        unreal.log_error("[twin_distance_fields] name the twins to change")
        return
    want = wanted_scale()
    sms = unreal.get_editor_subsystem(unreal.StaticMeshEditorSubsystem)
    eal = unreal.EditorAssetLibrary
    changed = same = failed = 0
    for full in eal.list_assets(ROOT, recursive=True, include_folder=False):
        path = full.split(".")[0]
        if not is_of_twin(path, names):
            continue
        mesh = eal.load_asset(path)
        if not isinstance(mesh, unreal.StaticMesh):
            continue
        bs = sms.get_lod_build_settings(mesh, 0)
        if bs.get_editor_property("distance_field_resolution_scale") <= want + 1e-3:     # 0 = none, wanted by its bake
            same += 1
            continue
        if not dry:
            bs.set_editor_property("distance_field_resolution_scale", want)
            sms.set_lod_build_settings(mesh, 0, bs)
            if not eal.save_asset(path, only_if_is_dirty=False):
                failed += 1
                continue
        changed += 1
    unreal.log("[twin_distance_fields] %s %d meshes to scale %.1f, %d already so, %d not saved" % (
        "would set" if dry else "set", changed, want, same, failed))


if __name__ == "__main__":
    main(sys.argv[1:])
