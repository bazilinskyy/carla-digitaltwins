"""The grass blades' render settings on levels that are already planted (grassfps80, 2026-12-22), in place: no replant.

    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass_lod.py Name ..."          # apply grass_look.LOD
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass_lod.py --info Name ..."   # report only
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass_lod.py --lod FILE Name"   # a trial: {LOD key: value}

ue/twin_grass.py plants the level's blades as foliage (InstancedFoliageActors, one per World Partition cell) with
the render settings of its foliage types at planting time; a foliage type changed later does not reach the planted
components. This sets grass_look.LOD (what the blades take part in, and where they are culled) on the level's grass
foliage types (FT_TwinGrass_* in /Game/Carla/Static/Lawn/Twins/<Name>/Grass, so a replant gets the same) and on every
planted grass component of the level (found by their blade materials, MI_TwinGrass_*: CARLA's own foliage, trees or
bushes, is never touched), then saves the foliage actors. The instances themselves (where, how tall, which mesh,
colour) stay exactly as planted.
"""
import json
import os
import sys

import unreal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grass_look as gl  # noqa: E402

EAL = unreal.EditorAssetLibrary
LEVEL_DIR_FMT = "/Game/Carla/Static/Lawn/Twins/%s/Grass"
SHARED_DIR = "/Game/Carla/Static/Lawn/TwinGrass"


def _log(msg):
    unreal.log("[twin_grass_lod] %s" % msg)


def _world(name):
    """Loads the level and, in a World Partition level, its foliage actors (all of them; nothing else)."""
    level = "/Game/Carla/Maps/Twins/%s/%s" % (name, name)
    if not unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(level):
        raise RuntimeError("cannot load " + level)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    wpl = getattr(unreal, "WorldPartitionBlueprintLibrary", None)
    if wpl is not None:
        try:
            descs = wpl.get_intersecting_actor_descs(unreal.Box(unreal.Vector(-1e8, -1e8, -1e7),
                                                                unreal.Vector(1e8, 1e8, 1e7))) or []
            fol = [d for d in descs if "InstancedFoliageActor" in str(_desc_class(d))]
            if descs and not fol and not any(_desc_class(d) for d in descs[:20]):
                _log("actor desc fields: %s" % [k for k in dir(descs[0]) if not k.startswith("_")][:60])
            pick = fol if fol else descs
            if pick:
                wpl.load_actors([d.guid for d in pick])
            _log("%s: %d of %d actors loaded (%s)" % (name, len(pick), len(descs),
                                                     "foliage actors" if fol else "all: no class in the descs"))
        except Exception as exc:  # noqa: BLE001  (not a World Partition level)
            _log("%s: no World Partition actors loaded (%s)" % (name, exc))
    return world


def _desc_class(d):
    for k in ("native_class", "actor_native_class", "base_class", "class_"):
        try:
            v = d.get_editor_property(k)
        except Exception:  # noqa: BLE001
            v = getattr(d, k, None)
        if v:
            return v
    return ""


def is_grass_component(comp, name):
    """A planted twin grass component: one of its materials is a blade material of this level (or round 78's)."""
    try:
        mats = comp.get_materials()
    except Exception:  # noqa: BLE001
        return False
    for m in mats or []:
        p = m.get_path_name() if m else ""
        if p.startswith(LEVEL_DIR_FMT % name + "/") or p.startswith(SHARED_DIR + "/"):
            return True
    return False


def _set(obj, prop, val, failed):
    try:
        obj.set_editor_property(prop, val)
        return True
    except Exception as exc:  # noqa: BLE001
        failed.setdefault(prop, str(exc)[:120])
        return False


def _value(prop, val):
    if prop == "cull_distance":           # a FoliageType's (start, end)
        cull = unreal.Int32Interval()
        cull.min, cull.max = val
        return cull
    return val


def tune_foliage_types(name, lod):
    d = LEVEL_DIR_FMT % name
    n, failed = 0, {}
    if EAL.does_directory_exist(d):
        for p in EAL.list_assets(d, recursive=False):
            a = EAL.load_asset(p)
            if not isinstance(a, unreal.FoliageType):
                continue
            for prop, val in gl.lod_props(lod, "foliage_type"):
                _set(a, prop, _value(prop, val), failed)
            EAL.save_asset(p, only_if_is_dirty=False)
            n += 1
    _log("%s: %d foliage types set%s" % (name, n, (" (not set: %s)" % failed) if failed else ""))
    return n


def report(name, comps):
    inst = sum(c.get_instance_count() for c in comps)
    if comps:
        c = comps[0]
        vals = {}
        for prop, _ in gl.lod_props(gl.LOD, "component"):
            try:
                vals[prop] = c.get_editor_property(prop)
            except Exception:  # noqa: BLE001
                vals[prop] = "?"
        try:
            vals["nanite"] = c.get_editor_property("static_mesh").get_editor_property("nanite_settings").enabled
        except Exception:  # noqa: BLE001
            pass
        _log("%s: first component %s" % (name, vals))
    _log("%s: %d grass components, %d instances" % (name, len(comps), inst))
    return inst


def tune(name, lod, info_only=False):
    world = _world(name)
    comps = []
    actors = [a for a in unreal.GameplayStatics.get_all_actors_of_class(world, unreal.InstancedFoliageActor)]
    for a in actors:
        for c in a.get_components_by_class(unreal.InstancedStaticMeshComponent) or []:
            if is_grass_component(c, name):
                comps.append((a, c))
    _log("%s: %d foliage actors" % (name, len(actors)))
    inst = report(name, [c for _, c in comps])
    if info_only:
        return inst
    tune_foliage_types(name, lod)
    failed = {}
    for a, c in comps:
        a.modify()
        c.modify()
        for prop, val in gl.lod_props(lod, "component"):
            if prop.startswith("instance_") and prop.endswith("cull_distance"):
                continue
            _set(c, prop, val, failed)
        try:
            c.set_cull_distances(int(lod["cull_start_cm"]), int(lod["cull_end_cm"]))
        except Exception as exc:  # noqa: BLE001
            failed.setdefault("set_cull_distances", str(exc)[:120])
            _set(c, "instance_start_cull_distance", int(lod["cull_start_cm"]), failed)
            _set(c, "instance_end_cull_distance", int(lod["cull_end_cm"]), failed)
        try:
            a.mark_package_dirty()
        except Exception:  # noqa: BLE001
            pass
    if failed:
        unreal.log_warning("[twin_grass_lod] %s: not set: %s" % (name, failed))
    if not unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True):
        raise RuntimeError("save failed")
    report(name, [c for _, c in comps])
    _log("%s: grass render settings applied to %d components (%d instances): %s" % (
        name, len(comps), inst, gl.lod_text(lod)))
    return inst


def main(argv):
    lod = dict(gl.LOD)
    if "--lod" in argv:
        with open(argv[argv.index("--lod") + 1]) as f:
            for k, v in json.load(f).items():
                if k not in lod:
                    raise SystemExit("--lod: grass_look.LOD has no %s" % k)
                lod[k] = v
    skip = {argv[argv.index("--lod") + 1]} if "--lod" in argv else set()
    names = [a for a in argv if not a.startswith("-") and a not in skip]
    for name in names:
        tune(name, lod, info_only="--info" in argv)


main(sys.argv[1:])
