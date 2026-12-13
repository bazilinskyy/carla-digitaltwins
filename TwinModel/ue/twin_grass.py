"""Grass blades on a twin's lawns (realism rounds 77-78, look77): CARLA's own grass tufts planted as foliage in a
baked level at the points tools/grass_scatter.py found on its lawn masks.

    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --points FILE Name"
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --points-dir DIR Name ..."  # DIR/grass_<Name>.json
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --off Name"     # remove them
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --info"         # mesh sizes only

The texture alone (twin_lawn.py's look) is flat: no silhouettes against a kerb, no parallax, a green carpet up
close. Foliage instances (hierarchical instanced Nanite meshes) of /Game/Carla/Static/Vegetation/Grass/SM_Grass*:
grass_look.pick keeps the squattest usable meshes, grass_look.scales sizes each to a mown lawn's 6-14 cm (lower
where the lawn is dry) with several tufts per point where one is too small for the scatter's cell, random turn,
tilted to the ground's normal, no collision, no shadows, culled beyond CULL_CM (fading from START_CM), so the cost
stays bounded whatever the lawn's area (the participant view's frame rate: coupled-carla tools/frame_budget.py).
Their colour comes from the place: material instances of the mesh's own material (MI_TwinGrass_<bucket>_<mat>)
with grass_look.colours for the level's lawn dryness (twin_materials.lawn_dryness from the OpenDRIVE geoReference),
shared by every level of that bucket, as are the foliage types (/Game/Carla/Static/Lawn/TwinGrass/
FT_TwinGrass_<bucket>_<k>). The heights come from one downward trace per metre cell that hits the level's own ground
tiles (actors *_ground_*): a point whose cell hits anything else first (a bridge, a roof) gets none.
The instances live in the level (its InstancedFoliageActors: in a World Partition level one per grid cell, external
actors under Content/__ExternalActors__/.../<Name>), so a rebake of the level drops them: run this again after one.
"""
import json
import math
import os
import random
import re
import sys

import unreal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import grass_look as gl  # noqa: E402

FT_DIR = "/Game/Carla/Static/Lawn/TwinGrass"
MESH_DIR = "/Game/Carla/Static/Vegetation/Grass"
START_CM, CULL_CM = 2200, 3500
EAL = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
VAR = ("Color Var Color 01", "Color Var Color 02", "Color Var Color 03")


def _log(msg):
    unreal.log("[twin_grass] %s" % msg)


def mesh_info():
    """{name: (mesh, height cm, widest cm, triangles)} of the candidate meshes there are."""
    out = {}
    for m in gl.CANDIDATES:
        p = "%s/%s" % (MESH_DIR, m)
        if not EAL.does_asset_exist(p):
            continue
        mesh = EAL.load_asset(p)
        b = mesh.get_bounding_box()
        d = b.max - b.min
        try:
            tris = mesh.get_num_triangles(0)
        except Exception:  # noqa: BLE001
            tris = 0
        out[m] = (mesh, float(d.z), float(max(d.x, d.y)), int(tris))
    return out


def info():
    for name, (m, h, foot, tris) in sorted(mesh_info().items()):
        mats = [s.get_editor_property("material_interface") for s in m.get_editor_property("static_materials")]
        _log("%s: height %.1f cm, across %.1f cm, %d tris, nanite %s, materials %s" % (
            name, h, foot, tris, m.get_editor_property("nanite_settings").enabled,
            [x.get_path_name() if x else None for x in mats]))
        for x in mats:
            if isinstance(x, unreal.MaterialInstance):
                vals = {}
                for n in ("AlbedoTint",) + VAR:
                    try:
                        c = MEL.get_material_instance_vector_parameter_value(x, n)
                        vals[n] = (round(c.r, 3), round(c.g, 3), round(c.b, 3))
                    except Exception:  # noqa: BLE001
                        pass
                try:
                    vals["amount"] = MEL.get_material_instance_scalar_parameter_value(x, "Random Color Variation Amount")
                except Exception:  # noqa: BLE001
                    pass
                _log("  %s: %s" % (x.get_name(), vals))
    info_ = {n: (h, f, t) for n, (_, h, f, t) in mesh_info().items()}
    _log("picked: %s" % gl.pick(info_))


def level_dryness(name):
    import twin_materials as tm
    p = os.path.join(unreal.Paths.project_content_dir(), "Carla", "Maps", "Twins", name, "OpenDrive", name + ".xodr")
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            head = f.read(20000)
    except OSError:
        return tm.DRYNESS_DEFAULT
    m = re.search(r"<geoReference>\s*(?:<!\[CDATA\[)?([^<\]]+)", head)
    ll = tm.proj_lat_lon(m.group(1)) if m else None
    return tm.lawn_dryness(*ll) if ll else tm.DRYNESS_DEFAULT


def _lc(c):
    return unreal.LinearColor(c[0], c[1], c[2], c[3] if len(c) > 3 else 1.0)


def _vec(mi, name):
    c = MEL.get_material_instance_vector_parameter_value(mi, name)
    return (c.r, c.g, c.b, c.a)


def grass_material(src, dryness):
    """MI_TwinGrass_<bucket>_<src> (a child of the mesh's own material instance src) coloured for this dryness."""
    d = "%s/Materials" % FT_DIR
    EAL.make_directory(d)
    name = "MI_TwinGrass_%s_%s" % (gl.bucket(dryness), src.get_name())
    path = "%s/%s" % (d, name)
    if EAL.does_asset_exist(path):
        mi = EAL.load_asset(path)
    else:
        mi = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, d, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    MEL.set_material_instance_parent(mi, src)
    try:
        albedo = _vec(src, "AlbedoTint")
        var = [_vec(src, n) for n in VAR]
        tint, vs, amount = gl.colours(dryness, albedo, var)
        MEL.set_material_instance_vector_parameter_value(mi, "AlbedoTint", _lc(tint))
        for n, c in zip(VAR, vs):
            MEL.set_material_instance_vector_parameter_value(mi, n, _lc(c))
        MEL.set_material_instance_scalar_parameter_value(mi, "Random Color Variation Amount", amount)
        try:
            MEL.set_material_instance_static_switch_parameter_value(mi, "ColorVariations", True)
        except Exception as exc:  # noqa: BLE001
            _log("%s: ColorVariations switch: %s" % (name, exc))
        MEL.update_material_instance(mi)
    except Exception as exc:  # noqa: BLE001  (another master: keep its colours)
        _log("%s: colours not set (%s)" % (name, exc))
    EAL.save_asset(path, only_if_is_dirty=False)
    return mi


def foliage_types(dryness, info_):
    """[(foliage type, height cm, widest cm)] for this dryness's bucket: one FoliageType_InstancedStaticMesh per
    picked mesh with the culling, no collision or shadow, and the place's materials."""
    EAL.make_directory(FT_DIR)
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    names = gl.pick({n: (h, f, t) for n, (_, h, f, t) in info_.items()})
    if not names:
        raise RuntimeError("no usable grass meshes in " + MESH_DIR)
    out = []
    for k, mname in enumerate(names):
        mesh, h, foot, _ = info_[mname]
        name = "FT_TwinGrass_%s_%d" % (gl.bucket(dryness), k)
        path = "%s/%s" % (FT_DIR, name)
        if EAL.does_asset_exist(path):
            ft = EAL.load_asset(path)
        else:
            factory = getattr(unreal, "FoliageType_InstancedStaticMeshFactory", None)
            ft = tools.create_asset(name, FT_DIR, unreal.FoliageType_InstancedStaticMesh, factory() if factory else None)
        ft.set_editor_property("mesh", mesh)
        mats = []
        for s in mesh.get_editor_property("static_materials"):
            src = s.get_editor_property("material_interface")
            mats.append(grass_material(src, dryness) if isinstance(src, unreal.MaterialInstance) else src)
        try:
            ft.set_editor_property("override_materials", mats)
        except Exception as exc:  # noqa: BLE001
            _log("foliage type materials: %s" % exc)
        cull = unreal.Int32Interval()
        cull.min, cull.max = START_CM, CULL_CM
        ft.set_editor_property("cull_distance", cull)
        for prop, val in (("cast_shadow", False), ("collision_with_world", False), ("align_to_normal", True),
                          ("receives_decals", False)):
            try:
                ft.set_editor_property(prop, val)
            except Exception as exc:  # noqa: BLE001
                _log("foliage type %s: %s" % (prop, exc))
        try:
            bi = ft.get_editor_property("body_instance")
            bi.set_editor_property("collision_profile_name", "NoCollision")
            ft.set_editor_property("body_instance", bi)
        except Exception as exc:  # noqa: BLE001
            _log("foliage type collision: %s" % exc)
        EAL.save_asset(path, only_if_is_dirty=False)
        out.append((ft, h, foot))
    _log("bucket %s (dryness %.2f): %s" % (gl.bucket(dryness), dryness, ", ".join(names)))
    return out


def all_foliage_types():
    out = []
    for p in EAL.list_assets(FT_DIR, recursive=False):
        a = EAL.load_asset(p)
        if isinstance(a, unreal.FoliageType):
            out.append(a)
    return out


def _world(name, box=None):
    """Loads the level; in a World Partition level (a commandlet loads only the always-loaded actors) also the
    actors within box (lo, hi in cm), so that the traces hit the ground tiles there."""
    level = "/Game/Carla/Maps/Twins/%s/%s" % (name, name)
    if not unreal.get_editor_subsystem(unreal.LevelEditorSubsystem).load_level(level):
        raise RuntimeError("cannot load " + level)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    wpl = getattr(unreal, "WorldPartitionBlueprintLibrary", None)
    if box is not None and wpl is not None:
        try:
            descs = wpl.get_intersecting_actor_descs(unreal.Box(unreal.Vector(*box[0]), unreal.Vector(*box[1])))
            if descs:
                wpl.load_actors([d.guid for d in descs])
                _log("%s: %d actors loaded" % (name, len(descs)))
        except Exception as exc:  # noqa: BLE001  (not a World Partition level)
            _log("%s: no World Partition actors loaded (%s)" % (name, exc))
    return world, level


def _save():
    if not unreal.EditorLoadingAndSavingUtils.save_dirty_packages(True, True):
        raise RuntimeError("level save failed")


def _names(actor, comp):
    names = [actor.get_name()]
    try:
        names.append(actor.get_actor_label())
    except Exception:  # noqa: BLE001
        pass
    try:
        names.append(comp.get_editor_property("static_mesh").get_name())
    except Exception:  # noqa: BLE001
        pass
    return names


SEEN = {}


def _ground_hit(world, x, y):
    hits = unreal.SystemLibrary.line_trace_multi(world, unreal.Vector(x, y, 200000.0), unreal.Vector(x, y, -50000.0),
                                                 unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, True, [],
                                                 unreal.DrawDebugTrace.NONE, True)
    for h in hits or []:
        t = unreal.GameplayStatics.break_hit_result(h)
        actor, comp = t[9], t[10]
        if actor is None:
            continue
        names = _names(actor, comp)
        if any("_ground_" in n for n in names):
            return t[5], t[7]      # impact point, impact normal
        if len(SEEN) < 12:
            SEEN[names[-1]] = SEEN.get(names[-1], 0) + 1
        return None                # something else is above the ground here
    return None


def plant(name, points_file):
    data = json.load(open(points_file))
    spacing = float(data.get("spacing_m", 0.5))
    xs = [p[0] for pts in data["tiles"].values() for p in pts]
    ys = [p[1] for pts in data["tiles"].values() for p in pts]
    if not xs:
        _log("%s: no grass points" % name)
        return
    world, level = _world(name, ((min(xs) - 1000, min(ys) - 1000, -100000), (max(xs) + 1000, max(ys) + 1000, 300000)))
    dry = level_dryness(name)
    fts = foliage_types(dry, mesh_info())
    for ft in all_foliage_types():
        unreal.InstancedFoliageActor.remove_all_instances(world, ft)
    lo, hi = gl.heights(dry)
    cells = {}
    per = [[] for _ in fts]
    n_pts = n_miss = 0
    for tag, pts in sorted(data["tiles"].items()):
        for x, y in pts:
            n_pts += 1
            key = (int(math.floor(x / 100.0)), int(math.floor(y / 100.0)))
            if key not in cells:
                cells[key] = _ground_hit(world, key[0] * 100.0 + 50.0, key[1] * 100.0 + 50.0)
            hit = cells[key]
            if hit is None:
                n_miss += 1
                continue
            p, nrm = hit
            rnd = random.Random(x * 73856093 ^ y * 19349663)
            k = rnd.randrange(len(fts))
            ft, h, foot = fts[k]
            sxy, sz, n = gl.scales(h, foot, rnd.uniform(lo, hi), spacing)
            for i in range(n):
                jx = x + (rnd.uniform(-0.5, 0.5) * spacing * 100.0 if i else 0.0)
                jy = y + (rnd.uniform(-0.5, 0.5) * spacing * 100.0 if i else 0.0)
                # the height at the point from the cell's plane (normal), not the cell centre's
                dz = -(nrm.x * (jx - p.x) + nrm.y * (jy - p.y)) / max(nrm.z, 0.3)
                rot = unreal.Rotator(0.0, 0.0, rnd.uniform(0.0, 360.0))     # roll, pitch, yaw
                per[k].append(unreal.Transform(unreal.Vector(jx, jy, p.z + dz - 1.0), rot,
                                               unreal.Vector(sxy, sxy, sz)))
    total = 0
    for (ft, _, _), tr in zip(fts, per):
        if tr:
            unreal.InstancedFoliageActor.add_instances(world, ft, tr)
            total += len(tr)
    if n_miss:
        _log("%s: first hits that were not ground: %s" % (name, SEEN))
    _save()
    _log("%s: %d grass tufts planted at %d of %d points (%d cells traced, %d points not over the ground; "
         "heights %.0f-%.0f cm)" % (name, total, n_pts - n_miss, n_pts, len(cells), n_miss, lo, hi))


def remove(name):
    world, level = _world(name, ((-1e7, -1e7, -1e6), (1e7, 1e7, 1e6)))
    for ft in all_foliage_types():
        unreal.InstancedFoliageActor.remove_all_instances(world, ft)
    _save()
    _log("%s: grass removed" % name)


def main(argv):
    if "--info" in argv:
        info()
        return
    pts = argv[argv.index("--points") + 1] if "--points" in argv else None
    pdir = argv[argv.index("--points-dir") + 1] if "--points-dir" in argv else None
    names = [a for a in argv if not a.startswith("-") and a not in (pts, pdir)]
    for name in names:
        if "--off" in argv:
            remove(name)
        else:
            f = pts or os.path.join(pdir, "grass_%s.json" % name)
            if not os.path.exists(f):
                _log("%s: no points file %s" % (name, f))
                continue
            plant(name, f)


main(sys.argv[1:])
