"""Grass blades on a twin's lawns (realism rounds 77-79, look77, grass79): CARLA's own grass tufts planted as foliage in a
baked level at the points tools/grass_scatter.py found on its lawn masks.

    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --points FILE Name"
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --points-dir DIR Name ..."  # DIR/grass_<Name>.json
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --off Name"     # remove them
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_grass.py --info"         # mesh sizes only

The texture alone (twin_lawn.py's look) is flat: no silhouettes against a kerb, no parallax, a green carpet up
close. Foliage instances (hierarchical instanced Nanite meshes) of CARLA's grass meshes: grass_look.pick takes a
carpet of SM_SmallGrass patches and a few longer single tufts (never meshes with seed heads), grass_look.scales sizes
each to a mown lawn's 5-9 cm, random turn, tilted to the ground's normal, no collision; grass_look.LOD sets what they
take part in (the main view only: no shadows, ray tracing, distance fields, Lumen surface cache or world position
offset) and where they are culled, so the cost stays bounded whatever the lawn's area (the participant view's frame
rate: coupled-carla tools/frame_budget.py; ue/twin_grass_lod.py sets the same on levels planted before). Their colour
is the level's lawn's: a plain two-sided foliage master
(blade_master, /Game/Carla/Static/Lawn/TwinGrass/Materials/M_TwinGrassBlade[_Masked]) with the mesh's own albedo and
normal maps and grass_look.blade_colours' gains from the level's lawn master (level_lawn); the material instances
and foliage types are the level's own (/Game/Carla/Static/Lawn/Twins/<Name>/Grass). The heights come from the
level's own ground meshes (GroundHeights: grass_look.is_ground_mesh, the ground plates, the groundplane slab and the
verges, the top one where they overlap), one per metre cell; a point over no ground mesh gets none (its lawn is not
drawn there either: the lawn masks show only on the ground meshes).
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

FT_DIR = "/Game/Carla/Static/Lawn/TwinGrass"            # round 78's shared foliage types (removed on replant)
LEVEL_DIR_FMT = "/Game/Carla/Static/Lawn/Twins/%s/Grass"   # round 79: the level's own
MESH_DIR = "/Game/Carla/Static/Vegetation/Grass"
EAL = unreal.EditorAssetLibrary
MEL = unreal.MaterialEditingLibrary
VAR = ("Color Var Color 01", "Color Var Color 02", "Color Var Color 03")


def _log(msg):
    unreal.log("[twin_grass] %s" % msg)


def mesh_info():
    """{name: (mesh, height cm, widest cm, triangles, material names)} of the candidate meshes there are."""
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
        mats = []
        for sm in mesh.get_editor_property("static_materials"):
            mi = sm.get_editor_property("material_interface")
            mats.append(mi.get_name() if mi else "")
        out[m] = (mesh, float(d.z), float(max(d.x, d.y)), int(tris), tuple(mats))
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
    _log("picked (carpet, tufts): %s" % (gl.pick({n: e[1:] for n, e in mesh_info().items()}),))


def level_dryness(name):
    """The level's lawn dryness: its lawn master's Lawn Dryness (twin_lawn_look.py: the climate lowered to what the
    aerial photo measures, round 78), else the climate's (twin_materials.lawn_dryness from the geoReference)."""
    import twin_materials as tm
    master = "%s/%s" % (tm.LAWN_DIR_FMT % name, tm.LAWN_MASTER)
    if EAL.does_asset_exist(master):
        try:
            v = MEL.get_material_default_scalar_parameter_value(EAL.load_asset(master), "Lawn Dryness")
            if v:
                return float(v)
        except Exception:  # noqa: BLE001
            pass
    p = os.path.join(unreal.Paths.project_content_dir(), "Carla", "Maps", "Twins", name, "OpenDrive", name + ".xodr")
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            head = f.read(20000)
    except OSError:
        return tm.DRYNESS_DEFAULT
    m = re.search(r"<geoReference>\s*(?:<!\[CDATA\[)?([^<\]]+)", head)
    ll = tm.proj_lat_lon(m.group(1)) if m else None
    return tm.lawn_dryness(*ll) if ll else tm.DRYNESS_DEFAULT


def level_lawn(name):
    """{scalar: value} of the level's lawn master that set its grass colour (grass_look.LAWN_KEYS: Lawn Value,
    Lawn Saturation, Grass B Share, Lawn Dryness), each its default (twin_materials.LOOK_SCALARS) where the master
    lacks it; Lawn Dryness as level_dryness says."""
    import twin_materials as tm
    out = {k: float(tm.LOOK_SCALARS.get(k, v)) for k, v in gl.LAWN_DEFAULTS.items()}
    master = "%s/%s" % (tm.LAWN_DIR_FMT % name, tm.LAWN_MASTER)
    if EAL.does_asset_exist(master):
        m = EAL.load_asset(master)
        try:        # a parameter the master lacks reads as 0.0: only those it has
            have = {str(n) for n in MEL.get_scalar_parameter_names(m)}
        except Exception:  # noqa: BLE001
            have = set()
        for k in gl.LAWN_DEFAULTS:
            if have and k not in have:
                continue
            try:
                v = float(MEL.get_material_default_scalar_parameter_value(m, k))
            except Exception:  # noqa: BLE001
                continue
            if have or v:
                out[k] = v
    out["Lawn Dryness"] = level_dryness(name)
    return out


def _lc(c):
    return unreal.LinearColor(c[0], c[1], c[2], c[3] if len(c) > 3 else 1.0)


def _vec(mi, name):
    c = MEL.get_material_instance_vector_parameter_value(mi, name)
    return (c.r, c.g, c.b, c.a)


BLADE_MASTER = "M_TwinGrassBlade"
BLADE_VERSION = "79.3"


def blade_master(masked, albedo, normal):
    """M_TwinGrassBlade[_Masked] in FT_DIR/Materials (built when missing or of another BLADE_VERSION): two-sided
    foliage, BaseColor = Albedo x lerp(Gain A, Gain B, per-instance random) x (1 +- Variation), Albedo's alpha as the
    opacity mask in the masked one (the tuft atlases), the mesh's normal map, no wind (a mown lawn does not sway).
    albedo, normal: the textures its parameters default to (a sample parameter without one does not compile: round
    79's first trial rendered the default material; engine textures are not in a commandlet's asset registry)."""
    d = "%s/Materials" % FT_DIR
    EAL.make_directory(d)
    name = BLADE_MASTER + ("_Masked" if masked else "")
    path = "%s/%s" % (d, name)
    if EAL.does_asset_exist(path):
        mat = EAL.load_asset(path)
        if EAL.get_metadata_tag(mat, "TwinGrassVersion") == BLADE_VERSION:
            return mat
        MEL.delete_all_material_expressions(mat)
    else:
        mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(name, d, unreal.Material,
                                                                      unreal.MaterialFactoryNew())
    for prop, val in (("blend_mode", unreal.BlendMode.BLEND_MASKED if masked else unreal.BlendMode.BLEND_OPAQUE),
                      ("two_sided", True), ("shading_model", unreal.MaterialShadingModel.MSM_TWO_SIDED_FOLIAGE),
                      ("used_with_instanced_static_meshes", True), ("used_with_nanite", True),
                      ("used_with_static_lighting", True)):
        try:
            mat.set_editor_property(prop, val)
        except Exception as exc:  # noqa: BLE001
            _log("%s %s: %s" % (name, prop, exc))

    def node(cls, x, y, **props):
        n = MEL.create_material_expression(mat, cls, x, y)
        for k, v in props.items():
            n.set_editor_property(k, v)
        return n

    def link(a, a_out, b, b_in):
        if not MEL.connect_material_expressions(a, a_out, b, b_in):
            raise RuntimeError("%s: cannot connect %s.%s -> %s.%s" % (name, a.get_name(), a_out, b.get_name(), b_in))

    def vec(pname, v, y):
        return node(unreal.MaterialExpressionVectorParameter, -900, y, parameter_name=pname,
                    default_value=unreal.LinearColor(v[0], v[1], v[2], 1.0))

    def scalar(pname, v, y):
        return node(unreal.MaterialExpressionScalarParameter, -900, y, parameter_name=pname, default_value=float(v))

    def binop(cls, a, b, x, y, a_out=""):
        n = node(cls, x, y)
        link(a, a_out, n, "A")
        link(b, "", n, "B")
        return n

    alb = node(unreal.MaterialExpressionTextureSampleParameter2D, -900, -300, parameter_name="Albedo", texture=albedo)
    try:        # the texture's own sampler type (Color, or Masks for a linear atlas)
        alb.set_editor_property("sampler_type", unreal.MaterialExpressionTextureBase.get_sampler_type_for_texture(albedo))
    except Exception:  # noqa: BLE001
        pass
    nrm = None
    if normal is not None:
        nrm = node(unreal.MaterialExpressionTextureSampleParameter2D, -900, 400, parameter_name="Normal",
                   sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_NORMAL, texture=normal)
    rnd = node(unreal.MaterialExpressionPerInstanceRandom, -900, 0)
    gain = node(unreal.MaterialExpressionLinearInterpolate, -600, 0)
    link(vec("Gain A", (0.5, 0.33, 0.4), 50), "", gain, "A")
    link(vec("Gain B", (0.55, 0.33, 0.32), 150), "", gain, "B")
    link(rnd, "", gain, "Alpha")
    # brightness: 1 + Variation * (2 * frac(7.13 * r) - 1), not tied to the A/B choice
    r2 = node(unreal.MaterialExpressionFrac, -600, 250)
    link(binop(unreal.MaterialExpressionMultiply, rnd,
               node(unreal.MaterialExpressionConstant, -800, 300, r=7.13), -700, 250), "", r2, "")
    sym = node(unreal.MaterialExpressionLinearInterpolate, -450, 250, const_a=-1.0, const_b=1.0)
    link(r2, "", sym, "Alpha")
    bright = node(unreal.MaterialExpressionAdd, -300, 250, const_a=1.0)
    link(binop(unreal.MaterialExpressionMultiply, sym, scalar("Variation", 0.15, 330), -380, 300), "", bright, "B")
    base = binop(unreal.MaterialExpressionMultiply, alb, gain, -300, -200, a_out="RGB")
    base = binop(unreal.MaterialExpressionMultiply, base, bright, -150, -100)
    sss = binop(unreal.MaterialExpressionMultiply, base, scalar("Subsurface", 0.6, 500), -150, 500)
    outs = [(base, "", "MP_BASE_COLOR"), (sss, "", "MP_SUBSURFACE_COLOR"),
            (scalar("Roughness", 0.85, 600), "", "MP_ROUGHNESS"), (scalar("Specular", 0.25, 700), "", "MP_SPECULAR")]
    if nrm is not None:
        outs.append((nrm, "RGB", "MP_NORMAL"))
    if masked:
        outs.append((alb, "A", "MP_OPACITY_MASK"))
    for n, out, prop in outs:
        if not MEL.connect_material_property(n, out, getattr(unreal.MaterialProperty, prop)):
            raise RuntimeError("%s: cannot connect %s" % (name, prop))
    MEL.recompile_material(mat)
    errs = []
    try:
        errs = list(MEL.get_material_compile_errors(mat) or [])   # not in every engine version
    except Exception:  # noqa: BLE001
        pass
    if errs:
        raise RuntimeError("%s does not compile: %s" % (name, "; ".join(str(e) for e in errs[:3])))
    EAL.set_metadata_tag(mat, "TwinGrassVersion", BLADE_VERSION)
    EAL.save_asset(path, only_if_is_dirty=False)
    _log("%s: built (%d expressions)" % (path, MEL.get_num_material_expressions(mat)))
    return mat


_MADE = {}


def _tex(src, pname):
    try:
        return MEL.get_material_instance_texture_parameter_value(src, pname)
    except Exception:  # noqa: BLE001
        return None


def grass_material(src, level, lawn, tag):
    """MI_TwinGrass_<level>_<tag>_<src> in the level's grass folder: a blade material (blade_master) with src's own
    albedo and normal maps (CARLA's M_VegetationMaster parameters "Albedo", "Normal") and the gains that give the
    level's lawn colour (grass_look.blade_colours); src itself where it has no albedo map (another master)."""
    key = (level, tag, src.get_name())
    if key in _MADE:                    # meshes that share a material share its blade material
        return _MADE[key]
    alb = _tex(src, "Albedo")
    if alb is None:
        _log("%s: no Albedo map: kept as it is" % src.get_name())
        return src
    tm_ = gl.TEX_MEANS.get(alb.get_name())
    masked = alb.get_name() not in gl.TEX_MEANS or alb.get_name() == "T_grass_d"
    d = LEVEL_DIR_FMT % level
    name = "MI_TwinGrass_%s_%s_%s" % (level, tag, src.get_name())
    path = "%s/%s" % (d, name)
    if EAL.does_asset_exist(path):
        mi = EAL.load_asset(path)
    else:
        mi = unreal.AssetToolsHelpers.get_asset_tools().create_asset(
            name, d, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
    nrm = _tex(src, "Normal")
    MEL.set_material_instance_parent(mi, blade_master(masked, alb, nrm))
    ga, gb, var = gl.blade_colours(lawn, tm_, tuft=(tag == "Tuft"))
    MEL.set_material_instance_texture_parameter_value(mi, "Albedo", alb)
    if nrm is not None:
        MEL.set_material_instance_texture_parameter_value(mi, "Normal", nrm)
    MEL.set_material_instance_vector_parameter_value(mi, "Gain A", unreal.LinearColor(ga[0], ga[1], ga[2], 1.0))
    MEL.set_material_instance_vector_parameter_value(mi, "Gain B", unreal.LinearColor(gb[0], gb[1], gb[2], 1.0))
    MEL.set_material_instance_scalar_parameter_value(mi, "Variation", var)
    MEL.update_material_instance(mi)
    EAL.save_asset(path, only_if_is_dirty=False)
    _log("%s: %s (texture mean %s) gains %s / %s" % (name, alb.get_name(), tm_, [round(x, 3) for x in ga],
                                                    [round(x, 3) for x in gb]))
    _MADE[key] = mi
    return mi


def _foliage_type(name, path_dir, mesh, mats):
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    path = "%s/%s" % (path_dir, name)
    if EAL.does_asset_exist(path):
        ft = EAL.load_asset(path)
    else:
        factory = getattr(unreal, "FoliageType_InstancedStaticMeshFactory", None)
        ft = tools.create_asset(name, path_dir, unreal.FoliageType_InstancedStaticMesh, factory() if factory else None)
    ft.set_editor_property("mesh", mesh)
    try:
        ft.set_editor_property("override_materials", mats)
    except Exception as exc:  # noqa: BLE001
        _log("foliage type materials: %s" % exc)
    props = [("collision_with_world", False), ("align_to_normal", True), ("receives_decals", False)]
    for prop, val in props + gl.lod_props(gl.LOD, "foliage_type"):     # what the blades take part in, the culling
        if prop == "cull_distance":
            cull = unreal.Int32Interval()
            cull.min, cull.max = val
            val = cull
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
    return ft


def foliage_types(level, lawn, info_):
    """([(foliage type, height cm, widest cm)] of the carpet, the same of the tufts) for this level: one
    FoliageType_InstancedStaticMesh per picked mesh with the culling, no collision or shadow, and the level's blade
    materials (coloured from its lawn master, grass_look.blade_colours), in LEVEL_DIR_FMT % level (the level's lawn
    folder: a copy of Carla/Static/Lawn/Twins/<Name> takes them along)."""
    d = LEVEL_DIR_FMT % level
    EAL.make_directory(d)
    carpet, tufts = gl.pick({n: e[1:] for n, e in info_.items()})
    if not carpet:
        raise RuntimeError("no usable grass meshes in " + MESH_DIR)
    out = ([], [])
    for group, (names, tag) in enumerate(((carpet, "Carpet"), (tufts, "Tuft"))):
        for k, mname in enumerate(names):
            mesh, h, foot = info_[mname][:3]
            mats = []
            for sm in mesh.get_editor_property("static_materials"):
                src = sm.get_editor_property("material_interface")
                mats.append(grass_material(src, level, lawn, tag) if isinstance(src, unreal.MaterialInstance) else src)
            ft = _foliage_type("FT_TwinGrass_%s_%s%d" % (level, tag, k), d, mesh, mats)
            out[group].append((ft, h, foot))
    _log("%s: carpet %s, tufts %s (lawn %s)" % (level, ", ".join(carpet), ", ".join(tufts) or "-",
                                                 {k: round(v, 3) for k, v in lawn.items()}))
    return out


def all_foliage_types(level=None):
    """The foliage types twin_grass made: round 78's shared ones (FT_DIR) and the level's own."""
    out = []
    for d in [FT_DIR] + ([LEVEL_DIR_FMT % level] if level else []):
        if not EAL.does_directory_exist(d):
            continue
        for p in EAL.list_assets(d, recursive=False):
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
    if not hits:        # simple collision (as ue/place_traffic_signs.py traces)
        h = unreal.SystemLibrary.line_trace_single(world, unreal.Vector(x, y, 200000.0), unreal.Vector(x, y, -50000.0),
                                                   unreal.TraceTypeQuery.TRACE_TYPE_QUERY1, False, [],
                                                   unreal.DrawDebugTrace.NONE, True)
        hits = [h] if h is not None and h.to_tuple()[0] else []
    for h in hits or []:
        t = unreal.GameplayStatics.break_hit_result(h)
        actor, comp = t[9], t[10]
        if actor is None:
            continue
        names = _names(actor, comp)
        if any(gl.is_ground_mesh(n) for n in names):
            return t[5], t[7]      # impact point, impact normal
        if len(SEEN) < 12:
            SEEN[names[-1]] = SEEN.get(names[-1], 0) + 1
        return None                # something else is above the ground here
    return None


def _ground_actors():
    out = []
    for a in unreal.get_editor_subsystem(unreal.EditorActorSubsystem).get_all_level_actors():
        for comp in a.get_components_by_class(unreal.StaticMeshComponent) or []:
            try:
                mesh = comp.get_editor_property("static_mesh")
            except Exception:  # noqa: BLE001
                mesh = None
            if mesh is not None and gl.is_ground_mesh(mesh.get_name()):
                out.append((a, comp, mesh))
    return out


class GroundHeights:
    """The ground meshes' own surface (grass_look.is_ground_mesh: ground plates and the groundplane slab; a
    commandlet's line traces miss the tiles of a World Partition level: SalamancaPlaza 2026-12-13, 0 hits in 35,289
    traces). Each triangle in world cm goes into the B-sized buckets its box touches; the height at a point is the
    plane of the topmost triangle that holds it (barycentric), the normal that triangle's. A point no triangle holds
    tries CRACK_CM around it (a seam between tiles), else it gets none: until round 79 it took the mean of ground
    vertices up to ~10 m away, which on the slab (0.35 m under the plates) left blades in the air."""
    B = 500.0
    CRACK_CM = 30.0

    def __init__(self, ground, need=None):
        """need: the (kx, ky) buckets that will be asked for (the grass cells'); only those (and their neighbours,
        for the crack look-ups) keep triangles. None keeps everything."""
        self.tris = {}
        self.n = 0
        self.n_tris = 0
        self.n_sec = 0
        index = None
        if need is not None:
            index = gl.need_index({(kx + i, ky + j) for kx, ky in need for i in (-1, 0, 1) for j in (-1, 0, 1)})
        for a, comp, mesh in ground:
            tf = comp.get_world_transform()
            for verts, tris in self._sections(mesh):
                self._add(tf, verts, tris, index)
                self.n_sec += 1

    @staticmethod
    def _sections(mesh):
        """(vertices, triangle indices) of every section of LOD 0 (the twins' ground tiles have one section each in
        round 79; a tile with more materials would otherwise lose the ground of all but the first)."""
        try:
            n = int(mesh.get_num_sections(0))
        except Exception:  # noqa: BLE001
            n = 1
        out = []
        for s in range(max(n, 1)):
            try:
                sec = unreal.ProceduralMeshLibrary.get_section_from_static_mesh(mesh, 0, s)
            except Exception as exc:  # noqa: BLE001
                _log("%s section %d: no vertices (%s)" % (mesh.get_name(), s, exc))
                continue
            if sec[0] and sec[1]:
                out.append((sec[0], sec[1]))
        return out

    def _add(self, tf, verts, tris, index):
        w = [tf.transform_location(v) for v in verts]
        self.n += len(w)
        for i in range(0, len(tris) - 2, 3):
            t = (w[tris[i]], w[tris[i + 1]], w[tris[i + 2]])
            tri = tuple((p.x, p.y, p.z) for p in t)
            x0, x1 = min(q[0] for q in tri), max(q[0] for q in tri)
            y0, y1 = min(q[1] for q in tri), max(q[1] for q in tri)
            kx0, kx1 = int(math.floor(x0 / self.B)), int(math.floor(x1 / self.B))
            ky0, ky1 = int(math.floor(y0 / self.B)), int(math.floor(y1 / self.B))
            if index is None:
                keys = ((kx, ky) for kx in range(kx0, kx1 + 1) for ky in range(ky0, ky1 + 1))
            else:
                keys = gl.box_keys(kx0, kx1, ky0, ky1, index)
            for k in keys:
                self.tris.setdefault(k, []).append(tri)
            self.n_tris += 1

    @classmethod
    def _key_of(cls, x, y):
        return int(math.floor(x / cls.B)), int(math.floor(y / cls.B))

    def _key(self, x, y):
        return self._key_of(x, y)

    @staticmethod
    def _bary(tri, x, y):
        (ax, ay, az), (bx, by, bz), (cx, cy, cz) = tri
        d = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(d) < 1e-6:
            return None
        u = ((by - cy) * (x - cx) + (cx - bx) * (y - cy)) / d
        v = ((cy - ay) * (x - cx) + (ax - cx) * (y - cy)) / d
        if u < -1e-4 or v < -1e-4 or u + v > 1.0001:
            return None
        z = u * az + v * bz + (1.0 - u - v) * cz
        nx = (by - ay) * (cz - az) - (bz - az) * (cy - ay)
        ny = (bz - az) * (cx - ax) - (bx - ax) * (cz - az)
        nz = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if nz < 0:
            nx, ny, nz = -nx, -ny, -nz
        ln = math.sqrt(nx * nx + ny * ny + nz * nz) or 1.0
        return z, (nx / ln, ny / ln, nz / ln)

    def _top(self, x, y):
        best = None
        for tri in self.tris.get(self._key(x, y), ()):
            got = self._bary(tri, x, y)
            if got is not None and (best is None or got[0] > best[0]):     # the top where meshes overlap
                best = got
        return best

    def at(self, x, y):
        best = self._top(x, y)
        if best is None:
            c = self.CRACK_CM
            for dx, dy in ((c, 0.0), (-c, 0.0), (0.0, c), (0.0, -c), (c, c), (-c, -c), (c, -c), (-c, c)):
                best = self._top(x + dx, y + dy)
                if best is not None:
                    z, (nx, ny, nz) = best      # that triangle's plane, carried back to the point
                    best = (z + (nx * dx + ny * dy) / max(nz, 0.3), (nx, ny, nz))
                    break
        if best is None:
            return None
        z, (nx, ny, nz) = best
        return unreal.Vector(x, y, z), unreal.Vector(nx, ny, max(nz, 0.3))


def plant(name, points_file):
    data = json.load(open(points_file))
    spacing = float(data.get("spacing_m", 0.5))
    xs = [p[0] for pts in data["tiles"].values() for p in pts]
    ys = [p[1] for pts in data["tiles"].values() for p in pts]
    if not xs:
        _log("%s: no grass points" % name)
        return
    world, level = _world(name, ((min(xs) - 1000, min(ys) - 1000, -100000), (max(xs) + 1000, max(ys) + 1000, 300000)))
    lawn = level_lawn(name)
    dry = lawn["Lawn Dryness"]
    carpet, tufts = foliage_types(name, lawn, mesh_info())
    for ft in all_foliage_types(name):
        unreal.InstancedFoliageActor.remove_all_instances(world, ft)
    lo, hi = gl.heights(dry)
    ground = _ground_actors()
    _log("%s: %d ground tile components loaded%s" % (name, len(ground), (
        " (first %s: collision %s)" % (ground[0][2].get_name(), ground[0][1].get_collision_enabled())) if ground else ""))
    heights = None
    if ground:      # the meshes' own surface: deterministic, and a tree crown or a canopy over a lawn does not hide it
        need = {GroundHeights._key_of(int(math.floor(x / 100.0)) * 100.0 + 50.0,
                                      int(math.floor(y / 100.0)) * 100.0 + 50.0)
                for pts in data["tiles"].values() for x, y in pts}
        heights = GroundHeights(ground, need)
        kinds = {}
        for _, _, mesh in ground:
            k = "groundplane" if "_groundplane_" in mesh.get_name() else "ground"
            kinds[k] = kinds.get(k, 0) + 1
        _log("%s: heights from the ground meshes' %d triangles (%d vertices, %d sections; meshes %s)" % (
            name, heights.n_tris, heights.n, heights.n_sec, kinds))
    else:
        _log("%s: no ground meshes loaded: heights from line traces" % name)
    cells = {}
    per_c = [[] for _ in carpet]
    per_t = [[] for _ in tufts]
    n_pts = n_miss = 0
    for tag, pts in sorted(data["tiles"].items()):
        for x, y in pts:
            n_pts += 1
            key = (int(math.floor(x / 100.0)), int(math.floor(y / 100.0)))
            if key not in cells:
                cx, cy = key[0] * 100.0 + 50.0, key[1] * 100.0 + 50.0
                cells[key] = heights.at(cx, cy) if heights is not None else _ground_hit(world, cx, cy)
            hit = cells[key]
            if hit is None:
                n_miss += 1
                continue
            p, nrm = hit
            rnd = random.Random(x * 73856093 ^ y * 19349663)

            def put(out, jx, jy, sxy, sz):
                # the height at the point from the cell's plane (normal), not the cell centre's
                dz = -(nrm.x * (jx - p.x) + nrm.y * (jy - p.y)) / max(nrm.z, 0.3)
                rot = unreal.Rotator(0.0, 0.0, rnd.uniform(0.0, 360.0))     # roll, pitch, yaw
                out.append(unreal.Transform(unreal.Vector(jx, jy, p.z + dz - 1.0), rot, unreal.Vector(sxy, sxy, sz)))

            k = rnd.randrange(len(carpet))
            ft, h, foot = carpet[k]
            sxy, sz, n = gl.scales(h, foot, rnd.uniform(lo, hi), spacing)
            for i in range(n):
                put(per_c[k], x + (rnd.uniform(-0.5, 0.5) * spacing * 100.0 if i else 0.0),
                    y + (rnd.uniform(-0.5, 0.5) * spacing * 100.0 if i else 0.0), sxy, sz)
            if tufts and rnd.random() < gl.TUFT_SHARE:          # a longer tuft between mowings
                j = rnd.randrange(len(tufts))
                ft, h, foot = tufts[j]
                st = rnd.uniform(*gl.TUFT_H_CM) / h
                put(per_t[j], x + rnd.uniform(-0.5, 0.5) * spacing * 100.0,
                    y + rnd.uniform(-0.5, 0.5) * spacing * 100.0, st, st)
    total = n_tuft = 0
    for (ft, _, _), tr in list(zip(carpet, per_c)) + list(zip(tufts, per_t)):
        if tr:
            unreal.InstancedFoliageActor.add_instances(world, ft, tr)
            total += len(tr)
    n_tuft = sum(len(t) for t in per_t)
    if n_miss:
        _log("%s: first hits that were not ground: %s" % (name, SEEN))
    if n_miss > 0.05 * max(n_pts, 1):
        unreal.log_warning("[twin_grass] %s: %.0f %% of the points have no ground mesh under them: the level's ground "
                           "differs from the export the points came from, e.g. an export made before the water step "
                           "cut rivers out of the ground (ZurichHB 2026-12-22: 43 %% of the points lay in the Limmat "
                           "and Sihl). Its lawn is drawn only on its ground meshes, so nothing visible is lost; "
                           "regenerate the points from a fresh export of the level's own twin model (water on)"
                           % (name, 100.0 * n_miss / n_pts))
    _save()
    _log("%s: %d grass tufts planted at %d of %d points (%d cells traced, %d points not over the ground; "
         "carpet %.0f-%.0f cm, %d longer tufts)" % (name, total, n_pts - n_miss, n_pts, len(cells), n_miss, lo, hi,
                                                     n_tuft))


def remove(name):
    world, level = _world(name, ((-1e7, -1e7, -1e6), (1e7, 1e7, 1e6)))
    for ft in all_foliage_types(name):
        unreal.InstancedFoliageActor.remove_all_instances(world, ft)
    _save()
    _log("%s: grass removed" % name)


def apply_look(path):
    """--look FILE: {grass_look constant: value} for a trial (lists become tuples)."""
    for k, v in json.load(open(path)).items():
        if not hasattr(gl, k):
            raise SystemExit("--look: grass_look has no %s" % k)
        setattr(gl, k, tuple(v) if isinstance(v, list) else v)
        _log("look %s = %s" % (k, getattr(gl, k)))


def main(argv):
    if "--look" in argv:
        apply_look(argv[argv.index("--look") + 1])
    if "--info" in argv:
        info()
        return
    pts = argv[argv.index("--points") + 1] if "--points" in argv else None
    pdir = argv[argv.index("--points-dir") + 1] if "--points-dir" in argv else None
    look = argv[argv.index("--look") + 1] if "--look" in argv else None
    names = [a for a in argv if not a.startswith("-") and a not in (pts, pdir, look)]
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
