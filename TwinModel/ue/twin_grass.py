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
        if any("_ground_" in n for n in names):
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
            if mesh is not None and "_ground_" in mesh.get_name():
                out.append((a, comp, mesh))
    return out


class GroundHeights:
    """The ground tiles' own surface from their meshes (a commandlet's line traces can miss the tiles of a World
    Partition level: SalamancaPlaza 2026-12-13, 0 hits in 35,289 traces). Each triangle in world cm goes into the
    B-sized buckets its box touches; the height at a point is the plane of the triangle that holds it (barycentric),
    the normal that triangle's. Only where no triangle holds the point (a gap between tiles) the inverse-distance
    mean of the nearest vertices within 3 buckets (round 77 used only that: the tiles' vertices lie about 9 m apart,
    so 57,002 of SalamancaPlaza's 108,076 points got no height)."""
    B = 500.0

    def __init__(self, ground, need=None):
        """need: the (kx, ky) buckets that will be asked for (the grass cells'); only those keep triangles and
        vertices (with their neighbours, for the gap fallback). None keeps everything."""
        self.tris = {}
        self.verts = {}
        self.n = 0
        self.n_tris = 0
        self.n_sec = 0
        index = gl.need_index(need) if need is not None else None
        near = None
        if need is not None:
            near = {(kx + i, ky + j) for kx, ky in need for i in (-1, 0, 1) for j in (-1, 0, 1)}
        for a, comp, mesh in ground:
            tf = comp.get_world_transform()
            for verts, tris in self._sections(mesh):
                self._add(tf, verts, tris, index, near)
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

    def _add(self, tf, verts, tris, index, near):
        w = [tf.transform_location(v) for v in verts]
        for p in w:
            k = self._key(p.x, p.y)
            if near is None or k in near:
                self.verts.setdefault(k, []).append((p.x, p.y, p.z))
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

    def at(self, x, y):
        best = None
        for tri in self.tris.get(self._key(x, y), ()):
            got = self._bary(tri, x, y)
            if got is not None and (best is None or got[0] > best[0]):     # the top where tiles overlap
                best = got
        if best is not None:
            z, (nx, ny, nz) = best
            return unreal.Vector(x, y, z), unreal.Vector(nx, ny, max(nz, 0.3))
        kx, ky = self._key(x, y)
        near = []
        for i in (-1, 0, 1):
            for j in (-1, 0, 1):
                for v in self.verts.get((kx + i, ky + j), ()):
                    near.append(((v[0] - x) ** 2 + (v[1] - y) ** 2, v))
        if not near:
            return None
        near.sort(key=lambda t: t[0])
        near = near[:4]
        ws = [1.0 / (d + 1.0) for d, _ in near]
        z = sum(w * v[2] for w, (_, v) in zip(ws, near)) / sum(ws)
        return unreal.Vector(x, y, z), unreal.Vector(0.0, 0.0, 1.0)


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
    ground = _ground_actors()
    _log("%s: %d ground tile components loaded%s" % (name, len(ground), (
        " (first %s: collision %s)" % (ground[0][2].get_name(), ground[0][1].get_collision_enabled())) if ground else ""))
    heights = None
    probe = [(p[0], p[1]) for pts in data["tiles"].values() for p in pts[:5]][:40]
    if probe and not any(_ground_hit(world, x, y) for x, y in probe):
        need = {GroundHeights._key_of(int(math.floor(x / 100.0)) * 100.0 + 50.0,
                                      int(math.floor(y / 100.0)) * 100.0 + 50.0)
                for pts in data["tiles"].values() for x, y in pts}
        heights = GroundHeights(ground, need)
        _log("%s: no trace hit the ground at %d probe points (seen %s): heights from the tiles' %d triangles "
             "(%d vertices, %d sections)" % (name, len(probe), SEEN, heights.n_tris, heights.n, heights.n_sec))
    cells = {}
    per = [[] for _ in fts]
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
