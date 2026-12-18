"""Put a far landscape ring (tools/far_ring.py -> far_ring.json) into a baked twin level. Editor Python, headless:

    UnrealEditor-Cmd <CarlaUnreal.uproject> -run=pythonscript \\
        -script="/abs/ue/bake_far_ring.py --far-ring /abs/far_ring/far_ring.json --name EhvCentre [--report r.json]"

bake_level.py calls ``add_ring`` itself when its manifest names a ``far_ring`` (or with ``--far-ring``), so a new
twin gets the ring in its bake; this script adds (or replaces) the ring in a level that is already baked.

What it does:
  1. textures and materials  /Game/Carla/Maps/Twins/<Name>/FarRing/{Textures,Materials}: the photo regions and the
                             facade textures on twin_materials.TEXTURED_PARENT (as the twin's own photo ground), the
                             photo textures clamped at their edges
  2. meshes                  /Game/Carla/Static/<Semantic>/Twins/<Name>/FarRing/ (Terrain, Building, Vegetation:
                             what ATagger reads for segmentation), Nanite, no collision, no distance field
  3. actors                  one StaticMeshActor per mesh, labels FR_*, folder Twin/FarRing, always loaded (World
                             Partition never streams the landscape out), no collision, shadows from buildings and
                             canopy only, kept out of Lumen's distance-field and dynamic indirect lighting
  4. haze                    the level sky's SkyAtmosphere aerial perspective scale and the height fog's second
                             layer (far_ring.json ``haze``; the runtime weather does not touch either)
  4b. whole twin              a twin up to 3 km gets its own meshes always loaded (World Partition streamed only a
                             few hundred metres around the vehicles and the spectator: beyond, the twin rendered as a
                             dark empty plane from a drone); a city-sized twin keeps streaming with its HLODs
  5. credits                 the ring's sources appended to the level's ATTRIBUTION.md (a marked section, replaced on
                             a re-run)
Re-running replaces the previous ring (actors labelled FR_* in Twin/FarRing, assets re-imported).

``--assets-only`` (a generated map's ring, which coupled-carla spawns at run time with static.prop.mesh): steps 1-2
only, meshes under /Game/Carla/Static/<Semantic>/FarRing/<Name>/ (ATagger reads the semantic), materials under
/Game/CoupledCarla/FarRing/<Name>/; a package needs both folders in DirectoriesToAlwaysCook.
"""
import argparse
import json
import os
import sys
import time
import traceback

import unreal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake_level as bl  # noqa: E402
import twin_materials  # noqa: E402

FOLDER = "Twin/FarRing"
LABEL = "FR_"
MESH_ROOT = "/Game/Carla/Static/{semantic}/Twins/{name}/FarRing"
ASSET_ROOT = "/Game/Carla/Static/{semantic}/FarRing/{name}"     # generated maps (coupled-carla spawns them)
ATTR_BEGIN = "<!-- far-ring: begin -->"
ATTR_END = "<!-- far-ring: end -->"


def log(msg):
    bl.log("far ring: " + str(msg))


def warn(msg):
    bl.warn("far ring: " + str(msg))


def load_ring(path):
    with open(path) as f:
        ring = json.load(f)
    ring["_path"] = os.path.abspath(path)
    ring["_scratch"] = os.path.dirname(os.path.abspath(path))
    return ring


def remove_old(world=None):
    """Destroy the actors of an earlier ring (label FR_*, folder Twin/FarRing)."""
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    n = 0
    for a in sub.get_all_level_actors():
        try:
            if a.get_actor_label().startswith(LABEL) and str(a.get_folder_path()).startswith(FOLDER):
                sub.destroy_actor(a)
                n += 1
        except Exception as exc:
            warn("remove %s: %s" % (a, exc))
    if n:
        log("removed %d actors of the previous ring" % n)
    return n


def clamp_textures(ring, tex_dir):
    """Photo textures: clamped at the edges (a far UV never wraps to the opposite side), world texture group."""
    for key, t in ring["textures"].items():
        stem = os.path.splitext(os.path.basename(t["base_color"]))[0]
        path = "%s/%s" % (tex_dir, stem)
        if not bl.asset_exists(path):
            continue
        tex = bl.load_asset(path)
        mode = unreal.TextureAddress.TA_CLAMP if t.get("address") == "clamp" else unreal.TextureAddress.TA_WRAP
        for prop in ("address_x", "address_y"):
            try:
                tex.set_editor_property(prop, mode)
            except Exception as exc:
                warn("%s %s: %s" % (stem, prop, exc))
        try:
            tex.set_editor_property("lod_group", unreal.TextureGroup.TEXTUREGROUP_WORLD)
        except Exception:
            pass
        unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)


def finish_ring_mesh(mesh, mic, water=False):
    """Material, Nanite (Unreal's default fallback: the ring needs no exact collision), no collision, no distance
    field. ``water``: no Nanite (the material is translucent) and full-precision UVs (metres up to 20 km: half floats
    would step by metres)."""
    info = {}
    for slot in range(max(len(mesh.get_editor_property("static_materials")), 1)):
        mesh.set_material(slot, mic)
    sms = bl.static_mesh_subsystem()
    try:
        ns = sms.get_nanite_settings(mesh) if sms else mesh.get_editor_property("nanite_settings")
        ns.set_editor_property("enabled", not water)
        if sms:
            sms.set_nanite_settings(mesh, ns, True)
        else:
            mesh.set_editor_property("nanite_settings", ns)
        info["nanite"] = not water
    except Exception as exc:
        warn("nanite: %s" % exc)
    if sms is not None:
        try:
            bs = sms.get_lod_build_settings(mesh, 0)
            bs.set_editor_property("generate_distance_field_as_if_two_sided", False)
            bs.set_editor_property("distance_field_resolution_scale", 0.0)
            if water:
                bs.set_editor_property("use_full_precision_u_vs", True)
            sms.set_lod_build_settings(mesh, 0, bs)
        except Exception as exc:
            warn("distance field off: %s" % exc)
    body = mesh.get_editor_property("body_setup")
    if body is not None:
        body.set_editor_property("collision_trace_flag", unreal.CollisionTraceFlag.CTF_USE_SIMPLE_AS_COMPLEX)
        try:
            agg = body.get_editor_property("agg_geom")
            for k in ("convex_elems", "box_elems", "sphere_elems", "sphyl_elems"):
                agg.set_editor_property(k, [])
        except Exception:
            pass
    try:
        info["triangles"] = int(mesh.get_num_triangles(0))
    except Exception:
        pass
    return info


# The height fog is a flat layer: on the sky below the horizontal it never ends and turns opaque, so between the
# horizontal and the planet's horizon (from 400 m, 0.65 deg) a camera saw a strip of the fog's own colour, darker and
# bluer than the sky: the "sea" under twin_drones' horizon (stills with r.Fog 0 on win5090, 2026-11-29: the strip
# went and the sky met the land). Past this margin beyond the ring's ground nothing but the sky is left.
FOG_CUTOFF_MARGIN_M = 10000.0
SKY_HEIGHT_FOG_CONTRIBUTION = 1.0
# The strip under the horizon had the hue of Unreal's default fog colour (0.447, 0.638, 1.0) at about 0.115 of it on
# screen, against the sky just above at sRGB ~111/111/99: the fog's own light set to match that horizon (linear
# ~0.16/0.16/0.125 on screen / 0.115). Tuned from 400 m over EhvCentre in the clips' daylight (2026-11-29).
FOG_INSCATTERING = (1.4, 1.4, 1.15)


def apply_haze(haze, horizon_m=None):
    """The ring's haze on the level's sky actor (SkyAtmosphere aerial perspective, the height fog's second layer, the
    fog's cutoff past the ring's ground: ``fog_cutoff_m``, else ``horizon_m`` plus FOG_CUTOFF_MARGIN_M)."""
    done = {}
    cut = haze.get("fog_cutoff_m")
    if cut is None and horizon_m:
        cut = float(horizon_m) + FOG_CUTOFF_MARGIN_M
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    skies = [a for a in sub.get_all_level_actors() if "Sky" in a.get_class().get_name()
             or a.get_actor_label() == "CarlaSky"]
    for sky in skies:
        for comp in sky.get_components_by_class(unreal.SkyAtmosphereComponent):
            # the sky shader adds the height fog onto the sky (HeightFogContribution) and ignores the fog's cutoff;
            # below the horizontal that fog is opaque, and without it the sky there is black (stills 2026-11-29 with
            # 0): keep it (1) and give the fog the horizon's colour instead (FOG_INSCATTERING below)
            v = haze.get("sky_height_fog_contribution", SKY_HEIGHT_FOG_CONTRIBUTION)
            if v is not None:
                done["sky_height_fog_contribution"] = (bl.set_prop(comp, "height_fog_contribution", float(v)) or
                                                       bl.set_prop(comp, "HeightFogContribution", float(v))) \
                    and float(v)
            v = haze.get("aerial_perspective_view_distance_scale")
            if v is not None:
                ok = bl.set_prop(comp, "AerialPespectiveViewDistanceScale", float(v)) or \
                    bl.set_prop(comp, "aerial_pespective_view_distance_scale", float(v))
                done["aerial_perspective_view_distance_scale"] = ok and float(v)
        for comp in sky.get_components_by_class(unreal.ExponentialHeightFogComponent):
            v = haze.get("fog_sky_ambient_scale")
            if v is not None:       # one number (grey) or [r, g, b] (farring.FOG_SKY_COLOUR)
                rgb = [float(x) for x in v] if isinstance(v, (list, tuple)) else [float(v)] * 3
                done["fog_sky_ambient_scale"] = bl.set_prop(
                    comp, "sky_atmosphere_ambient_contribution_color_scale",
                    unreal.LinearColor(rgb[0], rgb[1], rgb[2], 1.0)) and rgb
            if cut:     # cm: the sky (at infinity) gets no fog, the ring's ground (to horizon_m) still does
                done["fog_cutoff_m"] = (bl.set_prop(comp, "fog_cutoff_distance", float(cut) * 100.0) or
                                        bl.set_prop(comp, "FogCutoffDistance", float(cut) * 100.0)) and float(cut)
            v = haze.get("fog_inscattering", FOG_INSCATTERING)
            if v is not None:   # the fog's own light (Town10's copy kept Unreal's default blue 0.447/0.638/1.0)
                col = unreal.LinearColor(float(v[0]), float(v[1]), float(v[2]), 1.0)
                done["fog_inscattering"] = (bl.set_prop(comp, "fog_inscattering_luminance", col) or
                                            bl.set_prop(comp, "fog_inscattering_color", col)) and list(v)
            if haze.get("second_fog_density") is not None:
                try:
                    d = unreal.ExponentialHeightFogData()
                    d.set_editor_property("fog_density", float(haze["second_fog_density"]))
                    d.set_editor_property("fog_height_falloff", float(haze.get("second_fog_height_falloff", 0.05)))
                    d.set_editor_property("fog_height_offset", float(haze.get("second_fog_height_offset", 0.0)))
                    comp.set_editor_property("second_fog_data", d)
                    done["second_fog"] = True
                except Exception as exc:
                    warn("second fog layer: %s" % exc)
    if not skies:
        warn("no sky actor in the level: haze left to the runtime sky")
    log("haze: %s" % done)
    return done


def append_attribution(ring, name, map_root):
    src = os.path.join(os.path.dirname(ring["_path"]), ring.get("attribution") or "ATTRIBUTION_far_ring.md")
    if not os.path.exists(src):
        warn("no %s: the ring's sources are not credited beside the level" % src)
        return None
    level_dir = os.path.join(bl.content_dir_for(map_root), name)
    os.makedirs(level_dir, exist_ok=True)
    dst = os.path.join(level_dir, "ATTRIBUTION.md")
    text = open(dst, encoding="utf-8").read() if os.path.exists(dst) else "# %s: data sources and licences\n" % name
    if ATTR_BEGIN in text:
        head, rest = text.split(ATTR_BEGIN, 1)
        tail = rest.split(ATTR_END, 1)[1] if ATTR_END in rest else ""
        text = head.rstrip("\n") + "\n" + tail.lstrip("\n")
    ring_text = open(src, encoding="utf-8").read().strip("\n")
    text = text.rstrip("\n") + "\n\n" + ATTR_BEGIN + "\n" + ring_text + "\n" + ATTR_END + "\n"
    with open(dst, "w", encoding="utf-8") as f:
        f.write(text)
    log("credits appended to %s" % dst)
    return dst


def prepare_assets(ring, name, mat_dir, tex_dir, mesh_root, rep, skip_import=False):
    """Textures, materials and finished meshes of a ring; returns (asset -> mesh path, materials)."""
    keys = sorted({a["material"] for a in ring["assets"]})
    textured = {k for k in keys if k in ring["textures"]}
    mats = bl.make_textured_instances(name, ring, textured, mat_dir, tex_dir, None)
    if set(keys) - textured:          # the water: the twin's own material, no texture of the ring's
        mats.update(bl.make_material_instances(name, set(keys) - textured, mat_dir))
    clamp_textures(ring, tex_dir)
    paths = bl.import_meshes(ring, mesh_root, name, replace=not skip_import)
    by = {a["asset"]: a for a in ring["assets"]}
    for asset, path in sorted(paths.items()):
        a = by[asset]
        mic = (mats.get(a["material"]) or [None])[0]
        if mic is None:
            warn("no material %s for %s" % (a["material"], asset))
            continue
        mesh = bl.load_asset(path)
        info = finish_ring_mesh(mesh, mic, water=a["kind"] == "farring_water")
        info["path"] = path
        rep["assets"][asset] = info
        unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
    return paths, mats


TREE_DIR = "/Game/Carla/Static/Vegetation/Trees"
BARE_DIR = "/Game/Carla/Static/Vegetation/00_LegacyAssets/Trees"
TREES = {   # CARLA's own trees for the woods near the twin (farring.wood_trees) per look; those missing are left out
    "broadleaf": {"green": [TREE_DIR + "/SM_AcerSaccharum01_" + k for k in "ABC"],
                  "autumn": [TREE_DIR + "/SM_AcerSaccharum01_" + k for k in "ABC"],      # with autumn_materials
                  "bare": [BARE_DIR + "/" + n for n in ("SM_WhiteAsh01_B", "SM_WhiteAsh02_B", "SM_Maple01_L_F")]},
    "pine": {"green": [TREE_DIR + "/SMF_Pine01_" + k for k in "ABC"]},                   # evergreen: one look
}
# The season is chosen at run time (coupled-carla, season.far_trees): the trees are dealt over TREE_GROUPS actors per
# look, all in the same places. Only the green ones are visible as baked. Each actor carries the ring's marker (kind
# farring_marker, a tiny mesh modelled deep under the twin): CARLA lists a level's plain meshes as environment objects,
# and switching that one (world.enable_environment_objects) shows or hides its whole actor, thousands of trees, in one
# call. The client finds them by the actor's name, FRTREES_<look>_<group>_..., among the objects labelled Other.
TREE_GROUPS = 5
TREE_ACTOR = "FRTREES_%s_%d_%s"
# the canopy beyond the single trees: one actor per region and look (tools/far_ring.py CANOPY_LOOKS, asset "look"),
# in the tree group (region index mod TREE_GROUPS) so a group turns as one; labelled Vegetation by its mesh folder
CANOPY_ACTOR = "FRTREES_%s_%d_c%d_%s"
# leaf tint of the autumn maples, per leaf material: yellow, ochre, brown-orange (the woods of north-west Europe are
# more yellow and brown than red; stills of 2026-12-17 with redder tints read as one rust red)
AUTUMN_TINTS = [{"AlbedoTint": (0.22, 0.17, 0.015), "Subsurface Tint": (1.0, 0.85, 0.10), "SSSColor": (0.14, 0.115, 0.005)},
                {"AlbedoTint": (0.21, 0.13, 0.013), "Subsurface Tint": (1.0, 0.65, 0.08), "SSSColor": (0.14, 0.085, 0.004)},
                {"AlbedoTint": (0.17, 0.085, 0.014), "Subsurface Tint": (0.9, 0.48, 0.07), "SSSColor": (0.11, 0.055, 0.004)}]


def autumn_materials(mesh, mat_dir):
    """{slot index: material instance} with autumn tints for a tree mesh's leaf slots (children of its own leaf
    materials, so textures and shaders stay)."""
    out = {}
    tools = unreal.AssetToolsHelpers.get_asset_tools()
    leaves = [(i, s.material_interface) for i, s in enumerate(mesh.get_editor_property("static_materials"))
              if s.material_interface and "leaves" in s.material_interface.get_name().lower()]
    for j, (i, parent) in enumerate(leaves):
        mi = "MI_FR_autumn_" + parent.get_name().replace("MI_", "", 1)
        path = "%s/%s" % (mat_dir, mi)
        mic = bl.load_asset(path) if bl.asset_exists(path) else tools.create_asset(
            mi, mat_dir, unreal.MaterialInstanceConstant, unreal.MaterialInstanceConstantFactoryNew())
        unreal.MaterialEditingLibrary.set_material_instance_parent(mic, parent)
        entries = []
        for pname, rgb in sorted(AUTUMN_TINTS[j % len(AUTUMN_TINTS)].items()):
            e = unreal.VectorParameterValue()
            e.set_editor_property("parameter_info", unreal.MaterialParameterInfo(name=pname))
            e.set_editor_property("parameter_value", unreal.LinearColor(*rgb, 1.0))
            entries.append(e)
        mic.set_editor_property("vector_parameter_values", entries)
        unreal.MaterialEditingLibrary.update_material_instance(mic)
        unreal.EditorAssetLibrary.save_asset(path, only_if_is_dirty=False)
        out[i] = mic
    return out


def tree_meshes(paths):
    """[(name, mesh, lowest point cm, height cm)] of those that exist."""
    out = []
    for path in paths:
        m = bl.load_asset(path) if bl.asset_exists(path) else None
        if isinstance(m, unreal.StaticMesh):
            b = m.get_bounding_box()
            out.append((path.rsplit("/", 1)[-1], m, b.min.z, max(b.max.z - b.min.z, 1.0)))
        else:
            warn("tree mesh %s missing" % path)
    return out


def place_trees(world, ring, mat_dir, marker=None):
    """The ring's single trees as instances (no collision), one actor per look and group (see TREE_GROUPS), all
    at the origin. ``marker``: path of the ring's marker mesh."""
    import bake_windows
    tr = ring.get("trees") or {}
    inst = tr.get("instances") or []
    rep = {"instances": len(inst), "looks": {}, "actors": [], "unnamed": 0}
    if not inst:
        return rep
    marker = bl.load_asset(marker) if marker else None
    if marker is None:
        warn("no marker mesh: the far trees stay green all year")
    looks = TREES.get(tr.get("family"), TREES["broadleaf"])
    stamp = "%x" % int(time.time())        # a replaced ring's actors may still hold their names
    sds = unreal.get_engine_subsystem(unreal.SubobjectDataSubsystem)
    for look, paths in looks.items():
        if look != "green" and marker is None:
            continue
        meshes = tree_meshes(paths)
        if not meshes:
            continue
        mats = {n: autumn_materials(m, mat_dir) for n, m, _, _ in meshes} if look == "autumn" else {}
        rep["looks"][look] = {n: round(tall / 100.0, 2) for n, _, _, tall in meshes}
        for g in range(TREE_GROUPS):
            mine = inst[g::TREE_GROUPS]
            if not mine:
                continue
            host = bl.spawn(world, unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0),
                            "%strees_%s_%d" % (LABEL, look, g), FOLDER)
            name = TREE_ACTOR % (look, g, stamp)
            if not host.rename(name) or host.get_name() != name:
                rep["unnamed"] += 1
                warn("could not name %s: its season cannot be switched" % name)
                if look != "green":
                    unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(host)
                    continue
            root = host.get_editor_property("static_mesh_component")
            root.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
            if marker is not None:
                root.set_static_mesh(marker)
                root.set_collision_profile_name("NoCollision")
                root.set_editor_property("cast_shadow", False)
                root.set_editor_property("can_ever_affect_navigation", False)
            for k, (n, m, zmin, tall) in enumerate(meshes):
                comp = bake_windows._add_hism(host, sds)
                comp.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
                comp.set_static_mesh(m)
                for i, mic in mats.get(n, {}).items():
                    comp.set_material(i, mic)
                comp.set_collision_profile_name("NoCollision")
                for prop, val in (("cast_shadow", bool(tr.get("cast_shadow"))), ("can_ever_affect_navigation", False),
                                  ("affect_distance_field_lighting", False),
                                  ("affect_dynamic_indirect_lighting", False)):
                    try:
                        comp.set_editor_property(prop, val)
                    except Exception as exc:
                        warn("trees %s: %s" % (prop, exc))
                tfs = []
                for x, y, z, h, yaw in mine[k::len(meshes)]:
                    s = 100.0 * h / tall                          # model metres (y north) -> UE cm (y south)
                    tfs.append(unreal.Transform(
                        unreal.Vector(100.0 * x, -100.0 * y, 100.0 * (z - 0.1) - zmin * s),
                        unreal.Rotator(0.0, 0.0, yaw), unreal.Vector(s, s, s)))
                if tfs:
                    comp.add_instances(tfs, False, True)
            if look != "green":
                host.set_actor_hidden_in_game(True)
            try:
                host.set_editor_property("is_spatially_loaded", False)
            except Exception:
                pass
            rep["actors"].append(host.get_name())
    log("%d trees, looks %s, %d actors" % (len(inst), "/".join(rep["looks"]), len(rep["actors"])))
    return rep


WHOLE_TWIN_MAX_M = 3000.0   # a twin up to this size stays loaded whole; a city-sized one relies on its HLODs


def twin_size_m(ring):
    x0, y0, x1, y1 = ring.get("spec", {}).get("inner") or (0, 0, 0, 0)
    return max(x1 - x0, y1 - y0)


def load_whole_twin(ring, mode="auto"):
    """Make the twin's own meshes always loaded (is_spatially_loaded off on every actor in the Twin/* folders).

    World Partition streams a level's cells only around the streaming sources (vehicles, walkers, the spectator),
    a few hundred metres; a camera high up or far from them saw the twin end there in a dark empty plane (the
    "black ground plane" in the drone clip, 2026-11-28 stills), with the far ring only beyond the twin. A twin of a
    kilometre or two is a few hundred MB of Nanite meshes: cheaper to keep loaded than to show empty. ``mode``:
    auto (twins up to WHOLE_TWIN_MAX_M), on, off. Returns how many actors changed."""
    size = twin_size_m(ring)
    if mode == "off" or (mode == "auto" and not 0 < size <= WHOLE_TWIN_MAX_M):
        log("twin %.0f m: its cells keep streaming (mode %s)" % (size, mode))
        return 0
    try:   # a commandlet starts with the always-loaded actors only: load the rest first
        descs = unreal.WorldPartitionBlueprintLibrary.get_intersecting_actor_descs(
            unreal.Box(unreal.Vector(-1e7, -1e7, -1e6), unreal.Vector(1e7, 1e7, 1e6)))
        if descs:
            unreal.WorldPartitionBlueprintLibrary.load_actors([d.guid for d in descs])
    except Exception as exc:
        warn("loading the twin's actors: %s" % exc)
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    n = 0
    for a in sub.get_all_level_actors():
        try:
            folder = str(a.get_folder_path())
            if not folder.startswith("Twin/") or folder.startswith(FOLDER):
                continue
            if a.get_editor_property("is_spatially_loaded"):
                a.set_editor_property("is_spatially_loaded", False)
                n += 1
        except Exception:
            continue
    log("twin %.0f m: %d actors made always loaded" % (size, n))
    return n


def add_ring(world, ring_path, name, map_root=bl.MAP_ROOT, mesh_root=MESH_ROOT, skip_import=False):
    """Import and place the ring in the open level; returns a report dict (the caller saves)."""
    t0 = time.time()
    ring = load_ring(ring_path)
    rep = {"far_ring": ring["_path"], "assets": {}, "warnings": []}
    remove_old(world)
    map_dir = "%s/%s" % (map_root, name)
    paths, mats = prepare_assets(ring, name, "%s/FarRing/Materials" % map_dir, "%s/FarRing/Textures" % map_dir,
                                 mesh_root, rep, skip_import)
    placed = 0
    stamp = "%x" % int(time.time())
    canopy_i = {}
    for a in ring["assets"]:
        path = paths.get(a["asset"])
        if path is None or a["kind"] == "farring_marker":      # the marker goes on the tree actors
            continue
        actor = bl.spawn(world, unreal.StaticMeshActor, unreal.Vector(0, 0, 0), unreal.Rotator(0, 0, 0),
                         LABEL + a["asset"], FOLDER)
        if actor is None:
            warn("could not place %s" % a["asset"])
            continue
        look = a.get("look")
        if look:   # the far woods in one season's colours: switched with the near trees (see place_trees)
            i = canopy_i.setdefault(a["region"], len(canopy_i))
            cname = CANOPY_ACTOR % (look, i % TREE_GROUPS, i, stamp)
            if not actor.rename(cname) or actor.get_name() != cname:
                rep["warnings"].append("could not name %s: its season cannot be switched" % cname)
                if look != "green":
                    unreal.get_editor_subsystem(unreal.EditorActorSubsystem).destroy_actor(actor)
                    continue
            if look != "green":
                actor.set_actor_hidden_in_game(True)
        smc = actor.get_editor_property("static_mesh_component")
        smc.set_editor_property("mobility", unreal.ComponentMobility.STATIC)
        if not smc.set_static_mesh(bl.load_asset(path)):
            smc.set_editor_property("static_mesh", bl.load_asset(path))
        for prop, val in (("cast_shadow", bool(a.get("cast_shadow"))), ("affect_distance_field_lighting", False),
                          ("affect_dynamic_indirect_lighting", False), ("can_ever_affect_navigation", False)):
            try:
                smc.set_editor_property(prop, val)
            except Exception as exc:
                rep["warnings"].append("%s %s: %s" % (a["asset"], prop, exc))
        try:
            smc.set_collision_profile_name("NoCollision")
            smc.set_collision_enabled(unreal.CollisionEnabled.NO_COLLISION)
        except Exception as exc:
            rep["warnings"].append("%s collision: %s" % (a["asset"], exc))
        try:
            actor.set_editor_property("is_spatially_loaded", False)
        except Exception:
            pass
        placed += 1
    rep["actors_placed"] = placed
    rep["trees"] = place_trees(world, ring, "%s/FarRing/Materials" % map_dir, next(
        (paths.get(a["asset"]) for a in ring["assets"] if a["kind"] == "farring_marker"), None))
    rep["haze"] = apply_haze(ring.get("haze") or {}, (ring.get("spec") or {}).get("horizon_m"))
    rep["twin_always_loaded"] = load_whole_twin(ring, os.environ.get("FAR_RING_WHOLE_TWIN", "auto"))
    rep["attribution"] = append_attribution(ring, name, map_root)
    rep["triangles"] = sum(int(v.get("triangles") or 0) for v in rep["assets"].values())
    rep["materials"] = len(mats)
    rep["seconds"] = round(time.time() - t0, 1)
    log("%d actors, %d meshes, %d materials, %d triangles in %.0f s" % (
        placed, len(rep["assets"]), len(mats), rep["triangles"], rep["seconds"]))
    return rep


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("--far-ring", required=True, help="far_ring.json written by tools/far_ring.py")
    ap.add_argument("--name", required=True)
    ap.add_argument("--map-root", default=bl.MAP_ROOT)
    ap.add_argument("--mesh-root", default=MESH_ROOT)
    ap.add_argument("--skip-import", action="store_true")
    ap.add_argument("--whole-twin", choices=("auto", "on", "off"), default="auto",
                    help="keep the twin's own meshes always loaded (auto: twins up to %.0f m)" % WHOLE_TWIN_MAX_M)
    ap.add_argument("--report", default=None)
    ap.add_argument("--assets-only", action="store_true",
                    help="import the meshes and materials only, into no level: a generated map's ring, spawned at run "
                         "time by coupled-carla (default mesh root %s)" % ASSET_ROOT)
    args = ap.parse_args(argv)
    if args.assets_only:
        t0 = time.time()
        ring = load_ring(args.far_ring)
        root = args.mesh_root if args.mesh_root != MESH_ROOT else ASSET_ROOT
        rep = {"far_ring": ring["_path"], "assets": {}, "warnings": [], "mesh_root": root}
        base = "/Game/CoupledCarla/FarRing/%s" % args.name
        paths, mats = prepare_assets(ring, args.name, base + "/Materials", base + "/Textures", root, rep,
                                     args.skip_import)
        rep.update(meshes=len(paths), materials=len(mats), seconds=round(time.time() - t0, 1))
        bl.save_all()
        out = args.report or os.path.join(os.path.dirname(os.path.abspath(args.far_ring)), "assets_report.json")
        with open(out, "w") as f:
            json.dump(rep, f, indent=1)
        print("FAR_RING_ASSETS " + json.dumps({k: rep[k] for k in ("meshes", "materials", "seconds")}), flush=True)
        return 0
    les = unreal.get_editor_subsystem(unreal.LevelEditorSubsystem)
    level = "%s/%s/%s" % (args.map_root, args.name, args.name)
    if not les.load_level(level):
        raise RuntimeError("cannot load " + level)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    os.environ["FAR_RING_WHOLE_TWIN"] = args.whole_twin
    rep = add_ring(world, args.far_ring, args.name, args.map_root, args.mesh_root, args.skip_import)
    rep["level_saved"] = bool(bl.save_all())
    out = args.report or os.path.join(os.path.dirname(os.path.abspath(args.far_ring)), "bake_far_ring_report.json")
    with open(out, "w") as f:
        json.dump(rep, f, indent=1)
    log("report -> %s" % out)
    print("FAR_RING_BAKED " + json.dumps({k: rep[k] for k in ("actors_placed", "triangles", "materials",
                                                                 "seconds", "level_saved")}), flush=True)
    return 0


if __name__ == "__main__":
    try:
        rc = main(sys.argv[1:])
    except Exception:
        traceback.print_exc()
        unreal.log_error("[bake_far_ring] FAILED\n" + traceback.format_exc())
        rc = 1
    print("[bake_far_ring] exit %d" % rc, flush=True)
