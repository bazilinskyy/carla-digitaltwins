"""Street-scale paving detail in the ground of already baked twin levels (no rebake), as ue/twin_lawn.py builds it
in every bake since realism round 72 (2026-12-07).

    # 1. outside the editor (numpy, PIL): the generated paving maps and their luma into DIR
    python ue/twin_ground_detail.py --maps DIR
    # 2. inside the editor: each level's M_TwinLawn rebuilt in place with the detail (one editor at a time)
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_ground_detail.py --maps DIR [Name ...]"
    # back to the photo-only ground (the detail's share set to 0 in the same graph):
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_ground_detail.py --maps DIR --off [Name ...]"

Asphalt (round 73): DIR's maps include the asphalt (paving_textures "asphalt"), and --surface SDIR names the output of
``tools/ground_surface.py EXPORT/ue --out SDIR`` (SDIR/<Name>/surface.json + one T_<Name>_ground_<x>_<y>_s.png per
photo tile, from OSM surface tags). Step 2 then also imports each tile's surface texture into the level's
Textures folder and sets it as "Ground Surface" on the tile's instance (Materials/MI_<Name>_ground_<x>_<y>), so the
master draws asphalt where OSM says asphalt. A level without SDIR/<Name> gets the master's default (unknown: round
72's pavers or clinker everywhere); maps without the asphalt build round 72's graph.

A twin's aerial-photo ground tiles all sit on the level's lawn master (/Game/Carla/Static/Lawn/Twins/<Name>/
M_TwinLawn; ground_photo.py gives every photo tile ``material: lawn``). Step 2 imports DIR's maps into that folder
(T_Lawn_clinker_d, _n, T_Lawn_pavers_d, _n), loads the grass maps already there and rebuilds the master's graph in
the same asset, so every tile's instance keeps it. Levels without a lawn master are skipped (logged). The files
that change per level: Content/Carla/Static/Lawn/Twins/<Name>/M_TwinLawn.uasset and the T_Lawn_* maps (round 72:
clinker and pavers; round 73: also T_Lawn_asphalt_d, _n and T_Lawn_nosurface); with --surface also
Content/Carla/Maps/Twins/<Name>/Textures/T_<Name>_ground_<x>_<y>_s.uasset (new) and
Content/Carla/Maps/Twins/<Name>/Materials/MI_<Name>_ground_<x>_<y>.uasset (one texture parameter added).
Without names: every level under /Game/Carla/Static/Lawn/Twins.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def make_maps(d):
    """Outside the editor: the paving maps and paving.json (lawn_material keys) into d."""
    from pathlib import Path
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
    sys.path.insert(0, os.path.dirname(HERE))
    import paving_textures
    Path(d).mkdir(parents=True, exist_ok=True)
    entry = paving_textures.paving_detail(Path(d))
    entry = {k: (os.path.basename(v) if isinstance(v, str) and v.startswith("textures/") else v)
             for k, v in entry.items()}
    Path(d, "paving.json").write_text(json.dumps(entry, indent=1))
    print("paving maps in %s: %s" % (d, json.dumps(entry)))


MAP_ROOT = "/Game/Carla/Maps/Twins"


def set_surfaces(name, sdir, master):
    """Import SDIR/<Name>'s tile surface textures and set them on the tiles' lawn instances; returns (set, missing)."""
    import unreal
    import twin_lawn
    import twin_materials as tm
    eal = unreal.EditorAssetLibrary
    meta = os.path.join(sdir, name, "surface.json")
    if not os.path.exists(meta):
        unreal.log_warning("[twin_ground_detail] %s: no %s: the surface stays unknown (round 72 look)" % (name, meta))
        return 0, 0
    tiles = json.load(open(meta))["tiles"]
    tex_dir, mat_dir = "%s/%s/Textures" % (MAP_ROOT, name), "%s/%s/Materials" % (MAP_ROOT, name)
    n_set, missing = 0, []
    for tag, fn in sorted(tiles.items()):
        mi_path = "%s/MI_%s_ground_%s" % (mat_dir, name, tag)
        if not eal.does_asset_exist(mi_path):
            missing.append(tag)
            continue
        mic = eal.load_asset(mi_path)
        if mic.get_editor_property("parent") != master:      # not a lawn tile (e.g. a bake without the lawn)
            missing.append(tag)
            continue
        tex = twin_lawn._import(os.path.join(sdir, name, fn), tex_dir, os.path.splitext(fn)[0], False, "TC_DEFAULT")
        # UE 5.8 returns False here even when the value is set (seen 2026-12-09 on every texture parameter of these
        # instances): check by reading the value back instead
        mel = unreal.MaterialEditingLibrary
        mel.set_material_instance_texture_parameter_value(mic, tm.SURFACE_PARAM, tex)
        got = mel.get_material_instance_texture_parameter_value(mic, tm.SURFACE_PARAM)
        if got is None or got.get_path_name() != tex.get_path_name():
            raise RuntimeError("%s: cannot set %s" % (mi_path, tm.SURFACE_PARAM))
        unreal.MaterialEditingLibrary.update_material_instance(mic)
        eal.save_asset(mi_path, only_if_is_dirty=False)
        n_set += 1
    unreal.log("[twin_ground_detail] %s: surface set on %d tiles; no lawn instance for %d (%s)" % (
        name, n_set, len(missing), ",".join(missing[:8])))
    return n_set, len(missing)


def in_editor(d, names, off=False, sdir=None):
    import unreal
    sys.path.insert(0, HERE)
    import twin_lawn
    import twin_materials as tm
    eal = unreal.EditorAssetLibrary
    entry = json.load(open(os.path.join(d, "paving.json")))
    root = tm.LAWN_DIR_FMT % ""
    root = root.rstrip("/")
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    reg.scan_paths_synchronous([root], True)
    if not names:
        names = sorted({p.split("/")[len(root.split("/"))] for p in eal.list_assets(root, recursive=True,
                                                                                   include_folder=False)})
    done, skipped = [], []
    for name in names:
        folder = tm.LAWN_DIR_FMT % name
        master = "%s/%s" % (folder, tm.LAWN_MASTER)
        if not eal.does_asset_exist(master):
            skipped.append(name)
            unreal.log_warning("[twin_ground_detail] %s: no %s, skipped" % (name, master))
            continue
        texs = {}
        for slot in tm.LAWN_SHARED:
            p = "%s/T_Lawn_%s" % (folder, slot)
            if not eal.does_asset_exist(p):
                raise RuntimeError("%s missing" % p)
            texs[slot] = eal.load_asset(p)
        texs["plain"] = eal.load_asset("%s/T_Lawn_plain" % folder)
        for slot, (_, srgb, comp, _) in sorted(tm.PAVING_SHARED.items()):
            texs[slot] = twin_lawn._import(os.path.join(d, entry[slot]), folder, "T_Lawn_%s" % slot, srgb, comp)
        if all(entry.get(s) for s in tm.ASPHALT_SHARED):     # round 73: maps without them keep round 72's graph
            for slot, (_, srgb, comp, _) in sorted(tm.ASPHALT_SHARED.items()):
                texs[slot] = twin_lawn._import(os.path.join(d, entry[slot]), folder, "T_Lawn_%s" % slot, srgb, comp)
            texs["nosurface"] = twin_lawn.nosurface_texture(folder, d)
        old = eal.load_asset(master)
        grass_m = None
        try:        # keep the level's own grass tile size
            grass_m = unreal.MaterialEditingLibrary.get_material_default_scalar_parameter_value(old, "Grass Tile M")
        except Exception:  # noqa: BLE001
            pass
        scalars = dict(tm.LAWN_SCALARS)
        if grass_m:
            scalars["Grass Tile M"] = float(grass_m)
        scalars.update({k: float(v) for k, v in (entry.get("paving_scalars") or {}).items()})
        if off:
            scalars["Paving Detail"] = 0.0
        mat = twin_lawn.build_master(name, texs, scalars)
        if sdir and "nosurface" in texs:
            set_surfaces(name, sdir, mat)
        done.append(name)
    unreal.log("[twin_ground_detail] %s: %s; skipped (no lawn master): %s" % (
        "detail off" if off else ("detail on" + (", asphalt from %s" % sdir if sdir else "")),
        ", ".join(done) or "none", ", ".join(skipped) or "none"))


def main(argv):
    d = None
    if "--maps" in argv:
        d = argv[argv.index("--maps") + 1]
    off = "--off" in argv
    sdir = argv[argv.index("--surface") + 1] if "--surface" in argv else None
    names = [a for a in argv if not a.startswith("-") and a not in (d, sdir)]
    try:
        import unreal  # noqa: F401
    except ImportError:
        if not d:
            raise SystemExit("--maps DIR is needed")
        make_maps(d)
        return
    in_editor(d, names, off, sdir)


main(sys.argv[1:])
