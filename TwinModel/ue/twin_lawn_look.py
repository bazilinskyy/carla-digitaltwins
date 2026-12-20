"""The round-77 lawn look (twin_materials.LOOK_SHARED) in already baked twin levels, without a rebake.

    # 1. outside the editor: the look maps (ambientCG Grass001, Ground003; tools/fetch_lawn_textures.fetch_look) into DIR
    python ue/twin_lawn_look.py --maps DIR
    # 2. inside the editor: each level's M_TwinLawn rebuilt in place with the look (one editor at a time)
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_lawn_look.py --maps DIR [Name ...]"
    # back to the round-73 lawn (the same masters rebuilt without the look; the imported maps stay, unused):
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_lawn_look.py --maps DIR --off [Name ...]"

Every aerial-photo ground tile of a twin sits on its level's lawn master (/Game/Carla/Static/Lawn/Twins/<Name>/
M_TwinLawn), so rebuilding that one asset changes every tile of the level: no tile, mask or level file changes.
Step 2 imports DIR's maps into the level's lawn folder (T_Lawn_albedo_b, _normal_b, _wear_d, _wear_n), loads the
maps already there (grass, macro, paving and asphalt when the level has them), keeps the old master's grass tile and
paving scalars, sets Lawn Dryness from the level's place (the OpenDRIVE geoReference in
Content/Carla/Maps/Twins/<Name>/OpenDrive/<Name>.xodr; twin_materials.lawn_dryness) and rebuilds the graph (version
tag 5). Levels without a lawn master are skipped (logged). Files that change per level:
Content/Carla/Static/Lawn/Twins/<Name>/M_TwinLawn.uasset and four new T_Lawn_*_b / *_wear_* textures beside it.
Without names: every level under /Game/Carla/Static/Lawn/Twins. Scalars may be overridden: --set Lawn_Value=0.7 (underscores for spaces).
Lawn Dryness is the climate's guess lowered to what the level's aerial photo measures when look.json has "levels"
(tools/lawn_dryness.py EXPORT/ue --look DIR, round 78: Salamanca 0.45 -> 0.14); ue/twin_grass.py colours the blades
from the master's value, so plant after this.
"""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def make_maps(d):
    """Outside the editor: the look maps and look.json (lawn_material keys) into d."""
    from pathlib import Path
    import shutil
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tools"))
    import fetch_lawn_textures as flt
    Path(d).mkdir(parents=True, exist_ok=True)
    src = flt.fetch_look()
    entry = {}
    for slot, p in src.items():
        dst = Path(d) / Path(p).name
        if not dst.exists():
            shutil.copyfile(p, dst)
        entry[slot] = dst.name
    entry["look_scalars"] = {"Grass B Tile M": flt.LOOK_TILE_M["Grass001"], "Wear Tile M": flt.LOOK_TILE_M["Ground003"]}
    Path(d, "look.json").write_text(json.dumps(entry, indent=1))
    print("look maps in %s: %s" % (d, json.dumps(entry)))


def level_lat_lon(name):
    """(lat, lon) of a twin level from its OpenDRIVE's geoReference in the project's content, or None."""
    import unreal
    import twin_materials as tm
    p = os.path.join(unreal.Paths.project_content_dir(), "Carla", "Maps", "Twins", name, "OpenDrive", name + ".xodr")
    try:
        with open(p, encoding="utf-8", errors="replace") as f:
            head = f.read(20000)
    except OSError:
        return None
    m = re.search(r"<geoReference>\s*(?:<!\[CDATA\[)?([^<\]]+)", head)
    return tm.proj_lat_lon(m.group(1)) if m else None


def in_editor(d, names, off=False, overrides=None):
    import unreal
    sys.path.insert(0, HERE)
    import twin_lawn
    import twin_materials as tm
    eal = unreal.EditorAssetLibrary
    mel = unreal.MaterialEditingLibrary
    entry = json.load(open(os.path.join(d, "look.json")))
    root = (tm.LAWN_DIR_FMT % "").rstrip("/")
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
            unreal.log_warning("[twin_lawn_look] %s: no %s, skipped" % (name, master))
            continue
        texs = {}
        for slot in tm.LAWN_SHARED:
            p = "%s/T_Lawn_%s" % (folder, slot)
            if not eal.does_asset_exist(p):
                raise RuntimeError("%s missing" % p)
            texs[slot] = eal.load_asset(p)
        texs["plain"] = eal.load_asset("%s/T_Lawn_plain" % folder)
        for opt in (tm.PAVING_SHARED, tm.ASPHALT_SHARED):          # what the level already has
            if all(eal.does_asset_exist("%s/T_Lawn_%s" % (folder, s)) for s in opt):
                for s in opt:
                    texs[s] = eal.load_asset("%s/T_Lawn_%s" % (folder, s))
        if "asphalt_d" in texs and eal.does_asset_exist("%s/T_Lawn_nosurface" % folder):
            texs["nosurface"] = eal.load_asset("%s/T_Lawn_nosurface" % folder)
        if not off:
            for slot, (_, srgb, comp, _) in sorted(tm.LOOK_SHARED.items()):
                texs[slot] = twin_lawn._import(os.path.join(d, entry[slot]), folder, "T_Lawn_%s" % slot, srgb, comp)
        old = eal.load_asset(master)
        scalars = dict(tm.LAWN_SCALARS)
        keep = list(tm.LAWN_SCALARS) + (list(tm.PAVING_SCALARS) if "pavers_d" in texs else [])
        for k in keep:          # the level's own grass tile and paving scalars
            try:
                v = mel.get_material_default_scalar_parameter_value(old, k)
                if v or k == "Paving Detail":      # 0 is "no such parameter" except for the detail's share
                    scalars[k] = float(v)
            except Exception:  # noqa: BLE001
                pass
        if not off:
            scalars.update({k: float(v) for k, v in (entry.get("look_scalars") or {}).items()})
            ll = level_lat_lon(name)
            scalars["Lawn Dryness"] = tm.lawn_dryness(*ll) if ll else tm.DRYNESS_DEFAULT
            meas = ((entry.get("levels") or {}).get(name) or {}).get("Lawn Dryness")
            if meas is not None:        # tools/lawn_dryness.py: what the level's aerial photo measures (round 78)
                scalars["Lawn Dryness"] = min(scalars["Lawn Dryness"], float(meas))
            scalars.update(overrides or {})
        twin_lawn.build_master(name, texs, scalars)
        done.append("%s (dryness %.2f)" % (name, scalars.get("Lawn Dryness", 0.0)) if not off else name)
    unreal.log("[twin_lawn_look] %s: %s; skipped (no lawn master): %s" % (
        "look off" if off else "look on", ", ".join(done) or "none", ", ".join(skipped) or "none"))


def main(argv):
    d = argv[argv.index("--maps") + 1] if "--maps" in argv else None
    off = "--off" in argv
    overrides, sets = {}, []
    for i, a in enumerate(argv):
        if a == "--set" and i + 1 < len(argv):
            k, v = argv[i + 1].split("=", 1)
            overrides[k.strip().replace("_", " ")] = float(v)
            sets.append(argv[i + 1])
    names = [a for a in argv if not a.startswith("-") and a != d and a not in sets]
    try:
        import unreal  # noqa: F401
    except ImportError:
        if not d:
            raise SystemExit("--maps DIR is needed")
        make_maps(d)
        return
    in_editor(d, names, off, overrides)


main(sys.argv[1:])
