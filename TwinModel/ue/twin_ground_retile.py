"""Replace some of a baked twin level's aerial-photo ground tiles in place (no rebake): realism round 74's covers,
and round 77's lawn masks with the measured green (tools/ground_green.py --out DIR: changes.json "suffix": "l").

    # 1. outside the editor: the level's tiles extracted from its .uasset files and fixed (tools/ground_covers.py):
    python tools/ground_covers.py EXPORT --extract CONTENT/Carla/Maps/Twins/<Name>/Textures --out BAKED/<Name>
    python tools/ground_covers.py EXPORT --baked BAKED/<Name> --out DIR/<Name>
    # 2. inside the editor (one editor at a time): each changed tile re-imported over the level's texture
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_ground_retile.py --tiles DIR Name [Name ...]"

DIR/<Name>/changes.json (written by --baked) lists the changed tiles; each DIR/<Name>/T_<Name>_ground_<x>_<y>_d.jpg is
imported over /Game/Carla/Maps/Twins/<Name>/Textures/T_<Name>_ground_<x>_<y>_d with the bake's settings for a ground
photo (bake_level.TEXTURE_SETTINGS["base_color"]: sRGB, default compression; twin_lawn.configure_texture: World
group, never streamed, no virtual texture). With "suffix": "l" in changes.json each DIR/<Name>/T_<Name>_ground_<x>_<y>_l.png
is imported over the tile's lawn mask T_<Name>_ground_<x>_<y>_l with the bake's lawn settings (bake_level
TEXTURE_SETTINGS["lawn"]: linear, default compression). The tile's material instance keeps pointing at the same asset, so
nothing else changes: the files that change are Content/Carla/Maps/Twins/<Name>/Textures/T_<Name>_ground_<tag>_d.uasset
of the listed tiles. A tile whose texture does not exist in the level is skipped (never created), and a tile whose
size differs from the level's is refused (another bake's grid). Undo: put the .uasset files back from a backup.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MAP_ROOT = "/Game/Carla/Maps/Twins"
SRGB, COMPRESSION = True, "TC_DEFAULT"      # bake_level.TEXTURE_SETTINGS["base_color"]
# per texture suffix: (file extension, sRGB, compression) as bake_level.TEXTURE_SETTINGS imports them
SUFFIX = {"d": (".jpg", SRGB, COMPRESSION), "l": (".png", False, "TC_DEFAULT")}


def suffix_of(tiles_dir, name):
    """The texture suffix of DIR/<Name>/changes.json: "d" (the ground photo, default) or "l" (the lawn mask)."""
    s = json.load(open(os.path.join(tiles_dir, name, "changes.json"))).get("suffix", "d")
    if s not in SUFFIX:
        raise RuntimeError("%s: unknown suffix %r" % (name, s))
    return s


def tile_files(tiles_dir, name):
    """[(tag, file path)] of DIR/<Name>/changes.json's tiles."""
    meta = os.path.join(tiles_dir, name, "changes.json")
    tiles = json.load(open(meta))["tiles"]
    suf = suffix_of(tiles_dir, name)
    out = []
    for tag in sorted(tiles):
        f = os.path.join(tiles_dir, name, "T_%s_ground_%s_%s%s" % (name, tag, suf, SUFFIX[suf][0]))
        if not os.path.exists(f):
            raise RuntimeError("%s: %s listed but missing" % (meta, f))
        out.append((tag, f))
    return out


def in_editor(tiles_dir, names):
    import unreal
    sys.path.insert(0, HERE)
    import twin_lawn
    eal = unreal.EditorAssetLibrary
    for name in names:
        tex_dir = "%s/%s/Textures" % (MAP_ROOT, name)
        suf = suffix_of(tiles_dir, name)
        _, srgb, compression = SUFFIX[suf]
        done, skipped = [], []
        for tag, f in tile_files(tiles_dir, name):
            asset = "T_%s_ground_%s_%s" % (name, tag, suf)
            path = "%s/%s" % (tex_dir, asset)
            if not eal.does_asset_exist(path):
                skipped.append(tag)
                unreal.log_warning("[twin_ground_retile] %s: no %s, skipped" % (name, path))
                continue
            old = eal.load_asset(path)
            size = (old.blueprint_get_size_x(), old.blueprint_get_size_y())
            t = unreal.AssetImportTask()
            t.set_editor_property("filename", f)
            t.set_editor_property("destination_path", tex_dir)
            t.set_editor_property("destination_name", asset)
            t.set_editor_property("automated", True)
            t.set_editor_property("replace_existing", True)
            t.set_editor_property("save", False)
            unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
            tex = eal.load_asset(path)
            new = (tex.blueprint_get_size_x(), tex.blueprint_get_size_y())
            if new != size:
                raise RuntimeError("%s: %s is %s, the level's was %s" % (name, f, new, size))
            tex.set_editor_property("srgb", srgb)
            tex.set_editor_property("compression_settings", getattr(unreal.TextureCompressionSettings, compression))
            twin_lawn.configure_texture(tex)
            eal.save_asset(path, only_if_is_dirty=False)
            done.append(tag)
        unreal.log("[twin_ground_retile] %s: %d tiles replaced (%s); skipped %d (%s)" % (
            name, len(done), ", ".join(done) or "none", len(skipped), ", ".join(skipped) or "none"))


def main(argv):
    if "--tiles" not in argv:
        raise SystemExit("--tiles DIR is needed")
    d = argv[argv.index("--tiles") + 1]
    names = [a for a in argv if not a.startswith("-") and a != d]
    try:
        import unreal  # noqa: F401
    except ImportError:          # outside the editor: list what would be replaced
        for name in names:
            print("%s: %s" % (name, ", ".join(tag for tag, _ in tile_files(d, name))))
        return
    in_editor(d, names)


main(sys.argv[1:])
