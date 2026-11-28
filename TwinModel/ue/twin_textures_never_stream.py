"""Never-stream the textures of already baked twin levels (no rebake), as ue/twin_lawn.configure_texture does in a bake.

    UnrealEditor-Cmd <uproject> -run=pythonscript -script="/abs/ue/twin_textures_never_stream.py [Name ...] [--revert]"

Twin bakes run headless (-nullrhi), so their material instances get no texture streaming data and the streamer keeps
low mips of the ground photos, roofs and facades (twin_lawn.configure_texture explains). This sets NeverStream (and
the World group, no virtual texturing) on every Texture2D under /Game/Carla/Maps/Twins/<Name> and
/Game/Carla/Static/Lawn/Twins/<Name> (all twins when no name is given) and saves the changed ones. A package job runs
it before cooking; a level baked with twin_lawn.py needs nothing.
"""
import sys

import unreal

ROOTS = ("/Game/Carla/Maps/Twins", "/Game/Carla/Static/Lawn/Twins")


def main(argv):
    revert = "--revert" in argv
    names = [a for a in argv if not a.startswith("-")]
    eal = unreal.EditorAssetLibrary
    reg = unreal.AssetRegistryHelpers.get_asset_registry()
    reg.scan_paths_synchronous(list(ROOTS), True)
    changed = same = 0
    for root in ROOTS:
        dirs = ["%s/%s" % (root, n) for n in names] if names else [root]
        for d in dirs:
            if not eal.does_directory_exist(d):
                continue
            for p in eal.list_assets(d, recursive=True, include_folder=False):
                path = p.split(".")[0]
                if not path.rsplit("/", 1)[-1].startswith("T_"):     # the bake names its textures T_*
                    continue
                tex = eal.load_asset(path)
                if not isinstance(tex, unreal.Texture2D):
                    continue
                want = not revert
                if bool(tex.get_editor_property("never_stream")) == want and not tex.get_editor_property(
                        "virtual_texture_streaming"):
                    same += 1
                    continue
                tex.set_editor_property("never_stream", want)
                tex.set_editor_property("virtual_texture_streaming", False)
                eal.save_asset(path, only_if_is_dirty=False)
                changed += 1
    unreal.log("[twin_textures_never_stream] %s %d textures, %d already so" % (
        "reverted" if revert else "never-streamed", changed, same))


main(sys.argv[1:])
