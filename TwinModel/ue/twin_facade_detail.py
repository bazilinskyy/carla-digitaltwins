"""Facade detail in already baked twin levels (no rebake): a region's facade textures redrawn by the current
twinmodel/export/facades.py and imported over the level's own texture assets, as a new bake would draw them.

    # 1. outside the editor (numpy, PIL): the PNGs and facades.json into DIR
    python ue/twin_facade_detail.py --textures DIR --name ShibuyaCrossing --region jp
    # 2. inside the editor: DIR's PNGs imported over /Game/Carla/Maps/Twins/<Name>/Textures/T_<Name>_facade_*
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_facade_detail.py --textures DIR"
    # undo: step 2 with a DIR of the level's old PNGs (--from-export EXPORT_UE: the PNGs of the export the level
    # was baked from, or of any export made with the same facade code), or restore the backup of the Textures folder

Step 1 writes, for every style the region draws with street detail (REGION_DETAIL), each colour variant, the files
T_<Name>_facade_<style>_<v>_{d,n,orm,w}.png, the names a bake gives them (realbuildings.apply), so step 2 replaces
the assets of that name and every facade material instance of the level keeps pointing at them. A generic style
that the region draws in its own look (facades.REGION_STYLES: office_glass -> jp_curtain, render_modern -> jp_house
in Japan) is redrawn in that look under the generic name: the two have the same bay and storey (checked), so the
level's wall UVs fit; only which building has which colour variant can differ from a fresh bake (its pick is by
style name). Step 2 replaces only assets that exist (it never adds one), sets the bake's texture settings (sRGB,
compression, never streamed, World group) and saves each; the facade material instances are not touched.

Files that change per level: Content/Carla/Maps/Twins/<Name>/Textures/T_<Name>_facade_<style>_<v>_*.uasset.
The script's log lines go to Saved/Logs/CarlaUnreal.log ("[twin_facade_detail]").
"""
import json
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# the styles a region's baked levels get redrawn (step 1): the ones with round 73's street detail, and the generic
# styles the region draws in its own look
REGION_DETAIL = {"jp": ("jp_tile", "jp_mansion", "jp_office", "jp_concrete", "shopfront_jp", "blank_concrete")}
# bake_level.TEXTURE_SETTINGS (bake_level runs its bake on import, so the values are kept here; a test compares)
TEXTURE_SETTINGS = {
    "base_color": (True, "TC_DEFAULT"),
    "normal": (False, "TC_NORMALMAP"),
    "orm": (False, "TC_MASKS"),
    "windows": (False, "TC_BC7"),
}
SUFFIX_SLOT = {"d": "base_color", "n": "normal", "orm": "orm", "w": "windows"}


def plan(region):
    """[(level style, drawn style)] for a region: its detail styles, and its REGION_STYLES pairs (bay and storey
    checked equal, so the level's UVs fit the drawn style)."""
    sys.path.insert(0, os.path.dirname(HERE))
    from twinmodel.export import facades as fc
    out = [(s, s) for s in REGION_DETAIL.get(region, ())]
    for src, dst in sorted(fc.REGION_STYLES.get(region, {}).items()):
        a, b = fc.STYLES[src], fc.STYLES[dst]
        if (a.bay_m, a.storey_m) != (b.bay_m, b.storey_m):
            raise SystemExit("%s -> %s: bay/storey %s vs %s; the level's UVs would not fit" % (
                src, dst, (a.bay_m, a.storey_m), (b.bay_m, b.storey_m)))
        out.append((src, dst))
    if not out:
        raise SystemExit("no facade detail for region %r" % region)
    return out


def make_textures(d, name, region, px=None, only=None):
    """Outside the editor: the PNGs and facades.json (asset name -> file, slot) into d."""
    sys.path.insert(0, os.path.dirname(HERE))
    from twinmodel.export import facades as fc
    os.makedirs(d, exist_ok=True)
    px = px or fc.TEX_PX
    assets = {}
    for src, dst in plan(region):
        if only and src not in only:
            continue
        st_src, st = fc.STYLES[src], fc.STYLES[dst]
        # a level has the variants its bake picked: up to the generic style's colours (keys facade_<src>_<v>)
        for v in range(max(len(st_src.colours), len(st.colours) if src == dst else 0)):
            key = fc.material_key(src, v)
            alb, nrm, orm = fc.synth_facade(st, v, px=fc.texture_px_for(dst, px))
            arrs = {"d": alb, "n": nrm, "orm": orm}
            lights = fc.synth_window_lights(st, v)
            if lights is not None and not st_src.blank:
                arrs["w"] = lights
            for suf, arr in arrs.items():
                asset = "T_%s_%s_%s" % (name, key, suf)
                fc.save_png(os.path.join(d, asset + ".png"), arr)
                assets[asset] = {"file": asset + ".png", "slot": SUFFIX_SLOT[suf], "style": dst, "variant": v}
            print("%s: %s variant %d" % (key, dst, v), flush=True)
    meta = {"name": name, "region": region, "assets": assets, "source": "facades.py"}
    with open(os.path.join(d, "facades.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("%d textures for %s in %s" % (len(assets), name, d))


def copy_export(d, name, region, export_ue):
    """Outside the editor (undo): the PNGs of an export (``<export>/ue``) for the same assets into d."""
    os.makedirs(d, exist_ok=True)
    tex = os.path.join(export_ue, "textures")
    sys.path.insert(0, os.path.dirname(HERE))
    styles = {src for src, _ in plan(region)}
    assets = {}
    for f in sorted(os.listdir(tex)):
        stem, ext = os.path.splitext(f)
        pre = "T_%s_facade_" % name
        if ext != ".png" or not stem.startswith(pre):
            continue
        body, suf = stem[len(pre):].rsplit("_", 1)
        style = body.rsplit("_", 1)[0]
        if style not in styles or suf not in SUFFIX_SLOT:
            continue
        shutil.copy2(os.path.join(tex, f), os.path.join(d, f))
        assets[stem] = {"file": f, "slot": SUFFIX_SLOT[suf], "style": style}
    with open(os.path.join(d, "facades.json"), "w") as fh:
        json.dump({"name": name, "region": region, "assets": assets, "source": export_ue}, fh, indent=1)
    print("%d textures of %s copied into %s" % (len(assets), export_ue, d))


def in_editor(d):
    import unreal
    sys.path.insert(0, HERE)
    import twin_lawn
    eal = unreal.EditorAssetLibrary
    meta = json.load(open(os.path.join(d, "facades.json")))
    name = meta["name"]
    folder = "/Game/Carla/Maps/Twins/%s/Textures" % name
    unreal.AssetRegistryHelpers.get_asset_registry().scan_paths_synchronous([folder], True)
    done, missing = 0, []
    for asset, e in sorted(meta["assets"].items()):
        if not eal.does_asset_exist("%s/%s" % (folder, asset)):
            missing.append(asset)       # never add an asset the level's materials do not use
            continue
        srgb, comp = TEXTURE_SETTINGS[e["slot"]]
        twin_lawn._import(os.path.join(d, e["file"]), folder, asset, srgb, comp)   # replace, settings, save
        done += 1
    unreal.log("[twin_facade_detail] %s: %d textures replaced from %s; not in the level (skipped): %d %s" % (
        name, done, d, len(missing), ", ".join(missing[:12])))


def main(argv):
    def opt(flag, default=None):
        return argv[argv.index(flag) + 1] if flag in argv else default
    d = opt("--textures")
    if not d:
        raise SystemExit("--textures DIR is needed")
    try:
        import unreal  # noqa: F401
    except ImportError:
        name, region = opt("--name"), opt("--region")
        if not name or not region:
            raise SystemExit("--name and --region are needed outside the editor")
        if opt("--from-export"):
            copy_export(d, name, region, opt("--from-export"))
        else:
            only = opt("--styles")
            make_textures(d, name, region, int(opt("--px")) if opt("--px") else None,
                          set(only.split(",")) if only else None)
        return
    in_editor(d)


if __name__ == "__main__" or "unreal" in sys.modules:
    main(sys.argv[1:])
