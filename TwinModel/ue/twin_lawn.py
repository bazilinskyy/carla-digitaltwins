"""The lawn material of a twin's ground tiles (UE editor Python; called by bake_level.py).

twinmodel/export/lawn.py says where each ground tile is lawn (A of its "Lawn Mask Tint" texture) and how the grass
varies (RGB x 2). This module builds the master that draws it, once per level, in twin_materials.LAWN_DIR_FMT:

    uv1      = world XY / Grass Tile M                       (1.6 m: ambientCG Grass004's size)
    uv2      = (uv1.y, uv1.x) x 0.43                         (a second, turned and larger sample)
    pick     = saturate((macro(world XY / Macro A M) - 0.35) x 3)
    grass    = lerp(albedo(uv1), albedo(uv2), pick) x tint x lerp(0.88, 1.12, macro(world XY / Macro B M))
    base     = lerp(photo(UV0), grass, mask)
    normal   = lerp(flat, grass normal(uv1), mask)
    rough    = lerp(0.9, lerp(0.78, 1.0, grass roughness(uv1)), mask)
    specular = lerp(0.5, Lawn Specular, mask)                (no sky sheen on grass: part of the cyan look)

The grass maps come from the export (manifest ``lawn_material``, textures/lawn/) and are imported next to the
master; they are its texture-object defaults, so a tile's instance sets only BaseColor and Lawn Mask Tint. Not
weather-aware (CARLA's wetness lives in M_GeneralMaster's graph): a wet lawn looks as a dry one.
"""
import os

import unreal

import twin_materials as tm

MEL = unreal.MaterialEditingLibrary
EAL = unreal.EditorAssetLibrary
VERSION_TAG = "TwinLawnVersion"


def _log(msg):
    unreal.log("[twin_lawn] %s" % msg)


def _import(path, dest_dir, name, srgb, comp):
    t = unreal.AssetImportTask()
    t.set_editor_property("filename", path)
    t.set_editor_property("destination_path", dest_dir)
    t.set_editor_property("destination_name", name)
    t.set_editor_property("automated", True)
    t.set_editor_property("replace_existing", True)
    t.set_editor_property("save", False)
    unreal.AssetToolsHelpers.get_asset_tools().import_asset_tasks([t])
    obj = "%s/%s" % (dest_dir, name)
    if not EAL.does_asset_exist(obj):
        raise RuntimeError("lawn texture %s not imported" % path)
    tex = EAL.load_asset(obj)
    tex.set_editor_property("srgb", srgb)
    tex.set_editor_property("compression_settings", getattr(unreal.TextureCompressionSettings, comp))
    configure_texture(tex)
    EAL.save_asset(obj, only_if_is_dirty=False)
    return tex


def configure_texture(tex):
    """A twin texture's settings: World texture group (the project's anisotropy), never a virtual texture (the
    masters sample plain 2D textures) and never streamed.

    Never streamed because the bake runs headless (-nullrhi): a material instance made there gets no texture
    streaming data (UE measures a material's UV scales by rendering it), so the streamer falls back to "the whole
    texture covers the mesh" and keeps low mips; on a 250 m ground tile seen from a car the lawn's texels looked
    3-4 times coarser than the photo's 12 cm (twin_salamanca.mp4, 2026-11-28), as the sign atlases did at 64 px a
    sign (sign_textures_never_stream.py). A twin's own textures are a few hundred MB resident."""
    for prop, val in (("virtual_texture_streaming", False), ("never_stream", True),
                      ("lod_group", unreal.TextureGroup.TEXTUREGROUP_WORLD)):
        try:
            tex.set_editor_property(prop, val)
        except Exception as exc:  # noqa: BLE001
            _log("texture %s.%s: %s" % (tex.get_name(), prop, exc))


def _plain_png(path):
    """A 4 x 4 RGBA PNG of (128, 128, 128, 255) without PIL (the editor's Python has none)."""
    import struct
    import zlib
    raw = b"".join(b"\x00" + bytes((128, 128, 128, 255)) * 4 for _ in range(4))

    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c) & 0xFFFFFFFF)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 4, 4, 8, 6, 0, 0, 0)) +
                chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def shared_textures(manifest, name, scratch):
    """Import the export's grass maps (and a plain mask) into the level's lawn folder: slot -> Texture2D."""
    lm = manifest.get("lawn_material") or {}
    base = os.path.dirname(os.path.abspath(manifest["_path"]))
    d = tm.LAWN_DIR_FMT % name
    EAL.make_directory(d)
    out = {}
    for slot, (_, srgb, comp, _) in sorted(tm.LAWN_SHARED.items()):
        rel = lm.get(slot)
        if not rel or not os.path.exists(os.path.join(base, rel)):
            raise RuntimeError("lawn_material.%s missing in the export" % slot)
        out[slot] = _import(os.path.join(base, rel), d, "T_Lawn_%s" % slot, srgb, comp)
    plain = os.path.join(scratch, "T_Lawn_plain.png")
    _plain_png(plain)
    out["plain"] = _import(plain, d, "T_Lawn_plain", False, "TC_DEFAULT")
    return out


def build_master(name, texs, scalars=None):
    """(Re)build the level's M_TwinLawn from twin_materials' parameters; returns the material."""
    d = tm.LAWN_DIR_FMT % name
    path = "%s/%s" % (d, tm.LAWN_MASTER)
    if EAL.does_asset_exist(path):
        EAL.delete_asset(path)
    mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(tm.LAWN_MASTER, d, unreal.Material,
                                                                  unreal.MaterialFactoryNew())
    x0, y0 = -2600, -400

    def node(cls, dx, dy, **props):
        n = MEL.create_material_expression(mat, cls, x0 + dx, y0 + dy)
        for k, v in props.items():
            n.set_editor_property(k, v)
        return n

    alias = {"": ("", "Input"), "UVs": ("UVs", "Coordinates"), "Tex": ("Tex", "Texture", "TextureObject")}

    def link(a, a_out, b, b_in):
        for nm in alias.get(b_in, (b_in,)):
            if MEL.connect_material_expressions(a, a_out, b, nm):
                return
        raise RuntimeError("cannot connect %s.%s -> %s.%s" % (a.get_name(), a_out, b.get_name(), b_in))

    def scalar(pname, dy, dx=0):
        return node(unreal.MaterialExpressionScalarParameter, dx, dy, parameter_name=pname,
                    default_value=float((scalars or tm.LAWN_SCALARS)[pname]))

    def sampler(st):
        return getattr(unreal.MaterialSamplerType, st)

    def tex_object(slot, dy):
        pname, _, _, _ = tm.LAWN_SHARED[slot]
        return node(unreal.MaterialExpressionTextureObjectParameter, 300, dy, parameter_name=pname,
                    texture=texs[slot], sampler_type=sampler(tm.LAWN_SHARED[slot][3]))

    def sample(obj, slot, uv, dx, dy):
        s = node(unreal.MaterialExpressionTextureSample, dx, dy, sampler_type=sampler(tm.LAWN_SHARED[slot][3]))
        link(obj, "", s, "Tex")
        link(uv, "", s, "UVs")
        return s

    def binop(cls, a, b, dx, dy, a_out="", b_out=""):
        n = node(cls, dx, dy)
        link(a, a_out, n, "A")
        link(b, b_out, n, "B")
        return n

    def lerp(a, b, alpha, dx, dy, a_out="", b_out="", alpha_out=""):
        n = node(unreal.MaterialExpressionLinearInterpolate, dx, dy)
        link(a, a_out, n, "A")
        link(b, b_out, n, "B")
        link(alpha, alpha_out, n, "Alpha")
        return n

    def const(v, dx, dy):
        return node(unreal.MaterialExpressionConstant, dx, dy, r=float(v))

    # world-space UVs
    wp = node(unreal.MaterialExpressionWorldPosition, 0, 0)
    xy = node(unreal.MaterialExpressionComponentMask, 150, 0, r=True, g=True, b=False, a=False)
    link(wp, "", xy, "")
    tile_cm = binop(unreal.MaterialExpressionMultiply, scalar("Grass Tile M", 150), const(100.0, 0, 250), 150, 150)
    uv1 = binop(unreal.MaterialExpressionDivide, xy, tile_cm, 300, 50)
    u = node(unreal.MaterialExpressionComponentMask, 450, 100, r=True, g=False, b=False, a=False)
    v = node(unreal.MaterialExpressionComponentMask, 450, 180, r=False, g=True, b=False, a=False)
    link(uv1, "", u, "")
    link(uv1, "", v, "")
    vu = binop(unreal.MaterialExpressionAppendVector, v, u, 600, 140)
    uv2 = binop(unreal.MaterialExpressionMultiply, vu, const(0.43, 600, 260), 750, 140)
    macro_uv = []
    for k, pname in enumerate(("Macro A M", "Macro B M")):
        cm = binop(unreal.MaterialExpressionMultiply, scalar(pname, 400 + 120 * k), const(100.0, 0, 460 + 120 * k),
                   150, 400 + 120 * k)
        macro_uv.append(binop(unreal.MaterialExpressionDivide, xy, cm, 300, 400 + 120 * k))
    # grass colour
    alb = tex_object("albedo", -400)
    ga = sample(alb, "albedo", uv1, 900, -450)
    gb = sample(alb, "albedo", uv2, 900, -250)
    mac = tex_object("macro", 600)
    m1 = sample(mac, "macro", macro_uv[0], 900, 450)
    m2 = sample(mac, "macro", macro_uv[1], 900, 650)
    pick = node(unreal.MaterialExpressionSaturate, 1350, 450)
    sub = node(unreal.MaterialExpressionSubtract, 1050, 450, const_b=0.35)
    link(m1, "R", sub, "A")
    mul3 = node(unreal.MaterialExpressionMultiply, 1200, 450, const_b=3.0)
    link(sub, "", mul3, "A")
    link(mul3, "", pick, "")
    g = lerp(ga, gb, pick, 1500, -350, a_out="RGB", b_out="RGB")
    bright = node(unreal.MaterialExpressionLinearInterpolate, 1200, 650, const_a=0.88, const_b=1.12)
    link(m2, "R", bright, "Alpha")
    lt = node(unreal.MaterialExpressionTextureSampleParameter2D, 900, 900, parameter_name=tm.LAWN_TEXTURE_PARAM,
              texture=texs["plain"], sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    tint = node(unreal.MaterialExpressionMultiply, 1200, 900, const_b=2.0)
    link(lt, "RGB", tint, "A")
    gt = binop(unreal.MaterialExpressionMultiply, g, tint, 1700, -300)
    grass = binop(unreal.MaterialExpressionMultiply, gt, bright, 1900, -250)
    photo = node(unreal.MaterialExpressionTextureSampleParameter2D, 1700, -700,
                 parameter_name=tm.TEXTURE_PARAMS["base_color"],
                 texture=EAL.load_asset("/Engine/EngineResources/DefaultTexture"),
                 sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    base = lerp(photo, grass, lt, 2150, -400, a_out="RGB", alpha_out="A")
    # normal, roughness, specular
    nrm = tex_object("normal", 1200)
    gn = sample(nrm, "normal", uv1, 900, 1200)
    flat = node(unreal.MaterialExpressionConstant3Vector, 1700, 1100, constant=unreal.LinearColor(0.0, 0.0, 1.0, 1.0))
    normal = lerp(flat, gn, lt, 2150, 1150, b_out="RGB", alpha_out="A")
    rgh = tex_object("roughness", 1500)
    gr = sample(rgh, "roughness", uv1, 900, 1500)
    gr2 = node(unreal.MaterialExpressionLinearInterpolate, 1700, 1500, const_a=0.78, const_b=1.0)
    link(gr, "R", gr2, "Alpha")
    rough = lerp(const(0.9, 1700, 1400), gr2, lt, 2150, 1450, alpha_out="A")
    spec = lerp(const(0.5, 1700, 1750), scalar("Lawn Specular", 1850, 1700), lt, 2150, 1750, alpha_out="A")
    for n, prop in ((base, "MP_BASE_COLOR"), (normal, "MP_NORMAL"), (rough, "MP_ROUGHNESS"),
                    (spec, "MP_SPECULAR")):
        if not MEL.connect_material_property(n, "", getattr(unreal.MaterialProperty, prop)):
            raise RuntimeError("cannot connect %s" % prop)
    MEL.recompile_material(mat)
    EAL.set_metadata_tag(mat, VERSION_TAG, tm.LAWN_VERSION)
    EAL.save_asset(path, only_if_is_dirty=False)
    _log("%s: %d expressions" % (path, MEL.get_num_material_expressions(mat)))
    return mat


def ensure_master(manifest, name, scratch):
    """The level's lawn master, built (with its grass maps) when missing or of another version; None (with a
    log line) when the export has no lawn material or the build fails: the tiles then use the photo parent."""
    if not manifest.get("lawn_material"):
        return None
    path = "%s/%s" % (tm.LAWN_DIR_FMT % name, tm.LAWN_MASTER)
    try:
        if EAL.does_asset_exist(path):
            mat = EAL.load_asset(path)
            if EAL.get_metadata_tag(mat, VERSION_TAG) == tm.LAWN_VERSION:
                return mat
        texs = shared_textures(manifest, name, scratch)
        scalars = dict(tm.LAWN_SCALARS)
        scalars["Grass Tile M"] = float((manifest.get("lawn_material") or {}).get("tile_m") or scalars["Grass Tile M"])
        return build_master(name, texs, scalars)
    except Exception as exc:  # noqa: BLE001
        unreal.log_warning("[twin_lawn] lawn master unavailable (%s): lawns keep the photo" % exc)
        return None
