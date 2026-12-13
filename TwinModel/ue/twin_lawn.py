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

With paving maps in the export (twin_materials.PAVING_SHARED, round 72) the photo part gets street-scale detail:

    uvp      = world XY / Paving Tile M                      (2 m: tools/paving_textures.py's tile)
    w        = saturate(((photo.r - photo.b) / (photo.r + photo.g + photo.b) - Clinker Redness) x 8)
    pattern  = lerp(luma(pavers(uvp)) / Pavers Luma, luma(clinker(uvp)) / Clinker Luma, w)
    photo'   = photo x lerp(1, pattern, Paving Detail)       (the photo's colour kept, its brightness patterned)
    normal   = lerp(lerp(flat, paving normal(uvp), Paving Detail), grass normal, mask)

With the asphalt maps too (twin_materials.ASPHALT_SHARED, round 73) a third surface where the tile's "Ground
Surface" texture (tools/ground_surface.py: OSM surface tags; R = asphalt) says asphalt:

    uva      = world XY / Asphalt Tile M,  uvb = (uva.y, uva.x) x 0.43          (two samples against the tiling)
    asphalt  = (luma(asphalt(uva)) + luma(asphalt(uvb))) / 2 / Asphalt Luma
    pattern  = lerp(pattern, asphalt, surface.R)              (normal likewise); the default surface (black) is
                                                              "unknown": round 72's pavers or clinker

With the look maps too (twin_materials.LOOK_SHARED, round 77) the grass part becomes (twin_materials explains why):

    far      = saturate((camera distance - Far Start M) / Far Range M)
    pick     = max(pick, far)                                  (the larger, turned sample far away: no repeat)
    grassB   = lerp(albedoB(uvB), albedoB(uvB2), far)          (a darker, denser grass; uvB its own tile, offset)
    w        = saturate((macro(world XY / Macro C M) - (1 - Grass B Share)) x 4)
    grass    = lerp(grass, grassB, w) x tint x brightness
    dry      = saturate((macro(world XY / Dry Patch M) - (1 - Lawn Dryness)) x 3);  grass = lerp(grass, grass x straw, dry)
    grass    = desaturate(grass, 1 - Lawn Saturation) x Lawn Value
    mask     = A of Lawn Mask Tint; near = its mip + 2 (about a metre around); around = its mip + 4 (about 4 m)
    shade    = saturate((Fill Max Luma - luma(photo)) x 10)    (dark photo: shade, not paving)
    filled   = max(mask, saturate((around - 0.25) x 5) x shade)    (holes in a lawn: worn ground, not the photo)
    lawnish  = max(mask, saturate((around - 0.55) x 5) x shade)    (deep inside a lawn: grass)
    hole     = saturate((around - 0.88) x 10) x saturate((near - 0.7) x 5);  filled, lawnish = max(.., hole)
               (version 5: a small hole deep inside a lawn is grass whatever the photo's brightness)
    worn     = max(saturate((0.85 - near) x 3 x Wear Amount x 2 - noise(world XY / Wear Noise M)) x mask,
                   filled - lawnish)
    grass    = lerp(grass, wear(world XY / Wear Tile M) x Lawn Value, worn)      (normal likewise)
    alpha    = saturate((filled - 0.5) x Mask Sharpness + 0.5)  replaces the mask in the final lerps

The grass maps come from the export (manifest ``lawn_material``, textures/lawn/) and are imported next to the
master; they are its texture-object defaults, so a tile's instance sets only BaseColor and Lawn Mask Tint. Not
weather-aware (CARLA's wetness lives in M_GeneralMaster's graph): a wet lawn looks as a dry one.
"""
import os

import unreal

import twin_materials as tm

HOLE_AROUND, HOLE_NEAR = 0.88, 0.7     # mask mips +4 / +2 above which a hole is grass (version 5)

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


def _plain_png(path, rgba=(128, 128, 128, 255)):
    """A 4 x 4 RGBA PNG of one colour (default (128, 128, 128, 255)) without PIL (the editor's Python has none)."""
    import struct
    import zlib
    raw = b"".join(b"\x00" + bytes(rgba) * 4 for _ in range(4))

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
    for opt in (tm.PAVING_SHARED, tm.ASPHALT_SHARED, tm.LOOK_SHARED):        # optional (rounds 72, 73, 77)
        if all(lm.get(s) and os.path.exists(os.path.join(base, lm[s])) for s in opt):
            for slot, (_, srgb, comp, _) in sorted(opt.items()):
                out[slot] = _import(os.path.join(base, lm[slot]), d, "T_Lawn_%s" % slot, srgb, comp)
    plain = os.path.join(scratch, "T_Lawn_plain.png")
    _plain_png(plain)
    out["plain"] = _import(plain, d, "T_Lawn_plain", False, "TC_DEFAULT")
    out["nosurface"] = nosurface_texture(d, scratch)
    return out


def nosurface_texture(d, scratch):
    """T_Lawn_nosurface in folder d: the "Ground Surface" default (black: the surface unknown everywhere)."""
    p = os.path.join(scratch, "T_Lawn_nosurface.png")
    _plain_png(p, (0, 0, 0, 255))
    return _import(p, d, "T_Lawn_nosurface", False, "TC_DEFAULT")


def build_master(name, texs, scalars=None):
    """(Re)build the level's M_TwinLawn from twin_materials' parameters; returns the material."""
    d = tm.LAWN_DIR_FMT % name
    path = "%s/%s" % (d, tm.LAWN_MASTER)
    if EAL.does_asset_exist(path):      # rebuilt in place: the tiles' instances keep pointing at it
        mat = EAL.load_asset(path)
        MEL.delete_all_material_expressions(mat)
    else:
        mat = unreal.AssetToolsHelpers.get_asset_tools().create_asset(tm.LAWN_MASTER, d, unreal.Material,
                                                                      unreal.MaterialFactoryNew())
    paving = all(k in texs for k in tm.PAVING_SHARED)
    asphalt = paving and all(k in texs for k in tm.ASPHALT_SHARED) and "nosurface" in texs
    look = all(k in texs for k in tm.LOOK_SHARED)
    scalars = dict(scalars or tm.LAWN_SCALARS)
    if paving:
        scalars = {**tm.PAVING_SCALARS, **scalars}
    if look:
        scalars = {**tm.LOOK_SCALARS, **scalars}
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
                    default_value=float(scalars[pname]))

    def sampler(st):
        return getattr(unreal.MaterialSamplerType, st)

    shared = {**tm.LAWN_SHARED, **tm.PAVING_SHARED, **tm.ASPHALT_SHARED, **tm.LOOK_SHARED}

    def tex_object(slot, dy):
        pname, _, _, _ = shared[slot]
        return node(unreal.MaterialExpressionTextureObjectParameter, 300, dy, parameter_name=pname,
                    texture=texs[slot], sampler_type=sampler(shared[slot][3]))

    def sample(obj, slot, uv, dx, dy):
        s = node(unreal.MaterialExpressionTextureSample, dx, dy, sampler_type=sampler(shared[slot][3]))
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
    if look:        # far away the larger, turned sample (module docstring)
        cam = node(unreal.MaterialExpressionCameraPositionWS, 0, 2000)
        dist = binop(unreal.MaterialExpressionDistance, cam, wp, 150, 2000)
        dist_m = node(unreal.MaterialExpressionMultiply, 300, 2000, const_b=0.01)
        link(dist, "", dist_m, "A")
        far = node(unreal.MaterialExpressionSaturate, 750, 2000)
        link(binop(unreal.MaterialExpressionDivide,
                   binop(unreal.MaterialExpressionSubtract, dist_m, scalar("Far Start M", 2100), 450, 2000),
                   scalar("Far Range M", 2200), 600, 2000), "", far, "")
        pick = binop(unreal.MaterialExpressionMax, pick, far, 1450, 520)
    g = lerp(ga, gb, pick, 1500, -350, a_out="RGB", b_out="RGB")
    bright = node(unreal.MaterialExpressionLinearInterpolate, 1200, 650, const_a=0.88, const_b=1.12)
    link(m2, "R", bright, "Alpha")
    lt = node(unreal.MaterialExpressionTextureSampleParameter2D, 900, 900, parameter_name=tm.LAWN_TEXTURE_PARAM,
              texture=texs["plain"], sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
    tint = node(unreal.MaterialExpressionMultiply, 1200, 900, const_b=2.0)
    link(lt, "RGB", tint, "A")
    mask_node, mask_out = lt, "A"
    worn = wear_n = None
    if look:
        def world_uv(pname, dy, offset=None):
            cm = binop(unreal.MaterialExpressionMultiply, scalar(pname, dy), const(100.0, 0, dy + 60), 150, dy)
            uv = binop(unreal.MaterialExpressionDivide, xy, cm, 300, dy)
            if offset:
                off = node(unreal.MaterialExpressionConstant2Vector, 300, dy + 60, r=offset[0], g=offset[1])
                uv = binop(unreal.MaterialExpressionAdd, uv, off, 450, dy)
            return uv

        def turned(uv, dy, k=0.43):
            uu = node(unreal.MaterialExpressionComponentMask, 600, dy, r=True, g=False, b=False, a=False)
            vv = node(unreal.MaterialExpressionComponentMask, 600, dy + 60, r=False, g=True, b=False, a=False)
            link(uv, "", uu, "")
            link(uv, "", vv, "")
            return binop(unreal.MaterialExpressionMultiply, binop(unreal.MaterialExpressionAppendVector, vv, uu,
                                                                  750, dy), const(k, 750, dy + 60), 900, dy)

        def sat_ramp(x, sub_v, mul_v, dx, dy, x_out=""):
            a = node(unreal.MaterialExpressionSubtract, dx, dy, const_b=float(sub_v))
            link(x, x_out, a, "A")
            b = node(unreal.MaterialExpressionMultiply, dx + 100, dy, const_b=float(mul_v))
            link(a, "", b, "A")
            c = node(unreal.MaterialExpressionSaturate, dx + 200, dy)
            link(b, "", c, "")
            return c

        # the second grass, mixed in by a 9 m noise
        uvb = world_uv("Grass B Tile M", 2400, (0.37, 0.11))
        objb = tex_object("albedo_b", 2400)
        gb1 = sample(objb, "albedo_b", uvb, 1050, 2400)
        gb2 = sample(objb, "albedo_b", turned(uvb, 2500), 1050, 2550)
        grass_b = lerp(gb1, gb2, far, 1300, 2450, a_out="RGB", b_out="RGB")
        mc = sample(mac, "macro", world_uv("Macro C M", 2700, (0.21, 0.63)), 1050, 2700)
        share = binop(unreal.MaterialExpressionSubtract, const(1.0, 1050, 2800), scalar("Grass B Share", 2800, 900),
                      1200, 2800)
        wmix = node(unreal.MaterialExpressionSaturate, 1500, 2700)
        w4 = node(unreal.MaterialExpressionMultiply, 1400, 2700, const_b=4.0)
        link(binop(unreal.MaterialExpressionSubtract, mc, share, 1300, 2700, a_out="R"), "", w4, "A")
        link(w4, "", wmix, "")
        g = lerp(g, grass_b, wmix, 1600, 2450)
    gt = binop(unreal.MaterialExpressionMultiply, g, tint, 1700, -300)
    grass = binop(unreal.MaterialExpressionMultiply, gt, bright, 1900, -250)
    if look:
        # dry patches by climate
        md = sample(mac, "macro", world_uv("Dry Patch M", 3000, (0.53, 0.29)), 1050, 3000)
        dthr = binop(unreal.MaterialExpressionSubtract, const(1.0, 1050, 3100), scalar("Lawn Dryness", 3100, 900),
                     1200, 3100)
        dry = node(unreal.MaterialExpressionSaturate, 1500, 3000)
        d3 = node(unreal.MaterialExpressionMultiply, 1400, 3000, const_b=3.0)
        link(binop(unreal.MaterialExpressionSubtract, md, dthr, 1300, 3000, a_out="R"), "", d3, "A")
        link(d3, "", dry, "")
        straw = node(unreal.MaterialExpressionConstant3Vector, 1700, 3100,
                     constant=unreal.LinearColor(1.3, 1.05, 0.5, 1.0))
        grass = lerp(grass, binop(unreal.MaterialExpressionMultiply, grass, straw, 1850, 3100), dry, 2000, 3000)
        # grade: saturation and value
        frac = binop(unreal.MaterialExpressionSubtract, const(1.0, 2000, 3300), scalar("Lawn Saturation", 3300, 1900),
                     2100, 3300)
        des = node(unreal.MaterialExpressionDesaturation, 2250, 3200)
        link(grass, "", des, "")
        link(frac, "", des, "Fraction")
        value = scalar("Lawn Value", 3400, 2200)
        grass = binop(unreal.MaterialExpressionMultiply, des, value, 2400, 3200)
        # the mask's neighbourhood from its low mips: holes in a lawn and its edges
        def mask_mip(bias, dy):
            n = node(unreal.MaterialExpressionTextureSampleParameter2D, 900, dy,
                     parameter_name=tm.LAWN_TEXTURE_PARAM, texture=texs["plain"],
                     sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR,
                     mip_value_mode=unreal.TextureMipValueMode.TMVM_MIP_BIAS, const_mip_value=int(bias))
            return n
        near = mask_mip(2.0, 3600)
        around = mask_mip(4.0, 3750)
        luma_p = node(unreal.MaterialExpressionConstant3Vector, 1200, 3900,
                      constant=unreal.LinearColor(0.2126, 0.7152, 0.0722, 1.0))
        plum = binop(unreal.MaterialExpressionDotProduct, photo_raw := node(
            unreal.MaterialExpressionTextureSampleParameter2D, 900, 3900,
            parameter_name=tm.TEXTURE_PARAMS["base_color"],
            texture=EAL.load_asset("/Engine/EngineResources/DefaultTexture"),
            sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR), luma_p, 1350, 3900, a_out="RGB")
        shade = node(unreal.MaterialExpressionSaturate, 1700, 3900)
        sh10 = node(unreal.MaterialExpressionMultiply, 1600, 3900, const_b=10.0)
        link(binop(unreal.MaterialExpressionSubtract, scalar("Fill Max Luma", 4000, 1350), plum, 1500, 3900), "",
             sh10, "A")
        link(sh10, "", shade, "")
        fill_w = binop(unreal.MaterialExpressionMultiply, sat_ramp(around, 0.25, 5.0, 1200, 3750, x_out="A"), shade,
                       1800, 3750)
        fill_g = binop(unreal.MaterialExpressionMultiply, sat_ramp(around, 0.55, 5.0, 1200, 3820, x_out="A"), shade,
                       1800, 3820)
        # small holes deep inside a lawn whatever the photo's brightness (version 5): pale specks the mask left
        # out (sun flecks and inpainted crowns in the aerial photo) showed as white blotches on the lawn (TU/e);
        # a path keeps its photo, as its 4 m neighbourhood is not all lawn
        hole = binop(unreal.MaterialExpressionMultiply, sat_ramp(around, HOLE_AROUND, 10.0, 1200, 3680, x_out="A"),
                     sat_ramp(near, HOLE_NEAR, 5.0, 1200, 3640, x_out="A"), 1800, 3680)
        fill_w = binop(unreal.MaterialExpressionMax, fill_w, hole, 1880, 3750)
        fill_g = binop(unreal.MaterialExpressionMax, fill_g, hole, 1880, 3820)
        filled = binop(unreal.MaterialExpressionMax, lt, fill_w, 1950, 3750, a_out="A")
        lawnish = binop(unreal.MaterialExpressionMax, lt, fill_g, 1950, 3820, a_out="A")
        hole_wear = binop(unreal.MaterialExpressionSubtract, filled, lawnish, 2100, 3800)
        # edges: where the metre around is not all lawn, broken up by a fine noise
        mw = sample(mac, "macro", world_uv("Wear Noise M", 4200, (0.77, 0.41)), 1050, 4200)
        amt = node(unreal.MaterialExpressionMultiply, 1400, 4300, const_b=6.0)
        link(scalar("Wear Amount", 4300, 1250), "", amt, "A")
        edge0 = node(unreal.MaterialExpressionSubtract, 1200, 3600, const_a=0.85)
        link(near, "A", edge0, "B")
        edge = binop(unreal.MaterialExpressionMultiply, edge0, amt, 1500, 3600)
        edge = binop(unreal.MaterialExpressionSubtract, edge, mw, 1650, 3600, b_out="R")
        edge_s = node(unreal.MaterialExpressionSaturate, 1800, 3600)
        link(edge, "", edge_s, "")
        edge_w = binop(unreal.MaterialExpressionMultiply, edge_s, lt, 1950, 3600, b_out="A")
        worn = binop(unreal.MaterialExpressionMax, edge_w, hole_wear, 2250, 3700)
        uvw = world_uv("Wear Tile M", 4500, (0.13, 0.87))
        wear_c = sample(tex_object("wear_d", 4500), "wear_d", uvw, 1050, 4500)
        wear_rgb = binop(unreal.MaterialExpressionMultiply, wear_c, value, 1300, 4500, a_out="RGB")
        grass = lerp(grass, wear_rgb, worn, 2550, 3300)
        wear_n = sample(tex_object("wear_n", 4700), "wear_n", uvw, 1050, 4700)
        sharp = node(unreal.MaterialExpressionSubtract, 2100, 3950, const_b=0.5)
        link(filled, "", sharp, "A")
        alpha = binop(unreal.MaterialExpressionMultiply, sharp, scalar("Mask Sharpness", 4000, 2000), 2250, 3950)
        alpha_h = node(unreal.MaterialExpressionAdd, 2400, 3950, const_b=0.5)
        link(alpha, "", alpha_h, "A")
        mask_node = node(unreal.MaterialExpressionSaturate, 2550, 3950)
        link(alpha_h, "", mask_node, "")
        mask_out = ""
    photo = node(unreal.MaterialExpressionTextureSampleParameter2D, 1700, -700,
                 parameter_name=tm.TEXTURE_PARAMS["base_color"],
                 texture=EAL.load_asset("/Engine/EngineResources/DefaultTexture"),
                 sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_COLOR)
    flat = node(unreal.MaterialExpressionConstant3Vector, 1700, 1100, constant=unreal.LinearColor(0.0, 0.0, 1.0, 1.0))
    photo_rgb, photo_out, ground_n = photo, "RGB", flat
    if paving:      # street-scale paving detail in the photo part (module docstring)
        ptile = binop(unreal.MaterialExpressionMultiply, scalar("Paving Tile M", -1000), const(100.0, 0, -900),
                      150, -1000)
        uvp = binop(unreal.MaterialExpressionDivide, xy, ptile, 300, -950)
        luma_w = node(unreal.MaterialExpressionConstant3Vector, 1200, -1500,
                      constant=unreal.LinearColor(0.2126, 0.7152, 0.0722, 1.0))
        pats = []
        for k, (kind, lname) in enumerate((("pavers", "Pavers Luma"), ("clinker", "Clinker Luma"))):
            obj = tex_object(kind + "_d", -1700 + 300 * k)
            smp = sample(obj, kind + "_d", uvp, 900, -1700 + 300 * k)
            lum = binop(unreal.MaterialExpressionDotProduct, smp, luma_w, 1200, -1700 + 300 * k, a_out="RGB")
            pats.append(binop(unreal.MaterialExpressionDivide, lum, scalar(lname, -1600 + 300 * k, 900),
                              1400, -1700 + 300 * k))
        # how red the photo is: (r - b) / (r + g + b), above Clinker Redness -> clinker
        r_ = node(unreal.MaterialExpressionComponentMask, 1900, -1300, r=True, g=False, b=False, a=False)
        b_ = node(unreal.MaterialExpressionComponentMask, 1900, -1220, r=False, g=False, b=True, a=False)
        link(photo, "RGB", r_, "")
        link(photo, "RGB", b_, "")
        ones = node(unreal.MaterialExpressionConstant3Vector, 1900, -1140,
                    constant=unreal.LinearColor(1.0, 1.0, 1.0, 1.0))
        tot = binop(unreal.MaterialExpressionDotProduct, photo, ones, 2050, -1140, a_out="RGB")
        tot = binop(unreal.MaterialExpressionAdd, tot, const(0.01, 2050, -1060), 2200, -1140)
        red = binop(unreal.MaterialExpressionDivide, binop(unreal.MaterialExpressionSubtract, r_, b_, 2050, -1300),
                    tot, 2350, -1250)
        red = binop(unreal.MaterialExpressionSubtract, red, scalar("Clinker Redness", -1200, 2200), 2500, -1250)
        red8 = node(unreal.MaterialExpressionMultiply, 2650, -1250, const_b=8.0)
        link(red, "", red8, "A")
        wcl = node(unreal.MaterialExpressionSaturate, 2800, -1250)
        link(red8, "", wcl, "")
        pattern = lerp(pats[0], pats[1], wcl, 2950, -1500)
        if asphalt:     # asphalt where the tile's Ground Surface says so (module docstring)
            atile = binop(unreal.MaterialExpressionMultiply, scalar("Asphalt Tile M", -2700), const(100.0, 0, -2600),
                          150, -2700)
            uva = binop(unreal.MaterialExpressionDivide, xy, atile, 300, -2650)
            au = node(unreal.MaterialExpressionComponentMask, 450, -2700, r=True, g=False, b=False, a=False)
            av = node(unreal.MaterialExpressionComponentMask, 450, -2620, r=False, g=True, b=False, a=False)
            link(uva, "", au, "")
            link(uva, "", av, "")
            uvb = binop(unreal.MaterialExpressionMultiply, binop(unreal.MaterialExpressionAppendVector, av, au,
                                                                 600, -2660), const(0.43, 600, -2560), 750, -2660)
            aobj = tex_object("asphalt_d", -2900)
            lums = [binop(unreal.MaterialExpressionDotProduct, sample(aobj, "asphalt_d", uv, 900, -3000 + 150 * k),
                          luma_w, 1200, -3000 + 150 * k, a_out="RGB") for k, uv in enumerate((uva, uvb))]
            amean = node(unreal.MaterialExpressionMultiply, 1400, -2950, const_b=0.5)
            link(binop(unreal.MaterialExpressionAdd, lums[0], lums[1], 1300, -2950), "", amean, "A")
            apat = binop(unreal.MaterialExpressionDivide, amean, scalar("Asphalt Luma", -2850, 1300), 1550, -2950)
            surf = node(unreal.MaterialExpressionTextureSampleParameter2D, 1700, -3100,
                        parameter_name=tm.SURFACE_PARAM, texture=texs["nosurface"],
                        sampler_type=unreal.MaterialSamplerType.SAMPLERTYPE_LINEAR_COLOR)
            pattern = lerp(pattern, apat, surf, 3050, -1700, alpha_out="R")
        amount = scalar("Paving Detail", -900, 2800)
        det = node(unreal.MaterialExpressionLinearInterpolate, 3100, -1400, const_a=1.0)
        link(pattern, "", det, "B")
        link(amount, "", det, "Alpha")
        photo_rgb = binop(unreal.MaterialExpressionMultiply, photo, det, 3250, -900, a_out="RGB")
        photo_out = ""
        nobjs = [tex_object(kind + "_n", -2300 + 200 * k) for k, kind in enumerate(("pavers", "clinker"))]
        pn = lerp(sample(nobjs[0], "pavers_n", uvp, 900, -2300), sample(nobjs[1], "clinker_n", uvp, 900, -2100),
                  wcl, 1700, -2200, a_out="RGB", b_out="RGB")
        if asphalt:
            an = sample(tex_object("asphalt_n", -3300), "asphalt_n", uva, 900, -3300)
            pn = lerp(pn, an, surf, 1850, -2250, b_out="RGB", alpha_out="R")
        ground_n = lerp(flat, pn, amount, 1900, 1000)
    base = lerp(photo_rgb, grass, mask_node, 2150 + (1300 if paving else 0), -400, a_out=photo_out,
                alpha_out=mask_out)
    # normal, roughness, specular
    nrm = tex_object("normal", 1200)
    gn = sample(nrm, "normal", uv1, 900, 1200)
    gn_out = "RGB"
    if look:        # the second grass's and the worn ground's normals where they are drawn
        gnb = sample(tex_object("normal_b", 5000), "normal_b", uvb, 1050, 5000)
        gn = lerp(gn, gnb, wmix, 1700, 5000, a_out="RGB", b_out="RGB")
        gn = lerp(gn, wear_n, worn, 1850, 5000, b_out="RGB")
        gn_out = ""
    normal = lerp(ground_n, gn, mask_node, 2150, 1150, b_out=gn_out, alpha_out=mask_out)
    rgh = tex_object("roughness", 1500)
    gr = sample(rgh, "roughness", uv1, 900, 1500)
    gr2 = node(unreal.MaterialExpressionLinearInterpolate, 1700, 1500, const_a=0.78, const_b=1.0)
    link(gr, "R", gr2, "Alpha")
    rough = lerp(const(0.9, 1700, 1400), gr2, mask_node, 2150, 1450, alpha_out=mask_out)
    spec = lerp(const(0.5, 1700, 1750), scalar("Lawn Specular", 1850, 1700), mask_node, 2150, 1750,
                alpha_out=mask_out)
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
        lm = manifest.get("lawn_material") or {}
        scalars["Grass Tile M"] = float(lm.get("tile_m") or scalars["Grass Tile M"])
        scalars.update({k: float(v) for k, v in (lm.get("paving_scalars") or {}).items()})
        scalars.update({k: float(v) for k, v in (lm.get("look_scalars") or {}).items()})
        return build_master(name, texs, scalars)
    except Exception as exc:  # noqa: BLE001
        unreal.log_warning("[twin_lawn] lawn master unavailable (%s): lawns keep the photo" % exc)
        return None
