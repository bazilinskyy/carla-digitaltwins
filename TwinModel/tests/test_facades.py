"""Tests for twinmodel.export.facades (facade styles, wall/roof UVs, clipping, textures)."""
from __future__ import annotations

import numpy as np
import pytest

from twinmodel.export import facades as fc


def _info(**kw):
    base = dict(id="NL.IMBAG.Pand.1", year=1960, uses={"woonfunctie": 100}, height_m=9.0, area_m2=120.0)
    base.update(kw)
    return fc.BuildingInfo(**base)


@pytest.mark.parametrize("kw,style,shop", [
    (dict(year=1920), "brick_old", False),
    (dict(year=1955), "brick_wederopbouw", False),
    (dict(year=1972), "brick_late", False),
    (dict(year=1985), "brick_modern", False),
    (dict(year=None), "brick_postwar", False),
    (dict(year=1960, uses={"woonfunctie": 300, "winkelfunctie": 120}, height_m=10.0), "brick_wederopbouw", True),
    (dict(year=1960, uses={"woonfunctie": 300, "winkelfunctie": 120}, height_m=10.0, region="eu"),
     "brick_postwar", True),                                                         # outside nl: as before
    (dict(year=1992, uses={"kantoorfunctie": 2000}, height_m=15.0), "office_brick", False),
    (dict(year=1992, uses={"onderwijsfunctie": 2000}, height_m=15.0), "office_glass", False),
    (dict(year=1992, uses={"logiesfunctie": 2000}, height_m=11.0), "office_brick", False),
    # before 1940: brick whatever the use (a 1900 cafe on the Demer, a 1910 office)
    (dict(year=1900, uses={"bijeenkomstfunctie": 900}, height_m=14.2), "brick_old", True),
    (dict(year=1910, uses={"kantoorfunctie": 900, "woonfunctie": 100}, height_m=9.9), "brick_old", False),
    (dict(year=1970, uses={"kantoorfunctie": 2000}, height_m=20.0), "office_concrete", False),
    (dict(year=2005, uses={"kantoorfunctie": 2000}, height_m=40.0), "office_glass", False),
    (dict(year=1990, uses={"industriefunctie": 900}), "industrial", False),
    (dict(year=1975, uses={"winkelfunctie": 300}, height_m=4.5), "shopfront", False),
    (dict(year=1980, uses={}, height_m=2.5, area_m2=15.0), "blank_brick", False),
    (dict(year=1980, uses={}, osm_category="warehouse", area_m2=800.0), "industrial", False),
])
def test_classify(kw, style, shop):
    assert fc.classify(_info(**kw)) == (style, shop)


def test_classify_render_is_deterministic_share_of_modern_homes():
    picks = [fc.classify(_info(id="b%d" % i, year=2005, region="eu"))[0] for i in range(300)]
    share = picks.count("render_modern") / len(picks)
    assert set(picks) <= {"render_modern", "brick_modern"}
    assert 0.2 < share < 0.45
    assert picks == [fc.classify(_info(id="b%d" % i, year=2005, region="eu"))[0] for i in range(300)]
    # the Netherlands from 1995: a quarter rendered, the rest today's light, anthracite or red brick
    nl = [fc.classify(_info(id="b%d" % i, year=2005))[0] for i in range(300)]
    assert set(nl) == {"render_modern", "brick_contemporary"}
    assert 0.15 < nl.count("render_modern") / 300 < 0.35


def test_nl_flats_of_the_1960s_and_70s_are_partly_concrete_panels():
    picks = [fc.classify(_info(id="f%d" % i, year=1968, height_m=14.0))[0] for i in range(300)]
    assert set(picks) == {"concrete_panel", "brick_late"}
    assert 0.55 < picks.count("concrete_panel") / 300 < 0.8
    assert {fc.classify(_info(id="f%d" % i, year=1968, height_m=7.0))[0] for i in range(50)} == {"brick_late"}


@pytest.mark.parametrize("kw,shop", [
    (dict(uses={"woonfunctie": 300, "winkelfunctie": 120}, height_m=10.0, shop_pois=0), True),   # BAG shop unit
    (dict(uses={"woonfunctie": 300}, height_m=10.0, shop_pois=2), True),          # OSM shop, units say homes
    (dict(uses={"woonfunctie": 300, "bijeenkomstfunctie": 80}, height_m=10.0), True),   # unknown POIs: as before
    (dict(uses={"woonfunctie": 300, "bijeenkomstfunctie": 80}, height_m=10.0, shop_pois=0), False),
    (dict(uses={"woonfunctie": 300, "bijeenkomstfunctie": 80}, height_m=10.0, shop_pois=1), True),   # a cafe
])
def test_shop_floor_from_osm_shops(kw, shop):
    assert fc.classify(_info(**kw))[1] is shop


def test_assembly_halls_without_shops_are_not_shopfronts():
    # a one-storey lecture hall (bijeenkomstfunctie) on the TU/e campus: with OSM shops known, no shopfront
    hall = dict(year=1963, uses={"bijeenkomstfunctie": 6000, "industriefunctie": 50}, height_m=4.2, area_m2=5000.0)
    assert fc.classify(_info(**hall))[0] == "shopfront"                 # register alone: as before
    assert fc.classify(_info(shop_pois=0, **hall)) == ("office_concrete", False)
    assert fc.classify(_info(shop_pois=1, **hall))[0] == "shopfront"   # a mapped shop or cafe: a real shop


def test_campus_buildings_without_units_are_not_sheds():
    big = dict(year=1991, uses={}, height_m=4.0, area_m2=13000.0)
    assert fc.classify(_info(**big))[0] == "industrial"
    assert fc.classify(_info(osm_category="hospital", **big))[0] == "office_glass"
    assert fc.classify(_info(osm_category="university", **big))[0] == "office_glass"


@pytest.mark.parametrize("material,style", [
    ("glass", "office_glass"), ("concrete", "concrete_panel"), ("plaster", "render_modern"),
    ("brick", "brick_late"), ("stone", "stone_old"), ("wood", "brick_late"), ("metal", "industrial"),
])
def test_osm_material_overrides_the_wall(material, style):
    assert fc.classify(_info(year=1972, height_m=7.0, material=material))[0] == style


def test_osm_material_for_offices_and_colour_variants():
    office = dict(year=1975, uses={"kantoorfunctie": 2000}, height_m=15.0)
    assert fc.classify(_info(material="brick", **office))[0] == "office_brick"
    assert fc.classify(_info(material="concrete", **office))[0] == "office_concrete"
    # building:colour picks the nearest colour variant
    cols = fc.STYLES["brick_contemporary"].colours
    assert fc.variant_of("brick_contemporary", "x", fc.parse_colour("#525050")) == cols.index((82, 80, 80))
    assert fc.variant_of("brick_contemporary", "x", fc.parse_colour("tan")) == cols.index((186, 164, 134))
    assert fc.variant_of("brick_contemporary", "x") == fc.variant_of("brick_contemporary", "x", None)
    assert fc.parse_colour("#fff") == (255, 255, 255) and fc.parse_colour("Light Grey") == (200, 200, 200)
    assert fc.parse_colour("nonsense") is None and fc.parse_colour("#12") is None and fc.parse_colour("") is None


def test_floor_bands_are_drawn():
    st = fc.STYLES["brick_wederopbouw"]
    alb, _, _ = fc.synth_facade(st, 0, px=256)
    band_rows = alb[256 - 3:256, :, :].reshape(-1, 3).mean(axis=0)    # the band just above the floor
    assert np.allclose(band_rows, st.band, atol=12)
    assert all(fc.BLANK_OF.get(n, "blank_brick") in fc.STYLES for n in fc.STYLES)
    assert fc.PROCEDURAL_STYLES <= set(fc.STYLES)


def test_storeys_fit_the_eaves():
    n, h = fc.storeys_for(9.3, 2.9)
    assert n == 3 and abs(n * h - 9.3) < 1e-9
    assert fc.storeys_for(0.0, 3.0) == (1, 3.0)
    # a 1.2 m wall would make a 1.2 m storey: keep the nominal one
    assert fc.storeys_for(1.2, 3.0) == (1, 3.0)


def _wall(x0, x1, z0, z1, y=0.0):
    """A vertical wall facing -y (outside towards -y), CCW from outside."""
    v = np.array([[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], float)
    return v, np.array([0.0, -1.0, 0.0])


def test_wall_uv_whole_bays_and_storeys():
    v, nrm = _wall(10.0, 17.3, 5.0, 14.0)
    uv = fc.wall_uv(v, nrm, base_z=5.0, storey_h=3.0, bay_m=2.4)
    bays = round(7.3 / 2.4)
    # u spans a whole number of bays (in texture tiles of TEX_BAYS)
    assert np.isclose(np.ptp(uv[:, 0]) * fc.TEX_BAYS, bays)
    assert np.isclose(uv[:, 0].min(), 0.0)
    # v: 0 at the floor, 3 storeys up at the eaves, growing downwards (glTF)
    assert np.isclose(uv[0, 1], 0.0)
    assert np.isclose(uv[2, 1], -3.0 / fc.TEX_STOREYS)


def test_wall_uv_pieces_share_the_mapping_of_their_ring():
    v, nrm = _wall(0.0, 6.0, 0.0, 9.0)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    (vb, _), (va, _) = fc.clip_triangles(v, tris, 4.0)
    full = fc.wall_uv(v, nrm, 0.0, 3.0, 3.0, ring=v)
    upper = fc.wall_uv(va, nrm, 0.0, 3.0, 3.0, ring=v)
    assert np.isclose(upper[:, 0].min(), full[:, 0].min())
    assert np.isclose(upper[:, 0].max(), full[:, 0].max())


def _area(v, t):
    a, b, c = v[t[:, 0]], v[t[:, 1]], v[t[:, 2]]
    return 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()


def test_clip_triangles_keeps_area_and_winding():
    v, nrm = _wall(0.0, 5.0, 0.0, 8.0)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    (vb, tb), (va, ta) = fc.clip_triangles(v, tris, 3.0)
    assert np.isclose(_area(vb, tb), 15.0) and np.isclose(_area(va, ta), 25.0)
    assert vb[:, 2].max() <= 3.0 + 1e-9 and va[:, 2].min() >= 3.0 - 1e-9
    for vv, tt in ((vb, tb), (va, ta)):
        n = np.cross(vv[tt[:, 1]] - vv[tt[:, 0]], vv[tt[:, 2]] - vv[tt[:, 0]])
        assert (n @ np.cross(v[1] - v[0], v[2] - v[0]) > 0).all()


def test_clip_triangles_plane_outside():
    v, _ = _wall(0.0, 5.0, 0.0, 8.0)
    tris = np.array([[0, 1, 2], [0, 2, 3]])
    (vb, tb), (va, ta) = fc.clip_triangles(v, tris, -1.0)
    assert len(tb) == 0 and len(ta) == 2


def test_roof_uv_north_up():
    v = np.array([[250.0, 500.0, 20.0], [500.0, 250.0, 20.0]])
    uv = fc.roof_uv(v, (1, 1), 250.0)
    assert np.allclose(uv, [[0.0, 0.0], [1.0, 1.0]])


@pytest.mark.parametrize("name", sorted(fc.STYLES))
def test_synth_facade_tiles_and_is_deterministic(name):
    st = fc.STYLES[name]
    a, n, o = fc.synth_facade(st, 0, px=256)
    assert a.shape == (256, 256, 3) and n.shape == (256, 256, 3) and o.shape == (256, 256, 4)
    assert a.dtype == np.uint8
    b, _, _ = fc.synth_facade(st, 0, px=256)
    assert np.array_equal(a, b)
    # seamless: the wrap-around step is no larger than the steps inside the texture (brick joints)
    for axis in (0, 1):
        x = np.moveaxis(a.astype(int), axis, 0)
        inner = np.abs(np.diff(x, axis=0)).mean(axis=(1, 2)).max()
        wrap = np.abs(x[0] - x[-1]).mean()
        assert wrap <= 1.1 * inner + 1
    if not st.blank:
        # windows: some glossy pixels in the roughness channel
        assert (o[..., 1] < 40).any()


def test_variants_differ():
    st = fc.STYLES["brick_postwar"]
    a0, _, _ = fc.synth_facade(st, 0, px=128)
    a1, _, _ = fc.synth_facade(st, 1, px=128)
    assert not np.array_equal(a0, a1)
    assert fc.variant_of("brick_postwar", "x") in (0, 1)
    assert fc.material_key("brick_postwar", 1) == "facade_brick_postwar_1"


def test_ortho_tile_and_mean_colour():
    # 100 m x 100 m photo at 1 m, x in [0, 100], y in [0, 100], north up; left half red
    img = np.zeros((100, 100, 3), np.uint8)
    img[:, :50] = (200, 0, 0)
    img[:, 50:] = (0, 0, 200)
    tf = (1.0, 0.0, 0.0, 0.0, -1.0, 100.0)
    t = fc.ortho_tile(img, tf, (0, 0), 100.0, 10)
    assert t.shape == (10, 10, 3)
    assert tuple(t[0, 0]) == (200, 0, 0) and tuple(t[9, 9]) == (0, 0, 200)
    assert fc.ortho_tile(img, tf, (5, 5), 100.0, 10) is None
    ring = np.array([[10.0, 10.0], [40.0, 10.0], [40.0, 40.0], [10.0, 40.0]])
    assert fc.mean_colour(img, tf, ring) == (200, 0, 0)


def test_height_to_normal_flat():
    n = fc.height_to_normal(np.zeros((8, 8)))
    assert (n == (128, 128, 255)).all()


def test_procedural_capable_buildings():
    assert fc.procedural_ok("brick_postwar", 12.0)
    assert not fc.procedural_ok("brick_postwar", 6.0)          # too low for door + window + top rows
    assert not fc.procedural_ok("industrial", 20.0)            # no warehouse kit
    assert not fc.procedural_ok("blank_brick", 20.0)
    assert not fc.procedural_ok("brick_postwar", 9.55)         # Skysc21 needs 5.08 + 3.5 + 0.99 m
    assert fc.procedural_family("office_glass", 30.0) == "Skysc19"
    assert fc.procedural_family("office_glass", 12.0) == "Skysc21"   # too low for 5 m office storeys
    assert fc.procedural_ok("office_glass", 12.0)
    assert fc.procedural_family("brick_old", 30.0) == "Skysc21"


# --------------------------------------------------------------------------- lit windows at night

def test_wall_uv_tile_offset_moves_by_whole_tiles():
    v, nrm = _wall(10.0, 17.3, 5.0, 14.0)
    a = fc.wall_uv(v, nrm, base_z=5.0, storey_h=3.0, bay_m=2.4)
    b = fc.wall_uv(v, nrm, base_z=5.0, storey_h=3.0, bay_m=2.4, tile_offset=(3, 2))
    assert np.allclose(b - a, [[3.0, 2.0]])


def test_light_offset_is_deterministic_and_spread():
    offs = [fc.light_offset("NL.IMBAG.Pand.%d" % i, w) for i in range(400) for w in range(3)]
    assert offs == [fc.light_offset("NL.IMBAG.Pand.%d" % i, w) for i in range(400) for w in range(3)]
    assert {o[0] for o in offs} == set(range(fc.MASK_OFFSETS[0]))
    assert {o[1] for o in offs} == set(range(fc.MASK_OFFSETS[1]))
    # v per building: every wall of a building keeps its storeys' rows
    assert len({fc.light_offset("b", w)[1] for w in range(10)}) == 1
    assert fc.MASK_UV_SCALE * fc.MASK_OFFSETS[0] == 1.0


def test_blank_styles_have_no_window_lights():
    assert fc.synth_window_lights(fc.STYLES["blank_brick"]) is None
    assert set(fc.USE_OF_STYLE) == {n for n, s in fc.STYLES.items() if not s.blank}


@pytest.mark.parametrize("name", sorted(n for n, s in fc.STYLES.items() if not s.blank))
def test_window_lights_mask(name):
    st = fc.STYLES[name]
    m = fc.synth_window_lights(st, 0, px_bay=32)
    assert m.shape == (fc.MASK_STOREYS * 32, fc.MASK_BAYS * 32, 3) and m.dtype == np.uint8
    assert np.array_equal(m, fc.synth_window_lights(st, 0, px_bay=32))
    assert not np.array_equal(m, fc.synth_window_lights(st, 1, px_bay=32))
    # the lit glass lies inside the facade texture's glass (AO 0.85 behind the frame, glazing bars
    # included), in every one of its tiles, and fills most of it
    _, _, orm = fc.synth_facade(st, 0, px=64)
    glass_tex = orm[..., 0] < 240
    glass_mask = m[..., 0] > 0
    for ty in range(fc.MASK_OFFSETS[1]):
        for tx in range(fc.MASK_OFFSETS[0]):
            tile = glass_mask[ty * 64:(ty + 1) * 64, tx * 64:(tx + 1) * 64]
            assert not (tile & ~glass_tex).any()
            assert tile.sum() > 0.6 * glass_tex.sum()
    # ranks: about the share of windows is lit at any share, nested as the share drops
    for share in (0.1, 0.4, 0.7):
        assert abs(fc.lit_fraction(m, share) - share) < 0.04
    cells = m[16::32, 16::32, 1]
    assert ((cells < 0.1 * 255) <= (cells < 0.4 * 255)).all()
    assert cells.min() > 0 and cells.max() < 255      # never lit by day, never always on
    # a rank is uniform over its cell (filtering never mixes two windows' ranks inside the glass)
    c = m[:32, :32, 1]
    assert (c == c[0, 0]).all()


def test_old_towns_get_historic_facades_by_region():
    from twinmodel.export import facades as F
    home = dict(id="b1", uses={"residential": 400}, height_m=14.0, area_m2=300.0)
    # southern old town: ashlar and balconies for homes, plain ashlar for offices; outside it, as before
    assert F.classify(F.BuildingInfo(**home, year=1987, region="south", historic=True))[0] == "stone_balcony"
    assert F.classify(F.BuildingInfo(**dict(home, uses={"office": 900}), year=1987, region="south",
                                     historic=True))[0] == "stone_old"
    assert F.classify(F.BuildingInfo(**home, year=1987, region="south"))[0] == "render_warm"
    assert F.classify(F.BuildingInfo(**home, year=1780, region="south"))[0] == "stone_balcony"   # old by its year
    # central Europe: stucco in the old town, light plaster elsewhere, never Dutch brick
    assert F.classify(F.BuildingInfo(**home, region="central", historic=True))[0] == "stucco_old"
    assert F.classify(F.BuildingInfo(**home, region="central"))[0] == "render_central"
    assert F.classify(F.BuildingInfo(**dict(home, height_m=45.0), region="central", historic=True))[0] != "stucco_old"
    # churches: the region's stone or stucco whatever their height, never office glass
    church = dict(home, uses={}, height_m=34.0, osm_category="cathedral")
    assert F.classify(F.BuildingInfo(**church, region="central"))[0] == "stucco_old"
    assert F.classify(F.BuildingInfo(**church, region="south"))[0] == "stone_old"
    # the other regions do not change with the flag
    for region, year in (("nl", 1930), ("nl", 1985), ("us", 1930), ("jp", 1990), ("eu", 1950)):
        a = F.classify(F.BuildingInfo(**home, year=year, region=region))
        assert F.classify(F.BuildingInfo(**home, year=year, region=region, historic=True)) == a, region
    assert F.BLANK_OF["stucco_old"] == "blank_render" and F.USE_OF_STYLE["stone_balcony"] == "home"


def test_balcony_and_surround_are_drawn():
    import numpy as np
    from twinmodel.export import facades as F
    alb, nrm, orm = F.synth_facade(F.STYLES["stone_balcony"], 0, px=256)
    iron = (alb == np.array([38, 36, 34], np.uint8)).all(-1)
    assert iron.sum() > 200                           # railings
    assert (orm[..., 2][iron] > 100).all()            # metallic iron
    alb2, _, _ = F.synth_facade(F.STYLES["stucco_old"], 1, px=256)
    near_white = np.abs(alb2.astype(int) - np.array([242, 238, 228])).sum(-1) < 30
    assert near_white.sum() > 300                     # white surrounds


def test_central_buildings_keep_the_eu_geometry():
    # the central region (plaster facades) must not change roofs, storeys or floors (ZurichHB, 2026-11-25: its
    # guessed gables vanished when the region was not in these tables)
    from twinmodel.ingest import buildings_extrude as be
    for table in (be.REGION_ROOF, be.STOREY_M, be.DEFAULT_LEVELS):
        assert table["central"] == table["eu"]
    assert be.guess_roof("", 150.0, 8.0, "central") == be.guess_roof("", 150.0, 8.0, "eu") == "gabled"


def test_global_region_renders_homes_instead_of_brick():
    """Outside Europe, North America, Japan and Oceania city homes are rendered and painted concrete frames: Kigali
    came out 95 % post-war Dutch brick before the "global" region (2026-12-02)."""
    from twinmodel import regions
    from twinmodel.export import facades as F
    assert regions.plan_for("RW").facade_region == "global"
    assert regions.plan_for("IN").facade_region == "global"
    assert regions.plan_for("GB").facade_region == "eu" and regions.plan_for(None).facade_region == "eu"
    assert regions.plan_for("BR").facade_region == "south"
    styles = {F.classify(F.BuildingInfo(id=f"b{i}", uses={"residential": 400}, height_m=12.0, area_m2=250.0,
                                        region="global"))[0] for i in range(40)}
    assert styles == {"render_warm", "render_modern"}
    shed = F.classify(F.BuildingInfo(id="s", uses={}, height_m=3.0, area_m2=20.0, region="global"))[0]
    assert shed == "blank_render"


# --------------------------------------------------------------------------- round 73: street-scale detail

JP_DETAIL = ("jp_tile", "jp_mansion", "jp_office", "jp_concrete", "shopfront_jp", "blank_concrete", "jp_curtain",
             "jp_house")


def _edge_density(a, bay_px, st):
    """The gap analysis's edge measure (luma gradient over 2 px > 40) of a texture tiled 3 x 3 and scaled so a bay
    is bay_px pixels (box average)."""
    big = np.tile(a.astype(np.float32), (3, 3, 1))
    f = big.shape[1] // (3 * fc.TEX_BAYS * bay_px)
    h, w = (big.shape[0] // f) * f, (big.shape[1] // f) * f
    small = big[:h, :w].reshape(h // f, f, w // f, f, 3).mean(axis=(1, 3))
    lum = 0.2126 * small[..., 0] + 0.7152 * small[..., 1] + 0.0722 * small[..., 2]
    gx = np.zeros_like(lum)
    gy = np.zeros_like(lum)
    gx[:, 1:-1] = lum[:, 2:] - lum[:, :-2]
    gy[1:-1] = lum[2:] - lum[:-2]
    return float((np.hypot(gx, gy) > 40.0).mean())


def test_japanese_styles_carry_street_scale_detail():
    # Shibuya's facades had a quarter of the photos' edge detail (0.039 against 0.170, round 72): the Japanese
    # styles have window layouts, air-conditioner units, pipes, railings, fins, shop interiors at street scale
    for name in JP_DETAIL:
        st = fc.STYLES[name]
        dens = []
        for v in range(len(st.colours)):
            a, _, _ = fc.synth_facade(st, v, px=512)
            dens.append(_edge_density(a, 32, st))
        # a plain wall (ALC joints, pipes, outdoor units) had none at all before round 73
        assert np.mean(dens) > (0.03 if st.blank else 0.09), (name, dens)


def test_japanese_layouts_differ_between_cells_and_agree_with_the_night_mask():
    st = fc.STYLES["jp_tile"]
    lay = {fc._cell_windows(st, v, bx, sy) for v in range(len(st.colours)) for bx in range(2) for sy in range(2)}
    assert len(lay) >= 3
    # the mask repeats the facade tile: a cell and the same cell one tile on get the same windows
    assert fc._cell_windows(st, 0, 1, 0) == fc._cell_windows(st, 0, 3, 4)
    # a frosted or grilled window is matt
    for v in range(len(st.colours)):
        for bx in range(2):
            for sy in range(2):
                assert all(k in "wfg" for *_, k in fc._cell_windows(st, v, bx, sy))


def test_region_styles_fit_the_generic_style_uvs():
    # a baked level's office_glass / render_modern textures can be redrawn in Japan's look in place
    # (ue/twin_facade_detail.py) only when bay and storey are the same
    for region, pairs in fc.REGION_STYLES.items():
        for src, dst in pairs.items():
            a, b = fc.STYLES[src], fc.STYLES[dst]
            assert (a.bay_m, a.storey_m) == (b.bay_m, b.storey_m)
            assert fc.USE_OF_STYLE[src] == fc.USE_OF_STYLE[dst]
            assert fc.regional(src, region) == dst and fc.regional(src, "nl") == src
    assert fc.classify(fc.BuildingInfo(id="t", uses={"office": 1}, height_m=40.0, area_m2=900.0, year=2005,
                                       region="nl"))[0] == "office_glass"


def test_other_styles_draw_without_the_round_73_detail():
    # the new detail is off by default: only Japanese styles (and the regional ones) use it
    for name, st in fc.STYLES.items():
        uses = bool(st.layouts or st.ac or st.pipe or st.railings or st.fins or st.alc or st.siding or
                    st.shutter_box or st.shop_detail)
        assert uses == (name in JP_DETAIL), name


def test_mansion_railings_and_air_conditioners():
    st = fc.STYLES["jp_mansion"]
    solid, _, _ = fc.synth_facade(st, 0, px=256)
    bars, _, orm = fc.synth_facade(st, 2, px=256)
    # bar railings: many vertical light/dark steps across the parapet zone (solid: a flat panel)
    floor = 256 // fc.TEX_STOREYS
    row = floor - int(0.6 / st.storey_m * floor)
    steps = lambda a: int((np.abs(np.diff(a[row, :, 1].astype(int))) > 30).sum())
    assert steps(bars) > 3 * max(1, steps(solid))
    assert (orm[..., 2] > 100).any()     # aluminium is metallic


def _facade_detail_tool():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("twin_facade_detail_tool",
                                                  Path(__file__).resolve().parents[1] / "ue" / "twin_facade_detail.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_facade_detail_textures_for_a_baked_level(tmp_path):
    # ue/twin_facade_detail.py step 1: the PNGs a bake would write, under the level's own asset names
    import json
    tool = _facade_detail_tool()
    pairs = dict(tool.plan("jp"))
    assert pairs["office_glass"] == "jp_curtain" and pairs["render_modern"] == "jp_house"
    assert pairs["jp_tile"] == "jp_tile" and "brick_postwar" not in pairs
    tool.make_textures(str(tmp_path), "Lvl", "jp", px=64, only={"jp_tile", "office_glass", "blank_concrete"})
    meta = json.load(open(tmp_path / "facades.json"))
    names = set(meta["assets"])
    assert "T_Lvl_facade_jp_tile_4_w" in names and "T_Lvl_facade_office_glass_2_orm" in names
    assert "T_Lvl_facade_office_glass_3_d" not in names            # a level has office_glass's 3 variants
    assert "T_Lvl_facade_blank_concrete_0_d" in names and "T_Lvl_facade_blank_concrete_0_w" not in names
    assert all((tmp_path / e["file"]).exists() for e in meta["assets"].values())
    assert meta["assets"]["T_Lvl_facade_office_glass_0_d"]["style"] == "jp_curtain"
    with pytest.raises(SystemExit):
        tool.plan("nl")


def test_facade_detail_texture_settings_match_the_bake():
    import ast
    from pathlib import Path
    src = (Path(__file__).resolve().parents[1] / "ue" / "bake_level.py").read_text()
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "TEXTURE_SETTINGS":
            bake = ast.literal_eval(node.value)
    tool = _facade_detail_tool()
    assert all(bake[k] == v for k, v in tool.TEXTURE_SETTINGS.items())
