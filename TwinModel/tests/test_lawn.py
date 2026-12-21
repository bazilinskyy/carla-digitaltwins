"""Lawns on a twin's ground (twinmodel.export.lawn, tools/ground_photo.py --lawn, tools/fetch_lawn_textures.py,
ue/twin_materials.py); no network, no editor."""
from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage

from twinmodel.export import lawn

TOOLS = Path(__file__).resolve().parents[1] / "tools"
UE = Path(__file__).resolve().parents[1] / "ue"
PX_M = 0.125

LAWN_RGB = (95.0, 112.0, 88.0)      # a sunlit ortho lawn (b/g 0.79)
PAVING_RGB = (150.0, 146.0, 140.0)
WATER_RGB = (62.0, 76.0, 74.0)      # dark, blue-green (b/g 0.97)


def _tool(name):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name + "_tool", TOOLS / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _img(shape=(240, 240), rgb=PAVING_RGB, seed=0, noise=2.0):
    rng = np.random.default_rng(seed)
    return np.clip(np.full(shape + (3,), rgb, np.float32) + rng.normal(0, noise, shape + (3,)), 0, 255)


def _crown(img, cy, cx, r, seed=1):
    """A tree crown: dark green, rough (leaves and their shadows at 12 cm)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]
    disk = (yy - cy) ** 2 + (xx - cx) ** 2 < r * r
    leaves = ndimage.gaussian_filter(rng.random(img.shape[:2]), 1.0)
    leaves = (leaves - leaves.mean()) / leaves.std()
    crown = np.stack([45 + 14 * leaves, 68 + 20 * leaves, 40 + 12 * leaves], -1)
    img[disk] = np.clip(crown[disk], 0, 255)
    return disk


def test_exg_is_high_on_grass_and_low_on_paving_and_brick():
    e = lawn.exg(np.array([[LAWN_RGB, PAVING_RGB, (150.0, 80.0, 60.0)]]))
    assert e[0, 0] > 0.1 and abs(e[0, 1]) < 0.03 and e[0, 2] < 0


def test_lawn_mask_finds_the_lawn_not_paving_water_roads_or_buildings():
    img = _img()
    img[20:120, 20:220] = _img((100, 200), LAWN_RGB, seed=2)
    img[150:200, 20:120] = _img((50, 100), WATER_RGB, seed=3)
    covered = np.zeros(img.shape[:2], bool)
    covered[20:120, 180:220] = True            # a road over part of the green
    building = np.zeros_like(covered)
    building[20:60, 20:60] = True
    m = lawn.lawn_mask(img, PX_M, building=building, covered=covered)
    assert m[80, 100] == 1.0                   # open lawn
    assert m[100, 200] == 0.0 and m[40, 40] == 0.0       # road and building never
    assert m[175, 70] == 0.0                   # the canal: blue-green, not a lawn (TU/e, 2026-11-28)
    assert m[220, 200] == 0.0                  # paving
    assert 0.0 < m[120, 100] < 1.0             # a soft edge


def test_a_crown_is_lawn_in_a_park_but_not_on_a_plaza():
    park = _img((240, 240), LAWN_RGB, seed=4)
    disk = _crown(park, 120, 120, 24)
    m = lawn.lawn_mask(park, PX_M)
    assert m[disk].mean() > 0.9
    plaza = _img()
    disk = _crown(plaza, 120, 120, 24)
    m = lawn.lawn_mask(plaza, PX_M)
    assert m[disk].mean() < 0.1


def test_verges_are_lawn_throughout_and_specks_are_not():
    img = _img()
    img[100:106, 100:106] = LAWN_RGB          # 0.6 m: a planter
    verge = np.zeros(img.shape[:2], bool)
    verge[10:30, 10:200] = True
    m = lawn.lawn_mask(img, PX_M, covered=verge.copy(), verge=verge)
    assert (m[verge] == 1.0).all() and m[103, 103] == 0.0


def test_a_shadow_inside_a_lawn_stays_lawn():
    img = _img((240, 240), LAWN_RGB, seed=5)
    img[100:140, 100:140] *= 0.2               # a tree's cast shadow, too dark to measure
    m = lawn.lawn_mask(img, PX_M)
    assert m[120, 120] == 1.0


def test_tint_follows_brightness_and_dryness_never_the_hue():
    img = _img((200, 200), LAWN_RGB, seed=6)
    img[:, 100:] = _img((200, 100), (135.0, 128.0, 90.0), seed=7)     # a dry, straw-coloured half
    m = np.ones(img.shape[:2], np.float32)
    t = lawn.lawn_tint(img, m, PX_M)
    base = np.asarray(lawn.BASE_TINT) ** lawn.GAMMA
    green, dry = t[100, 30] / base, t[100, 170] / base
    assert abs(green[0] - green[1]) < 0.05                  # the green half: the base tint only (no haze hue)
    assert dry[0] > dry[1] > dry[2]                         # the dry half: towards straw
    assert 0.0 <= t.min() and t.max() <= 2.0                # fits the texture (RGB / 2)
    # no lawn: the base tint
    assert np.allclose(lawn.lawn_tint(img, np.zeros_like(m), PX_M), base)


def test_painted_lines_on_a_pitch_stay_the_photo():
    img = _img((240, 240), LAWN_RGB, seed=8)
    img[:, 118:122] = (235.0, 238.0, 232.0)    # a 0.5 m white line across the lawn
    img[60:64, 30:90] = (235.0, 238.0, 232.0)  # and a short one inside it (a hole the fill must leave)
    m = lawn.lawn_mask(img, PX_M)
    assert m[120, 120] < 0.5 and m[62, 60] < 0.5 and m[120, 60] == 1.0


def test_pack_halves_the_tint_and_stores_the_mask_in_alpha():
    m = np.zeros((2048, 2048), np.float32)
    m[:1024] = 1.0
    t = np.ones((2048, 2048, 3), np.float32)
    t[..., 0] = 1.4
    p = lawn.pack(m, t, 1024)
    assert p.shape == (1024, 1024, 4) and p.dtype == np.uint8
    assert p[10, 10, 3] == 255 and p[1000, 10, 3] == 0
    assert p[10, 10, 0] == round(1.4 * 0.5 * 255) and p[10, 10, 1] == round(0.5 * 255)
    assert (lawn.plain()[..., 3] == 255).all() and lawn.plain()[0, 0, 1] > lawn.plain()[0, 0, 0]


def test_macro_noise_tiles_seamlessly_and_spans_the_range():
    n = lawn.macro_noise(256).astype(np.float32)
    assert n.min() == 0 and n.max() == 255
    inner = np.abs(np.diff(n, axis=1)).mean()
    seam = np.abs(n[:, 0] - n[:, -1]).mean()
    assert seam < 3 * inner + 2                 # wraps like any neighbouring column
    assert np.abs(n[0] - n[-1]).mean() < 3 * np.abs(np.diff(n, axis=0)).mean() + 2


def _zip_bytes():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for m in ("Color", "NormalDX", "NormalGL", "Roughness", "Displacement"):
            z.writestr("Grass004_2K-JPG_%s.jpg" % m, b"\xff\xd8" + m.encode() * 600)
    return buf.getvalue()


def test_fetch_lawn_textures_keeps_three_maps_once(tmp_path):
    flt = _tool("fetch_lawn_textures")
    calls = []

    class Resp:
        content = _zip_bytes()

        def raise_for_status(self):
            pass

    class Sess:
        def get(self, url, headers=None, timeout=None):
            calls.append(url)
            return Resp()
    got = flt.fetch(tmp_path, session=Sess())
    assert set(got) == {"albedo", "normal", "roughness"}
    assert got["normal"].read_bytes().startswith(b"\xff\xd8NormalDX")       # DirectX normals for UE
    assert calls == ["https://ambientcg.com/get?file=Grass004_2K-JPG.zip"]
    flt.fetch(tmp_path, session=Sess())
    assert len(calls) == 1 and not list(tmp_path.glob("*.part"))


def test_ground_photo_copies_the_grass_into_the_export_and_credits_it(tmp_path):
    flt = _tool("fetch_lawn_textures")
    gpt = _tool("ground_photo")
    src = tmp_path / "cache"
    src.mkdir()
    maps = flt.files(src)
    for p in maps.values():
        p.write_bytes(b"\xff\xd8" + b"x" * 2000)
    out = tmp_path / "ue"
    (out / "textures").mkdir(parents=True)
    e = gpt.lawn_material(out, maps)
    assert e["provider"] == "ambientcg_grass004" and e["tile_m"] == flt.TILE_M
    for slot in ("albedo", "normal", "roughness", "macro"):
        assert (out / e[slot]).exists() and e[slot].startswith("textures/lawn/")
    from twinmodel import regions
    assert regions.SOURCES[e["provider"]][1] == "CC0 1.0"
    man = {"name": "X", "stats": {"ground_photo": {"providers": [e["provider"]]}}}
    assert e["provider"] in regions.used_sources(None, man)


def test_twin_materials_lawn_parameters_match_the_bake():
    sys.path.insert(0, str(UE))
    import twin_materials as tm
    assert tm.TEXTURE_PARAMS["lawn"] == tm.LAWN_TEXTURE_PARAM
    assert tm.is_lawn({"material": "lawn", "lawn": "textures/x_l.png", "base_color": "a.jpg"})
    assert not tm.is_lawn({"base_color": "a.jpg"}) and not tm.is_lawn({"material": "lawn"})
    assert set(tm.LAWN_SHARED) == {"albedo", "normal", "roughness", "macro"}
    assert tm.LAWN_SHARED["normal"][2] == "TC_NORMALMAP" and tm.LAWN_SHARED["albedo"][1] is True
    assert tm.LAWN_DIR_FMT % "SalamancaPlaza" == "/Game/Carla/Static/Lawn/Twins/SalamancaPlaza"
    # the level copies take Carla/Static/*/Twins/<Name> (bake42.sh, pkg jobs): the master must sit under that glob
    assert (tm.LAWN_DIR_FMT % "N").split("/")[2:4] == ["Carla", "Static"]
    src = (UE / "bake_level.py").read_text()
    assert '"lawn": (False, "TC_DEFAULT")' in src and "twin_lawn.ensure_master" in src
    lawn_src = (UE / "twin_lawn.py").read_text()
    for pname, *_ in tm.LAWN_SHARED.values():
        assert pname in json.dumps(tm.LAWN_SHARED)
    assert "MP_SPECULAR" in lawn_src and "LAWN_TEXTURE_PARAM" in lawn_src
    # headless bakes give material instances no texture streaming data: twin textures are never streamed
    assert '("never_stream", True)' in lawn_src and "twin_lawn.configure_texture(tex)" in src
    fix = (UE / "twin_textures_never_stream.py").read_text()
    assert '"/Game/Carla/Maps/Twins"' in fix and "never_stream" in fix


def test_paving_detail_maps_are_generated_with_their_luma(tmp_path):
    """Round 72: the photo part of the ground gets a generated paving's brightness pattern (mean 1 after dividing by
    the texture's mean linear luma) and normal; the maps come from tools/paving_textures.py, nothing from imagery."""
    pt = _tool("paving_textures")
    e = pt.paving_detail(tmp_path, px=128)
    for slot in ("clinker_d", "clinker_n", "pavers_d", "pavers_n"):
        assert (tmp_path / Path(e[slot]).name).exists() and e[slot].startswith("textures/lawn/")
    sc = e["paving_scalars"]
    assert sc["Paving Tile M"] == pt.TILE_M
    assert 0.05 < sc["Clinker Luma"] < sc["Pavers Luma"] < 0.4      # red clinker darker than grey pavers
    assert pt.linear_luma(np.full((4, 4, 3), 255, np.uint8)) == pytest.approx(1.0)
    assert pt.linear_luma(np.full((4, 4, 3), 0, np.uint8)) == 0.0
    again = pt.paving_detail(tmp_path, px=128)      # kept, not drawn again
    assert again == e


def test_lawn_master_draws_the_paving_detail_when_the_export_has_it():
    sys.path.insert(0, str(UE))
    import twin_materials as tm
    assert set(tm.PAVING_SHARED) == {"clinker_d", "clinker_n", "pavers_d", "pavers_n"}
    assert not set(tm.PAVING_SHARED) & set(tm.LAWN_SHARED)       # optional: an older export bakes without it
    assert tm.LAWN_VERSION == "5"      # 3: asphalt (round 73), 4: the lawn look (round 77), 5: holes filled
    assert 0 < tm.PAVING_SCALARS["Paving Detail"] <= 1
    lawn_src = (UE / "twin_lawn.py").read_text()
    for pname, *_ in tm.PAVING_SHARED.values():
        assert pname in json.dumps(tm.PAVING_SHARED)
    for p in ("Paving Tile M", "Paving Detail", "Clinker Redness", "Clinker Luma", "Pavers Luma"):
        assert p in lawn_src or p in json.dumps(tm.PAVING_SCALARS)
    # rebuilt in place, so the tiles' instances keep their parent (twin_ground_detail.py repairs baked levels)
    assert "delete_all_material_expressions" in lawn_src and "EAL.delete_asset(path)" not in lawn_src
    fix = (UE / "twin_ground_detail.py").read_text()
    assert "build_master" in fix and "PAVING_SHARED" in fix
    gp = (Path(__file__).resolve().parents[1] / "tools" / "ground_photo.py").read_text()
    assert "paving_textures.paving_detail(d)" in gp


def test_paving_detail_has_a_jointless_asphalt_on_its_own_tile(tmp_path):
    """Round 73: the third surface of the photo ground, grey asphalt, generated like the pavers (luma of mean 1 after
    dividing by the texture's mean) on a 4 m tile, without joints."""
    pt = _tool("paving_textures")
    e = pt.paving_detail(tmp_path, px=256)
    for slot in ("asphalt_d", "asphalt_n"):
        assert (tmp_path / Path(e[slot]).name).exists() and e[slot].startswith("textures/lawn/")
    sc = e["paving_scalars"]
    assert sc["Asphalt Tile M"] == pt.ASPHALT_TILE_M == 4.0
    assert 0.03 < sc["Asphalt Luma"] < sc["Pavers Luma"]           # darker than the concrete pavers
    from PIL import Image
    lum = np.asarray(Image.open(tmp_path / Path(e["asphalt_d"]).name).convert("L"), np.float64)
    # no joints: no row or column is a dark line (the pavers' joints are), and the grain is fine
    assert lum.mean(axis=0).min() > 0.8 * lum.mean() and lum.mean(axis=1).min() > 0.8 * lum.mean()
    assert 0.05 < lum.std() / lum.mean() < 0.4
    # seamless: the wrap-around step is no larger than any other neighbour step
    step = np.abs(np.diff(lum, axis=1)).mean()
    assert np.abs(lum[:, 0] - lum[:, -1]).mean() < 1.5 * step


def _surface_data():
    """A synthetic Overpass answer in lon/lat = model metres (identity frame)."""
    nodes, ways, rels = {}, [], []

    def ring(nid0, pts):
        ids = []
        for k, (x, y) in enumerate(pts):
            nodes[nid0 + k] = (x, y)
            ids.append(nid0 + k)
        return ids

    lot = ring(100, [(10, 10), (90, 10), (90, 60), (10, 60)])
    ways.append({"type": "way", "id": 1, "nodes": lot + [lot[0]],
                 "tags": {"amenity": "parking", "surface": "asphalt"}})
    path = ring(200, [(50, 0), (50, 100)])                           # a paved footway across the car park
    ways.append({"type": "way", "id": 2, "nodes": path, "tags": {"highway": "footway", "surface": "paving_stones"}})
    bare = ring(300, [(120, 10), (180, 10), (180, 60), (120, 60)])  # a car park without a surface: unknown
    ways.append({"type": "way", "id": 3, "nodes": bare + [bare[0]], "tags": {"amenity": "parking"}})
    outer = ring(400, [(10, 110), (110, 110), (110, 190), (10, 190)])
    inner = ring(500, [(40, 130), (80, 130), (80, 170), (40, 170)])
    ways.append({"type": "way", "id": 4, "nodes": outer + [outer[0]], "tags": {}})
    ways.append({"type": "way", "id": 5, "nodes": inner + [inner[0]], "tags": {}})
    rels.append({"type": "relation", "id": 9, "tags": {"type": "multipolygon", "place": "square", "surface": "sett"},
                 "members": [{"type": "way", "ref": 4, "role": "outer"}, {"type": "way", "ref": 5, "role": "inner"}]})
    loop = ring(600, [(130, 120), (190, 120), (190, 180), (130, 180)])   # a closed road loop is a line, not an area
    ways.append({"type": "way", "id": 6, "nodes": loop + [loop[0]],
                 "tags": {"highway": "service", "surface": "asphalt", "width": "4"}})
    els = [{"type": "node", "id": i, "lon": float(x), "lat": float(y)} for i, (x, y) in nodes.items()]
    return {"elements": els + ways + rels}


def test_ground_surface_from_osm_areas_and_lines():
    gs = _tool("ground_surface")
    assert gs.surface_class({"surface": "asphalt"}) == 1 and gs.surface_class({"surface": "concrete"}) == 1
    assert gs.surface_class({"surface": "paving_stones"}) == 2 and gs.surface_class({"surface": "sett"}) == 2
    assert gs.surface_class({"surface": "paving_stones:30"}) == 2
    assert gs.surface_class({"amenity": "parking"}) == 0 and gs.surface_class({"surface": "gravel"}) == 0
    shapes = gs.surface_shapes(_surface_data(), lambda lon, lat: (np.asarray(lon), np.asarray(lat)))
    assert len(shapes) == 4                       # the untagged car park paints nothing
    cls = gs.raster(shapes, 0.0, 200.0, 1.0, 200, 200)       # row 0 at y = 200 (north)

    def at(x, y):
        return int(cls[int(200 - y), int(x)])
    assert at(25, 35) == 1 and at(80, 20) == 1    # the asphalt car park
    assert at(50.4, 35) == 2                      # the footway over it wins (painted after the areas)
    assert at(150, 35) == 0                       # untagged car park: unknown
    assert at(20, 150) == 2 and at(60, 150) == 0  # the square's setts, not in its hole
    assert at(131, 150) == 1 and at(160, 150) == 0     # the closed road loop is a 4 m line, its inside unknown
    px = gs.pack(cls)
    assert px.shape == (200, 200, 3) and px.dtype == np.uint8
    assert (px[..., 0] == np.where(cls == 1, 255, 0)).all() and (px[..., 1] == np.where(cls > 0, 255, 0)).all()


def test_ground_surface_tiles_follow_the_photo_tiles(tmp_path):
    """The surface texture of tile (x, y) covers the same 250 m as its photo (row 0 north), and build_into gives each
    photo tile entry its "surface" slot (bake_level sets it on the lawn instance as "Ground Surface")."""
    gs = _tool("ground_surface")
    man = {"name": "Synth", "tile_m": 100.0, "bbox_wgs84": [0, 0, 0, 0],
           "geo_reference": "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"}
    from pyproj import Transformer
    tr = Transformer.from_crs("+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs",
                              "EPSG:4326", always_xy=True)
    data = _surface_data()
    for e in data["elements"]:
        if e["type"] == "node":
            e["lon"], e["lat"] = tr.transform(e["lon"], e["lat"])
    textured = {(0, 0): {"base_color": "textures/a.jpg"}, (1, 1): {"base_color": "textures/b.jpg"}}
    stats = gs.build_into(tmp_path, man, textured, px=100, data=data)
    assert textured[(0, 0)]["surface"] == "textures/T_Synth_ground_0_0_s.png"
    assert man["stats"]["ground_surface"]["tiles"] == 2 and 0 < stats["asphalt"] < 1
    from PIL import Image
    t00 = np.asarray(Image.open(tmp_path / "textures" / "T_Synth_ground_0_0_s.png"))
    assert t00[100 - 35, 25, 0] == 255 and t00[100 - 35, 25, 1] == 255      # car park at (25, 35): asphalt
    assert t00[100 - 95, 25, 1] == 0                                        # (25, 95): nothing known
    t11 = np.asarray(Image.open(tmp_path / "textures" / "T_Synth_ground_1_1_s.png"))
    assert t11[200 - 150, 131 - 100, 0] == 255                              # the loop road at (131, 150)


def test_lawn_master_draws_asphalt_where_the_ground_surface_says():
    sys.path.insert(0, str(UE))
    import twin_materials as tm
    assert set(tm.ASPHALT_SHARED) == {"asphalt_d", "asphalt_n"}
    assert not set(tm.ASPHALT_SHARED) & (set(tm.PAVING_SHARED) | set(tm.LAWN_SHARED))
    assert tm.TEXTURE_PARAMS["surface"] == tm.SURFACE_PARAM == "Ground Surface"
    assert {"Asphalt Tile M", "Asphalt Luma"} <= set(tm.PAVING_SCALARS)
    lawn_src = (UE / "twin_lawn.py").read_text()
    assert "tm.SURFACE_PARAM" in lawn_src and "nosurface" in lawn_src and "ASPHALT_SHARED" in lawn_src
    # optional: maps without the asphalt build round 72's graph; --off still zeroes the share of all three
    assert 'asphalt = paving and all(k in texs for k in tm.ASPHALT_SHARED)' in lawn_src
    src = (UE / "bake_level.py").read_text()
    assert '"surface": (False, "TC_DEFAULT")' in src and '("base_color", "lawn", "surface")' in src
    fix = (UE / "twin_ground_detail.py").read_text()
    assert "--surface" in fix and "set_material_instance_texture_parameter_value" in fix and "ASPHALT_SHARED" in fix
    gp = (Path(__file__).resolve().parents[1] / "tools" / "ground_photo.py").read_text()
    assert "ground_surface.build_into" in gp and "--no-surface" in gp


def test_lawn_look_maps_are_fetched_once_per_asset(tmp_path):
    """Round 77: the look's second grass (Grass001) and worn ground (Ground003), colour and DirectX normal each."""
    flt = _tool("fetch_lawn_textures")
    calls = []

    def zip_of(asset):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as z:
            for m in ("Color", "NormalDX", "NormalGL", "Roughness"):
                z.writestr("%s_2K-JPG_%s.jpg" % (asset, m), b"\xff\xd8" + m.encode() * 600)
        return buf.getvalue()

    class Sess:
        def get(self, url, headers=None, timeout=None):
            calls.append(url)
            asset = url.split("file=")[1].split("_")[0]

            class R:
                content = zip_of(asset)

                def raise_for_status(self):
                    pass
            return R()
    got = flt.fetch_look(tmp_path, session=Sess())
    assert set(got) == {"albedo_b", "normal_b", "wear_d", "wear_n"}
    assert got["wear_n"].name == "Ground003_2K_NormalDX.jpg" and got["normal_b"].read_bytes().startswith(b"\xff\xd8Normal")
    assert sorted(calls) == ["https://ambientcg.com/get?file=Grass001_2K-JPG.zip",
                             "https://ambientcg.com/get?file=Ground003_2K-JPG.zip"]
    flt.fetch_look(tmp_path, session=Sess())
    assert len(calls) == 2
    from twinmodel import regions
    for p in flt.LOOK_PROVIDERS:
        assert regions.SOURCES[p][1] == "CC0 1.0"


def test_ground_photo_adds_the_look_maps_and_their_credits(tmp_path):
    flt = _tool("fetch_lawn_textures")
    gpt = _tool("ground_photo")
    src = tmp_path / "cache"
    src.mkdir()
    maps = {**flt.files(src), **flt.look_files(src)}
    for p in maps.values():
        p.write_bytes(b"\xff\xd8" + b"x" * 2000)
    out = tmp_path / "ue"
    (out / "textures").mkdir(parents=True)
    e = gpt.lawn_material(out, maps)
    for slot in ("albedo_b", "normal_b", "wear_d", "wear_n"):
        assert (out / e[slot]).exists()
    assert e["look_scalars"]["Grass B Tile M"] == 1.4 and set(e["look_providers"]) == set(flt.LOOK_PROVIDERS)
    # the dry patches follow the place: Salamanca (Mediterranean) browner than Eindhoven
    sal = gpt.twin_lawn_geo({"geo_reference": "+proj=tmerc +lat_0=40.96503 +lon_0=-5.66405 +k=1 +x_0=0"})
    ehv = gpt.twin_lawn_geo({"geo_reference": "+proj=tmerc +lat_0=51.4416 +lon_0=5.4697 +k=1"})
    assert sal > ehv and gpt.twin_lawn_geo({}) is None


def test_lawn_look_parameters_and_climate():
    sys.path.insert(0, str(UE))
    import twin_materials as tm
    assert set(tm.LOOK_SHARED) == {"albedo_b", "normal_b", "wear_d", "wear_n"}
    assert not set(tm.LOOK_SHARED) & (set(tm.LAWN_SHARED) | set(tm.PAVING_SHARED) | set(tm.ASPHALT_SHARED))
    assert tm.LOOK_SHARED["normal_b"][2] == "TC_NORMALMAP" and tm.LOOK_SHARED["wear_d"][1] is True
    assert 0 < tm.LOOK_SCALARS["Lawn Value"] < 1 and tm.LOOK_SCALARS["Mask Sharpness"] > 1
    assert tm.proj_lat_lon("+proj=tmerc +lat_0=35.6595 +lon_0=139.7005 +k=1") == (35.6595, 139.7005)
    assert tm.proj_lat_lon("+proj=utm +zone=31") is None and tm.proj_lat_lon(None) is None
    assert tm.lawn_dryness(40.965, -5.664) == 0.45            # Salamanca: dry summer
    assert tm.lawn_dryness(37.77, -122.42) == 0.45            # San Francisco
    assert tm.lawn_dryness(25.2, 55.27) == 0.6                # Dubai: arid
    for lat, lon in ((51.44, 5.47), (35.66, 139.70), (40.75, -73.99), (60.17, 24.95), (47.38, 8.54)):
        assert tm.lawn_dryness(lat, lon) == tm.DRYNESS_DEFAULT     # Eindhoven, Tokyo, NYC, Helsinki, Zurich
    for s, w, n, e, dry in tm.DRY_CLIMATES:
        assert s < n and w < e and 0 < dry < 1
    src = (UE / "twin_lawn.py").read_text()
    for pname in tm.LOOK_SCALARS:
        assert '"%s"' % pname in src, pname
    assert "look = all(k in texs for k in tm.LOOK_SHARED)" in src and "TMVM_MIP_BIAS" in src
    assert "tm.LOOK_SHARED" in src and 'lm.get("look_scalars")' in src
    fix = (UE / "twin_lawn_look.py").read_text()
    assert "build_master" in fix and "LOOK_SHARED" in fix and "lawn_dryness" in fix and "--off" in fix


def test_grass_points_stay_off_lawn_edges_and_inside_the_band():
    import numpy as np
    from tools import grass_scatter as gs
    m = np.zeros((500, 500), np.float32)
    m[100:400, 100:400] = 1.0                     # a 150 m lawn square on a 250 m tile (0.5 m pixels)
    pts = gs.tile_points(m, (0, -1), 250.0, spacing=1.0, band=10.0, edge=0.5, seed=1)
    assert len(pts) > 0
    x = pts[:, 0] / 100.0                         # model metres east
    y = -pts[:, 1] / 100.0                        # model metres north
    col, row = x / 0.5, (0.0 - y) / 0.5           # tile (0, -1) spans y in [-250, 0): row 0 at y = 0
    assert ((col > 100) & (col < 400) & (row > 100) & (row < 400)).all()
    inner = (col > 125) & (col < 375) & (row > 125) & (row < 375)   # deeper than the 10 m band
    assert not inner.any()
    assert len(gs.tile_points(np.zeros((64, 64), np.float32), (0, 0), 250.0)) == 0


def test_measured_dryness_lowers_a_dry_climate_only():
    # a watered green lawn in a dry-summer place: the photo's dryness wins; a brown one keeps the climate's guess
    g = np.zeros((40, 40, 3), np.float32)
    g[...] = (80, 110, 60)                                     # r/g 0.73: green
    m = np.ones((40, 40), np.float32)
    s, n = lawn.measured_dryness(g, m)
    assert n == 1600 and s == 0.0
    assert lawn.place_dryness(0.45, s * 20, n * 20) == 0.12      # floor: the temperate default
    brown = g.copy()
    brown[...] = (120, 112, 70)                                # r/g 1.07: straw
    s2, n2 = lawn.measured_dryness(brown, m)
    assert s2 / n2 == 1.0
    assert lawn.place_dryness(0.45, s2 * 20, n2 * 20) == 0.45    # never raised
    assert lawn.place_dryness(0.12, s2 * 20, n2 * 20) == 0.12
    assert lawn.place_dryness(0.45, s, 100) == 0.45              # too few pixels measured: the climate
    assert lawn.place_dryness(None, s, n) is None


def test_grass_points_only_where_the_level_has_lawn_ground(tmp_path):
    """Round 79: points only over the export's ground / groundplane meshes and under no road or pavement mesh (the
    masks cover whole tiles: past the slab's apron and under pavements there is no lawn to stand on)."""
    import json as _json
    import numpy as np
    from PIL import Image
    from tools import grass_scatter as gs
    from twinmodel.export.ue import write_glb
    ue = tmp_path / "ue"
    (ue / "meshes").mkdir(parents=True)
    (ue / "textures").mkdir()

    def quad(name, x0, y0, x1, y1, z=0.0):
        v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
        bb = write_glb(ue / f"meshes/{name}.glb", name, v, np.tile([0, 0, 1.0], (4, 1)), v[:, :2].copy(),
                       np.array([[0, 1, 2], [0, 2, 3]]), "M")
        return bb

    assets = []
    for name, kind, layer, box in (("T_L0_groundplane_0_0", "groundplane", 0, (0, 0, 60, 100)),   # west 60 m
                                   ("T_L0_sidewalk_0_0", "sidewalk", 0, (20, 0, 30, 100)),         # a pavement
                                   ("T_L1_drivable_0_0", "drivable", 1, (40, 0, 50, 100)),         # a deck above
                                   ("T_FR_ground_0_0", "ground", 0, (60, 0, 100, 100))):           # far ring only
        assets.append({"file": f"meshes/{name}.glb", "asset": name, "kind": kind, "layer": layer,
                       "bbox_ue": quad(name, *box)})
    a = np.zeros((200, 200, 4), np.uint8)
    a[..., 3] = 255                                                   # the whole tile is lawn (0.5 m pixels)
    Image.fromarray(a).save(ue / "textures/T_T_ground_0_0_l.png")
    man = {"name": "T", "tile_m": 100.0, "assets": assets,
           "textures": {"ground_0_0": {"lawn": "textures/T_T_ground_0_0_l.png"}}}
    (ue / "manifest.json").write_text(_json.dumps(man))
    res = gs.scatter(ue, spacing=1.0, band=100.0, edge=0.5, max_points=0)
    pts = np.array([p for v in res["tiles"].values() for p in v], float)
    x = pts[:, 0] / 100.0
    assert len(pts) > 0 and (x < 60).all()                            # nothing past the slab (far ring: no)
    assert not ((x > 20.0) & (x < 30.0)).any()                        # nothing under the pavement
    assert ((x > 41) & (x < 49)).any()                                # the lawn under a deck keeps its points
    assert 0.45 < res["lawn_on_ground"] < 0.55                        # 50 of 100 m: slab minus pavement
    # --masks: a replaced mask (no lawn) wins over the export's
    alt = tmp_path / "alt"
    alt.mkdir()
    Image.fromarray(np.zeros((200, 200, 4), np.uint8)).save(alt / "T_T_ground_0_0_l.png")
    res2 = gs.scatter(ue, spacing=1.0, band=100.0, edge=0.5, max_points=0, masks_dir=alt)
    assert res2["points"] == 0 and res2["masks_replaced"] == 1
    # round 78's behaviour on request
    assert gs.scatter(ue, spacing=1.0, band=100.0, edge=0.5, max_points=0, surfaces=False)["points"] > len(pts)
