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
    assert tm.LAWN_VERSION == "2"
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
