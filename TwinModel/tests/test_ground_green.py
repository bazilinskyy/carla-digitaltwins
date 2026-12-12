"""Measured green on a twin's ground (tools/ground_green.py, lawn.lawn_mask(measured=), ue/twin_ground_retile.py
for lawn masks; realism round 77). No network, no editor."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from twinmodel.export import lawn

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"


def _tool(name="ground_green"):
    sys.path.insert(0, str(TOOLS))
    spec = importlib.util.spec_from_file_location(name + "_tool", TOOLS / (name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ident(lon, lat):
    return np.asarray(lon, float), np.asarray(lat, float)


def test_which_bgt_parts_are_planted():
    gg = _tool()
    assert gg.bgt_planted("begroeidterreindeel", {"fysiek_voorkomen": "grasland overig",
                                                  "relatieve_hoogteligging": 0})
    assert gg.bgt_planted("ondersteunendwegdeel", {"fysiek_voorkomen": "groenvoorziening"})
    assert not gg.bgt_planted("ondersteunendwegdeel", {"fysiek_voorkomen": "gesloten verharding"})
    assert not gg.bgt_planted("begroeidterreindeel", {"relatieve_hoogteligging": 1})       # a green roof
    assert not gg.bgt_planted("begroeidterreindeel", {"eind_registratie": "2020-01-01"})   # no longer there


def _sq(i0, x, y, d):
    ids = list(range(i0, i0 + 4))
    nodes = [{"type": "node", "id": k, "lon": float(px), "lat": float(py)}
             for k, (px, py) in zip(ids, [(x, y), (x + d, y), (x + d, y + d), (x, y + d)])]
    return nodes, ids + [ids[0]]


def _osm():
    el = []
    n, park = _sq(1, 0, 0, 100)                       # a park (landuse=grass) 0..100
    el += n + [{"type": "way", "id": 100, "nodes": park, "tags": {"landuse": "grass"}}]
    n, paved = _sq(10, 120, 0, 40)                    # landuse=grass with a paved surface: not planted
    el += n + [{"type": "way", "id": 101, "nodes": paved, "tags": {"landuse": "grass", "surface": "paving_stones"}}]
    n, pitch = _sq(20, 0, 120, 40)                    # a grass pitch, and an artificial one
    el += n + [{"type": "way", "id": 102, "nodes": pitch, "tags": {"leisure": "pitch", "surface": "grass"}}]
    n, turf = _sq(30, 60, 120, 40)
    el += n + [{"type": "way", "id": 103, "nodes": turf, "tags": {"leisure": "pitch", "surface": "artificial_turf"}}]
    el += [{"type": "node", "id": 40, "lon": 50.0, "lat": -10.0}, {"type": "node", "id": 41, "lon": 50.0, "lat": 110.0}]
    el += [{"type": "way", "id": 104, "nodes": [40, 41], "tags": {"highway": "footway", "width": "3"}}]
    n, sq = _sq(50, 70, 70, 20)                       # a paved square inside the park
    el += n + [{"type": "way", "id": 105, "nodes": sq, "tags": {"place": "square"}}]
    n, outer = _sq(60, 200, 0, 60)                    # a wood as a multipolygon with a clearing
    n2, inner = _sq(70, 220, 20, 20)
    el += n + n2 + [{"type": "way", "id": 106, "nodes": outer}, {"type": "way", "id": 107, "nodes": inner},
                    {"type": "relation", "id": 200, "tags": {"type": "multipolygon", "natural": "wood"},
                     "members": [{"type": "way", "ref": 106, "role": "outer"},
                                 {"type": "way", "ref": 107, "role": "inner"}]}]
    return {"elements": el}


def test_osm_green_with_its_paths_and_squares_cut_out():
    gg = _tool()
    green, cut = gg.osm_shapes(_osm(), _ident)
    assert len(green) == 3 and len(cut) == 2          # park, grass pitch, wood; the footway and the square
    m = gg.tile_raster(green, cut, (0, 0), 300.0, 300)    # 1 m cells, row 0 at y = 300

    def at(x, y):
        return bool(m[int(300 - y), int(x)])
    assert at(20, 20) and at(90, 50)                  # the park
    assert not at(50, 50) and not at(51, 50)          # the 3 m footway across it
    assert at(53, 50)
    assert not at(80, 80)                             # the square in it
    assert not at(140, 20)                            # the paved "grass"
    assert at(20, 140) and not at(80, 140)            # grass pitch yes, artificial turf no
    assert at(205, 5) and not at(230, 30)             # the wood, not its clearing


def test_bgt_shapes_in_the_model_frame():
    gg = _tool()
    feats = [{"c": "begroeidterreindeel", "geometry": {"type": "Polygon", "coordinates": [
        [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]], [[2, 2], [4, 2], [4, 4], [2, 4], [2, 2]]]}},
             {"c": "begroeidterreindeel", "geometry": {"type": "MultiPolygon", "coordinates": [
                 [[[20, 0], [30, 0], [30, 10], [20, 10], [20, 0]]]]}},
             {"c": "begroeidterreindeel", "geometry": {"type": "Polygon", "coordinates": [
                 [[0, 0], [0.1, 0], [0.1, 0.1], [0, 0]]]}}]      # a sliver: dropped
    shapes = gg.bgt_shapes(feats, _ident)
    assert len(shapes) == 2 and abs(shapes[0].area - 96.0) < 1e-6


def test_lawn_mask_draws_measured_green_the_photo_misses():
    img = np.full((160, 160, 3), (120.0, 116.0, 110.0), np.float32)      # grey-brown: a leaf-off lawn
    assert lawn.lawn_mask(img, 0.25).max() == 0.0
    meas = np.zeros((160, 160), bool)
    meas[20:140, 20:140] = True
    building = np.zeros_like(meas)
    building[20:50, 20:50] = True
    covered = np.zeros_like(meas)
    covered[100:110, :] = True                       # a road across it
    m = lawn.lawn_mask(img, 0.25, building=building, covered=covered, measured=meas)
    assert m[80, 80] == 1.0 and m[5, 5] == 0.0
    assert m[30, 30] == 0.0 and m[105, 80] == 0.0     # never on a building or the twin's own surfaces


def test_relawn_raises_the_mask_keeps_the_tint_and_never_covers():
    gg = _tool()
    old = np.zeros((100, 100, 4), np.uint8)
    old[..., :3] = (40, 60, 30)
    old[:20, :20, 3] = 255                            # a lawn the photo found
    meas = np.zeros((100, 100), bool)
    meas[40:90, 40:90] = True
    never = np.zeros_like(meas)
    never[60:70, :] = True
    new = gg.relawn(old, meas, never, 0.25)
    assert (new[..., :3] == old[..., :3]).all()
    assert new[10, 10, 3] == 255 and new[50, 50, 3] == 255 and new[80, 80, 3] == 255
    assert new[65, 50, 3] == 0 and new[5, 90, 3] == 0
    assert 0 < new[40, 65, 3] < 255                   # a soft edge, as the export's


def test_run_writes_changed_lawn_masks_and_changes_json(tmp_path, monkeypatch):
    gg = _tool()
    import ground_photo as gp
    from PIL import Image
    ue = tmp_path / "ue"
    (ue / "textures").mkdir(parents=True)
    man = {"name": "Synth", "tile_m": 100.0, "bbox_wgs84": [0, 0, 1, 1], "textures": {
        "ground_0_0": {"lawn": "textures/T_Synth_ground_0_0_l.png"},
        "ground_1_0": {"lawn": "textures/T_Synth_ground_1_0_l.png"}}}
    (ue / "manifest.json").write_text(json.dumps(man))
    blank = np.zeros((100, 100, 4), np.uint8)
    for t in ("0_0", "1_0"):
        Image.fromarray(blank, "RGBA").save(ue / "textures" / f"T_Synth_ground_{t}_l.png")
    from shapely.geometry import box
    monkeypatch.setattr(gg, "load", lambda man, cache: ([box(10, 10, 60, 60)], [], ["bgt_begroeid"]))
    monkeypatch.setattr(gp, "building_raster", lambda man, tile, tile_m, px: np.zeros((px, px), bool))
    monkeypatch.setattr(gp, "cover_raster", lambda man, d, tile, tile_m, px, kinds: np.zeros((px, px), bool))
    st = gg.run(ue, tmp_path / "out", measure=True)
    assert st["changed"] == ["0_0"] and st["green_lawn_share_before"] == 0.0 and st["green_lawn_share_after"] == 1.0
    assert abs(st["green_m2"] - 2500) < 50
    meta = json.loads((tmp_path / "out" / "Synth" / "changes.json").read_text())
    assert meta["suffix"] == "l" and meta["tiles"] == ["0_0"]
    a = np.asarray(Image.open(tmp_path / "out" / "Synth" / "T_Synth_ground_0_0_l.png"))
    assert a[100 - 35, 35, 3] == 255 and a[100 - 90, 90, 3] == 0      # row 0 north
    assert not (tmp_path / "out" / "Synth" / "T_Synth_ground_1_0_l.png").exists()


def test_retile_imports_lawn_masks_with_the_bakes_lawn_settings(tmp_path):
    d = tmp_path / "tiles" / "Synth"
    d.mkdir(parents=True)
    (d / "changes.json").write_text(json.dumps({"name": "Synth", "suffix": "l", "tiles": ["0_0", "1_-1"]}))
    for tag in ("0_0", "1_-1"):
        (d / f"T_Synth_ground_{tag}_l.png").write_bytes(b"x")
    r = subprocess.run([sys.executable, str(ROOT / "ue" / "twin_ground_retile.py"), "--tiles", str(tmp_path / "tiles"),
                        "Synth"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "Synth: 0_0, 1_-1"
    src = (ROOT / "ue" / "twin_ground_retile.py").read_text()
    bake = (ROOT / "ue" / "bake_level.py").read_text()
    assert '"lawn": (False, "TC_DEFAULT")' in bake and '"l": (".png", False, "TC_DEFAULT")' in src


def test_ground_photo_uses_measured_green_by_default_and_credits_it():
    src = (TOOLS / "ground_photo.py").read_text()
    assert "--no-green" in src and "ground_green.tile_raster" in src and "measured=meas" in src
    from twinmodel import regions
    assert "bgt_begroeid" in regions.SOURCES
