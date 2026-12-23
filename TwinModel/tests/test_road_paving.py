import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import paving_textures  # noqa: E402
import road_paving  # noqa: E402


def test_herringbone_covers_the_plane_once():
    t = np.linspace(0.01, 39.99, 400)
    x, y = np.meshgrid(t, t)
    a, b, vert, u, v, w, h = paving_textures.herringbone(x, y)
    assert ((u >= 0) & (u < w) & (v >= 0) & (v < h)).all()
    # bricks are 2 x 1: horizontal ones 2 wide, vertical ones 2 high
    assert set(np.unique(w[vert])) == {1.0} and set(np.unique(h[vert])) == {2.0}


def test_textures_tile_seamlessly():
    d, n, o = paving_textures.render("clinker", px=256)
    assert d.shape == (256, 256, 3)
    # opposite edges continue each other: the edge rows differ about as much as neighbouring rows inside
    inner = np.abs(d[128].astype(int) - d[129].astype(int)).mean()
    edge = np.abs(d[0].astype(int) - d[-1].astype(int)).mean()
    assert edge < 3 * inner + 5


def test_style_of():
    assert road_paving.style_of({"surface": "paving_stones"}, "NL") == "clinker"
    assert road_paving.style_of({"surface": "paving_stones"}, "DE") == "pavers"
    assert road_paving.style_of({"surface": "paving_stones", "colour": "grey"}, "NL") == "pavers"
    assert road_paving.style_of({"surface": "sett"}, "NL") == "sett"
    assert road_paving.style_of({"surface": "asphalt"}, "NL") is None


def test_mark_xodr(tmp_path):
    src = tmp_path / "a.xodr"
    src.write_text('<OpenDRIVE>\n  <header name="T">\n    <geoReference>x</geoReference>\n  </header>\n</OpenDRIVE>\n')
    dst = tmp_path / "b.xodr"
    road_paving.mark_xodr(src, dst, ["sett", "clinker"])
    road_paving.mark_xodr(dst, dst, ["clinker"])        # idempotent: one marker
    text = dst.read_text()
    assert text.count("twinPaving") == 1 and 'value="clinker"' in text
    src.write_text('<OpenDRIVE><header name="T"/></OpenDRIVE>')
    road_paving.mark_xodr(src, dst, ["clinker"])
    assert '<header name="T">' in dst.read_text() and "</header>" in dst.read_text()


def test_restore_keeps_what_later_steps_added():
    # a restore put the whole pre-paving manifest back and dropped ground_photo's lawn masks (2026-11-29)
    saved = {"assets": [{"asset": "a"}], "textures": {"ground_0_0": {"base_color": "g.jpg"}}}
    current = {"assets": [{"asset": "a"}, {"asset": "p", "paving": True}], "paving": {"x": 1},
               "lawn_material": {"albedo": "l.jpg"},
               "textures": {"ground_0_0": {"base_color": "g.jpg", "lawn": "g_l.png", "material": "lawn"},
                            "paving_clinker": {"base_color": "c.png"}}}
    man = road_paving.keep_later(saved, current, own=("paving",), own_textures=("paving_",))
    assert man["lawn_material"] == {"albedo": "l.jpg"} and "paving" not in man
    assert man["textures"]["ground_0_0"]["lawn"] == "g_l.png" and "paving_clinker" not in man["textures"]
    assert man["assets"] == saved["assets"]


def test_paved_regions_stop_at_the_main_road():
    # twin_eindhoven 19 s (2026-11-29): a brick street's paving reached into the junction in a sawtooth; the regions
    # are outlines now, and a higher-class asphalt road keeps the junction
    from shapely.geometry import LineString, Point
    main = {"line": LineString([(-50, 0), (50, 0)]), "style": None, "rank": 6, "half": 4.5, "layer": 0}
    side = {"line": LineString([(0, 0), (0, 60)]), "style": "clinker", "rank": 4, "half": 3.2, "layer": 0}
    reg = road_paving.style_regions([main, side], 0)
    cl = reg["clinker"]
    assert cl.contains(Point(0, 20)) and not cl.contains(Point(0, 2)) and not cl.contains(Point(10, 1))
    assert cl.bounds[1] >= 4.9                                 # starts at the main road's edge (+0.5 m)


def test_a_paved_building_passage_continues_the_street_on_its_level():
    # twin_tue_campus (2026-12-12): De Zaale under Atlas is mapped as layer -1 tunnel=building_passage; its paving
    # stopped at the layer 0 street's round end cap and the passage's road stayed grey around a red half disc
    from shapely.geometry import Point
    assert road_paving.street_layer({"layer": "-1", "tunnel": "building_passage"}) == 0
    assert road_paving.street_layer({"layer": "-1", "covered": "yes"}) == 0
    assert road_paving.street_layer({"layer": "-1", "tunnel": "yes"}) == -1
    assert road_paving.street_layer({"layer": "1", "bridge": "yes"}) == 1
    data = {"elements": [
        {"type": "way", "id": 1, "tags": {"highway": "unclassified", "surface": "paving_stones"},
         "geometry": [{"lat": 0.0, "lon": -20.0}, {"lat": 0.0, "lon": 0.0}]},
        {"type": "way", "id": 2, "tags": {"highway": "unclassified", "surface": "paving_stones", "layer": "-1",
                                          "tunnel": "building_passage"},
         "geometry": [{"lat": 0.0, "lon": 0.0}, {"lat": 0.0, "lon": 20.0}]}]}
    roads = road_paving.car_roads(data, lambda lat, lon: (lon, lat), "NL")
    cl = road_paving.style_regions(roads, 0)["clinker"]
    assert all(cl.contains(Point(x, y)) for x in (2.0, 5.0, 10.0, 18.0) for y in (-3.0, 0.0, 3.0))


def test_no_paved_strip_between_asphalt_carriageways():
    # Delft j24 (net80, 2026-12-23): a brick street's way between Phoenixstraat's asphalt carriageways left a 1 m
    # strip of clinkers in the middle of the asphalt; pieces narrower than MIN_PAVED_M stay asphalt, a real brick
    # street keeps its full width and square corners
    from shapely.geometry import LineString, Point
    a = {"line": LineString([(-50, 0), (50, 0)]), "style": None, "rank": 5, "half": 3.8, "layer": 0}
    b = {"line": LineString([(-50, 9.6), (50, 9.6)]), "style": None, "rank": 5, "half": 3.8, "layer": 0}
    mid = {"line": LineString([(-50, 4.3), (50, 4.3)]), "style": "clinker", "rank": 4, "half": 3.2, "layer": 0}
    side = {"line": LineString([(0, 14), (0, 70)]), "style": "clinker", "rank": 4, "half": 3.2, "layer": 0}
    old = road_paving.open_narrow
    try:
        road_paving.open_narrow = lambda g, width=None: g          # what the claims alone leave
        raw = road_paving.style_regions([a, b, mid, side], 0)["clinker"]
    finally:
        road_paving.open_narrow = old
    assert raw.contains(Point(-30, 4.8))                           # the 1 m strip between the carriageways
    cl = road_paving.style_regions([a, b, mid, side], 0)["clinker"]
    assert not cl.contains(Point(-30, 4.8)) and not cl.intersects(LineString([(-45, 4.8), (-6, 4.8)]))
    assert cl.contains(Point(0, 30)) and cl.contains(Point(3.0, 30)) and cl.contains(Point(-3.0, 30))
    assert cl.contains(Point(3.0, 69.0))                           # the street's square end corner stays
    # a 1.5 m spur off a paved street goes, the street stays
    from shapely.geometry import box
    g = box(0, 0, 6, 40).union(box(6, 10, 9, 11.5))
    o = road_paving.open_narrow(g)
    assert not o.contains(Point(8, 10.7)) and o.contains(Point(3, 20)) and abs(o.area - 240) < 0.5
