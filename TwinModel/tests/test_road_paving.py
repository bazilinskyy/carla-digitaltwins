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


def _xodr(tmp_path, roads):
    """A minimal OpenDRIVE: roads = [(id, junction, x0, y0, hdg, length, [(lane id, width)], twin id, pred, succ)]."""
    out = ['<?xml version="1.0"?>', "<OpenDRIVE>", '  <header name="T"/>']
    for rid, j, x0, y0, hdg, length, lanes, tid, pred, succ in roads:
        link = ""
        if pred is not None or succ is not None:
            link = "<link>" + (f'<predecessor elementType="road" elementId="{pred}" contactPoint="end"/>' if pred is not None else "") \
                + (f'<successor elementType="road" elementId="{succ}" contactPoint="start"/>' if succ is not None else "") + "</link>"
        left = "".join(f'<lane id="{i}" type="driving"><width sOffset="0" a="{w}" b="0" c="0" d="0"/></lane>'
                       for i, w in lanes if i > 0)
        right = "".join(f'<lane id="{i}" type="driving"><width sOffset="0" a="{w}" b="0" c="0" d="0"/></lane>'
                        for i, w in lanes if i < 0)
        out.append(f'  <road id="{rid}" junction="{j}" length="{length}">{link}'
                   f'<planView><geometry s="0" x="{x0}" y="{y0}" hdg="{hdg}" length="{length}"><line/></geometry></planView>'
                   f'<lanes><laneSection s="0"><left>{left}</left><center><lane id="0" type="none"/></center>'
                   f'<right>{right}</right></laneSection></lanes>'
                   + (f'<userData><twin roadId="{tid}" junctionId=""/></userData>' if tid else "") + "</road>")
    out.append("</OpenDRIVE>")
    p = tmp_path / "T.xodr"
    p.write_text("\n".join(out))
    return p


def test_paving_follows_the_built_lanes_not_the_class_width(tmp_path):
    # Delft j30 (net80, 2026-12-23): Coenderstraat (asphalt tertiary) is built wider than road_paving's class-default
    # half width (3.8 m), and the brick pedestrian way beside it claimed its edge: a clinker triangle on the asphalt.
    # The built OpenDRIVE's lanes decide now: the asphalt road's own lanes stay asphalt, the brick road's are brick.
    from shapely.geometry import LineString, Point
    main = {"id": 1, "line": LineString([(-50, 0), (50, 0)]), "style": None, "rank": 5, "half": 3.8, "layer": 0}
    ped = {"id": 2, "line": LineString([(-50, 8), (50, 8)]), "style": "clinker", "rank": 1, "half": 3.0, "layer": 0}
    xodr = _xodr(tmp_path, [(1, -1, -50, 0, 0, 100, [(1, 6.0), (-1, 6.0)], "r1", None, None),
                            (2, -1, -50, 9, 0, 100, [(1, 1.5), (-1, 1.5)], "r2", None, None)])
    old = road_paving.style_regions([main, ped], 0)["clinker"]
    assert old.contains(Point(0, 5.0))                     # the old OSM buffers: brick on the asphalt road's edge
    for ways in ({"r1": [1], "r2": [2]}, {}):              # by the model's road -> way map, or by geometry
        new = road_paving.lane_regions(xodr, [main, ped], 0, ways)["clinker"]
        assert not new.contains(Point(0, 5.0)) and not new.contains(Point(0, 5.9))
        assert new.contains(Point(0, 9.0)) and new.contains(Point(0, 7.8)) and new.contains(Point(0, 10.3))
        assert new.contains(Point(0, 11.2))                # the mesh just past the brick lane (no lane there) is brick
        assert not new.contains(Point(0, 13.0))


def test_a_junction_takes_the_paving_both_ends_share(tmp_path):
    # a connecting road between a brick side street and the asphalt main road is asphalt (the junction keeps the main
    # road's surface); between two brick streets it is brick; the side street's mouth (its own road) stays brick
    from shapely.geometry import LineString, Point
    main = {"id": 1, "line": LineString([(-50, 0), (50, 0)]), "style": None, "rank": 5, "half": 3.8, "layer": 0}
    side = {"id": 3, "line": LineString([(0, 10), (0, 60)]), "style": "clinker", "rank": 4, "half": 3.2, "layer": 0}
    other = {"id": 7, "line": LineString([(0, -10), (0, -60)]), "style": "clinker", "rank": 4, "half": 3.2, "layer": 0}
    import math
    xodr = _xodr(tmp_path, [
        (1, -1, -50, 0, 0, 40, [(1, 3.5), (-1, 3.5)], "r1", None, 5),
        (3, -1, 0, 10, math.pi / 2, 50, [(1, 3.0), (-1, 3.0)], "r3", 6, None),
        (7, -1, 0, -10, -math.pi / 2, 50, [(1, 3.0), (-1, 3.0)], "r7", 6, None),
        (5, 1, -10, 0, 0, 20, [(1, 3.5), (-1, 3.5)], None, 1, 3),       # main -> side: asphalt
        (6, 1, 0, -10, math.pi / 2, 20, [(1, 3.0), (-1, 3.0)], None, 7, 3)])   # brick -> brick: brick
    st = road_paving.road_styles(xodr, [main, side, other], {"r1": [1], "r3": [3], "r7": [7]})
    assert st[1][0] is None and st[3][0] == "clinker" and st[7][0] == "clinker"
    assert st[5][0] is None and st[6][0] == "clinker"
    reg = road_paving.lane_regions(xodr, [main, side, other], 0, {"r1": [1], "r3": [3], "r7": [7]}, st)["clinker"]
    assert reg.contains(Point(0, 12)) and reg.contains(Point(0, 40))        # the side street's mouth and body
    assert not reg.contains(Point(-5, 0)) and not reg.contains(Point(-15, 0))   # asphalt wins where lanes overlap


def test_a_square_without_lanes_keeps_its_osm_paving(tmp_path):
    # road mesh no OpenDRIVE lane reaches (a paved square, a parking area) keeps the OSM regions (Delft's Markt)
    from shapely.geometry import LineString, Point
    main = {"id": 1, "line": LineString([(-50, 0), (50, 0)]), "style": None, "rank": 5, "half": 3.8, "layer": 0}
    sq = {"id": 9, "line": LineString([(-20, 30), (20, 30)]), "style": "clinker", "rank": 1, "half": 6.0, "layer": 0}
    xodr = _xodr(tmp_path, [(1, -1, -50, 0, 0, 100, [(1, 3.5), (-1, 3.5)], "r1", None, None)])
    reg = road_paving.lane_regions(xodr, [main, sq], 0, {"r1": [1]})["clinker"]
    assert reg.contains(Point(0, 30)) and reg.contains(Point(0, 25))
    assert not reg.contains(Point(0, 2))


def test_a_junction_corner_without_lanes_goes_with_its_nearest_lane(tmp_path):
    # a junction of two brick streets: the corner the connecting lanes leave open is brick, not asphalt (Delft j946)
    import math
    from shapely.geometry import LineString, Point
    a = {"id": 1, "line": LineString([(-60, 0), (-10, 0)]), "style": "clinker", "rank": 4, "half": 3.0, "layer": 0}
    b = {"id": 2, "line": LineString([(0, 10), (0, 60)]), "style": "clinker", "rank": 4, "half": 3.0, "layer": 0}
    xodr = _xodr(tmp_path, [(1, -1, -60, 0, 0, 50, [(1, 3.0), (-1, 3.0)], "r1", None, 3),
                            (2, -1, 0, 10, math.pi / 2, 50, [(1, 3.0), (-1, 3.0)], "r2", 3, None),
                            (3, 1, -10, 0, math.pi / 4, 14.2, [(1, 3.0), (-1, 3.0)], None, 1, 2),
                            (4, 1, -10, -3, 0, 13, [(-1, 0.5)], None, 1, 2)])
    reg = road_paving.lane_regions(xodr, [a, b], 0, {"r1": [1], "r2": [2]})["clinker"]
    assert reg.contains(Point(-1, -1.5))       # inside the junction's outline, beyond the lanes' reach


def test_a_road_built_from_ways_of_different_surfaces_is_paved_stretch_by_stretch(tmp_path):
    # one model road often joins several OSM ways (Helsinki's Aleksanterinkatu: sett and pavers; Amsterdam's
    # Herengracht: asphalt and klinkers): each stretch takes its own way's surface, a junction its end's
    from shapely.geometry import LineString, Point
    w1 = {"id": 1, "line": LineString([(-50, 0), (0, 0)]), "style": None, "rank": 3, "half": 3.2, "layer": 0}
    w2 = {"id": 2, "line": LineString([(0, 0), (50, 0)]), "style": "clinker", "rank": 3, "half": 3.2, "layer": 0}
    w3 = {"id": 3, "line": LineString([(70, 0), (120, 0)]), "style": "clinker", "rank": 3, "half": 3.2, "layer": 0}
    xodr = _xodr(tmp_path, [(1, -1, -50, 0, 0, 100, [(1, 3.0), (-1, 3.0)], "r1", None, 5),
                            (3, -1, 70, 0, 0, 50, [(1, 3.0), (-1, 3.0)], "r3", 5, None),
                            (5, 1, 50, 0, 0, 20, [(1, 3.0), (-1, 3.0)], None, 1, 3)])
    ways = {"r1": [1, 2], "r3": [3]}
    st = road_paving.road_styles(xodr, [w1, w2, w3], ways)
    assert st[1][0] is None and [x[2] for x in st[1][2]] == [None, "clinker"]
    assert st[5][0] == "clinker"                        # r1 ends brick, r3 is brick: the connection is brick
    reg = road_paving.lane_regions(xodr, [w1, w2, w3], 0, ways, st)["clinker"]
    assert reg.contains(Point(25, 1)) and reg.contains(Point(60, -1))
    assert not reg.contains(Point(-25, 1)) and not reg.contains(Point(-3, 0))


def test_an_asphalt_way_folded_into_a_paved_road_keeps_its_carriageway(tmp_path):
    # Amsterdam's Damrak: the model built one klinker road over the busway in its middle (no road of its own); the
    # busway stays asphalt. An asphalt way beside the road (outside its lanes) changes nothing.
    from shapely.geometry import LineString, Point
    dam = {"id": 1, "line": LineString([(-50, 0), (50, 0)]), "style": "clinker", "rank": 4, "half": 3.8, "layer": 0}
    bus = {"id": 2, "line": LineString([(-50, 0.5), (50, 0.5)]), "style": None, "rank": 2, "half": 3.2, "layer": 0}
    svc = {"id": 3, "line": LineString([(-50, 14), (50, 14)]), "style": None, "rank": 2, "half": 2.8, "layer": 0}
    xodr = _xodr(tmp_path, [(1, -1, -50, 0, 0, 100, [(2, 4.0), (1, 4.0), (-1, 4.0), (-2, 4.0)], "r1", None, None)])
    reg = road_paving.lane_regions(xodr, [dam, bus, svc], 0, {"r1": [1]})["clinker"]
    assert not reg.contains(Point(0, 1)) and not reg.contains(Point(0, -2))
    assert reg.contains(Point(0, 6)) and reg.contains(Point(0, -6)) and reg.contains(Point(0, 9.2))


def test_the_main_roads_connecting_lanes_do_not_take_a_brick_mouth(tmp_path):
    # a junction's asphalt connecting lane reaching over the end of a brick side street leaves the mouth brick
    import math
    from shapely.geometry import LineString, Point
    main = {"id": 1, "line": LineString([(-50, 0), (50, 0)]), "style": None, "rank": 5, "half": 3.8, "layer": 0}
    side = {"id": 3, "line": LineString([(0, 4), (0, 60)]), "style": "sett", "rank": 4, "half": 3.2, "layer": 0}
    xodr = _xodr(tmp_path, [(1, -1, -50, 0, 0, 40, [(1, 3.5), (-1, 3.5)], "r1", None, 5),
                            (3, -1, 0, 4, math.pi / 2, 56, [(1, 3.0), (-1, 3.0)], "r3", 5, None),
                            (5, 1, -10, 0, 0, 20, [(1, 6.0), (-1, 3.5)], None, 1, 3)])   # its left lane reaches y = 6
    reg = road_paving.lane_regions(xodr, [main, side], 0, {"r1": [1], "r3": [3]})["sett"]
    assert reg.contains(Point(0, 5.5)) and not reg.contains(Point(-5, 1))


def test_bgt_decides_first_where_it_covers_the_lanes(tmp_path):
    """NL (real74 2026-12-23): BGT's surface wins on every SEG_M stretch whose lanes its road parts cover at least half;
    open without a finer type keeps OSM's open material, else the Dutch brick; elsewhere OSM decides."""
    from shapely.geometry import box
    xodr = _xodr(tmp_path, [(1, -1, -50, 0, 0, 100, [(1, 3.0), (-1, 3.0)], "r1", None, None),
                            (2, -1, -50, 20, 0, 100, [(1, 3.0), (-1, 3.0)], "r2", None, None),
                            (3, -1, -50, 40, 0, 100, [(1, 3.0), (-1, 3.0)], "r3", None, None),
                            (4, -1, -50, 60, 0, 100, [(1, 3.0), (-1, 3.0)], "r4", None, None)])
    styles = {1: (None, 0, None), 2: ("clinker", 0, None), 3: ("sett", 0, None), 4: (None, 0, None)}
    bgt = [(box(-50, -4, 0, 4), "open verharding", None, 0),                 # road 1: west half paved, no finer type
           (box(-50, 16, 50, 24), "gesloten verharding", None, 0),           # road 2: asphalt in BGT
           (box(-50, 36, 50, 44), "open verharding", None, 0),               # road 3: open, OSM says sett
           (box(-50, 56, 50, 64), "open verharding", "betonstraatstenen", 0),  # road 4: concrete blocks
           (box(-50, 56, 50, 64), "open verharding", "gebakken klinkers", 1)]  # another level: ignored
    out, rep = road_paving.bgt_stretch_styles(xodr, styles, bgt)
    st1, _, segs1 = out[1]
    assert st1 is None and segs1[0][2] == "clinker" and abs(segs1[0][1] - 50) <= 2.1 and segs1[-1][2] is None
    assert out[2][0] is None and out[2][2] is None
    assert out[3][0] == "sett" and out[4][0] == "pavers"
    assert rep["bgt_m"] > 340 and 40 <= rep["osm_m"] <= 52 and rep["changed_m"] > 140


def test_bgt_under_half_the_lanes_leaves_osm(tmp_path):
    from shapely.geometry import box
    xodr = _xodr(tmp_path, [(1, -1, -50, 0, 0, 100, [(1, 3.0), (-1, 3.0)], "r1", None, None)])
    out, rep = road_paving.bgt_stretch_styles(xodr, {1: ("clinker", 0, None)},
                                              [(box(-50, -3, 50, -1), "gesloten verharding", None, 0)])
    assert out[1][0] == "clinker" and rep["bgt_m"] == 0


def test_bgt_pedestrian_areas_count_and_connecting_roads_fill_from_their_bgt_stretches(tmp_path):
    """DelftCentre j109 (net80 2026-12-24): a junction's connecting lanes crossed a brick plaza (BGT voetgangersgebied,
    open verharding) and a passage under a building (no BGT part): no carriageway part covered half the lanes, OSM's
    junction fallback made an asphalt piece. The other road parts count now, and the connecting road's stretches
    nothing decides take its nearest BGT-decided stretch; an ordinary road there keeps OSM's surface."""
    from shapely.geometry import box
    xodr = _xodr(tmp_path, [(1, 5, -50, 0, 0, 100, [(1, 3.0), (-1, 3.0)], None, None, None),    # connecting road
                            (2, -1, -50, 20, 0, 100, [(1, 3.0), (-1, 3.0)], "r2", None, None)])  # ordinary road
    styles = {1: (None, 0, None), 2: (None, 0, None)}
    bgt = [(box(-50, -4, -30, 4), "open verharding", "gebakken klinkers", 0),        # carriageway, west end
           (box(-50, 16, -30, 24), "open verharding", "gebakken klinkers", 0)]
    others = [(box(-30, -4, 0, 4), "open verharding", None, 0),                        # plaza; 0..50: passage, nothing
              (box(-30, 16, 0, 24), "open verharding", None, 0)]
    out, rep = road_paving.bgt_stretch_styles(xodr, styles, bgt)                       # carriageway parts only
    assert out[1][0] == "clinker" and 75 <= rep["filled_m"] <= 82                        # filled from its west end
    assert out[2][2][-1][2] is None and out[2][2][0][1] <= 22                            # ordinary road: OSM after 20 m
    out, rep = road_paving.bgt_stretch_styles(xodr, styles, bgt, others)
    assert out[1][0] == "clinker" and out[1][2] is None                                 # all of it brick
    st2, _, segs2 = out[2]
    assert segs2[0][2] == "clinker" and abs(segs2[0][1] - 50) <= 2.1 and segs2[-1][2] is None   # OSM beyond the BGT
    assert 45 <= rep["filled_m"] <= 52
    # the carriageway parts still win where they cover enough: closed carriageway under an open footway stays asphalt
    out, _ = road_paving.bgt_stretch_styles(xodr, styles, [(box(-50, -4, 50, 4), "gesloten verharding", None, 0)],
                                            [(box(-50, -4, 50, 4), "open verharding", None, 0)])
    assert out[1][0] is None and out[1][2] is None


def test_bgt_others_reads_the_junction_cache(tmp_path):
    import json as _json
    man = {"geo_reference": "+proj=tmerc +lat_0=52.0 +lon_0=4.36 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs"}
    assert road_paving.bgt_others(man, tmp_path) == []
    sq = {"type": "Polygon", "coordinates": [[[84000, 447000], [84010, 447000], [84010, 447010], [84000, 447010], [84000, 447000]]]}
    parts = [{"c": "wegdeel", "f": "voetgangersgebied", "s": "open verharding", "h": 0, "g": sq},
             {"c": "wegdeel", "f": "rijbaan lokale weg", "s": "open verharding", "h": 0, "g": sq},     # a carriageway: bgt_roads'
             {"c": "wegdeel", "f": "voetpad", "s": "onverhard", "h": 0, "g": sq},                     # unknown surface
             {"c": "begroeidterreindeel", "f": "", "s": "grasland overig", "h": 0, "g": sq}]
    (tmp_path / road_paving.JUNCTION_CACHE).write_text(_json.dumps({"crs": "EPSG:28992", "parts": parts}))
    got = road_paving.bgt_others(man, tmp_path)
    assert len(got) == 1 and got[0][1] == "open verharding" and got[0][2] is None and abs(got[0][0].area - 100) < 2


def test_only_dutch_twins_read_the_bgt(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(road_paving, "bgt_roads", lambda *a, **k: calls.append(a) or [])
    x = tmp_path / "T.xodr"
    x.write_text("<OpenDRIVE/>")
    for region in ("CH", "ES", "FI", "JP", "US", "", None):
        assert road_paving.bgt_for(region, {}, tmp_path, x) is None
    assert road_paving.bgt_for("NL", {}, tmp_path, None) is None and not calls
    assert road_paving.bgt_for("nl", {}, tmp_path, x) == [] and len(calls) == 1
