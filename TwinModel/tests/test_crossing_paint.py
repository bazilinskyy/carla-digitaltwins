"""Crossings painted as OSM maps them (nldetail77): zebra bars only for zebras; two lines of blocks or dashes for
crossing:markings=dots/dashes (Dutch cycle and signalised crossings), a solid line pair for lines, no paint for
no/surface/unmarked; the profile's default for crossings that name no markings."""
import dataclasses

import numpy as np
import pytest
from shapely.geometry import box
from shapely.ops import unary_union

from twinmodel import profiles
from twinmodel.export import ue
from twinmodel.export.ue import EDGE_PATTERNS, crossing_pattern, edge_marks, zebra_stripes


def test_pattern_from_osm_tags():
    eu = profiles.by_name("eu_dense").crossing
    nl = profiles.by_name("nl_urban").crossing
    assert crossing_pattern({"crossing": "uncontrolled", "crossing:markings": "zebra"}, eu) == "zebra"
    assert crossing_pattern({"crossing": "traffic_signals", "crossing:markings": "dots"}, eu) == "dots"
    assert crossing_pattern({"crossing": "traffic_signals", "crossing:markings": "dashes"}, nl) == "dashes"
    assert crossing_pattern({"crossing:markings": "zebra:double"}, eu) == "zebra"
    assert crossing_pattern({"crossing:markings": "ladder:skewed"}, eu) == "zebra"
    assert crossing_pattern({"crossing:markings": "lines:paired"}, eu) == "lines"
    assert crossing_pattern({"crossing:markings": "zebra;dots"}, eu) == "zebra"      # the first known value
    for none in ({"crossing:markings": "no"}, {"crossing:markings": "surface"}, {"crossing": "unmarked"},
                 {"crossing": "traffic_signals", "crossing:markings": "no"}):
        assert crossing_pattern(none, nl) is None
    assert crossing_pattern({"crossing": "zebra"}, eu) == "zebra"
    # nothing about markings: the profile's defaults (zebra everywhere as before; NL signalised: dashes)
    assert crossing_pattern({}, eu) == "zebra" and crossing_pattern(None, eu) == "zebra"
    assert crossing_pattern({"crossing:markings": "yes"}, nl) == "zebra"
    assert crossing_pattern({"crossing": "traffic_signals"}, eu) == "zebra"
    assert crossing_pattern({"crossing": "traffic_signals"}, nl) == "dashes"
    off = dataclasses.replace(eu, untagged_markings="none")
    assert crossing_pattern({}, off) is None


def test_edge_marks_lie_on_both_edges_along_the_walk():
    # a 4 m wide crossing (along x, the road) over a 9 m carriageway (walking along y)
    poly = box(0.0, 0.0, 4.0, 9.0)
    walk = np.array([0.0, 1.0])
    blen, bwid, gap = EDGE_PATTERNS["dots"]
    dots = edge_marks(poly, "dots", along=walk)
    assert dots and all(p.within(poly.buffer(1e-6)) for p in dots)
    xs = sorted({round(p.bounds[0], 3) for p in dots})
    assert xs == [0.0, pytest.approx(4.0 - bwid)]         # two lines, one on each edge
    assert len(dots) == 2 * 9           # 0.5 m blocks, 0.5 m apart, over 9 m: nine a side
    for p in dots:
        x0, y0, x1, y1 = p.bounds
        assert x1 - x0 == pytest.approx(bwid) and y1 - y0 == pytest.approx(blen)
    # dashes: narrower blocks; lines: one solid strip a side; much less paint than a zebra
    dashes = edge_marks(poly, "dashes", along=walk)
    assert max(p.bounds[2] - p.bounds[0] for p in dashes) == pytest.approx(EDGE_PATTERNS["dashes"][1])
    lines = edge_marks(poly, "lines", along=walk)
    assert len(lines) == 2 and all(p.bounds[3] - p.bounds[1] == pytest.approx(9.0) for p in lines)
    zebra = unary_union(zebra_stripes(poly, along=walk)).area
    assert unary_union(dots).area < 0.6 * zebra
    assert edge_marks(poly, "zebra", along=walk) == [] and edge_marks(box(0, 0, 1, 1), "dots") == []


def test_export_counts_patterns(tmp_path):
    from tests import synthetic
    from twinmodel.surfaces import build_surfaces
    m = build_surfaces(synthetic.four_way_junction())
    crossings = [s for s in m.surfaces if s.kind == "crossing"]
    if not crossings:
        pytest.skip("synthetic junction has no crossings")
    sigs = {sg.id: sg for sg in m.signals}
    marked = [sigs[s.tags["signal_id"]] for s in crossings if s.tags.get("signal_id") in sigs]
    if not marked:
        pytest.skip("synthetic crossings carry no signal")
    marked[0].tags = dict(marked[0].tags or {}, **{"crossing:markings": "no"})
    man = ue.export_ue(m, tmp_path / "ue", name="t", tile_m=0.0, buildings=False)
    paint = man["stats"]["crossing_paint"]
    assert paint.get("none", 0) >= 1 and sum(paint.values()) == len(crossings)
