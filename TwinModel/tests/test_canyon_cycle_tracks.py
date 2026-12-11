"""Separate cycle tracks in a street canyon (lanegraph._cycle_track_sides): where OSM maps the cycle track beside a
street as a ``highway=cycleway`` way of its own, the canyon's leftover width on that side becomes a biking lane
instead of a parking lane; the widths stay as they were. Before, the leftover between the carriageway and the pavement became a parking
lane right on top of the real track (EhvCentre: 132 parked cars of coupled-carla r74k stood on the BGT's
fietspaden). Synthetic OSM, no network; the street layout as tests/test_kerb_parking.py.

    +------------------------- building ---------------------------+   face at y = +h
    - - - - - - - - - - - - - cycleway (y = +c) - - - - - - - - - - -
    ======================= the street (y = 0) ======================
    - - - - - - - - - - - - - cycleway (y = -c) - - - - - - - - - - -
    +------------------------- building ---------------------------+   face at y = -h
"""
from __future__ import annotations

from twinmodel import profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import parse_osm
from twinmodel.lanegraph import build_lanegraph

ORIGIN = (51.4430, 5.4815)          # Eindhoven
_frame = LocalFrame(*ORIGIN)


def _wgs(x: float, y: float) -> tuple[float, float]:
    lon, lat = _frame.to_wgs84(x, y)
    return float(lat), float(lon)


_s, _w = _wgs(-200.0, -100.0)
_n, _e = _wgs(200.0, 100.0)
BBOX = (_s, _w, _n, _e)
PAD = profiles.NL_URBAN.streetspace.building_pad_m


def _osm(half: float, tags: dict, cycleways=()):
    """A 240 m street between two building rows whose faces are `half` m from its centre line, and cycleways
    [(points, tags)]."""
    half += PAD
    elements, ids = [], {}

    def node(x, y):
        if (x, y) not in ids:
            lat, lon = _wgs(x, y)
            ids[(x, y)] = len(ids) + 1
            elements.append({"type": "node", "id": ids[(x, y)], "lat": lat, "lon": lon})
        return ids[(x, y)]

    def way(wid, pts, t):
        elements.append({"type": "way", "id": wid, "nodes": [node(x, y) for x, y in pts], "tags": t})

    way(100, [(-120.0, 0.0), (-40.0, 0.0), (40.0, 0.0), (120.0, 0.0)], {"name": "Teststraat", **tags})
    for wid, y0, y1 in ((400, half, half + 15.0), (401, -half - 15.0, -half)):
        way(wid, [(-130.0, y0), (130.0, y0), (130.0, y1), (-130.0, y1), (-130.0, y0)],
            {"building": "apartments", "building:levels": "5"})
    for k, (pts, t) in enumerate(cycleways):
        way(200 + k, pts, {"highway": "cycleway", **t})
    return parse_osm({"elements": elements})


def _street(half: float, tags: dict, cycleways=(), profile: str = "nl_urban"):
    with profiles.use(profile):
        m = build_lanegraph(_osm(half, tags, cycleways), _frame, BBOX, name="track")
    roads = [r for r in m.roads if r.junction_id is None and r.tags.get("cross_section_source") == "buildings"]
    assert roads, "the street must be a canyon"
    return max(roads, key=lambda r: r.length)


def _of(r, kind):
    return sorted((l for l in r.lanes if l.type == kind), key=lambda l: l.id)


def _along(y):
    return [(-118.0, y), (-60.0, y), (0.0, y), (60.0, y), (118.0, y)]


def test_without_cycleways_the_leftover_is_parking():
    # 20 m between the faces, a residential two-way street: parking lanes on both sides (the r74k twins' Kruisstraat)
    r = _street(10.0, {"highway": "residential"})
    assert len(_of(r, "parking")) == 2 and _of(r, "biking") == []


def test_cycle_tracks_on_both_sides_take_the_leftover():
    r = _street(10.0, {"highway": "residential"}, [(_along(5.5), {}), (_along(-5.5), {"oneway": "yes"})])
    bikes = _of(r, "biking")
    assert [l.id > 0 for l in bikes] == [False, True]
    lane = profiles.NL_URBAN.lane
    assert all(lane.parking_min - 1e-6 <= l.width <= lane.parking_max + 1e-6 for l in bikes)
    assert all(l.tags.get("cycle_source") == "separate_way" for l in bikes)
    assert _of(r, "parking") == [] and r.tags["cycle_track_separate"] == "both"
    # the track lies outside the carriageway: outermost but for the sidewalk, on each side
    for side in (r.lanes_left(), r.lanes_right()):
        types = [l.type for l in side]
        assert types[-2:] == ["biking", "sidewalk"]


def test_one_track_keeps_parking_on_the_other_side():
    r = _street(10.0, {"highway": "residential"}, [(_along(-5.5), {})])
    assert [l.id > 0 for l in _of(r, "biking")] == [False]
    assert [l.id > 0 for l in _of(r, "parking")] == [True]
    assert r.tags["cycle_track_separate"] == "right"


def test_widths_stay_as_without_the_track():
    plain = _street(10.0, {"highway": "residential"})
    r = _street(10.0, {"highway": "residential"}, [(_along(-5.5), {})])
    assert [round(l.width, 3) for l in r.lanes] == [round(l.width, 3) for l in plain.lanes]


def test_tagged_parking_is_left_as_tagged():
    # parking:right=lane: OSM says what the kerb is; the cycleway beside it adds nothing and takes nothing
    tags = {"highway": "residential", "parking:right": "lane", "parking:right:orientation": "parallel"}
    plain, r = _street(10.0, tags), _street(10.0, tags, [(_along(-6.0), {})])
    assert [l.type for l in r.lanes] == [l.type for l in plain.lanes] and "parking" in [l.type for l in r.lanes]


def test_a_cycleway_that_crosses_or_ends_is_no_track():
    crossing = ([(0.0, -9.0), (0.0, 9.0)], {})                       # across the street
    short = ([(-118.0, -5.5), (-90.0, -5.5)], {})                     # along a tenth of it
    r = _street(10.0, {"highway": "residential"}, [crossing, short])
    assert _of(r, "biking") == [] and len(_of(r, "parking")) == 2


def test_a_cycle_lane_on_the_way_is_kept_as_it_is():
    # cycleway:right=track on the street's own way already gives a biking lane: no second one from the separate way
    r = _street(10.0, {"highway": "residential", "cycleway:right": "track"}, [(_along(-5.5), {})])
    assert len([l for l in _of(r, "biking") if l.id < 0]) == 1
