"""Kerb parking where OSM says nothing (``LaneRules.kerb_parking``): in regions where parked cars line residential
and minor streets (the European profiles), an untagged street canyon of such a class gets parking lanes from its
leftover width and, for one lane (both with room), from its sidewalks down to ``sidewalk.min_width``; explicit
parking tags (also ``no``) win; Japan and the other classes keep their cross sections. Synthetic OSM, no network.

    +------------------------- building ---------------------------+   face at y = +h
    ======================= the street (y = 0) ======================
    +------------------------- building ---------------------------+   face at y = -h
"""
from __future__ import annotations

import pytest

from twinmodel import profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import parse_osm
from twinmodel.lanegraph import build_lanegraph

ORIGIN = (40.9650, -5.6640)        # Salamanca (any place: the profile is chosen by the test)
_frame = LocalFrame(*ORIGIN)


def _wgs(x: float, y: float) -> tuple[float, float]:
    lon, lat = _frame.to_wgs84(x, y)
    return float(lat), float(lon)


_s, _w = _wgs(-200.0, -100.0)
_n, _e = _wgs(200.0, 100.0)
BBOX = (_s, _w, _n, _e)


PAD = profiles.EU_DENSE.streetspace.building_pad_m     # the faces are measured this far off the footprints


def _osm(half: float, tags: dict):
    """A 240 m street between two building rows whose faces are `half` m from its centre line."""
    half += PAD
    elements, ids = [], {}

    def node(x, y):                      # one node per point: a building ring closes on its first node
        if (x, y) not in ids:
            lat, lon = _wgs(x, y)
            ids[(x, y)] = len(ids) + 1
            elements.append({"type": "node", "id": ids[(x, y)], "lat": lat, "lon": lon})
        return ids[(x, y)]

    def way(wid, pts, t):
        elements.append({"type": "way", "id": wid, "nodes": [node(x, y) for x, y in pts], "tags": t})

    way(100, [(-120.0, 0.0), (-40.0, 0.0), (40.0, 0.0), (120.0, 0.0)], {"name": "Calle Test", **tags})
    for wid, y0, y1 in ((400, half, half + 15.0), (401, -half - 15.0, -half)):
        way(wid, [(-130.0, y0), (130.0, y0), (130.0, y1), (-130.0, y1), (-130.0, y0)],
            {"building": "apartments", "building:levels": "5"})
    return parse_osm({"elements": elements})


def _street(half: float, tags: dict, profile: str = "eu_dense"):
    with profiles.use(profile):
        m = build_lanegraph(_osm(half, tags), _frame, BBOX, name="kerb")
    roads = [r for r in m.roads if r.junction_id is None and r.tags.get("cross_section_source") == "buildings"]
    assert roads, "the street must be a canyon"
    return max(roads, key=lambda r: r.length)


def _types(r):
    return [(l.id, l.type) for l in sorted(r.lanes, key=lambda l: l.id)]


def _parking(r):
    return sorted((l for l in r.lanes if l.type == "parking"), key=lambda l: l.id)


def test_eu_profiles_have_the_rule_japan_does_not():
    assert {"residential", "unclassified", "tertiary"} <= profiles.EU_DENSE.lane.kerb_parking
    assert profiles.NL_URBAN.lane.kerb_parking == profiles.EU_DENSE.lane.kerb_parking
    assert profiles.JP_URBAN.lane.kerb_parking == frozenset()
    assert profiles.US_URBAN.lane.kerb_parking == frozenset()      # (their class defaults carry parking lanes)


def test_untagged_two_way_residential_gets_parking_on_the_kerb_side():
    # 12 m between the faces: 2 x 2.5 m sidewalks and 2 x 3.5 m lanes before; now one 2.0 m parking lane on the
    # right (right-hand traffic) and 1.5 m sidewalks (sidewalk.min_width)
    r = _street(6.0, {"highway": "residential"})
    park = _parking(r)
    assert len(park) == 1 and park[0].id < 0 and 2.0 - 1e-6 <= park[0].width <= 2.5
    assert park[0].tags.get("parking_source") == "kerb_norm" and r.tags["kerb_parking_norm"] == "right"
    drv = [l for l in r.lanes if l.type == "driving"]
    assert len(drv) == 2 and all(abs(l.width - 3.5) < 1e-6 for l in drv)
    assert all(l.width >= profiles.EU_DENSE.sidewalk.min_width - 1e-6 for l in r.lanes if l.type == "sidewalk")
    # the carriageway still fits between the faces with its sidewalks
    sw = sum(l.width for l in r.lanes if l.type == "sidewalk")
    assert r.width_left() + r.width_right() + sw <= 12.0 + 0.05


def test_wide_untagged_street_gets_both_sides():
    r = _street(8.0, {"highway": "residential"})       # 16 m between the faces
    assert [l.id > 0 for l in _parking(r)] == [False, True] and r.tags["kerb_parking_norm"] == "both"


def test_untagged_oneway_gets_its_right_side():
    r = _street(5.0, {"highway": "residential", "oneway": "yes"})     # 10 m: one lane, one parking lane
    park = _parking(r)
    assert len(park) == 1 and [l.type for l in r.lanes].count("driving") == 1


@pytest.mark.parametrize("tags", [{"parking:both": "no"}, {"parking:right": "no_stopping"},
                                  {"parking:lane:both": "no_parking"}])
def test_explicit_no_parking_wins(tags):
    r = _street(6.0, {"highway": "residential", **tags})
    assert _parking(r) == [] and "kerb_parking_norm" not in r.tags


def test_other_classes_and_japan_keep_their_cross_section():
    for hw in ("primary", "secondary", "living_street"):
        assert _parking(_street(6.0, {"highway": hw})) == []
    jp = _street(6.0, {"highway": "residential"}, profile="jp_urban")
    assert _parking(jp) == [] and "kerb_parking_norm" not in jp.tags


def test_narrow_canyon_has_no_room():
    # 9 m between the faces: 2 x 3.5 m lanes leave 2 m for two 1.5 m sidewalks: no parking lane
    r = _street(4.5, {"highway": "residential"})
    assert _parking(r) == []


def test_nl_urban_has_it_too():
    r = _street(6.0, {"highway": "unclassified"}, profile="nl_urban")
    assert len(_parking(r)) == 1
