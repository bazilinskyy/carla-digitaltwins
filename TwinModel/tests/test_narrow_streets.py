"""Narrow streets keep their real width (floor79, Pavlo 2026-12-21 "do all"): Delft's historic streets had 2 x 3.3 m
lanes plus 2 x 1.5 m sidewalks (9.6 m) between facades 2.6-4.3 m apart, because the 3.3 m taper floor
(LaneRules.min_width) held every lane. Now a narrow minor street (LaneRules.narrow_classes) goes down to
LaneRules.narrow_floor (2.25 m: two cars pass at walking pace on 4.5 m) where its real width says so: the building
faces (narrower sidewalks, then a shared surface without raised sidewalks), the official street-surface map's
carriageway (NL: the BGT rijbaan, kerb to kerb), or OSM ``width``. Every other class keeps min_width. Synthetic OSM and
areas, no network; the street layout of tests/test_canyon_cycle_tracks.py.
"""
from __future__ import annotations

import pytest
from shapely.geometry import box

from twinmodel import profiles
from twinmodel.ingest.osm import parse_osm
from twinmodel.lanegraph import build_lanegraph, lanes_for_way, _lane_floor

from tests.test_canyon_cycle_tracks import BBOX, PAD, _frame, _of, _osm, _street, _wgs

NL = profiles.NL_URBAN


def _cross(r):
    return r.width_left() + r.width_right()


def _drv(r):
    return [l.width for l in r.lanes if l.type == "driving"]


@pytest.mark.parametrize("half", [1.8, 2.0, 2.4])
def test_a_historic_two_way_alley_is_a_shared_surface_at_the_narrow_floor(half):
    # Vijverstraat 3.5 m, Cellebroerstraat 4.3 m: no room for lanes plus sidewalks -> one shared surface
    r = _street(half, {"highway": "residential"})
    assert r.tags["narrow_street"] == "shared" and _of(r, "sidewalk") == []
    assert all(w >= NL.lane.narrow_floor - 1e-9 for w in _drv(r))
    assert _cross(r) <= max(2 * half, 2 * NL.lane.narrow_floor) + 1e-6      # was 9.6 m
    assert _of(r, "parking") == []


def test_a_one_way_alley_is_as_wide_as_its_faces():
    r = _street(1.9, {"highway": "living_street", "oneway": "yes"})           # Delft's Singelstraat: 3.3 m
    assert r.tags["narrow_street"] == "shared" and _of(r, "sidewalk") == []
    assert _drv(r) == [pytest.approx(3.8, abs=0.01)]                          # was 3.3 m + 2 x 1.5 m sidewalks


def test_a_narrow_street_narrows_its_sidewalks_before_its_lanes():
    # 7 m between the faces: 2 x 3.5 m lanes + 2 x 1.5 m sidewalks do not fit; sidewalks 1 m, lanes 2.5 m
    r = _street(3.5, {"highway": "residential"})
    assert r.tags["narrow_street"] == "narrow"
    assert [round(l.width, 2) for l in _of(r, "sidewalk")] == [NL.sidewalk.narrow_min] * 2
    assert _drv(r) == [pytest.approx(2.5, abs=0.01)] * 2
    assert _cross(r) + 2 * NL.sidewalk.narrow_min <= 7.0 + 1e-6


def test_a_street_with_room_keeps_the_normal_cross_section():
    r = _street(10.0, {"highway": "residential"})
    assert "narrow_street" not in r.tags and min(_drv(r)) >= NL.lane.min_width - 1e-9


def test_through_roads_keep_the_taper_floor():
    r = _street(2.0, {"highway": "tertiary"})
    assert "narrow_street" not in r.tags and min(_drv(r)) >= NL.lane.min_width - 1e-9
    assert _lane_floor("tertiary") == NL.lane.min_width and _lane_floor("residential") == NL.lane.narrow_floor


def test_a_building_over_the_road_is_no_street_width():
    # faces closer than _NARROW_MIN_STREET_M: a passage under a building, not a 1.6 m street
    r = _street(0.8, {"highway": "residential"})
    assert r.tags.get("narrow_street") is None


def test_the_us_profiles_have_no_narrow_regime():
    r = _street(2.0, {"highway": "residential"}, profile="us_urban")
    assert r.tags.get("narrow_street") is None
    assert min(_drv(r)) >= profiles.US_URBAN.lane.min_width - 1e-9


def test_an_osm_width_tag_narrows_a_minor_street_to_its_floor():
    with profiles.use("nl_urban"):
        lanes = lanes_for_way({"highway": "residential", "width": "4"}, "residential").lanes
        assert [l.width for l in lanes if l.type == "driving"] == [NL.lane.narrow_floor] * 2   # 4 m: at the floor
        lanes = lanes_for_way({"highway": "residential", "width": "5.4"}, "residential").lanes
        assert [l.width for l in lanes if l.type == "driving"] == [pytest.approx(2.7)] * 2
        lanes = lanes_for_way({"highway": "secondary", "width": "5"}, "secondary").lanes
        assert min(l.width for l in lanes if l.type == "driving") >= NL.lane.min_width - 1e-9


def _band(y0, y1, kind, x0=-125.0, x1=125.0):
    return (box(x0, y0, x1, y1), kind)


def test_the_map_carriageway_sets_a_canyon_street_kerb_to_kerb():
    # BGT: a 3.6 m rijbaan in a 16 m canyon (Delft's Bagijnestraat): 2 x 2.25 m lanes at the floor, no parking lanes,
    # the pavements reach the faces (was 2 x 3.5 m lanes + 2 x 2.5 m parking)
    areas = [_band(-1.8, 1.8, "carriageway"), _band(1.8, 8.0, "pedestrian"), _band(-8.0, -1.8, "pedestrian")]
    with profiles.use("nl_urban"):
        m = build_lanegraph(_osm(8.0, {"highway": "residential"}), _frame, BBOX, name="t", street_areas=areas)
    r = max((r for r in m.roads if r.junction_id is None), key=lambda r: r.length)
    assert r.tags["narrow_street"] == "street_area" and r.tags["street_area_carriageway_m"] == pytest.approx(3.6)
    assert _drv(r) == [NL.lane.narrow_floor] * 2 and _of(r, "parking") == []
    assert sum(l.width for l in _of(r, "sidewalk")) == pytest.approx(16.0 - 4.5, abs=0.05)


def _open_road(tags):
    """A 240 m street without buildings (no canyon)."""
    elements, ids = [], {}

    def node(x, y):
        lat, lon = _wgs(x, y)
        ids[(x, y)] = len(ids) + 1
        elements.append({"type": "node", "id": ids[(x, y)], "lat": lat, "lon": lon})
        return ids[(x, y)]
    elements.append({"type": "way", "id": 100, "tags": {"name": "Open", **tags},
                     "nodes": [node(-120.0, 0.0), node(-40.0, 0.0), node(40.0, 0.0), node(120.0, 0.0)]})
    return parse_osm({"elements": elements})


@pytest.mark.parametrize("hw,width,expect", [("residential", 3.6, [2.25, 2.25]), ("residential", 5.6, [2.8, 2.8]),
                                             ("living_street", 3.0, [2.25, 2.25]), ("secondary", 5.0, [3.3, 3.3])])
def test_outside_the_canyons_the_map_carriageway_narrows_the_lanes(hw, width, expect):
    areas = [_band(-width / 2, width / 2, "carriageway"), _band(width / 2, 9.0, "pedestrian"),
             _band(-9.0, -width / 2, "pedestrian")]
    with profiles.use("nl_urban"):
        m = build_lanegraph(_open_road({"highway": hw}), _frame, BBOX, name="t", street_areas=areas)
    r = max((r for r in m.roads if r.junction_id is None), key=lambda r: r.length)
    assert _drv(r) == [pytest.approx(w, abs=0.01) for w in expect]
    assert r.tags["carriageway_source"] == "street_area"
    assert m.metadata["lanegraph"]["street_area_narrowed_roads"] >= 1


def test_a_map_as_wide_as_the_lanes_or_a_cycle_path_beside_them_changes_nothing():
    for areas in ([_band(-3.5, 3.5, "carriageway")],
                  [_band(-2.0, 2.0, "carriageway"), _band(2.0, 4.0, "cycle"), _band(-4.0, -2.0, "cycle")]):
        with profiles.use("nl_urban"):
            m = build_lanegraph(_open_road({"highway": "residential"}), _frame, BBOX, name="t", street_areas=areas)
        r = max((r for r in m.roads if r.junction_id is None), key=lambda r: r.length)
        assert _drv(r) == [3.5, 3.5] and "carriageway_source" not in r.tags
