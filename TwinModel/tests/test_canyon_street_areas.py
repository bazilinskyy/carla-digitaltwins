"""Street canyons and an official street-surface map (lanegraph._kerb_cycle_sides, twinmodel.ingest.street_areas):
where the map (NL: the BGT wegdeel) has a cycle path as the strip next to the pavement, the canyon's leftover on that
side becomes a biking lane instead of a parking lane, also when the map and the OSM street are a few metres apart
(Eindhoven: 2-3 m); a row of parking bays there keeps the parking. And where the street's own tags say
``cycleway=track``, the leftover parking lies between the traffic and the track, not on top of it. Before,
EhvCentre's twin had 1,135 m2 of parking lanes on the BGT's fietspaden that no OSM way showed (coupled-carla r74k:
93 of the 152 parked cars on cycle paths). Synthetic OSM and areas, no network; the street as
tests/test_canyon_cycle_tracks.py (20 m between the faces, centre line y = 0).
"""
from __future__ import annotations

import pytest
from shapely.geometry import box

from twinmodel import profiles, regions
from twinmodel.ingest import street_areas
from twinmodel.lanegraph import build_lanegraph

from tests.test_canyon_cycle_tracks import BBOX, _frame, _of, _osm, _street


def _street_with(areas, tags=None, half=10.0):
    with profiles.use("nl_urban"):
        m = build_lanegraph(_osm(half, tags or {"highway": "residential"}), _frame, BBOX, name="areas",
                            street_areas=areas)
    roads = [r for r in m.roads if r.junction_id is None and r.tags.get("cross_section_source") == "buildings"]
    assert roads, "the street must be a canyon"
    return max(roads, key=lambda r: r.length), m


def _band(y0, y1, kind, dy=0.0, x0=-125.0, x1=125.0):
    return (box(x0, y0 + dy, x1, y1 + dy), kind)


def _layout(dy=0.0, left="cycle", right="cycle"):
    """The real street: carriageway |y| < 3, the strip 3..5 m out on each side (cycle path or other), pavement to
    the faces; all shifted by dy across the street (the OSM/BGT offset)."""
    return [_band(-3.0, 3.0, "carriageway", dy),
            _band(3.0, 5.0, left, dy), _band(5.0, 10.0, "pedestrian", dy),
            _band(-5.0, -3.0, right, dy), _band(-10.0, -5.0, "pedestrian", dy)]


def test_no_areas_and_empty_areas_change_nothing():
    plain = _street(10.0, {"highway": "residential"})
    for areas in (None, []):
        r, _ = _street_with(areas)
        assert [(l.type, round(l.width, 3)) for l in r.lanes] == [(l.type, round(l.width, 3)) for l in plain.lanes]
        assert "cycle_track_area" not in r.tags


def test_cycle_paths_next_to_the_pavement_take_the_leftover():
    plain = _street(10.0, {"highway": "residential"})
    r, m = _street_with(_layout())
    bikes = _of(r, "biking")
    assert _of(r, "parking") == [] and len(bikes) == 2 and r.tags["cycle_track_area"] == "both"
    assert all(l.tags["cycle_source"] == "street_area" and l.tags["cycleway"] == "track" for l in bikes)
    # the widths are the map's (floor79): pavement 5 m, cycle path 2 m, a 6 m carriageway of two 3 m lanes
    assert [round(l.width, 3) for l in r.lanes] == [5.0, 2.0, 3.0, 3.0, 2.0, 5.0]
    assert r.tags["carriageway_source"] == "street_area" and r.tags["street_area_carriageway_m"] == 6.0
    for side in (r.lanes_left(), r.lanes_right()):
        assert [l.type for l in side][-2:] == ["biking", "sidewalk"]
    assert m.metadata["lanegraph"]["canyon_cycle_areas"] == 2


@pytest.mark.parametrize("dy", [-3.0, -2.5, 2.5, 3.0])
def test_the_map_a_few_metres_off_the_osm_street_still_matches(dy):
    # Eindhoven: the OSM-based street lies 2-3 m off the BGT; the order of the strips, not their place, counts
    r, _ = _street_with(_layout(dy))
    assert _of(r, "parking") == [] and r.tags["cycle_track_area"] == "both"


def test_one_cycle_path_keeps_parking_on_the_other_side():
    r, _ = _street_with(_layout(left="parking"))
    assert [l.id > 0 for l in _of(r, "biking")] == [False]
    assert [l.id > 0 for l in _of(r, "parking")] == [True]
    assert r.tags["cycle_track_area"] == "right"


def test_parking_bays_between_the_cycle_path_and_the_pavement_stay_parking():
    # the BGT draws a row of bays as separate parkeervlakken with pavement between them: the strip next to the
    # pavement is parking at most samples, the cycle path only at the gaps
    areas = [_band(-3.0, 3.0, "carriageway"), _band(3.0, 5.0, "cycle"), _band(5.0, 10.0, "pedestrian"),
             _band(-5.0, -3.0, "cycle"), _band(-10.0, -7.0, "pedestrian")]
    x = -125.0
    while x < 125.0:
        areas += [_band(-7.0, -5.0, "parking", x0=x, x1=x + 10.0), _band(-7.0, -5.0, "pedestrian", x0=x + 10.0,
                                                                         x1=x + 12.0)]
        x += 12.0
    r, _ = _street_with(areas)
    assert [l.id > 0 for l in _of(r, "parking")] == [False]
    assert [l.id > 0 for l in _of(r, "biking")] == [True]


def test_a_cycle_path_across_the_street_or_beyond_the_faces_is_none():
    areas = [_band(-3.0, 3.0, "carriageway"), _band(3.0, 10.0, "pedestrian"), _band(-10.0, -3.0, "pedestrian"),
             (box(-2.0, -10.0, 2.0, 10.0), "cycle"),                  # a crossing
             _band(14.0, 17.0, "cycle"), _band(-17.0, -14.0, "cycle")]  # behind the buildings
    r, _ = _street_with(areas)
    # no cycle path along the street; and the map draws no parking strip beside its 6 m carriageway, so none
    # (floor79: before, the canyon's estimated leftover became two parking lanes)
    assert _of(r, "biking") == [] and _of(r, "parking") == []
    assert abs(r.width_left(("driving",)) + r.width_right(("driving",)) - 6.0) < 1e-6


def test_a_tagged_cycle_lane_and_the_map_cycle_path_are_one_lane():
    # cycleway:right=lane on the street's way and a BGT fietspad beside the pavement: no parking lane on that side,
    # the biking lane takes the leftover (one cycle path, not two lanes)
    r, _ = _street_with(_layout(left="parking"), {"highway": "residential", "cycleway:right": "lane"})
    right = r.lanes_right()
    assert [l.type for l in right] == ["driving", "biking", "sidewalk"]
    assert right[1].tags["cycle_source"] == "street_area"
    assert abs(right[1].width - 2.0) < 1e-6       # the map's 2 m fietspad (floor79: widths from the map)
    assert [l.id > 0 for l in _of(r, "parking")] == [True]


def test_a_tagged_track_has_the_parking_inside_it():
    # cycleway:right=track: a track beside the pavement; the leftover parking lies between it and the traffic
    r, m = _street_with(None, {"highway": "residential", "cycleway:right": "track"})
    assert [l.type for l in r.lanes_right()] == ["driving", "parking", "biking", "sidewalk"]
    assert r.tags["parking_inside_track"] == "right"
    assert m.metadata["lanegraph"]["canyon_parking_inside_track"] == 1
    # a lane (painted on the carriageway) keeps the parking outside it, as before
    r, _ = _street_with(None, {"highway": "residential", "cycleway:right": "lane"})
    assert [l.type for l in r.lanes_right()] == ["driving", "biking", "parking", "sidewalk"]


def test_bgt_kinds():
    k = street_areas.bgt_kind
    assert k({"functie": "fietspad", "relatieve_hoogteligging": 0}) == "cycle"
    assert k({"functie": "voetpad op trap"}) == "pedestrian" and k({"functie": "voetgangersgebied"}) == "pedestrian"
    assert k({"functie": "parkeervlak"}) == "parking" and k({"functie": "rijbaan lokale weg"}) == "carriageway"
    assert k({"functie": "inrit"}) == "other"
    assert k({"functie": "fietspad", "relatieve_hoogteligging": 1}) is None          # a bridge
    assert k({"functie": "fietspad", "eind_registratie": "2020-01-01"}) is None      # ended


def test_the_source_is_the_bgt_in_the_netherlands_only():
    ehv = (51.436, 5.470, 51.450, 5.493)
    assert street_areas.source_for("NL", ehv) == "NL"
    assert street_areas.source_for(None, ehv) == "NL"                          # country unknown, inside NL's box
    assert street_areas.source_for(None, (40.96, -5.67, 40.97, -5.66)) is None   # Salamanca
    assert street_areas.source_for("ES", ehv) is None
    assert street_areas.source_for(None, (40.96, -5.67, 40.97, -5.66), profile_name="nl_urban") == "NL"


def test_a_failed_fetch_is_no_areas(monkeypatch, tmp_path):
    def boom(*a, **kw):
        raise OSError("offline")
    monkeypatch.setitem(street_areas.SOURCES, "NL", ("bgt_wegdeel", boom))
    areas, rec = street_areas.fetch("NL", (51.436, 5.470, 51.450, 5.493), _frame, tmp_path)
    assert areas is None and rec["source"] is None and "offline" in rec["error"]
    areas, rec = street_areas.fetch("JP", (35.65, 139.69, 35.66, 139.71), _frame, tmp_path)
    assert areas is None and rec == {"source": None}


def test_the_bgt_is_credited():
    rep = {"build": {"street_areas": {"source": "bgt_wegdeel", "parts": 10}}}
    assert "bgt_wegdeel" in regions.used_sources(rep, {})
    assert "BGT wegdeel" in regions.attribution_text("T", rep, {})
    assert "bgt_wegdeel" not in regions.used_sources({"build": {"street_areas": {"source": None}}}, {})
