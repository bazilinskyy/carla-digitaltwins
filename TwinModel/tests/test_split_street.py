"""A street split around an island for one block: two one-way carriageways (2 lanes one way, 1 lane the other) between
the same two junctions, meeting at one node near the eastern junction (Eindhoven, Pastoor Petersstraat between Vestdijk
and the next corner). The EU profiles have no divided-carriageway model, so each carriageway got sidewalks on both sides,
their bands covered each other's lanes, and the band-overlap cut ground both down to 1 m stubs lying on top of each other
in opposite directions (the EhvCentre twin's junction 2121: SUMO collisions and blocked junctions).

      Vestdijk (x = -60)                      Oost (x = 0)
          |    <==== 2 lanes west (y ~ 6) ====\\     |
          |                                     >-- * ---- two-way on to the east
          |    ---- 1 lane east (y ~ -0.5) ---/     |
"""
from __future__ import annotations

import pytest

from twinmodel import profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import parse_osm
from twinmodel.lanegraph import _road_band, build_lanegraph

ORIGIN = (51.44, 5.48)
_frame = LocalFrame(*ORIGIN)


def _wgs(x: float, y: float) -> tuple[float, float]:
    lon, lat = _frame.to_wgs84(x, y)
    return float(lat), float(lon)


_s, _w = _wgs(-200.0, -200.0)
_n, _e = _wgs(200.0, 200.0)
BBOX = (_s, _w, _n, _e)


def _osm():
    els: list[dict] = []
    at: dict[tuple[float, float], int] = {}

    def node(x: float, y: float) -> int:
        key = (round(x, 3), round(y, 3))
        if key not in at:
            lat, lon = _wgs(x, y)
            at[key] = len(at) + 1
            els.append({"type": "node", "id": at[key], "lat": lat, "lon": lon})
        return at[key]

    def way(wid: int, pts, tags: dict) -> None:
        els.append({"type": "way", "id": wid, "nodes": [node(x, y) for x, y in pts], "tags": tags})

    street = {"highway": "unclassified", "name": "Pastoor Petersstraat"}
    way(1, [(-60.0, -150.0), (-60.0, -1.0), (-60.0, 6.0), (-60.0, 150.0)], {"highway": "secondary", "name": "Vestdijk"})
    way(2, [(0.0, -150.0), (0.0, 0.0), (0.0, 150.0)], {"highway": "unclassified", "name": "Oost"})
    way(3, [(-4.0, 0.0), (-30.0, 6.5), (-45.0, 6.5), (-60.0, 6.0)], dict(street, oneway="yes", lanes="2"))
    way(4, [(-60.0, -1.0), (-45.0, -0.5), (-30.0, -0.5), (-4.0, 0.0)], dict(street, oneway="yes", lanes="1"))
    way(5, [(-4.0, 0.0), (0.0, 0.0)], dict(street))
    way(6, [(0.0, 0.0), (150.0, 0.0)], dict(street))
    return parse_osm({"elements": els})


@pytest.fixture(scope="module")
def model():
    with profiles.use(profiles.EU_DENSE):
        return build_lanegraph(_osm(), _frame, BBOX, name="split")


def test_split_carriageways_keep_their_length(model):
    west = [r for r in model.roads if r.junction_id is None and 3 in r.osm_way_ids]
    east = [r for r in model.roads if r.junction_id is None and 4 in r.osm_way_ids]
    assert len(west) == 1 and len(east) == 1
    # before: both ground down to 1 m stubs between the two junctions
    assert west[0].length > 10.0 and east[0].length > 10.0


def test_split_carriageways_do_not_overlap(model):
    (west,) = [r for r in model.roads if r.junction_id is None and 3 in r.osm_way_ids]
    (east,) = [r for r in model.roads if r.junction_id is None and 4 in r.osm_way_ids]
    assert _road_band(west, full=False).intersection(_road_band(east, full=False)).area <= 0.5
    # no pavement between the two carriageways: the island side has no sidewalk
    for r in (west, east):
        assert all(l.type != "sidewalk" for l in r.lanes if l.id > 0)
    assert model.metadata["lanegraph"]["side_by_side_pairs"] == 1
