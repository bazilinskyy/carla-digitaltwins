"""RoadDatum.nearest on two carriageways that overlap (Shibuya's Route 3, roads r198/r236).

The two one-way carriageways of the deck each have their lanes on the left of their reference line and a 1 m
shoulder on the right; drawn 0.8 m too close, each shoulder lies over the other's inner lane, and they are 3.4 m
apart in height. Ranked by the normalised distance alone (a 2 m reach on the shoulder side, 10.5 m on the lanes'
side) each road won a strip around its own reference line inside the other's lane: three switches within 1.3 m,
0.9 m from a lane centre, where no seam may be cut, and the inner lanes lay 1-2 m off the deck. A driving lane now
beats a shoulder over it: one switch, in the middle of the overlap."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import LineString

from twinmodel.datum import RoadDatum
from twinmodel.model import Lane, Road

LANES = [Lane(id=-1, type="shoulder", width=1.0), Lane(id=1, type="driving", width=3.5),
         Lane(id=2, type="driving", width=3.5), Lane(id=3, type="shoulder", width=2.5)]


def _road(rid, coords):
    return Road(id=rid, reference_line=LineString(coords), lanes=list(LANES))


def test_overlapping_carriageways_switch_once_in_the_middle():
    # upper: westbound at y=0 (its lanes to the south, y < 0); lower: eastbound at y=-0.8 (lanes to the north)
    upper = _road("upper", [(100, 0.0, 59.1), (0, 0.0, 59.1)])
    lower = _road("lower", [(0, -0.8, 55.7), (100, -0.8, 55.7)])
    d = RoadDatum([upper, lower], None, max_dist=25.0)
    ys = np.arange(-9.0, 8.0, 0.05)
    z = np.asarray([d.z(50.0, y) for y in ys])
    switches = np.flatnonzero(np.abs(np.diff(z)) > 1.0)
    assert len(switches) == 1
    y_switch = ys[switches[0]]
    assert -0.45 <= y_switch <= -0.35                      # half way between the reference lines
    assert (z[ys < y_switch - 0.01] == pytest.approx(59.1)) # south of it, the upper road's lanes
    assert (z[ys > y_switch + 0.06] == pytest.approx(55.7))
    # both inner lane centres keep a seam's distance from the switch
    assert min(abs(y_switch - (-1.75)), abs(y_switch - (-0.8 + 1.75))) > 1.0


def test_a_road_wins_over_its_own_reach_pad_only_by_distance():
    # unchanged where the classes agree: two roads' driving lanes side by side, no overlap
    a = Road(id="a", reference_line=LineString([(0, 0, 1.0), (100, 0, 1.0)]),
             lanes=[Lane(id=1, type="driving", width=3.0), Lane(id=-1, type="driving", width=3.0)])
    b = Road(id="b", reference_line=LineString([(0, 8, 2.0), (100, 8, 2.0)]),
             lanes=[Lane(id=1, type="driving", width=3.0), Lane(id=-1, type="driving", width=3.0)])
    d = RoadDatum([a, b], None, max_dist=25.0)
    assert d.z(50.0, 2.0) == pytest.approx(1.0) and d.z(50.0, 6.0) == pytest.approx(2.0)
    assert d.z(50.0, 3.6) == pytest.approx(1.0)            # a's pad, beyond b's pad: nearer a


def test_in_a_junction_the_distance_alone_ranks():
    # a connecting road among the candidates: as before the lane-class ranking (nearest by normalised distance)
    road = Road(id="r", reference_line=LineString([(0, 0, 1.0), (100, 0, 1.0)]),
                lanes=[Lane(id=1, type="sidewalk", width=6.0), Lane(id=-1, type="driving", width=3.5)])
    conn = Road(id="j1c1", reference_line=LineString([(40, 4.0, 2.0), (60, 4.0, 2.0)]),
                lanes=[Lane(id=-1, type="driving", width=3.5)], junction_id="j1")
    d = RoadDatum([road, conn], None, max_dist=25.0)
    # 1.5 m into the road's 6 m sidewalk (nd 0.21), 2.5 m into the connecting road's lane (nd 0.56): the road
    assert d.z(50.0, 1.5) == pytest.approx(1.0)
    conn.junction_id = None
    d2 = RoadDatum([road, conn], None, max_dist=25.0)
    assert d2.z(50.0, 1.5) == pytest.approx(2.0)           # off a junction: the driving lane beats the sidewalk


def test_past_a_roads_end_the_distance_alone_ranks():
    # two roads end to end, b continuing a 0.5 m higher: a point on b's lane 1 m past a's end lies 1.41 m from a's
    # end point (its depth in a's lane by that offset: 1.41) and 1 m right of b (depth 1.0): b, as by the distance
    a = Road(id="a", reference_line=LineString([(-50, 0, 1.0), (0, 0, 1.0)]),
             lanes=[Lane(id=-1, type="driving", width=3.5)])
    b = Road(id="b", reference_line=LineString([(0, 0, 1.5), (50, 0, 1.5)]),
             lanes=[Lane(id=-1, type="driving", width=3.5)])
    d = RoadDatum([a, b], None, max_dist=25.0)
    assert d.z(1.0, -1.0) == pytest.approx(1.5)
    assert d.z(-1.0, -1.0) == pytest.approx(1.0)


def test_roads_at_an_angle_rank_by_distance():
    # a road linked on at a bend, the two overlapping by 3 m near the joint (Salamanca r133 -> r93): not side by
    # side, so the distance ranks: 0.96 m right of a (nd 0.27) beats 2.31 m right of b (deeper in its lane: 1.19 m)
    a = Road(id="a", reference_line=LineString([(0, 50, 1.0), (0, -0.5, 1.0)]),
             lanes=[Lane(id=-1, type="driving", width=3.5)])
    b = Road(id="b", reference_line=LineString([(-3.27, 2.31, 0.7), (60, 2.31, 0.7)]),
             lanes=[Lane(id=-1, type="driving", width=3.5)])
    d = RoadDatum([a, b], None, max_dist=25.0)
    assert d.z(-0.96, 0.0) == pytest.approx(1.0)
