"""Walls standing in a lane that passes below a plate (tools/lane_riser_cut.py, net80 round 82): a plate edge wall
whose foot stands on the carriageway is cut back to a fascia over the head room, a wall beside the road stays, and a
kerb-high skirt on a lane polygon wider than the carriageway is not counted."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lane_riser_cut  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb  # noqa: E402

from .test_surface_defects import _add, _xodr  # noqa: E402
from .test_surface_gaps import _export  # noqa: E402

Z = 16.26   # road height (OpenDRIVE and mesh); the road runs along x, lanes y -3.5..3.5


def _wall_y(y, x0, x1, z0, z1):
    """A vertical wall along y = const from x0 to x1."""
    return [[x0, y, z0], [x1, y, z0], [x1, y, z1], [x0, y, z1]], [[0, 1, 2], [0, 2, 3]]


def _wall_x(x, y0, y1, z0, z1):
    return [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]], [[0, 1, 2], [0, 2, 3]]


def _tris(ue, name):
    man = json.loads((ue / "manifest.json").read_text())
    a = next(a for a in man["assets"] if a["asset"] == name)
    g = read_glb(ue / a["file"])
    return gltf_to_model(g["positions"].astype(float))[g["faces"].astype(int)]


def _setup(tmp_path):
    ue = _export(tmp_path, [("drivable", -20, 20, -3.5, 3.5, Z), ("sidewalk", -20, 20, 3.5, 6.0, Z + 0.15)],
                 ground_z=Z - 0.5)
    # a plate's edge wall across the road (the road passes under the plate at x > 0): 8 m tall, foot on the road
    v, f = _wall_x(0.0, -6.0, 6.0, Z, Z + 8.0)
    _add(ue, "riser", "T_riser_across", v, f)
    # a retaining wall beside the road (y = 7, outside the carriageway and its pavement)
    v, f = _wall_y(7.0, -20, 20, Z, Z + 6.0)
    _add(ue, "riser", "T_riser_beside", v, f)
    # the pavement's skirt at the lane edge, 0.4 m: a kerb, not a wall in the way
    v, f = _wall_y(3.4, -20, 20, Z - 0.2, Z + 0.2)
    _add(ue, "riser", "T_riser_kerb", v, f)
    return ue, _xodr(tmp_path, z=Z)


def test_a_plate_wall_standing_on_the_carriageway_is_measured(tmp_path):
    ue, x = _setup(tmp_path)
    s = lane_riser_cut.measure(ue, x, log=lambda *a: None)
    # only the wall across the road counts: 7 m of carriageway (two lanes), give or take a sample
    assert 6.5 < s["wall_m_in_lanes"] < 7.8
    assert {w["asset"] for w in s["worst"]} == {"T_riser_across"}


def test_the_cut_leaves_a_fascia_over_the_head_room_and_the_wall_outside_the_road(tmp_path):
    ue, x = _setup(tmp_path)
    beside, kerb = _tris(ue, "T_riser_beside"), _tris(ue, "T_riser_kerb")
    res = lane_riser_cut.apply(ue, x, log=lambda *a: None)
    assert res["assets"] == ["T_riser_across"] and res["stats_after"]["wall_m_in_lanes"] == 0
    t = _tris(ue, "T_riser_across")
    c = t.mean(1)
    inside = np.abs(c[:, 1]) < 3.5 - 0.05
    # over the carriageway nothing comes lower than the head room; past it (margin 0.3 m) the wall goes on down
    assert inside.any() and t[inside][:, :, 2].min() >= Z + lane_riser_cut.HEAD - 1e-6
    outside = np.abs(c[:, 1]) > 3.5 + lane_riser_cut.MARGIN + 0.05
    assert outside.any() and t[outside][:, :, 2].min() <= Z + 1e-6
    # the full wall's area minus the cut piece (about 7.6 m x 4 m)
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    assert abs(area - (12 * 8 - 7.6 * 4)) < 2.5
    # the other walls are untouched, a re-run does nothing, --restore brings the wall back
    assert np.allclose(_tris(ue, "T_riser_beside"), beside) and np.allclose(_tris(ue, "T_riser_kerb"), kerb)
    assert lane_riser_cut.apply(ue, x, log=lambda *a: None)["assets"] == []
    assert lane_riser_cut.restore(ue)
    assert len(_tris(ue, "T_riser_across")) == 2


def test_a_wall_over_the_head_room_is_left_alone(tmp_path):
    # a bridge fascia: the plate edge ends 4.5 m over the road, nothing stands in the lane
    ue = _export(tmp_path, [("drivable", -20, 20, -3.5, 3.5, Z)], ground_z=Z - 0.5)
    v, f = _wall_x(0.0, -6.0, 6.0, Z + 4.5, Z + 8.0)
    _add(ue, "riser", "T_fascia", v, f)
    assert lane_riser_cut.measure(ue, _xodr(tmp_path, z=Z), log=lambda *a: None)["wall_m_in_lanes"] == 0
