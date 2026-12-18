"""The far ring's water: meets the twin's surface, stays off the land, and keeps thin dams."""
import numpy as np
import pytest

pytest.importorskip("rasterio")
from shapely.geometry import box  # noqa: E402

from twinmodel import farring as fr  # noqa: E402
from twinmodel import farwater as fw  # noqa: E402
from twinmodel.water import Candidate  # noqa: E402

RECT = (-700.0, -700.0, 700.0, 700.0)
BOX = (-2000.0, -2000.0, 2000.0, 2000.0)


def channel(dam=True):
    """A 600 m channel along y = 0 through everything, with a 12 m dam in it east of the twin."""
    g = box(-2500, -300, 2500, 300)
    return g.difference(box(800, -6, 1900, 6)) if dam else g


def ring(level=0.0, dam=True):
    spec = fr.RingSpec(inner=RECT, near_km=1.3)
    geom = fw.near_water([Candidate(channel(dam), "harbour", "osm")], BOX)
    grid = fw.WaterGrid(fw.rasterize(geom, BOX, fw.NEAR_CELL_M), BOX, fw.NEAR_CELL_M, lambda b, s: level)
    return spec, geom, fw.RingWater(spec, grid, None)


def test_the_surface_meets_the_twin_without_a_step_and_bends_with_the_ground():
    spec, geom, w = ring(level=0.4)
    p, f, uv = fw.surface_mesh(geom.buffer(8).difference(box(*RECT)), 100.0, w)
    edge = np.isclose(np.abs(p[:, 0]), 700.0)
    assert edge.any() and np.allclose(p[edge, 2], 0.4, atol=1e-6)
    inside = (np.abs(p[f].mean(axis=1)[:, :2]) < 700.0 - 1e-6).all(axis=1)
    assert not inside.any()                                # never over the twin's own water
    far = p[:, 0] > 1990.0
    drop = (2000.0 ** 2 - 700.0 ** 2) / (2 * fr.EARTH_R_EFF)
    assert p[far, 2].min() == pytest.approx(0.4 - drop, abs=0.02)
    assert np.allclose(uv, np.column_stack([p[:, 0], -p[:, 1]]))
    n = np.cross(p[f[:, 1]] - p[f[:, 0]], p[f[:, 2]] - p[f[:, 0]])
    assert (n[:, 2] > 0).all()


def test_the_ring_water_laps_under_the_twins_a_little_lower():
    # meeting edge to edge they left a hairline crack at the seam (EuropoortPort, 2026-12-18)
    spec, geom, w = ring(level=0.4)
    p, f, uv = fw.surface_mesh(geom.buffer(8).difference(fw.twin_cut(RECT)), 100.0, w, fw.SEAM_DROP_M)
    lap = np.isclose(np.abs(p[:, 0]), 700.0 - fw.SEAM_LAP_M)
    assert lap.any() and np.allclose(p[lap, 2], 0.4 - fw.SEAM_DROP_M, atol=1e-6)
    c = p[f].mean(axis=1)
    assert ((np.abs(c[:, 0]) > 700.0 - fw.SEAM_LAP_M - 1e-6) | (np.abs(c[:, 1]) > 700.0 - fw.SEAM_LAP_M - 1e-6)).all()
    assert (np.abs(c[:, 0]) < 700.0).any()                # a band under the twin's own water
    assert 0.0 < fw.SEAM_DROP_M <= 0.05 and 0.5 <= fw.SEAM_LAP_M <= 5.0


def test_the_ground_goes_under_the_water_and_crosses_it_at_the_shore():
    _, _, w = ring()
    x = np.full(5, 1500.0); y = np.array([-100.0, -290.0, -302.0, -310.0, -600.0])
    z = w.carve(x, y, np.array([2.0, 2.0, -1.0, 3.0, -2.0]), 20.0)
    s = w.surface(x, y)
    assert z[0] == pytest.approx(s[0] - fw.BED_M, abs=0.2)
    assert s[1] - 5.0 < z[1] < s[1]
    assert z[2] > s[2]                                     # low land at the shore stands over the water
    assert z[3] == 3.0 and z[4] == -2.0                    # higher and farther land keeps its height
    keep = w.carve(x, y, np.full(5, -1.0), 20.0, raise_land=np.zeros(5, bool))
    assert keep[2] == -1.0


def test_a_thin_dam_stays_over_the_water():
    _, _, w = ring()
    p, f = fw.shore_strip(w, lambda x, y: np.full(np.shape(x), 1.5), RECT)
    on = (np.abs(p[:, 1]) < 1.0) & (p[:, 0] > 850) & (p[:, 0] < 1850)
    assert on.any() and (p[on, 2] > 0.5).all()
    c = p[f].mean(axis=1)
    assert not ((np.abs(c[:, 0]) < 699) & (np.abs(c[:, 1]) < 699)).any()


def test_ditches_and_ponds_stay_photo():
    c = [Candidate(box(0, 0, 1500, 6), "stream", "bgt"), Candidate(box(0, 100, 50, 150), "pond", "osm"),
         Candidate(box(0, 300, 200, 500), "lake", "osm")]
    g = fw.near_water(c, BOX)
    assert g.area == pytest.approx(40000, rel=0.02)


def test_levels_from_the_twin_then_from_the_shore():
    f = fw.edge_levels(np.array([[700.0, 0.0, 1.75], [700.0, 20.0, 1.75]]))
    assert f(np.array([702.0]), np.array([5.0])) == 1.75
    assert f(np.array([900.0]), np.array([5.0])) is None and fw.edge_levels(None)(np.zeros(1), np.zeros(1)) is None
    lv = fw.shore_level(lambda x, y: np.full(np.shape(x), 3.0), (np.zeros(4), np.zeros(4)))
    assert lv == pytest.approx(3.0 - fw.FREEBOARD_M)


def test_no_water_leaves_the_ground_alone():
    spec = fr.RingSpec(inner=RECT)
    g = fw.WaterGrid(np.zeros((40, 40), bool), (-100, -100, 100, 100), 5.0, lambda b, s: 0.0)
    w = fw.RingWater(spec, g, None)
    z = np.array([1.0, -3.0])
    assert np.array_equal(w.carve(np.array([0.0, 5000.0]), np.zeros(2), z, 20.0), z)
