"""twinmodel.export.ue.slab_heights: the ground slab stays under the roads between its 20 m grid points."""
import numpy as np

from twinmodel.export import ue


class _Model:
    """A road datum with a sag: z = 0 everywhere but a 2 m deep, 8 m wide dip along x = 10."""
    def sample_z(self, x, y, layer=None, ground=False):
        x = np.asarray(x, float)
        return -2.0 * np.clip(1.0 - np.abs(x - 10.0) / 4.0, 0.0, 1.0)


def _square(x0, y0, s=20.0):
    v = np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], float)
    return v, np.array([[0, 1, 2], [0, 2, 3]])


def _check(model, pieces, zs, step=0.5):
    worst = -np.inf
    for (tile, v, f), z in zip(pieces, zs):
        for t in f:
            a, b, c = (np.r_[v[k], z[k]] for k in t)
            for i in np.linspace(0, 1, 21):
                for j in np.linspace(0, 1 - i, max(2, int(21 * (1 - i)))):
                    p = (1 - i - j) * a + i * b + j * c
                    if not 5 <= p[1] <= 15:
                        continue                      # only under the road
                    lim = model.sample_z(p[0], p[1], ground=True) - ue.GROUND_PLANE_DROP
                    worst = max(worst, p[2] - float(lim))
    return worst


def test_the_slab_follows_the_datum_only_at_its_grid_points_before():
    m = _Model()
    v, f = _square(0.0, 0.0)
    z = m.sample_z(v[:, 0], v[:, 1]) - ue.GROUND_PLANE_DROP
    assert _check(m, [((0, 0), v, f)], [z]) > 1.5          # the old slab: 2 m over the sag's bottom


def test_the_slab_goes_under_a_sag_between_its_grid_points_and_stays_closed():
    m = _Model()
    pieces = [((0, 0), *_square(0.0, 0.0)), ((0, 0), *_square(20.0, 0.0)), ((0, 0), *_square(0.0, 20.0))]
    xs = np.arange(0.0, 40.01, 0.5)
    road = []
    for x0, x1 in zip(xs[:-1], xs[1:]):           # a road across the sag (y 5..15), on the datum
        z0, z1 = float(m.sample_z(x0, 0)), float(m.sample_z(x1, 0))
        road += [[[x0, 5, z0], [x1, 5, z1], [x1, 15, z1]], [[x0, 5, z0], [x1, 15, z1], [x0, 15, z0]]]
    zs = ue.slab_heights(m, pieces, ue.RoadMeshZ(np.array(road)), check_m=0.5)
    assert _check(m, pieces, zs) < 0.15                 # between the check points (0.5 m) of a sharp V: a little
    # one height per vertex: the corners the squares share agree
    z_at = {}
    for (_, v, _), z in zip(pieces, zs):
        for (x, y), zz in zip(v, z):
            z_at.setdefault((x, y), set()).add(round(float(zz), 6))
    assert all(len(s) == 1 for s in z_at.values())
    # far from the sag the slab keeps its height
    (_, v, _), z = pieces[1], zs[1]
    assert np.isclose(z[1], -ue.GROUND_PLANE_DROP)       # (40, 0): the square right of the one with the sag


def test_open_ground_without_a_surface_over_it_is_not_lowered():
    m = _Model()
    pieces = [((0, 0), *_square(0.0, 0.0))]
    (z,) = ue.slab_heights(m, pieces, None)
    assert np.allclose(z, m.sample_z(pieces[0][1][:, 0], pieces[0][1][:, 1]) - ue.GROUND_PLANE_DROP)


def test_a_flat_datum_leaves_the_slab_as_it_was():
    class Flat:
        def sample_z(self, x, y, layer=None, ground=False):
            return np.full(np.shape(x), 3.0) if np.ndim(x) else 3.0
    v, f = _square(0.0, 0.0)
    (z,) = ue.slab_heights(Flat(), [((0, 0), v, f)], None)
    assert np.allclose(z, 3.0 - ue.GROUND_PLANE_DROP)


def test_the_road_mesh_under_the_datum_pulls_the_slab_down():
    class Flat:
        def sample_z(self, x, y, layer=None, ground=False):
            return np.zeros(np.shape(x)) if np.ndim(x) else 0.0
    road = ue.RoadMeshZ(np.array([[[5, 5, -1.0], [15, 5, -1.0], [10, 15, -1.0]]]))   # a road 1 m under the datum
    v, f = _square(0.0, 0.0)
    (z,) = ue.slab_heights(Flat(), [((0, 0), v, f)], road, check_m=0.5)
    assert z.max() <= -1.0 - ue.GROUND_PLANE_DROP + 1e-6


def test_a_base_surface_is_kept_where_nothing_is_lowered():
    m = _Model()
    pieces = [((0, 0), *_square(40.0, 40.0, 5.0))]       # far from any road
    (z,) = ue.slab_heights(m, pieces, None, base=lambda xy: np.full(len(xy), 7.0))
    assert np.allclose(z, 7.0)
