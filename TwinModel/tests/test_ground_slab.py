"""twinmodel.export.ue.slab_heights: the ground slab stays under the roads between its 20 m grid points."""
import numpy as np
import pytest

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
    assert _under(v, f, z, road) <= 1e-3        # under the road everywhere under it


def _under(v, f, z, road, n=41):
    """The most the slab (v, f, z) stands over road - GROUND_PLANE_DROP at points of the road's footprint."""
    worst = -np.inf
    for t in road.tris:
        for i in np.linspace(0, 1, n):
            for j in np.linspace(0, 1 - i, max(2, int(n * (1 - i)))):
                p = (1 - i - j) * t[0] + i * t[1] + j * t[2]
                for tri in f:
                    a, b, c = (np.r_[v[k], z[k]] for k in tri)
                    m = np.array([[b[0] - a[0], c[0] - a[0]], [b[1] - a[1], c[1] - a[1]]])
                    l1, l2 = np.linalg.solve(m, p[:2] - a[:2])
                    if l1 >= -1e-9 and l2 >= -1e-9 and l1 + l2 <= 1 + 1e-9:
                        worst = max(worst, (1 - l1 - l2) * a[2] + l1 * b[2] + l2 * c[2] - (p[2] - ue.GROUND_PLANE_DROP))
    return worst


def test_only_the_corners_by_a_low_road_go_down_by_its_depth():
    """A road piece 1 m deep near one corner of a 20 m cell: that corner goes down by 1 m, the others much less
    (the first cut sank all three vertices of the triangle by its worst point: creases 6 m deep through lawns)."""
    class Flat:
        def sample_z(self, x, y, layer=None, ground=False):
            return np.zeros(np.shape(x)) if np.ndim(x) else 0.0
    road = ue.RoadMeshZ(np.array([[[0, 0, -1.0], [3, 0, -1.0], [0, 3, -1.0]]]))
    v = np.array([[0, 0], [20, 0], [20, 20], [0, 20]], float)
    f = np.array([[0, 1, 3], [1, 2, 3]])
    (z,) = ue.slab_heights(Flat(), [((0, 0), v, f)], road, check_m=0.5)
    assert _under(v, f, z, road) <= 1e-3
    assert z[0] <= -1.0 - ue.GROUND_PLANE_DROP + 1e-6          # the corner at the road
    assert z[2] == -ue.GROUND_PLANE_DROP                        # the corner of the other triangle: untouched
    assert z[1] > -0.6 and z[3] > -0.6                          # the two shared corners: far less than the road's 1 m


def test_a_base_surface_is_kept_where_nothing_is_lowered():
    m = _Model()
    pieces = [((0, 0), *_square(40.0, 40.0, 5.0))]       # far from any road
    (z,) = ue.slab_heights(m, pieces, None, base=lambda xy: np.full(len(xy), 7.0))
    assert np.allclose(z, 7.0)


def test_slab_lower_cuts_lowers_and_keeps_uvs(tmp_path):
    """tools/slab_lower.py on a tiny export: a 20 m slab tile over a road in a 2 m sag gets 5 m cells, sinks under
    the road, keeps its UVs on the same planar mapping, and the skirt end over it follows."""
    import json, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import slab_lower
    ue = tmp_path / "ue"
    (ue / "meshes").mkdir(parents=True)
    # slab: one 20 m square at z -0.35 (two triangles), uv = xy / 10
    v = np.array([[0, 0, -0.35], [20, 0, -0.35], [20, 20, -0.35], [0, 20, -0.35]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    ue.joinpath("meshes/gp.glb")
    ue_mod = __import__("twinmodel.export.ue", fromlist=["write_glb"])
    nrm = np.tile([0, 0, 1.0], (4, 1))
    b1 = ue_mod.write_glb(ue / "meshes/gp.glb", "gp", v, nrm, v[:, :2] / 10, f, "groundplane")
    # road: a strip y 8..12 across, 2 m down in the middle (x 10)
    xs = np.array([0, 6, 10, 14, 20], float)
    zr = np.array([0, 0, -2, 0, 0], float)
    rv = np.array([[x, y, z] for x, z in zip(xs, zr) for y in (8, 12)], float)
    rf = np.array([[2 * i, 2 * i + 2, 2 * i + 3] for i in range(4)] + [[2 * i, 2 * i + 3, 2 * i + 1] for i in range(4)])
    b2 = ue_mod.write_glb(ue / "meshes/road.glb", "road", rv, np.tile([0, 0, 1.0], (len(rv), 1)), rv[:, :2], rf, "drivable")
    # a skirt: a vertical quad at y 6 from z 0.15 down to -0.5 (old slab -0.35)
    sv = np.array([[9, 6, 0.15], [11, 6, 0.15], [11, 6, -0.5], [9, 6, -0.5]], float)
    b3 = ue_mod.write_glb(ue / "meshes/riser.glb", "riser", sv, np.tile([0, 1.0, 0], (4, 1)), sv[:, :2], np.array([[0, 1, 2], [0, 2, 3]]), "riser")
    man = {"name": "T", "assets": [
        dict(kind="groundplane", asset="gp", file="meshes/gp.glb", layer=0, tile=[0, 0], bbox_ue=b1),
        dict(kind="drivable", asset="road", file="meshes/road.glb", layer=0, tile=[0, 0], bbox_ue=b2),
        dict(kind="riser", asset="riser", file="meshes/riser.glb", layer=0, tile=[0, 0], bbox_ue=b3)]}
    (ue / "manifest.json").write_text(json.dumps(man))
    res = slab_lower.apply(ue)
    assert set(res["assets"]) == {"gp", "riser"}
    g = ue_mod.read_glb(ue / "meshes/gp.glb")
    gv = ue_mod.gltf_to_model(g["positions"].astype(float))
    assert len(g["faces"]) > 2                                   # cut into 5 m cells
    assert np.allclose(g["uvs"], gv[:, :2] / 10, atol=1e-4)     # the same planar mapping
    # under the road's low point the slab is now under it
    c = (np.abs(gv[:, 0] - 10) < 0.01) & (np.abs(gv[:, 1] - 10) < 0.01)
    assert c.any() and gv[c, 2].max() <= -2 - ue_mod.GROUND_PLANE_DROP + 1e-6
    # far corners stay
    k = (np.abs(gv[:, 0]) < 0.01) & (np.abs(gv[:, 1]) < 0.01)
    assert np.allclose(gv[k, 2], -0.35)
    s = ue_mod.gltf_to_model(ue_mod.read_glb(ue / "meshes/riser.glb")["positions"].astype(float))
    assert s[:, 2].min() < -0.5                                  # the skirt reaches the lowered slab
    assert np.allclose(np.sort(s[:, 2])[-2:], 0.15)              # its top stays
    assert slab_lower.restore(ue)
    assert len(ue_mod.read_glb(ue / "meshes/gp.glb")["faces"]) == 2


def test_slab_lower_closes_the_slit_under_a_long_wall(tmp_path):
    """A 20 m wall (one quad) beside a road in a sag: its ends stay where the slab stays, the slab sinks between
    them, and a strip under the wall closes the opening (the seam through ZurichHB's lawn after the first cut)."""
    import json, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import slab_lower
    u = tmp_path / "ue"
    (u / "meshes").mkdir(parents=True)
    v = np.array([[0, 0, -0.35], [20, 0, -0.35], [20, 20, -0.35], [0, 20, -0.35]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    b1 = ue.write_glb(u / "meshes/gp.glb", "gp", v, np.tile([0, 0, 1.0], (4, 1)), v[:, :2] / 10, f, "groundplane")
    xs = np.array([0, 6, 10, 14, 20], float)
    zr = np.array([0, 0, -1.2, 0, 0], float)
    rv = np.array([[x, y, z] for x, z in zip(xs, zr) for y in (7, 12)], float)
    rf = np.array([[2 * i, 2 * i + 2, 2 * i + 3] for i in range(4)] + [[2 * i, 2 * i + 3, 2 * i + 1] for i in range(4)])
    b2 = ue.write_glb(u / "meshes/road.glb", "road", rv, np.tile([0, 0, 1.0], (len(rv), 1)), rv[:, :2], rf, "drivable")
    # the wall of a lawn plate along y 6.5, x 0..20, from 0.15 down to -0.5
    sv = np.array([[0, 6.5, 0.15], [20, 6.5, 0.15], [20, 6.5, -0.5], [0, 6.5, -0.5]], float)
    b3 = ue.write_glb(u / "meshes/riser.glb", "riser", sv, np.tile([0, -1.0, 0], (4, 1)),
                      np.array([[0, 0.85], [23.3, 0.85], [23.3, 0.994], [0, 0.994]]), np.array([[0, 1, 2], [0, 2, 3]]), "riser")
    man = {"name": "T", "assets": [
        dict(kind="groundplane", asset="gp", file="meshes/gp.glb", layer=0, tile=[0, 0], bbox_ue=b1),
        dict(kind="drivable", asset="road", file="meshes/road.glb", layer=0, tile=[0, 0], bbox_ue=b2),
        dict(kind="riser", asset="riser", file="meshes/riser.glb", layer=0, tile=[0, 0], bbox_ue=b3)]}
    (u / "manifest.json").write_text(json.dumps(man))
    res = slab_lower.apply(u)
    st = res["stats"]
    assert st["wall_gaps_lowered_without_strips"]["wall_gap_m"] > 1.0      # the slab sank under the wall's middle
    assert st["wall_gaps_seen_after"]["wall_gap_m"] == 0 and st["open_ground_caps_m2"] > 0
    gp = ue.read_glb(u / "meshes/gp.glb")
    gv = ue.gltf_to_model(gp["positions"].astype(float))
    gt = gv[gp["faces"].astype(np.int64)]
    tree = ue.shapely.STRtree(ue.shapely.polygons(gt[:, :, :2]))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    # the open ground beside the wall is seen where it was (caps at the old height), under the road the slab is down
    for x in np.linspace(0.5, 19.5, 39):
        assert slab_lower._tri_z_top(gt, tree, np.array([[x, 6.0]]))[0] == pytest.approx(-0.35, abs=1e-3)
    zr_mid = ue._tri_z_min(gt, tree, np.array([[10.0, 9.5]]))[0]
    assert zr_mid <= -1.2 - 0.3 + 1e-3                                      # under the road's sag


def test_open_ground_between_two_plates_stays_where_it_was(tmp_path):
    """Two lawn plates 0.4 m apart beside a road that dips 2 m: the slab goes down under the road and the
    plates, but the strip of open ground between the plates is seen at the old height, not as a dark slit
    (ZurichHB pose 3, net80 2026-12-24)."""
    import json, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import slab_lower
    u = tmp_path / "ue"
    (u / "meshes").mkdir(parents=True)
    v = np.array([[0, 0, -0.35], [20, 0, -0.35], [20, 20, -0.35], [0, 20, -0.35]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    b1 = ue.write_glb(u / "meshes/gp.glb", "gp", v, np.tile([0, 0, 1.0], (4, 1)), v[:, :2] / 10, f, "groundplane")
    rv = np.array([[0, 0, -2.0], [20, 0, -2.0], [20, 4, -2.0], [0, 4, -2.0]], float)
    b2 = ue.write_glb(u / "meshes/road.glb", "road", rv, np.tile([0, 0, 1.0], (4, 1)), rv[:, :2], f, "drivable")
    def plate(x0, x1):
        pv = np.array([[x0, 4, 0.1], [x1, 4, 0.1], [x1, 20, 0.1], [x0, 20, 0.1]], float)
        return pv
    p1, p2 = plate(0, 9.8), plate(10.2, 20)
    b3 = ue.write_glb(u / "meshes/l1.glb", "l1", p1, np.tile([0, 0, 1.0], (4, 1)), p1[:, :2], f, "ground")
    b4 = ue.write_glb(u / "meshes/l2.glb", "l2", p2, np.tile([0, 0, 1.0], (4, 1)), p2[:, :2], f, "ground")
    man = {"name": "T", "assets": [
        dict(kind="groundplane", asset="gp", file="meshes/gp.glb", layer=0, tile=[0, 0], bbox_ue=b1),
        dict(kind="drivable", asset="road", file="meshes/road.glb", layer=0, tile=[0, 0], bbox_ue=b2),
        dict(kind="ground", asset="l1", file="meshes/l1.glb", layer=0, tile=[0, 0], bbox_ue=b3),
        dict(kind="ground", asset="l2", file="meshes/l2.glb", layer=0, tile=[0, 0], bbox_ue=b4)]}
    (u / "manifest.json").write_text(json.dumps(man))
    st = slab_lower.apply(u)["stats"]
    assert st["slab_vertices_lowered"] > 0 and st["open_ground_caps_m2"] > 0
    gp = ue.read_glb(u / "meshes/gp.glb")
    gv = ue.gltf_to_model(gp["positions"].astype(float))
    gt = gv[gp["faces"].astype(np.int64)]
    tree = ue.shapely.STRtree(ue.shapely.polygons(gt[:, :, :2]))
    for y in np.linspace(4.5, 19.5, 16):
        assert slab_lower._tri_z_top(gt, tree, np.array([[10.0, y]]))[0] == pytest.approx(-0.35, abs=1e-3)
    assert ue._tri_z_min(gt, tree, np.array([[5.0, 2.0]]))[0] < -2.0          # under the road it went down


def test_a_wall_standing_above_the_old_slab_keeps_its_opening(tmp_path):
    """A plate edge whose wall ends 3 m above the old slab (an opening there before any lowering): the slab goes
    down under the road beside it, but the wall is not taken down to it and gets no strip, else it becomes a
    3 m block (ZurichHB spot 5, net80 2026-12-24)."""
    import json, sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    import slab_lower
    u = tmp_path / "ue"
    (u / "meshes").mkdir(parents=True)
    v = np.array([[0, 0, -0.35], [20, 0, -0.35], [20, 20, -0.35], [0, 20, -0.35]], float)
    f = np.array([[0, 1, 2], [0, 2, 3]])
    b1 = ue.write_glb(u / "meshes/gp.glb", "gp", v, np.tile([0, 0, 1.0], (4, 1)), v[:, :2] / 10, f, "groundplane")
    rv = np.array([[0, 0, -2.0], [20, 0, -2.0], [20, 11.5, -2.0], [0, 11.5, -2.0]], float)
    b2 = ue.write_glb(u / "meshes/road.glb", "road", rv, np.tile([0, 0, 1.0], (4, 1)), rv[:, :2], f, "drivable")
    pv = np.array([[0, 12, 3.5], [20, 12, 3.5], [20, 20, 3.5], [0, 20, 3.5]], float)
    b3 = ue.write_glb(u / "meshes/plate.glb", "plate", pv, np.tile([0, 0, 1.0], (4, 1)), pv[:, :2], f, "ground")
    sv = np.array([[0, 12, 3.5], [20, 12, 3.5], [20, 12, 2.85], [0, 12, 2.85]], float)     # 3.2 m above the slab
    b4 = ue.write_glb(u / "meshes/riser.glb", "riser", sv, np.tile([0, -1.0, 0], (4, 1)),
                      np.array([[0, 0.85], [20, 0.85], [20, 0.994], [0, 0.994]]), f, "riser")
    man = {"name": "T", "assets": [
        dict(kind="groundplane", asset="gp", file="meshes/gp.glb", layer=0, tile=[0, 0], bbox_ue=b1),
        dict(kind="drivable", asset="road", file="meshes/road.glb", layer=0, tile=[0, 0], bbox_ue=b2),
        dict(kind="ground", asset="plate", file="meshes/plate.glb", layer=0, tile=[0, 0], bbox_ue=b3),
        dict(kind="riser", asset="riser", file="meshes/riser.glb", layer=0, tile=[0, 0], bbox_ue=b4)]}
    (u / "manifest.json").write_text(json.dumps(man))
    res = slab_lower.apply(u)
    assert res["stats"]["slab_vertices_lowered"] > 0
    g = ue.read_glb(u / "meshes/riser.glb")
    w = ue.gltf_to_model(g["positions"].astype(float))
    assert len(g["faces"]) == 2 and w[:, 2].min() == pytest.approx(2.85, abs=1e-4)
