"""The far landscape ring (twinmodel.farring, tools/far_ring.py, ue/bake_far_ring.py) without network or Unreal:
a watertight ground that meets the twin under its edge, UVs that stay inside their textures, outward buildings, a
canopy that slopes to the ground, and the credits."""
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

from twinmodel import farring as fr
from twinmodel import regions

UE = Path(__file__).resolve().parents[1] / "ue"
RECT = (-860.0, -850.0, 858.0, 840.0)


def spec(**kw):
    return fr.RingSpec(inner=RECT, **kw)


def tri_area(xy, faces):
    t = xy[faces]
    return 0.5 * ((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                  - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))


def test_star_grid_is_a_watertight_ccw_annulus():
    s = spec()
    g = fr.star_grid(s)
    a = tri_area(g.xy, g.faces)
    assert (a > 0).all()                                   # every face counter-clockwise, none degenerate
    w, h = RECT[2] - RECT[0], RECT[3] - RECT[1]
    inner = (w - 2 * s.overlap_m) * (h - 2 * s.overlap_m)  # the first row lies overlap_m inside the twin
    disc = 0.5 * len(g.perim) * s.horizon_m ** 2 * np.sin(2 * np.pi / len(g.perim))
    assert abs(a.sum() - (disc - inner)) / disc < 0.01
    # every edge is shared by two faces except the inner and outer rims: no cracks, no T-junctions
    e = np.sort(np.concatenate([g.faces[:, [0, 1]], g.faces[:, [1, 2]], g.faces[:, [2, 0]]]), axis=1)
    _, counts = np.unique(e, axis=0, return_counts=True)
    assert set(counts.tolist()) <= {1, 2}
    assert (counts == 1).sum() == 2 * len(g.perim)
    assert np.isclose(g.rho.max(), s.horizon_m)


def test_row_steps_grow_and_stay_square():
    offs = fr.row_offsets(850.0, 60000.0, 20.0, 340)
    steps = np.diff(offs)
    assert offs[0] == 0 and np.isclose(offs[-1], 60000 - 850)
    assert len(fr.row_offsets(850.0, 150000.0, 20.0, 340)) < len(offs) + 60      # the far skirt is cheap
    assert steps[0] == pytest.approx(20.0) and (steps[1:-1] >= steps[:-2] - 1e-9).all()
    assert len(offs) < 400


def flat_dem(z0=17.0):
    return lambda x, y: np.full(np.shape(x), z0)


def test_heights_meet_the_twin_under_its_edge_and_follow_the_dem_beyond():
    s = spec()
    g = fr.star_grid(s)
    seam = np.full(len(g.perim), 18.0)                      # the twin's ground is 1 m above the DEM at its edge
    z = fr.ring_heights(g, s, flat_dem(17.0), seam)
    at_seam = np.isclose(g.off, 0.0)
    assert np.allclose(z[at_seam], 18.0 - s.sink_m)
    assert np.allclose(z[g.off < 0], 18.0 - s.sink_m)       # the overlap row too
    far = g.off > s.blend_m * 1.01
    drop = fr.curvature_drop(g.rho[far])
    assert np.allclose(z[far], 17.0 - drop)
    assert fr.curvature_drop(np.array([20000.0]))[0] == pytest.approx(31.4, abs=0.5)    # Unreal's planet


def test_ring_surface_matches_the_grid():
    s = spec()
    g = fr.star_grid(s)
    seam = 18.0 + np.sin(np.arange(len(g.perim)) / 7.0)
    dem = lambda x, y: 15.0 + 0.001 * np.asarray(x)        # noqa: E731
    z = fr.ring_heights(g, s, dem, seam)
    surf = fr.RingSurface(s, dem, seam)
    sel = (g.off >= 0) & (g.off < 3000)
    assert np.abs(surf(g.xy[sel, 0], g.xy[sel, 1]) - z[sel]).max() < 0.05


def test_every_uv_stays_inside_its_texture():
    s = spec()
    regs = fr.regions_for(s)
    g, parts = fr.ground_parts(s, flat_dem(), np.full(len(fr.perimeter_points(RECT, s.seam_step_m)), 17.0), regs)
    assert {regs[i].kind for i in parts} == {"near", "mid", "apron"}
    for i, p in parts.items():
        assert p.uvs.min() >= 0.0 and p.uvs.max() <= 1.0, regs[i].key
    near = [r for r in regs if r.kind == "near"]
    assert all(r.px <= s.tex_px and r.res <= 1.1 for r in near)
    assert sum(p.n_tris for p in parts.values()) == len(g.faces)


def test_layers_blend_without_a_step():
    coarse = fr.Layer(np.full((100, 100), 10.0), -50000, 50000, 1000.0, "coarse")
    fine = fr.Layer(np.full((200, 200), 12.0), -2000, 2000, 20.0, "fine")
    L = fr.Layers([fine, coarse], blend_m=1000.0)
    x = np.linspace(-1990, -900, 200)
    z = L(x, np.zeros_like(x))
    assert z[0] == pytest.approx(10.0, abs=0.05) and z[-1] == pytest.approx(12.0)
    assert np.abs(np.diff(z)).max() < 0.05
    assert L(np.array([30000.0]), np.array([0.0]))[0] == pytest.approx(10.0)


def test_fill_from_small_holes_locally_and_big_ones_from_the_coarse_layer():
    z = np.full((300, 300), 5.0)
    z[10:12, 10:12] = np.nan                               # a building in a terrain model
    z[:, 200:] = np.nan                                    # beyond the border
    fine = fr.Layer(z, 0.0, 3000.0, 10.0, "fine")
    coarse = fr.Layer(np.full((10, 10), 105.0), -500.0, 3500.0, 400.0, "coarse")
    out = fr.fill_from(fine, coarse)
    assert np.isfinite(out.z).all()
    assert out.z[11, 11] == pytest.approx(5.0)
    assert np.allclose(out.z[:, 250], 5.0)                 # the coarse layer shifted to meet the fine one


def test_seam_heights_take_the_lowest_ground_and_fill_gaps():
    P = fr.perimeter_points((0, 0, 100, 100), 10.0)
    pts = np.array([[0, 0, 5.0], [0, 0, 7.0], [100, 100, 9.0]])
    z = fr.seam_heights(P, pts, radius=5.0)
    assert z[0] == 5.0 and np.isfinite(z).all()
    assert 5.0 <= z.min() and z.max() <= 9.0
    assert np.allclose(fr.seam_heights(P, None, default=3.0), 3.0)


def test_buildings_are_closed_prisms_with_outward_walls():
    s = spec()
    regs = fr.regions_for(s)
    sq = Polygon([(1000, 1000), (1020, 1000), (1020, 1010), (1000, 1010)])
    court = Polygon([(1100, 1000), (1160, 1000), (1160, 1060), (1100, 1060)],
                    [[(1120, 1020), (1120, 1040), (1140, 1040), (1140, 1020)]])
    surf = lambda x, y: np.full(np.shape(x), 17.0)         # noqa: E731
    roofs, walls = fr.building_parts([fr.FarBuilding(sq, 9.0), fr.FarBuilding(court, 12.0)], surf, regs, 3)
    assert roofs and walls
    for p in roofs.values():
        assert (tri_area(p.positions[:, :2], p.faces) > 0).all()
        assert p.uvs.min() >= 0 and p.uvs.max() <= 1
    for p in walls.values():
        t = p.positions[p.faces]
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        cent = t.mean(axis=1)
        # outward: away from the footprint's inside (sample a point a little along the normal)
        probe = cent[:, :2] + 0.2 * n[:, :2] / np.linalg.norm(n[:, :2], axis=1)[:, None]
        from shapely import contains_xy
        inside = contains_xy(sq, probe[:, 0], probe[:, 1]) | contains_xy(court, probe[:, 0], probe[:, 1])
        assert not inside.any()
        assert np.allclose(n[:, 2], 0.0, atol=1e-6)


def test_canopy_slopes_to_the_ground_and_keeps_out_of_the_twin():
    m = np.zeros((40, 40), bool)
    m[5:20, 5:35] = True
    surf = lambda x, y: np.full(np.shape(x), 10.0)         # noqa: E731
    pos, faces = fr.canopy_mesh(m, 0.0, 800.0, 20.0, surf, mean_h=15.0, exclude=(0.0, 0.0, 300.0, 800.0))
    assert len(faces)
    assert (tri_area(pos[:, :2], faces) > 0).all()
    assert pos[:, 2].max() <= 10.0 + 15.0 * 1.31 * (1 + fr.CROWN_JITTER) and pos[:, 2].min() == pytest.approx(9.5)
    cent = pos[faces][:, :, :2].mean(axis=1)
    assert (cent[:, 0] > 300.0 - 20.0).all()               # nothing over the excluded box (one rim cell at most)


def test_canopy_has_crowns_and_leaves_out_built_blocks():
    m = np.zeros((30, 30), bool)
    m[2:28, 2:28] = True
    surf = lambda x, y: np.full(np.shape(x), 0.0)          # noqa: E731
    pos, faces = fr.canopy_mesh(m, 0.0, 600.0, 20.0, surf, mean_h=15.0)
    inner = pos[(pos[:, 2] > 5.0)]
    # crowns: neighbouring nodes differ by metres, not a smooth hill (2026-11-29: suburbs read as hills from a drone)
    assert np.std(inner[:, 2]) > 2.0
    # houses under "tree cover": a block of footprints over the west half takes the canopy away there
    houses = [Polygon([(x, y), (x + 12, y), (x + 12, y + 12), (x, y + 12)])
              for x in range(40, 280, 20) for y in range(40, 560, 20)]
    built = fr.built_share(houses, 0.0, 600.0, 20.0, m.shape)
    assert built[10, 5] > 0.3 and built[10, 20] == 0.0
    pos2, faces2 = fr.canopy_mesh(m, 0.0, 600.0, 20.0, surf, mean_h=15.0, built=built)
    high = pos2[pos2[:, 2] > 5.0]
    assert len(high) and high[:, 0].min() > 260.0           # trees only east of the houses


def test_canopy_edges_are_steep():
    # a wood's edge drops within one node step, not over a whole cell: woods read as hills
    m = np.zeros((20, 20), bool)
    m[5:15, 5:15] = True
    surf = lambda x, y: np.full(np.shape(x), 0.0)          # noqa: E731
    pos, faces = fr.canopy_mesh(m, 0.0, 400.0, 20.0, surf, mean_h=15.0)
    row = pos[np.isclose(pos[:, 1], 200.0)]
    high, low = row[row[:, 2] > 5.0], row[row[:, 2] < 0.0]
    assert len(high) and len(low)
    assert high[:, 0].min() - low[low[:, 0] < high[:, 0].min(), 0].max() <= fr.CANOPY_NODE_M + 1e-6
    assert abs(high[:, 0].min() - 100.0) < fr.TREE_SPACING_M        # the edge where the wood is, not a cell out


def test_simplify_footprint_and_facades():
    small = Polygon([(0, 0), (5, 0.2), (10, 0), (10, 8), (0, 8)])
    assert len(fr.simplify_footprint(small).exterior.coords) == 5
    rgb, orm = fr.facade_texture((150, 92, 72), seed=1, px=256)
    assert rgb.shape == (256, 256, 3) and orm.shape == (256, 256, 3)
    assert rgb.mean() < 150 and (orm[..., 1] < 60).any()   # dark glass, glossy
    cols = fr.wall_colours([(10, 10, 10), (200, 200, 200), (100, 90, 80), (150, 140, 130)], "nl")
    assert len(cols) == 3 and cols[0][0] < cols[-1][0]
    assert fr.wall_colours([], "jp") == fr.REGION_WALLS["jp"]


def test_nodata_is_large_blank_areas_only():
    from twinmodel.ingest.farring_data import colour_match, nodata_mask
    img = np.full((200, 200, 3), 120, np.uint8)
    img[10:14, 10:14] = 255                                 # a white roof
    img[:, 150:] = 255                                     # outside the country
    m = nodata_mask(img, 1000)
    assert not m[11, 11] and m[:, 160].all()
    src = np.full((50, 50, 3), 60, np.uint8)
    ref = np.full((50, 50, 3), 120, np.uint8)
    assert colour_match(src, ref, np.ones((50, 50), bool)).mean() == pytest.approx(120, abs=1)


def test_every_ring_provider_is_credited():
    from twinmodel.ingest.farring_data import SOURCES
    assert set(SOURCES) <= set(regions.SOURCES)
    man = {"stats": {"far_ring": {"providers": ["ahn_wcs", "aws_terrain", "pdok_luchtfoto", "eox_s2cloudless_2016",
                                                "esa_worldcover", "3dbag_wfs"]}}}
    used = regions.used_sources({}, man)
    for p in ("eox_s2cloudless_2016", "esa_worldcover", "3dbag_wfs", "aws_terrain"):
        assert p in used
    assert "CC BY 4.0" in regions.attribution_text("X", {}, man)


def test_haze_defaults():
    h = fr.haze_settings(20000.0)
    assert h["aerial_perspective_view_distance_scale"] == 1.0 and 0.0 < h["second_fog_density"] < 0.002
    r, g, b = h["fog_sky_ambient_scale"]          # brighter than the sky's ambient light, and less blue (2026-11-29)
    assert r > g > b > 1.0


def _bake_far_ring(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "unreal", types.ModuleType("unreal"))
    monkeypatch.syspath_prepend(str(UE))
    spec_ = importlib.util.spec_from_file_location("bake_far_ring_under_test", UE / "bake_far_ring.py")
    mod = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(mod)
    monkeypatch.setattr(mod.bl, "content_dir_for", lambda root: str(tmp_path / "Content"))
    monkeypatch.setattr(mod, "log", lambda m: None)
    monkeypatch.setattr(mod, "warn", lambda m: None)
    return mod


def test_ring_credits_are_appended_once_beside_the_level(monkeypatch, tmp_path):
    bfr = _bake_far_ring(monkeypatch, tmp_path)
    ring_dir = tmp_path / "ring"
    ring_dir.mkdir()
    (ring_dir / "far_ring.json").write_text(json.dumps({"assets": [], "textures": {},
                                                        "attribution": "ATTRIBUTION_far_ring.md"}))
    (ring_dir / "ATTRIBUTION_far_ring.md").write_text("## EhvCentre: far landscape ring\n- ESA WorldCover\n")
    level = tmp_path / "Content" / "EhvCentre"
    level.mkdir(parents=True)
    (level / "ATTRIBUTION.md").write_text("# EhvCentre: data sources and licences\n- OSM\n")
    ring = bfr.load_ring(str(ring_dir / "far_ring.json"))
    bfr.append_attribution(ring, "EhvCentre", "/Game/Carla/Maps/Twins")
    bfr.append_attribution(ring, "EhvCentre", "/Game/Carla/Maps/Twins")   # a re-run replaces, never doubles
    text = (level / "ATTRIBUTION.md").read_text()
    assert text.startswith("# EhvCentre") and "- OSM" in text
    assert text.count("ESA WorldCover") == 1 and text.count(bfr.ATTR_BEGIN) == 1


def test_whole_twin_only_for_twins_up_to_3_km(monkeypatch, tmp_path):
    bfr = _bake_far_ring(monkeypatch, tmp_path)
    city = {"spec": {"inner": [-4545.0, -3960.0, 4557.0, 3957.0]}}       # EhvCity: keeps streaming (HLODs)
    assert bfr.twin_size_m(city) > bfr.WHOLE_TWIN_MAX_M
    assert bfr.load_whole_twin(city, "auto") == 0
    assert bfr.load_whole_twin({"spec": {"inner": list(RECT)}}, "off") == 0


def test_far_photos_fade_into_haze_with_distance():
    img = np.full((200, 200, 3), 60, np.uint8)
    out = fr.bake_haze(img, (-30000.0, -30000.0, 30000.0, 30000.0), (0.0, 0.0))
    assert abs(int(out[100, 100, 0]) - 60) <= 1                    # the middle: no haze
    corner = out[0, 0].astype(int)
    assert corner[2] > 150 and corner[2] > corner[0]                 # 42 km out: mostly the light blue-grey haze


def test_canopy_outline_is_crowns_not_spikes():
    # seen from the side: neighbouring nodes of a crown belong together (until 2026-12-16 every 10 m node had its own
    # random height, a saw's outline), and the wood still has single trees
    m = np.zeros((40, 40), bool)
    m[10:30, 5:35] = True
    surf = lambda x, y: np.zeros(np.shape(x))              # noqa: E731
    pos, _ = fr.canopy_mesh(m, 0.0, 400.0, 10.0, surf, mean_h=15.0)
    xs = np.unique(pos[:, 0])
    line = np.array([pos[np.isclose(pos[:, 0], x), 2].max() for x in xs if 60 < x < 340])
    assert np.diff(xs).max() <= fr.CANOPY_NODE_M + 1e-6
    assert np.abs(np.diff(line)).max() < 5.0 and np.std(line) > 0.3


def test_woods_near_the_twin_are_single_trees():
    m = np.ones((100, 100), bool)
    m[:, :50] = False
    rect = (400.0, 400.0, 600.0, 600.0)
    surf = lambda x, y: np.full(np.shape(x), 2.0)          # noqa: E731
    t, reach = fr.wood_trees(m, 0.0, 1000.0, 10.0, surf, rect, 300.0, 100000)
    assert reach == 300.0 and len(t) > 1000
    d = fr.rect_gap(t[:, 0], t[:, 1], rect)
    assert (t[:, 0] >= 500.0).all() and d.min() > 3.0 and d.max() <= 300.0      # in the wood, not in the twin
    assert np.allclose(t[:, 2], 2.0) and t[:, 3].min() > 8.0 and t[:, 3].max() < 22.0
    few, reach = fr.wood_trees(m, 0.0, 1000.0, 10.0, surf, rect, 300.0, 200)
    assert len(few) == 200 and fr.rect_gap(few[:, 0], few[:, 1], rect).max() <= reach < 300.0   # the nearest ones
    none, _ = fr.wood_trees(m, 0.0, 1000.0, 10.0, surf, rect, 300.0, 100000, built=np.ones((100, 100)))
    assert len(none) == 0


def test_marker_is_a_tiny_closed_mesh_deep_under_the_trees():
    t = np.array([[0.0, 0.0, 3.0, 15.0, 0.0], [9.0, 9.0, -1.0, 15.0, 0.0]])
    m = fr.marker_part(t, (0.0, 0.0, 10.0, 20.0))
    assert m.n_tris == 4 and np.allclose(m.positions.mean(axis=0), [5.0, 10.0, -41.0]) and np.ptp(m.positions) > 0
    P = m.positions[m.faces]
    n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    assert (np.einsum("ij,ij->i", n, P.mean(axis=1) - m.positions.mean(axis=0)) > 0).all()       # faces outwards


def test_twin_extent_counts_water_past_the_ground(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("far_ring_tool", Path(__file__).parents[1] / "tools" / "far_ring.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    def a(kind, x0, x1):
        return {"kind": kind, "file": "none.glb", "bbox_ue": {"min": [x0 * 100, -70000, 0], "max": [x1 * 100, 70000, 0]}}
    man = {"assets": [a("groundplane", -700, 160), a("water", 0, 220), a("building_3dbag", 0, 400)]}
    rect, _ = tool.twin_extent(man, tmp_path)
    assert rect == (-700.0, -700.0, 220.0, 700.0)        # EuropoortPort: the ring starts where the twin's water ends


def test_canopy_looks_are_autumn_and_bare_colours_of_the_same_woods(tmp_path):
    spec = importlib.util.spec_from_file_location("far_ring_tool", Path(__file__).parents[1] / "tools" / "far_ring.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    rng = np.random.default_rng(3)
    img = np.clip(rng.normal((70, 105, 55), 18, (64, 64, 3)), 0, 255).astype(np.uint8)     # a wood seen from above
    g, au, ba = (tool.canopy_texture(img, k).astype(float) for k in ("green", "autumn", "bare"))
    assert np.array_equal(g, tool.canopy_texture(img).astype(float))                     # green as before
    mean = {k: v.reshape(-1, 3).mean(axis=0) for k, v in (("green", g), ("autumn", au), ("bare", ba))}
    assert mean["green"][1] > mean["green"][0]                                            # green: G over R
    ratio = {k: (m[0] / m[1], m[2] / m[1]) for k, m in mean.items()}
    assert ratio["autumn"][0] > ratio["green"][0] + 0.2 and ratio["autumn"][1] < ratio["green"][1]   # yellower
    assert mean["bare"][0] > mean["bare"][2] and np.ptp(mean["bare"]) < np.ptp(mean["autumn"])   # grey-brown
    assert mean["bare"].mean() > mean["green"].mean()                                     # twigs lighter than shade
    assert np.corrcoef(g.mean(axis=2).ravel(), au.mean(axis=2).ravel())[0, 1] > 0.5      # the photo's detail kept
    part = fr.MeshPart(np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]), np.array([[0, 1, 2]]), np.zeros((3, 2)))
    assets = []
    tool.write_part(tmp_path, "X_FR_canopy_n0_autumn", part, "fr_n0_canopy_autumn", "farring_canopy", "fr_n0",
                    assets, look="autumn")
    tool.write_part(tmp_path, "X_FR_ground_n0", part, "fr_n0", "farring_ground", "fr_n0", assets)
    assert assets[0]["look"] == "autumn" and "look" not in assets[1]


def test_the_ring_takes_the_twins_height_file_offset(tmp_path):
    """HelsinkiSenate on the city's terrain model (net80 2026-12-24): the global tiles round it stand ~24 m higher;
    the ring's DEM layers take the offset the build found (report.json), --terrain-shift overrides, the sea does not move."""
    from types import SimpleNamespace
    spec = importlib.util.spec_from_file_location("far_ring_tool", Path(__file__).parents[1] / "tools" / "far_ring.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    ue = tmp_path / "ue"
    ue.mkdir()
    assert tool.terrain_shift(SimpleNamespace(terrain_shift=None), ue) == 0.0          # no report: no shift
    (tmp_path / "report.json").write_text(json.dumps({"elevation": {"source": "geotiff", "height_file": {
        "file": "t.tif", "credit": "x", "fallback": "aws_terrain", "fallback_offset_m": -23.9}}}))
    assert tool.terrain_shift(SimpleNamespace(terrain_shift=None), ue) == -23.9
    assert tool.terrain_shift(SimpleNamespace(terrain_shift=1.5), ue) == 1.5
    assert tool.terrain_shift(SimpleNamespace(terrain_shift=None), None) == 0.0
