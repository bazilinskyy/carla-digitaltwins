"""tools/cycle_paths.py: red cycle paths cut into the twin's own surface meshes."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from twinmodel.export.ue import gltf_to_model, read_glb, write_glb

TOOL = Path(__file__).resolve().parents[1] / "tools" / "cycle_paths.py"


def _tool():
    spec = importlib.util.spec_from_file_location("cycle_paths_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


XODR = """<?xml version="1.0"?>
<OpenDRIVE><header revMajor="1" revMinor="4"><userData code="twinPaving" value="clinker"/></header>
<road id="1" length="40" junction="-1">
 <planView><geometry s="0" x="0" y="10" hdg="0" length="40"><line/></geometry></planView>
 <lanes><laneSection s="0">
   <left><lane id="1" type="driving"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane></left>
   <center><lane id="0" type="none"/></center>
   <right><lane id="-1" type="driving"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane>
          <lane id="-2" type="biking"><width sOffset="0" a="2" b="0" c="0" d="0"/></lane></right>
 </laneSection></lanes></road>
</OpenDRIVE>
"""


def _square(path, x0, y0, x1, y1, z=1.0):
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    n = np.tile([0.0, 0.0, 1.0], (4, 1))
    uv = v[:, :2] * 0.1
    f = np.array([[0, 1, 2], [0, 2, 3]])
    return write_glb(path, path.stem, v, n, uv, f, "road")


def _export(tmp_path):
    ue = tmp_path / "ue"
    (ue / "meshes").mkdir(parents=True)
    bb = _square(ue / "meshes" / "T_road.glb", 0, 0, 40, 20)
    man = {"name": "T", "country": "NL", "geo_reference": "+proj=tmerc +lat_0=51.4 +lon_0=5.4 +k=1 +x_0=0 +y_0=0",
           "bbox_wgs84": [51.39, 5.39, 51.41, 5.41], "textures": {},
           "assets": [{"file": "meshes/T_road.glb", "asset": "T_road", "layer": 0, "kind": "drivable",
                       "material": "road", "semantic": "Road", "tile": [0, 0], "bbox_ue": bb}]}
    (ue / "manifest.json").write_text(json.dumps(man))
    (tmp_path / "m.xodr").write_text(XODR)
    return ue


def test_the_biking_lane_is_cut_out_of_the_road_mesh_flush_and_red(tmp_path):
    cp = _tool()
    ue = _export(tmp_path)
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", bgt=False, log=lambda *_: None, tex_px=64)
    assert abs(rep["painted_m2"]["drivable"] - 80.0) < 1.0              # 40 m x 2 m biking lane
    man = json.loads((ue / "manifest.json").read_text())
    red = [a for a in man["assets"] if a.get("cycle_path")]
    assert len(red) == 1 and red[0]["texture"] == "paving_red_asphalt" and red[0]["kind"] == "drivable"
    assert "paving_red_asphalt" in man["textures"]
    g = read_glb(ue / red[0]["file"])
    v = gltf_to_model(g["positions"])
    assert np.allclose(v[:, 2], 1.0)                                    # flush: the road's own height
    assert v[:, 1].min() > 5.0 - 1e-6 and v[:, 1].max() < 7.0 + 1e-6     # y 5-7: right of the car lane
    rest = read_glb(ue / "meshes" / "T_road.glb")
    rv, rf = gltf_to_model(rest["positions"]), rest["faces"]
    t = rv[rf]
    area = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum()
    assert abs(area - (800.0 - 80.0)) < 1.0                             # the rest keeps the remaining road
    # the rest keeps its own UVs (interpolated): uv = 0.1 * xy
    assert np.allclose(rest["uvs"], 0.1 * rv[:, :2], atol=1e-4)


def test_car_lanes_win_over_a_bgt_polygon_and_restore_undoes(tmp_path):
    cp = _tool()
    ue = _export(tmp_path)
    # a BGT cycle path that reaches 1 m into the right car lane (y 6..8 is the right lane: 7..10 at 3 m)
    bgt = [[[(0.0, 2.0), (40.0, 2.0), (40.0, 8.0), (0.0, 8.0), (0.0, 2.0)]]]
    red, where = cp.red_region(bgt, tmp_path / "m.xodr", log=lambda *_: None)
    assert where["bgt"] == 1 and where["biking_lanes"] == 1
    assert red.bounds[3] <= 7.0 + 0.05                                  # cut at the car lane's edge (y = 7)
    assert abs(red.area - 40.0 * 5.0) < 2.0
    cp.apply(ue, "NL", tmp_path / "m.xodr", bgt=False, log=lambda *_: None, tex_px=64)
    assert cp.restore(ue)
    man = json.loads((ue / "manifest.json").read_text())
    assert not any(a.get("cycle_path") for a in man["assets"]) and "cycle_paths" not in man
    assert len(read_glb(ue / "meshes" / "T_road.glb")["faces"]) == 2


def test_no_red_outside_the_netherlands_and_the_header_is_marked(tmp_path):
    cp = _tool()
    ue = _export(tmp_path)
    assert cp.apply(ue, "ES", tmp_path / "m.xodr", bgt=False, log=lambda *_: None, tex_px=64)["area_m2"] == 0.0
    out = tmp_path / "out.xodr"
    assert cp.mark_xodr(tmp_path / "m.xodr", out) == "clinker,red_asphalt"
    assert 'value="clinker,red_asphalt"' in out.read_text()


def test_bgt_paths_never_paint_the_carriageway(tmp_path):
    # a BGT path across the road mesh (a cycle crossing over a side street): red on the road only where the
    # OpenDRIVE has a biking lane (2026-11-29: red spilled onto the junction in twin_eindhoven)
    cp = _tool()
    red_cw, _ = cp.red_region([[[(10.0, -5.0), (14.0, -5.0), (14.0, 25.0), (10.0, 25.0), (10.0, -5.0)]]],
                              tmp_path / "m.xodr" if (tmp_path / "m.xodr").exists() else None, log=lambda *_: None,
                              carriageway=True)
    assert red_cw is None
    ue = _export(tmp_path)
    cp.fetch_bgt = lambda *a, **k: [[[(10.0, -5.0), (14.0, -5.0), (14.0, 25.0), (10.0, 25.0), (10.0, -5.0)]]]
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", bgt=True, log=lambda *_: None, tex_px=64)
    assert abs(rep["painted_m2"]["drivable"] - 80.0) < 1.0      # the biking lane only, not the 4 m crossing strip


def test_an_edge_band_and_footway_tiles_beside_the_red(tmp_path):
    """The footway beside a Dutch cycle path is its own surface (cycle77): a light edge band along the red's edges
    that are not a car lane, cut into the sidewalk meshes, and the BGT's tiled footways beyond it as footway tiles;
    nothing of either on the carriageway."""
    cp = _tool()
    ue = _export(tmp_path)
    man = json.loads((ue / "manifest.json").read_text())
    bb = _square(ue / "meshes" / "T_walk.glb", 0, 0, 40, 4.99)          # the pavement beside the biking lane (y 5-7)
    man["assets"].append({"file": "meshes/T_walk.glb", "asset": "T_walk", "layer": 0, "kind": "sidewalk",
                          "material": "sidewalk", "semantic": "Sidewalk", "tile": [0, 0], "bbox_ue": bb})
    (ue / "manifest.json").write_text(json.dumps(man))
    # the regions: the band hugs the red's outer edge (y 4.88-5), not its edge on the car lane (y 7)
    red, _ = cp.red_region([], tmp_path / "m.xodr", log=lambda *_: None)
    walk = [[[(0.0, 1.0), (40.0, 1.0), (40.0, 4.95), (0.0, 4.95), (0.0, 1.0)]]]
    band, foot = cp.footway_regions(walk, red, tmp_path / "m.xodr")
    import shapely
    along = band.intersection(shapely.box(0.5, -10, 39.5, 30))         # (the ends of a road that just stops get a cap)
    assert along.bounds[1] > 4.85 and along.bounds[3] < 5.0 + 1e-6
    assert abs(foot.area - 40.0 * (5.0 - cp.BAND_M - 1.0)) < 1.0 and foot.bounds[3] <= 5.0 - cp.BAND_M + 1e-6
    # painted: the band on the sidewalk mesh, with its own texture; the red on the road as before
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", bgt=False, log=lambda *_: None, tex_px=64)
    assert "tiles" not in rep["footway"] or rep["footway"]["tiles"]["assets"] == 0      # tiles: only on request
    man = json.loads((ue / "manifest.json").read_text())
    eb = [a for a in man["assets"] if a.get("edge_band")]
    assert len(eb) == 1 and eb[0]["kind"] == "sidewalk" and eb[0]["texture"] == cp.BAND_KEY
    assert cp.BAND_KEY in man["textures"] and rep["footway"]["concrete_band"]["m2"] > 40 * 0.1
    v = gltf_to_model(read_glb(ue / eb[0]["file"])["positions"])
    assert v[:, 1].min() > 4.85 - 1e-6 and np.allclose(v[:, 2], 1.0)
    assert cp.restore(ue)
    man = json.loads((ue / "manifest.json").read_text())
    assert not any(a.get("cycle_path") for a in man["assets"])


def _grid_mesh(x0, y0, x1, y1, step, z=1.0):
    """A flat mesh of right triangles, `step` m apart (as the export's 5 m ground grids, finer here)."""
    xs, ys = np.arange(x0, x1 + 1e-9, step), np.arange(y0, y1 + 1e-9, step)
    gx, gy = np.meshgrid(xs, ys)
    v = np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, z)])
    nx = len(xs)
    f = []
    for j in range(len(ys) - 1):
        for i in range(nx - 1):
            a, b, c, d = j * nx + i, j * nx + i + 1, (j + 1) * nx + i + 1, (j + 1) * nx + i
            f += [[a, b, c], [a, c, d]]
    return v, np.tile([0.0, 0.0, 1.0], (len(v), 1)), v[:, :2] * 0.1, np.array(f)


def _cover(parts):
    import shapely
    polys = []
    for v, f in parts:
        if len(f):
            p = shapely.polygons(v[f][:, :, :2])
            polys += [q for q in p if q.is_valid and q.area > 0]
    return shapely.unary_union(polys)


def test_cutting_pass_after_pass_along_the_same_edge_leaves_no_hole():
    """tiles80: the red, then its edge band, then the footway tiles are each cut into the meshes the pass before left.
    The cuts make small triangles along the red's edge, and the next pass along the band's edges used to drop every
    piece under 0.02 m2 from both sides: rows of black slits along the band and sawtooth holes beside the tiles. Now
    every piece is kept (or a sliver stays with its triangle) and the surface stays whole, pass after pass."""
    import shapely
    from shapely.geometry import Polygon
    cp = _tool()
    v, n, uv, f = _grid_mesh(0, 0, 20, 20, 0.4)
    src = _cover([(v, f)])
    # a cycle path at a slant to the grid, its 0.12 m band, a footway beyond it with a wobbly real-world edge
    red = Polygon([(0, 8.03), (20, 9.71), (20, 11.71), (0, 10.03)])
    halo = red.buffer(cp.BAND_M, join_style=2)
    band = halo.difference(red)
    walk = Polygon([(0, 10.0)] + [(x, 12.9 + 0.13 * np.sin(x * 1.7)) for x in np.arange(0, 20.01, 0.37)]
                   + [(20, 15.0), (0, 15.0)])
    foot = walk.difference(halo)
    pieces = []
    rest = (v, n, uv, f)
    for reg in (red, band, foot):
        shapely.prepare(reg)
        rest, part, m2 = cp.split_mesh(*rest, reg, prepared=True)
        pieces.append(part)
        assert abs(m2 - _cover([(part[0], part[2])]).area) < 1e-6
    out = _cover([(rest[0], rest[3])] + [(p[0], p[2]) for p in pieces])
    lost = src.difference(out)
    assert lost.area < 1e-6, f"{lost.area:.4f} m2 of holes"
    # each painted piece is where its region is (to a sliver), and the band is all there along the path
    for reg, part in zip((red, band, foot), pieces):
        cov = _cover([(part[0], part[2])])
        assert cov.symmetric_difference(reg.intersection(src)).area < 0.01 * reg.intersection(src).area + 0.02
    bandcov = _cover([(pieces[1][0], pieces[1][2])])
    assert bandcov.area > 0.9 * band.intersection(src).area
    # flush: every piece at the height of the mesh it came from
    assert np.allclose(rest[0][:, 2], 1.0) and all(np.allclose(p[0][:, 2], 1.0) for p in pieces)


def test_a_sliver_cut_off_stays_with_its_triangle():
    """A region that only grazes a triangle (a corner under MIN_PIECE_M2, a small share of it, and within SNAP_M of
    the outline) does not cut it: no needle triangles (Unreal's tangents and Nanite make dark streaks of them), and
    nothing is lost. A corner that reaches further is cut, however small its share (tiles80 2026-12-23)."""
    from shapely.geometry import Polygon
    cp = _tool()
    v = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0]], float)
    n = np.tile([0.0, 0.0, 1.0], (3, 1))
    f = np.array([[0, 1, 2]])
    e = cp.SNAP_M * 0.6
    graze = Polygon([(-1, -1), (e, -1), (e, e), (-1, e)])                  # a corner within SNAP_M
    rest, part, m2 = cp.split_mesh(v, n, v[:, :2], f, graze)
    assert len(part[2]) == 0 and len(rest[3]) == 1 and m2 == 0.0
    most = Polygon([(-1, -1), (5, -1), (5, 5), (-1, 5)]).difference(graze)  # all of it but that corner
    rest, part, m2 = cp.split_mesh(v, n, v[:, :2], f, most)
    assert len(rest[3]) == 0 and len(part[2]) == 1 and abs(m2 - 8.0) < 1e-9
    corner = Polygon([(-1, -1), (0.05, -1), (0.05, 0.05), (-1, 0.05)])    # 0.0025 m2, but 5 cm out: cut
    rest, part, m2 = cp.split_mesh(v, n, v[:, :2], f, corner)
    assert abs(m2 - 0.0025) < 1e-9 and abs(_cover([(rest[0], rest[3])]).area - (8.0 - 0.0025)) < 1e-9
    half = Polygon([(-1, -1), (1, -1), (1, 5), (-1, 5)])                    # a real cut: both sides kept
    rest, part, m2 = cp.split_mesh(v, n, v[:, :2], f, half)
    assert abs(m2 - (8.0 - 0.5 * 3 * 3)) < 1e-9
    assert abs(_cover([(rest[0], rest[3])]).area + m2 - 8.0) < 1e-9


def test_a_long_thin_triangle_never_moves_the_outline():
    """A long thin triangle across the outline whose tip is under 2 % of it (TUeCampusWin ground_2_m2, 3.7 m x 0.23
    m) went whole to the bigger side: a red spike 0.23 m out of the path, or, mirrored, a ground sliver 1 m into it
    with a step in the band beside it. Now the painted part follows the region to SNAP_M either way."""
    import shapely
    from shapely.geometry import Polygon
    cp = _tool()
    v = np.array([[605.228, -263.654, 1.0], [605.0, -260.0, 1.0], [605.0, -263.727, 1.0]])
    n = np.tile([0.0, 0.0, 1.0], (3, 1))
    f = np.array([[0, 1, 2]])
    tri = Polygon(v[:, :2])
    for red in (shapely.box(600, -270, 610, -260.23),                    # the tip (0.004 m2, 1 %) outside
                shapely.box(600, -260.6, 610, -250)):                    # mirrored: only the tip (0.016 m2, 4 %) red
        rest, part, m2 = cp.split_mesh(v, n, v[:, :2], f, red)
        want = tri.intersection(red)
        got = _cover([(part[0], part[2])])
        assert got.symmetric_difference(want).area < 1e-6 and abs(m2 - want.area) < 1e-6
        assert got.hausdorff_distance(want) < cp.SNAP_M if not got.is_empty else want.is_empty
        assert abs(_cover([(rest[0], rest[3])]).area + m2 - tri.area) < 1e-6


def test_the_edge_band_is_not_dropped_from_long_triangles():
    """A 0.12 m edge band across long terrain triangles is under 2 % of each: it was left out of them, so the band had
    gaps (TUeCampusWin: 1373 m of the red's outline without band). The band is cut out of every triangle it crosses."""
    import shapely
    cp = _tool()
    xs = np.arange(0.0, 10.01, 0.5)
    v = np.array([[x, 0.0, 1.0] for x in xs] + [[x + 0.25, 12.0, 1.0] for x in xs])
    k = len(xs)
    f = np.array([[i, i + 1, k + i] for i in range(k - 1)] + [[i + 1, k + i + 1, k + i] for i in range(k - 1)])
    n = np.tile([0.0, 0.0, 1.0], (len(v), 1))
    red = shapely.box(-5, 6.0, 15, 30)
    band = red.buffer(cp.BAND_M, join_style=2).difference(red)
    rest, part, m2 = cp.split_mesh(v, n, v[:, :2], f, red)
    rest, bpart, b2 = cp.split_mesh(*rest, band)
    surf = _cover([(v, f)])
    want = surf.intersection(band)
    assert abs(b2 - want.area) < 1e-6 and _cover([(bpart[0], bpart[2])]).symmetric_difference(want).area < 1e-6


def test_paving_uvs_stay_small_and_line_up():
    """Piece UVs are metres / TILE_M less a whole multiple of UV_STEP: small numbers (the bake keeps 16-bit UVs or a
    short float mantissa, and at a few km the tile joints wobbled), and the same pattern on every piece."""
    sys.path.insert(0, str(TOOL.parent))
    import paving_textures as pt
    rng = np.random.default_rng(3)
    for x0 in (0.0, 470.0, -3100.0, 2950.0):
        xy = rng.uniform(0, 20, (50, 2)) + [x0, -x0 / 2]
        uv, off = pt.tile_uv(xy)
        assert np.all(uv >= 0) and np.all(uv < pt.UV_STEP + 20 / pt.TILE_M)
        assert np.allclose(np.mod(off, pt.UV_STEP), 0)
        assert np.allclose(np.mod(uv - xy / pt.TILE_M + 0.5, 1.0), 0.5)       # whole UV units off: seamless
        uv2, _ = pt.tile_uv(xy[:5], off)
        assert np.allclose(uv2, uv[:5])


def test_polygons_of_nested_results():
    from shapely.geometry import GeometryCollection, LineString, MultiPolygon, Polygon
    cp = _tool()
    a, b = Polygon([(0, 0), (1, 0), (1, 1)]), Polygon([(2, 0), (3, 0), (3, 1)])
    g = GeometryCollection([LineString([(0, 0), (1, 1)]), MultiPolygon([a, b])])
    assert len(cp._polygons(g)) == 2 and abs(sum(t.size for t in cp._triangles(g)) - 12) == 0


def _walk_export(tmp_path):
    """The test export with a pavement mesh (y 0-4.99) beside the biking lane (y 5-7) of XODR."""
    ue = _export(tmp_path)
    man = json.loads((ue / "manifest.json").read_text())
    bb = _square(ue / "meshes" / "T_walk.glb", 0, 0, 40, 4.99)
    man["assets"].append({"file": "meshes/T_walk.glb", "asset": "T_walk", "layer": 0, "kind": "sidewalk",
                          "material": "sidewalk", "semantic": "Sidewalk", "tile": [0, 0], "bbox_ue": bb})
    (ue / "manifest.json").write_text(json.dumps(man))
    return ue


WALK = [[[(0.0, 1.0), (40.0, 1.0), (40.0, 4.95), (0.0, 4.95), (0.0, 1.0)]]]


def _fake_bgt(cp, monkeypatch, asked, walk=None, plus=None):
    walk = WALK if walk is None else walk
    plus = [None] * len(walk) if plus is None else plus

    def fake(man, cache, log=print, timeout=120, functie="fietspad", surface="gesloten verharding", with_plus=False):
        asked.append((functie, surface))
        w = walk if functie == "voetpad" else []
        return (w, plus if functie == "voetpad" else []) if with_plus else w
    monkeypatch.setattr(cp, "fetch_bgt", fake)


def test_footway_tiles_are_on_by_default_in_the_netherlands(tmp_path, monkeypatch):
    """Pavlo, 2026-12-22 ("Turn them on"): the BGT's tiled footways get footway tiles by default in the Netherlands;
    `--no-footway-tiles` (apply tiles=False) leaves them out; asked only for voetpad with an open surface."""
    cp = _tool()
    asked = []
    _fake_bgt(cp, monkeypatch, asked)
    ue = _walk_export(tmp_path)
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
    assert rep["footway"]["tiles_on"] and rep["footway"]["tiles"]["assets"] == 1
    assert ("voetpad", "open verharding") in asked and ("voetpad", "gesloten verharding") not in asked
    man = json.loads((ue / "manifest.json").read_text())
    fw = [a for a in man["assets"] if a.get("footway") and not a.get("default_tiles")]
    assert len(fw) == 1 and fw[0]["texture"] == cp.FOOT_KEY and cp.FOOT_KEY in man["textures"]
    v = gltf_to_model(read_glb(ue / fw[0]["file"])["positions"])
    assert v[:, 1].min() > 1.0 - 1e-6 and v[:, 1].max() < 5.0 - cp.BAND_M + 1e-6 and np.allclose(v[:, 2], 1.0)
    # off on request
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    assert not rep["footway"]["tiles_on"] and rep["footway"]["tiles"]["assets"] == 0
    man = json.loads((ue / "manifest.json").read_text())
    assert not any(a.get("footway") for a in man["assets"]) and any(a.get("edge_band") for a in man["assets"])
    # the command line: the default, and the switch
    calls = []
    monkeypatch.setattr(cp, "apply", lambda *a, **k: calls.append(k) or {})
    cp.main([str(ue)])
    cp.main([str(ue), "--no-footway-tiles"])
    assert calls[0]["tiles"] is None and calls[1]["tiles"] is False
    assert calls[0]["default_tiles"] is None


def test_the_rest_of_a_dutch_pavement_gets_plain_tiles(tmp_path, monkeypatch):
    """net80 (2026-12-23): the pavement where the BGT has no tiled footway (here y 0-1, the BGT's footway is y 1-4.95)
    kept the level's checkerboard beside the tiles; now it gets the same plain tiles (default_tiles); off on request
    and with the tiles off; never on the carriageway."""
    cp = _tool()
    _fake_bgt(cp, monkeypatch, [])
    ue = _walk_export(tmp_path)
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
    assert rep["footway"]["default_tiles"]["assets"] == 1
    man = json.loads((ue / "manifest.json").read_text())
    d = [a for a in man["assets"] if a.get("default_tiles")]
    assert len(d) == 1 and d[0]["texture"] == cp.FOOT_KEY and d[0]["kind"] == "sidewalk"
    v = gltf_to_model(read_glb(ue / d[0]["file"])["positions"])
    assert v[:, 1].min() > -1e-6 and v[:, 1].max() < 1.0 + 1e-6            # the strip the BGT footway left
    assert not any(a.get("default_tiles") and a["kind"] == "drivable" for a in man["assets"])
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, default_tiles=False)
    assert "default_tiles" not in rep["footway"]
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    assert "default_tiles" not in rep["footway"]


def test_no_footway_tiles_outside_the_netherlands(tmp_path, monkeypatch):
    cp = _tool()
    asked = []
    _fake_bgt(cp, monkeypatch, asked)
    ue = _walk_export(tmp_path)
    rep = cp.apply(ue, "ES", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
    assert asked == [] and rep["area_m2"] == 0.0
    man = json.loads((ue / "manifest.json").read_text())
    assert not any(a.get("cycle_path") for a in man["assets"])


def test_footway_tiles_where_there_is_no_cycle_path(tmp_path, monkeypatch):
    """A Dutch twin (or part of one) with tiled footways but no cycle path still gets its tiles (no edge band)."""
    cp = _tool()
    _fake_bgt(cp, monkeypatch, [])
    ue = _walk_export(tmp_path)
    (tmp_path / "m.xodr").write_text(XODR.replace('type="biking"', 'type="shoulder"'))
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
    assert rep["footway"]["tiles"]["assets"] == 1 and not rep["painted_m2"]
    man = json.loads((ue / "manifest.json").read_text())
    assert not any(a.get("edge_band") for a in man["assets"]) and cp.KEY not in man["textures"]
    fw = [a for a in man["assets"] if a.get("footway")][0]
    v = gltf_to_model(read_glb(ue / fw["file"])["positions"])
    assert v[:, 1].min() > 1.0 - 1e-6 and v[:, 1].max() < 4.95 + 1e-6


def test_only_the_tiled_bgt_footways_are_kept(tmp_path, monkeypatch):
    """fetch_bgt keeps only the asked surface: voetpad with "open verharding" (tiles, bricks) gets tiles; asphalt or
    concrete footways ("gesloten verharding") and unpaved ones keep the pavement's own paving; raised ones are left."""
    import sys
    import types
    cp = _tool()
    x0, y0 = 161000.0, 383000.0          # RD New, Eindhoven

    def sq(dx):
        return {"type": "Polygon", "coordinates": [[[x0 + dx, y0], [x0 + dx + 10, y0], [x0 + dx + 10, y0 + 3],
                                                    [x0 + dx, y0 + 3], [x0 + dx, y0]]]}
    feats = [{"properties": {"functie": "voetpad", "fysiek_voorkomen": "open verharding"}, "geometry": sq(0)},
             {"properties": {"functie": "voetpad", "fysiek_voorkomen": "gesloten verharding"}, "geometry": sq(20)},
             {"properties": {"functie": "voetpad", "fysiek_voorkomen": "onverhard"}, "geometry": sq(40)},
             {"properties": {"functie": "voetpad", "fysiek_voorkomen": "open verharding",
                             "relatieve_hoogteligging": 1}, "geometry": sq(60)}]
    seen = []

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"features": feats, "links": []}

    def get(url, params=None, timeout=None, headers=None):
        seen.append(params)
        return R()
    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(get=get))
    man = {"geo_reference": "+proj=tmerc +lat_0=51.44 +lon_0=5.48 +k=1 +x_0=0 +y_0=0 +datum=WGS84 +units=m",
           "bbox_wgs84": [51.43, 5.47, 51.45, 5.49]}
    polys = cp.fetch_bgt(man, tmp_path / "bgt_footway.json", log=lambda *_: None, functie="voetpad",
                         surface=cp.FOOT_SURFACE)
    assert len(polys) == 1 and "functie = 'voetpad'" in seen[0]["filter"]
    # the finer surface comes along (cache version 2); an old cache without it is fetched again
    feats[0]["properties"]["plus_fysiek_voorkomen"] = "gebakken klinkers"
    polys, plus = cp.fetch_bgt(man, tmp_path / "bgt_footway.json", log=lambda *_: None, functie="voetpad",
                               surface=cp.FOOT_SURFACE, with_plus=True)
    assert plus == [None] and len(seen) == 1                       # from the cache made above
    old = json.loads((tmp_path / "bgt_footway.json").read_text())
    old.pop("plus"); old["version"] = 1
    (tmp_path / "bgt_footway.json").write_text(json.dumps(old))
    polys, plus = cp.fetch_bgt(man, tmp_path / "bgt_footway.json", log=lambda *_: None, functie="voetpad",
                               surface=cp.FOOT_SURFACE, with_plus=True)
    assert plus == ["gebakken klinkers"] and len(seen) == 2 and len(polys) == 1
    from shapely.geometry import Polygon
    assert abs(Polygon(polys[0][0]).area - 30.0) < 0.5
    assert cp.FOOT_SURFACE == "open verharding"


def test_brick_footways_get_the_clinker_paving_and_tiles_the_rest(tmp_path, monkeypatch):
    """The BGT's finer surface (plus_fysiek_voorkomen) picks the footway's paving: gebakken klinkers -> the brick
    streets' clinker, betonstraatstenen -> grey pavers, tegels / sierbestrating / no value -> 30 x 30 cm tiles."""
    cp = _tool()
    assert cp.foot_style("gebakken klinkers") == "clinker" and cp.foot_style("Betonstraatstenen") == "pavers"
    assert cp.foot_style("tegels") == cp.foot_style(None) == cp.foot_style("sierbestrating") == "tiles"
    walk = [[[(0.0, 1.0), (20.0, 1.0), (20.0, 4.95), (0.0, 4.95), (0.0, 1.0)]],
            [[(20.0, 1.0), (40.0, 1.0), (40.0, 4.95), (20.0, 4.95), (20.0, 1.0)]]]
    _fake_bgt(cp, monkeypatch, [], walk=walk, plus=["gebakken klinkers", None])
    ue = _walk_export(tmp_path)
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
    assert rep["footway"]["footway_styles"] == {"clinker": 1, "tiles": 1}
    assert rep["footway"]["clinker"]["assets"] == 1 and rep["footway"]["tiles"]["assets"] == 1
    man = json.loads((ue / "manifest.json").read_text())
    fw = {a["texture"]: a for a in man["assets"] if a.get("footway") and not a.get("default_tiles")}
    assert set(fw) == {"paving_clinker", cp.FOOT_KEY} and "paving_clinker" in man["textures"]
    vk = gltf_to_model(read_glb(ue / fw["paving_clinker"]["file"])["positions"])
    vt = gltf_to_model(read_glb(ue / fw[cp.FOOT_KEY]["file"])["positions"])
    assert vk[:, 0].max() < 20.0 + 1e-6 and vt[:, 0].min() > 20.0 - 1e-6
    assert fw["paving_clinker"]["asset"].endswith("_fwk") and fw[cp.FOOT_KEY]["asset"].endswith("_fw")
    # a re-run restores first: the same pieces again, nothing doubled
    cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
    man = json.loads((ue / "manifest.json").read_text())
    assert sum(1 for a in man["assets"] if a.get("footway") and not a.get("default_tiles")) == 2
    assert sum(1 for a in man["assets"] if a.get("default_tiles")) == 1


def test_mark_xodr_keeps_the_line_ends(tmp_path):
    """A level's OpenDRIVE copied from the Windows tree has CRLF line ends: the mark adds one header line and keeps
    every other byte (the in-place job copies it back into the level and coupled-carla's map folder)."""
    cp = _tool()
    src = tmp_path / "a.xodr"
    body = XODR.replace("\n", "\r\n")
    src.write_bytes(body.encode())
    cp.mark_xodr(src, tmp_path / "b.xodr")
    out = (tmp_path / "b.xodr").read_bytes().decode()
    assert "\r\n" in out and out.count("\n") == out.count("\r\n")
    assert 'value="clinker,red_asphalt"' in out
    assert len(out) - len(body) < 80


def _crossing_export(tmp_path, cp, monkeypatch, band):
    """The test road (car lanes y 7-13, z 1.0) with a raised pavement north of it (y 13-20, z 1.15) and the BGT's
    cycle path `band` (rings) as the only fietspad; no footways."""
    ue = _export(tmp_path)
    man = json.loads((ue / "manifest.json").read_text())
    bb = _square(ue / "meshes" / "T_walk.glb", 0, 13, 40, 20, z=1.15)
    man["assets"].append({"file": "meshes/T_walk.glb", "asset": "T_walk", "layer": 0, "kind": "sidewalk",
                          "material": "sidewalk", "semantic": "Sidewalk", "tile": [0, 0], "bbox_ue": bb})
    (ue / "manifest.json").write_text(json.dumps(man))

    def fake(man, cache, log=print, timeout=120, functie="fietspad", surface="gesloten verharding", with_plus=False):
        w = band if functie == "fietspad" else []
        return (w, [None] * len(w)) if with_plus else w
    monkeypatch.setattr(cp, "fetch_bgt", fake)
    return ue


def _raised_vertices(ue, man):
    out = []
    for a in man["assets"]:
        if a["kind"] in ("sidewalk", "curb", "riser"):
            out.append(gltf_to_model(read_glb(ue / a["file"])["positions"]))
    return np.concatenate(out)


def test_a_priority_cycle_path_carries_on_across_the_side_street(tmp_path, monkeypatch):
    """net80 (real74, 2026-12-23, EhvCentre ehv_follow_4s): the BGT's cycle path crosses the street (x 18-22): the
    part under the car lanes is a crossing (the band carries on north and south of it), painted red on the road, and
    the raised cycle path ramps down to it: flush for FLUSH_M from the crossing's edge, rising over RAMP_M, the
    pavement beside the band untouched."""
    cp = _tool()
    band = [[[(30.0, 0.0), (34.0, 0.0), (34.0, 20.0), (30.0, 20.0), (30.0, 0.0)]]]     # 6 m from the road's end
    ue = _crossing_export(tmp_path, cp, monkeypatch, band)
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    assert rep["crossings"]["crossings"] == 1 and abs(rep["crossings"]["m2"] - 24.0) < 0.5
    man = json.loads((ue / "manifest.json").read_text())
    cx = [a for a in man["assets"] if a.get("cycle_crossing")]
    assert cx and all(a["kind"] == "drivable" and a["texture"] == cp.KEY for a in cx)
    v = np.concatenate([gltf_to_model(read_glb(ue / a["file"])["positions"]) for a in cx])
    assert v[:, 0].min() > 30.0 - 1e-6 and v[:, 0].max() < 34.0 + 1e-6 and np.allclose(v[:, 2], 1.0)
    w = _raised_vertices(ue, man)
    at_edge = (w[:, 0] > 30.0 - 1e-6) & (w[:, 0] < 34.0 + 1e-6) & (np.abs(w[:, 1] - 13.0) < 0.05)
    top = cp.FLUSH_M + cp.RAMP_M
    far = (w[:, 1] > 13.0 + top + 1e-6) | (w[:, 0] < 30.0 - 0.3 - 1e-6) | (w[:, 0] > 34.0 + 0.3 + 1e-6)
    assert at_edge.any() and np.allclose(w[at_edge, 2], 1.0, atol=0.005)   # flush with the road at the crossing
    assert far.any() and np.allclose(w[far, 2], 1.15)                  # the pavement beyond the ramp stays raised
    flush = (w[:, 0] > 30.0 + 1e-6) & (w[:, 0] < 34.0 - 1e-6) & (w[:, 1] > 13.0 + 0.05) & (w[:, 1] < 13.0 + cp.FLUSH_M - 1e-6)
    mid = (w[:, 0] > 30.0 + 1e-6) & (w[:, 0] < 34.0 - 1e-6) & (np.abs(w[:, 1] - (13.0 + cp.FLUSH_M + cp.RAMP_M / 2)) < 1e-3)
    ramp_top = (w[:, 0] > 30.0 + 1e-6) & (w[:, 0] < 34.0 - 1e-6) & (np.abs(w[:, 1] - (13.0 + top)) < 1e-3)
    assert np.allclose(w[flush, 2], 1.0, atol=0.005)                   # flush for FLUSH_M ...
    assert ramp_top.any() and np.allclose(w[ramp_top, 2], 1.15, atol=0.005)   # ... a vertex row at the ramp's top
    assert not mid.any() or np.allclose(w[mid, 2], 1.075, atol=0.01)   # linear in between
    assert rep["crossings"]["ramp_vertices"] > 0
    # a re-run restores first: the pavement is raised again before it ramps, nothing doubled
    cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    man = json.loads((ue / "manifest.json").read_text())
    assert len([a for a in man["assets"] if a.get("cycle_crossing")]) == len(cx)
    w2 = _raised_vertices(ue, man)
    assert np.isclose(w2[:, 2].max(), 1.15) and np.isclose(w2[:, 2].min(), 1.0, atol=0.005)


def test_the_crossing_red_reaches_over_the_asphalt_beside_it(tmp_path, monkeypatch):
    """net80 (real74, 2026-12-23, EhvCentre crossing j2179): the carriageway mesh spreads under the cycle path beyond
    the car lanes (here y 0-5, south of the biking lane): that band is red too within CROSS_SPILL_M of the crossing,
    so the red does not end mid-band in a notch at RAMP_M; its end is a straight cut across the band."""
    cp = _tool()
    band = [[[(30.0, 0.0), (34.0, 0.0), (34.0, 20.0), (30.0, 20.0), (30.0, 0.0)]]]
    ue = _crossing_export(tmp_path, cp, monkeypatch, band)
    cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    man = json.loads((ue / "manifest.json").read_text())
    v = np.concatenate([gltf_to_model(read_glb(ue / a["file"])["positions"]) for a in man["assets"]
                        if a.get("cycle_crossing")])
    assert v[:, 0].min() > 30.0 - 1e-6 and v[:, 0].max() < 34.0 + 1e-6
    assert abs(v[:, 1].min() - (7.0 - cp.CROSS_SPILL_M)) < 0.05       # the crossing's south edge is y 7
    south = v[v[:, 1] < 7.0 - cp.RAMP_M - 0.5]
    assert len(south) and np.allclose(south[:, 2], 1.0)
    # the band on the car lanes away from the crossing stays out: only the band is red
    from shapely.geometry import Polygon, box
    paint = cp.crossing_paint(box(30, 7, 34, 13), Polygon(band[0][0]), cars=box(0, 7, 40, 13))
    assert paint.within(Polygon(band[0][0]).buffer(1e-6)) and abs(paint.bounds[1] - 1.0) < 1e-6


def test_a_zebra_crossing_over_the_band_takes_the_red(tmp_path, monkeypatch):
    """net80 (real74, 2026-12-23, EhvCentre crossing j2179): a pedestrian crossing's mesh (kind crossing) that lies over
    the cycle crossing was left out of the red and cut notches into it; the band over it is red now, the zebra
    beside the band stays."""
    cp = _tool()
    band = [[[(30.0, 0.0), (34.0, 0.0), (34.0, 20.0), (30.0, 20.0), (30.0, 0.0)]]]
    ue = _crossing_export(tmp_path, cp, monkeypatch, band)
    man = json.loads((ue / "manifest.json").read_text())
    bb = _square(ue / "meshes" / "T_zebra.glb", 31.0, 7.0, 36.0, 13.0, z=1.01)
    man["assets"].append({"file": "meshes/T_zebra.glb", "asset": "T_zebra", "layer": 0, "kind": "crossing",
                          "material": "road", "semantic": "RoadLine", "tile": [0, 0], "bbox_ue": bb})
    (ue / "manifest.json").write_text(json.dumps(man))
    cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    man = json.loads((ue / "manifest.json").read_text())
    red = [a for a in man["assets"] if a.get("cycle_crossing") and a["kind"] == "crossing"]
    assert red and red[0]["texture"] == cp.KEY
    v = gltf_to_model(read_glb(ue / red[0]["file"])["positions"])
    assert v[:, 0].min() > 31.0 - 1e-6 and v[:, 0].max() < 34.0 + 1e-6
    z = gltf_to_model(read_glb(ue / "meshes" / "T_zebra.glb")["positions"])
    g = read_glb(ue / "meshes" / "T_zebra.glb")
    c = z[g["faces"].astype(int)].mean(1)
    assert len(c) and (c[:, 0] > 34.0 - 1e-6).all()                   # what is left of the zebra lies beside the band


def test_a_kerb_across_the_band_drops_with_it(tmp_path, monkeypatch):
    """net80 (real74, 2026-12-23, EhvCentre j2227/j2179): a kerb along the road edge that crosses the band in one long
    face (no vertex on the band) is cut at the band's edge and lies flush across it; beyond the band it keeps its
    height, with a short drop at the edge instead of a tilted corner."""
    cp = _tool()
    band = [[[(30.0, 0.0), (34.0, 0.0), (34.0, 20.0), (30.0, 20.0), (30.0, 0.0)]]]
    ue = _crossing_export(tmp_path, cp, monkeypatch, band)
    man = json.loads((ue / "manifest.json").read_text())
    bb = _square(ue / "meshes" / "T_kerb.glb", 0, 13.0, 40, 13.15, z=1.15)
    man["assets"].append({"file": "meshes/T_kerb.glb", "asset": "T_kerb", "layer": 0, "kind": "curb",
                          "material": "curb", "semantic": "Sidewalk", "tile": [0, 0], "bbox_ue": bb})
    (ue / "manifest.json").write_text(json.dumps(man))
    cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    k = gltf_to_model(read_glb(ue / "meshes" / "T_kerb.glb")["positions"])
    on = (k[:, 0] > 30.0 - 0.3 + cp.KERB_EDGE_M - 1e-3) & (k[:, 0] < 34.0 + 0.3 - cp.KERB_EDGE_M + 1e-3)
    off = (k[:, 0] < 30.0 - 0.3 - 1e-3) | (k[:, 0] > 34.0 + 0.3 + 1e-3)
    assert on.sum() >= 4 and np.allclose(k[on, 2], 1.0, atol=0.005)    # flush across the band
    assert off.any() and np.allclose(k[off, 2], 1.15)                  # full height beyond it
    edge = (np.abs(k[:, 0] - 29.69) < 0.02) | (np.abs(k[:, 0] - 34.31) < 0.02)
    assert edge.any() and np.allclose(k[edge, 2], 1.15)                # the drop lies within KERB_EDGE_M
    # a re-run restores the kerb first
    cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    k2 = gltf_to_model(read_glb(ue / "meshes" / "T_kerb.glb")["positions"])
    assert np.isclose(k2[:, 2].max(), 1.15) and np.isclose(k2[:, 2].min(), 1.0, atol=0.005)
    assert len(k2) == len(k)


def test_a_cycle_path_along_the_road_under_a_twin_lane_is_no_crossing(tmp_path, monkeypatch):
    """The red spill of 2026-11-29 stays out: a BGT path along the road whose edge lies under the twin's car lane
    (y 12-14 against the lane's edge at 13) touches the band beyond on one side only: no crossing, nothing red on the
    road, the pavement keeps its kerb."""
    cp = _tool()
    band = [[[(0.0, 12.0), (40.0, 12.0), (40.0, 14.0), (0.0, 14.0), (0.0, 12.0)]]]
    ue = _crossing_export(tmp_path, cp, monkeypatch, band)
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    assert rep["crossings"] == {}
    man = json.loads((ue / "manifest.json").read_text())
    assert not any(a.get("cycle_crossing") for a in man["assets"])
    assert np.allclose(_raised_vertices(ue, man)[:, 2], 1.15)


def test_a_mid_block_cycle_path_crossing_is_left_alone(tmp_path, monkeypatch):
    """Only at a junction's mouth (MOUTH_M from a junction's lanes or a road's end): a BGT path across the middle of
    the 40 m road (x 18-22, 18 m from both ends) gets no red and no ramp."""
    cp = _tool()
    band = [[[(18.0, 0.0), (22.0, 0.0), (22.0, 20.0), (18.0, 20.0), (18.0, 0.0)]]]
    ue = _crossing_export(tmp_path, cp, monkeypatch, band)
    rep = cp.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64, tiles=False)
    assert rep["crossings"] == {}


def _face_up(v, f):
    t = v[f]
    return np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])[:, 2]


def test_cut_passes_merge_coplanar_triangles_back():
    """Leaner cuts (real74 2026-12-23: EhvCity's tiles step grew its re-cut meshes 3x): after each cut, flat triangles
    of one plane and uv map are joined and triangulated again. Far fewer triangles, the same surface, its uvs and
    normals from the source, every face still facing up, and no hole between the rest and the pieces."""
    import shapely
    from shapely.geometry import Polygon
    cp = _tool()
    v, n, uv, f = _grid_mesh(0, 0, 20, 20, 0.4)
    src = _cover([(v, f)])
    red = Polygon([(0, 8.03), (20, 9.71), (20, 11.71), (0, 10.03)])
    band = red.buffer(cp.BAND_M, join_style=2).difference(red)
    foot = Polygon([(0, 10.0)] + [(x, 12.9 + 0.13 * np.sin(x * 1.7)) for x in np.arange(0, 20.01, 0.37)]
                   + [(20, 15.0), (0, 15.0)]).difference(red.buffer(cp.BAND_M, join_style=2))
    counts = {}
    for merge in (False, True):
        rest, pieces = (v, n, uv, f), []
        for reg in (red, band, foot):
            shapely.prepare(reg)
            rest, part, m2 = cp.split_mesh(*rest, reg, prepared=True, merge=merge)
            pieces.append(part)
            assert abs(m2 - _cover([(part[0], part[2])]).area) < 1e-6
        counts[merge] = len(rest[3]) + sum(len(p[2]) for p in pieces)
        out = _cover([(rest[0], rest[3])] + [(p[0], p[2]) for p in pieces])
        assert src.difference(out).area < 1e-3 and abs(out.area - src.area) < 1e-3
        assert np.allclose(rest[0][:, 2], 1.0) and all(np.allclose(p[0][:, 2], 1.0) for p in pieces)
        assert np.allclose(rest[2], rest[0][:, :2] * 0.1, atol=1e-9)          # the source's uv map
        assert np.allclose(rest[1], [0.0, 0.0, 1.0])
        assert (_face_up(rest[0], rest[3]) > 0).all() and all((_face_up(p[0], p[2]) > 0).all() for p in pieces)
    assert counts[True] < 0.5 * counts[False], counts


def test_merge_coplanar_keeps_creases_kerbs_and_uv_seams():
    """Only triangles of one plane, one uv map and one normal map are joined: a ridge stays a ridge, a kerb face stays
    as it was, and two pavements with different uv maps are not joined across their seam."""
    cp = _tool()
    va, na, uva, fa = _grid_mesh(0, 0, 4, 4, 0.25)
    va[:, 2] = 1.0 + 0.1 * va[:, 0]                                  # a slope rising east ...
    vb, nb, uvb, fb = _grid_mesh(4, 0, 8, 4, 0.25)
    vb[:, 2] = 1.4 - 0.1 * (vb[:, 0] - 4)                            # ... and falling again: a ridge at x 4
    vc, nc, uvc, fc = _grid_mesh(8, 0, 12, 4, 0.25)
    uvc = uvc + 0.5                                                  # level, another uv map from x 8
    vc[:, 2] = 1.0
    vd, nd, uvd, fd = _grid_mesh(12, 0, 16, 4, 0.25)
    vd[:, 2] = 1.0
    kerb_v = np.array([[0, 0, 1.0], [4, 0, 1.4], [4, 0, 1.25], [0, 0, 0.85]])     # a steep face along y 0
    kerb_f = np.array([[0, 3, 2], [0, 2, 1]])
    parts = [(va, na, uva, fa), (vb, nb, uvb, fb), (vc, nc, uvc, fc), (vd, nd, uvd, fd),
             (kerb_v, np.tile([0, -1.0, 0], (4, 1)), np.zeros((4, 2)), kerb_f)]
    v, n, uv, f, base = [], [], [], [], 0
    for pv, pn, puv, pf in parts:
        v.append(pv); n.append(pn); uv.append(puv); f.append(pf + base); base += len(pv)
    v, n, uv, f = np.concatenate(v), np.concatenate(n), np.concatenate(uv), np.concatenate(f)
    v2, n2, uv2, f2 = cp.merge_coplanar(v, n, uv, f)
    assert len(f2) < len(f) / 4
    t = v2[f2]
    cx = t[:, :, 0].mean(axis=1)
    steep = np.abs(_face_up(v2, f2)) < 1e-9
    assert steep.sum() == 2                                          # the kerb face, untouched
    flat = ~steep
    west, east, lvl = flat & (cx < 4), flat & (cx > 4) & (cx < 8), flat & (cx > 8)
    assert np.allclose(t[west][:, :, 2], 1.0 + 0.1 * t[west][:, :, 0])
    assert np.allclose(t[east][:, :, 2], 1.4 - 0.1 * (t[east][:, :, 0] - 4))
    assert np.allclose(t[lvl][:, :, 2], 1.0)
    # uvs: x 8-12 keep +0.5, x 12-16 none: no triangle spans the seam at x 12
    tu = uv2[f2]
    seam_l, seam_r = lvl & (t[:, :, 0].max(axis=1) <= 12 + 1e-9), lvl & (t[:, :, 0].min(axis=1) >= 12 - 1e-9)
    assert (seam_l | seam_r)[lvl].all()
    assert np.allclose(tu[seam_l], t[seam_l][:, :, :2] * 0.1 + 0.5) and np.allclose(tu[seam_r], t[seam_r][:, :, :2] * 0.1)
    assert (_face_up(v2, f2)[flat] > 0).all()


def test_bgt_outlines_lose_their_centimetre_steps():
    """The BGT draws arcs at centimetre steps; each step became a triangle corner in every mesh the outline cuts.
    simplify_rings keeps the shape to BGT_SIMPLIFY_M, its hole included, with a small share of the vertices."""
    from shapely.geometry import Polygon
    cp = _tool()
    a = np.linspace(0, 2 * np.pi, 3142)[:-1]                        # a 5 m circle in 1 cm steps
    outer = [(5 * np.cos(t), 5 * np.sin(t)) for t in a]
    hole = [(1 + 0.5 * np.cos(t), 0.5 * np.sin(t)) for t in a[::5]]
    rings = cp.simplify_rings([outer, hole])
    p0, p1 = Polygon(outer, [hole]), Polygon(rings[0], rings[1:])
    assert len(rings) == 2 and len(rings[0]) < 0.1 * len(outer)
    assert p1.is_valid and p0.symmetric_difference(p1).area < 2 * cp.BGT_SIMPLIFY_M * p0.length
    assert p0.hausdorff_distance(p1) <= cp.BGT_SIMPLIFY_M + 1e-9


def test_merging_keeps_every_corner_the_cut_made():
    """The merge drops only outline points float32 cannot tell apart: a real bend of 0.2 mm stays, else the piece
    beside it keeps the corner and a hairline opens between them, where the ground below shows through."""
    from shapely.geometry import Polygon
    cp = _tool()
    v, n, uv, f = _grid_mesh(0, 0, 4, 4, 0.25)
    cut = Polygon([(-1, -1), (5, -1), (5, 2.03), (2.1, 2.0302), (-1, 2.03)])      # a 0.2 mm kink at x 2.1
    rest, part, m2 = cp.split_mesh(v, n, uv, f, cut, merge=False)
    before = _cover([(part[0], part[2])])
    mv, mn, muv, mf = cp.merge_coplanar(part[0], part[1], np.zeros((len(part[0]), 2)), part[2])
    assert len(mf) < len(part[2])
    after = _cover([(mv, mf)])
    assert after.symmetric_difference(before).area < 1e-9
    rv, rn, ruv, rf = cp.merge_coplanar(*rest)
    assert _cover([(rv, rf)]).symmetric_difference(_cover([(rest[0], rest[3])])).area < 1e-9
