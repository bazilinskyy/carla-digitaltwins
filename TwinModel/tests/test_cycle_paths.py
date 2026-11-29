"""tools/cycle_paths.py: red cycle paths cut into the twin's own surface meshes."""
import importlib.util
import json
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
