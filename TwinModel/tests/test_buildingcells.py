"""Building meshes merged per 250 m tile split into 62.5 m cells (twinmodel.export.buildingcells, shade79)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from twinmodel.export import buildingcells as bc
from twinmodel.export.ue import read_glb, write_glb

TOOLS = Path(__file__).resolve().parents[1] / "tools"


def _box(x0, y0, w, d, h):
    """A building as separate wall and roof polygons (own vertices each, as realbuildings._Builder adds them)."""
    pos, faces = [], []
    corners = [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]
    for k in range(4):
        (ax, ay), (bx, by) = corners[k], corners[(k + 1) % 4]
        n = len(pos)
        pos += [(ax, ay, 0), (bx, by, 0), (bx, by, h), (ax, ay, h)]
        faces += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    n = len(pos)
    pos += [(x, y, h) for x, y in corners]
    faces += [(n, n + 1, n + 2), (n, n + 2, n + 3)]
    return np.array(pos, float), np.array(faces, int)


def _ring_ue(x0, y0, w, d):
    return [[[x * 100.0, -y * 100.0] for x, y in [(x0, y0), (x0 + w, y0), (x0 + w, y0 + d), (x0, y0 + d)]]]


def _export(tmp_path, boxes, asset="T_L0_building_0_0_jp_office_2", kind="building_3dbag"):
    ue = tmp_path / "ue"
    (ue / "meshes").mkdir(parents=True)
    pos, faces = np.zeros((0, 3)), np.zeros((0, 3), int)
    for b in boxes:
        p, f = _box(*b)
        faces = np.vstack([faces, f + len(pos)])
        pos = np.vstack([pos, p])
    nrm = np.tile([0.0, 0.0, 1.0], (len(pos), 1))
    uv = pos[:, :2] / 10.0
    bbox = write_glb(ue / "meshes" / f"{asset}.glb", asset, pos, nrm, uv, faces, "facade_jp_office_2")
    other = {"file": "meshes/T_L0_drivable_0_0.glb", "asset": "T_L0_drivable_0_0", "kind": "drivable",
             "semantic": "Road", "tile": [0, 0]}
    man = {"name": "T", "tile_m": 250.0,
           "assets": [other, {"file": f"meshes/{asset}.glb", "asset": asset, "kind": kind,
                              "material": "facade_jp_office_2", "texture": "facade_jp_office_2",
                              "semantic": "Building", "tile": [0, 0], "triangles": int(len(faces)),
                              "vertices": int(len(pos)), "bbox_ue": bbox}],
           "buildings": [{"id": str(i), "rings_ue": _ring_ue(*b[:4])} for i, b in enumerate(boxes)],
           "stats": {}}
    (ue / "manifest.json").write_text(json.dumps(man))
    return ue, int(len(faces))


def test_cell_names_follow_realbuildings():
    assert bc.cell_name("T_L0_building_m1_2_jp_office_2_p", (3, 0)) == "T_L0_building_m1_2_c30_jp_office_2_p"
    assert bc.cell_name("T_L0_building_0_0_cut_plain_industrial_0", (1, 2)) == \
        "T_L0_building_0_0_c12_cut_plain_industrial_0"
    assert bc.cell_name("T_L0_roof_0_m2_plain", (0, 0)) == "T_L0_roof_0_m2_c00_plain"
    assert bc.cell_name("T_L0_building_0_0", (2, 2)) == "T_L0_building_0_0_c22"
    assert bc.cell_name("T_L0_building_0_0_c12_jp_tile_0", (0, 0)) is None     # a cell already
    assert bc.is_cell_asset("T_L0_building_0_0_c12_jp_tile_0") and bc.is_cell_asset("T_L0_building_0_0_c12")
    assert not bc.is_cell_asset("T_L0_building_0_0_cut_x")
    assert not bc.splittable({"asset": "T_LM_osm_steps", "kind": "landmark"})


def test_split_keeps_each_building_whole_in_the_cell_of_its_centre(tmp_path):
    # two buildings in cell (0, 0), one straddling the line into cell (1, 0) with its centre in (1, 0), one in (3, 3)
    boxes = [(5, 5, 10, 10, 20), (20, 30, 10, 8, 12), (55, 5, 20, 10, 30), (200, 210, 15, 15, 40)]
    ue, n_tri = _export(tmp_path, boxes)
    st = bc.split_export(ue, 62.5, log=lambda *a: None)
    assert st["assets_split"] == 1 and st["assets_new"] == 3 and st["triangles"] == n_tri
    man = json.loads((ue / "manifest.json").read_text())
    cells = {a["asset"]: a for a in man["assets"] if a.get("split_from")}
    assert set(cells) == {"T_L0_building_0_0_c00_jp_office_2", "T_L0_building_0_0_c10_jp_office_2",
                          "T_L0_building_0_0_c33_jp_office_2"}
    assert sum(a["triangles"] for a in cells.values()) == n_tri
    c10 = read_glb(ue / cells["T_L0_building_0_0_c10_jp_office_2"]["file"])
    assert len(c10["faces"]) == 10                     # the straddling building whole (4 walls + roof)
    for a in cells.values():
        assert a["texture"] == "facade_jp_office_2" and a["kind"] == "building_3dbag" and a["tile"] == [0, 0]
        assert (ue / a["file"]).exists()
    assert not (ue / "meshes" / "T_L0_building_0_0_jp_office_2.glb").exists()
    assert (ue / "meshes" / "precell" / "T_L0_building_0_0_jp_office_2.glb").exists()
    assert man["stats"]["building_cells"] == {"cell_m": 62.5, "split": 1, "assets": 3}
    assert man["building_cells"]["originals"][0]["triangles_solid"] == n_tri
    assert [a["asset"] for a in man["assets"]][0] == "T_L0_drivable_0_0"        # other assets untouched
    # again: nothing left to split
    assert bc.split_export(ue, 62.5, log=lambda *a: None)["assets_split"] == 0
    # undo
    assert bc.unsplit(ue, man)
    assert {a["asset"] for a in man["assets"]} == {"T_L0_drivable_0_0", "T_L0_building_0_0_jp_office_2"}
    assert (ue / "meshes" / "T_L0_building_0_0_jp_office_2.glb").exists()
    assert not any((ue / "meshes").glob("*_c??_*.glb"))


def test_a_piece_far_from_every_footprint_goes_by_its_own_centre(tmp_path):
    ue, _ = _export(tmp_path, [(5, 5, 10, 10, 20)])
    man = json.loads((ue / "manifest.json").read_text())
    man["buildings"] = []                               # no footprints (an OSM-slab export)
    (ue / "manifest.json").write_text(json.dumps(man))
    bc.split_export(ue, 62.5, log=lambda *a: None)
    man = json.loads((ue / "manifest.json").read_text())
    assert [a["asset"] for a in man["assets"] if a.get("split_from")] == ["T_L0_building_0_0_c00_jp_office_2"]


def test_tool_copy_leaves_the_export_as_it_was(tmp_path):
    ue, _ = _export(tmp_path, [(5, 5, 10, 10, 20), (100, 100, 10, 10, 20)])
    before = (ue / "manifest.json").read_text()
    sys.path.insert(0, str(TOOLS))
    import split_buildings
    split_buildings.main([str(ue), "--copy", str(tmp_path / "new" / "ue")])
    assert (ue / "manifest.json").read_text() == before
    assert (ue / "meshes" / "T_L0_building_0_0_jp_office_2.glb").exists()
    man = json.loads((tmp_path / "new" / "ue" / "manifest.json").read_text())
    assert len([a for a in man["assets"] if a.get("split_from")]) == 2


def test_solid_triangles_leave_out_the_ones_of_no_area():
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [2, 0, 0]], float)
    faces = np.array([[0, 1, 2], [0, 1, 3], [1, 1, 2]])           # one real, one flat on a line, one with a twice-used corner
    assert bc.solid_triangles(pos, faces) == 1


def test_in_place_swap_imports_the_cells_before_it_loads_the_level():
    """ue/split_buildings.py (runs in the editor, not importable here): with a big level's actors loaded every glb
    import is ~26x slower (EhvCity 2026-12-22: 64 h instead of 2.5 h), so the cell import comes before open_level."""
    import ast
    src = (Path(__file__).resolve().parents[1] / "ue" / "split_buildings.py").read_text()
    main = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "main")
    calls = {}
    for node in ast.walk(main):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            calls.setdefault(node.func.attr, []).append(node.lineno)
    assert min(calls["import_meshes"]) < min(calls["open_level"]) < min(calls["spawn"])
