"""Bars across lanes and plates over steps (twin_tue_campus, 2026-11-29): stray kerb faces, landings along the
flight, no gap patch on steps, and tools/surface_check.py finding them."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import osm_detail  # noqa: E402
import surface_check  # noqa: E402
import surface_gaps  # noqa: E402
from landmarks import Mesh  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb, write_glb  # noqa: E402

from .test_surface_gaps import _export  # noqa: E402


def _add(ue, kind, name, v, f, extra=None):
    man = json.loads((ue / "manifest.json").read_text())
    rel = f"meshes/{name}.glb"
    v = np.asarray(v, float)
    f = np.asarray(f, np.int64)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    nv = np.zeros_like(v)
    for tri, nn in zip(f, n):
        nv[tri] = nn / max(np.linalg.norm(nn), 1e-12)
    bbox = write_glb(ue / rel, name, v, nv, v[:, :2], f, kind)
    e = {"file": rel, "asset": name, "layer": 0, "kind": kind, "material": kind, "semantic": "SideWalk",
         "tile": [0, 0], "vertices": len(v), "triangles": len(f), "bbox_ue": bbox}
    e.update(extra or {})
    man["assets"].append(e)
    (ue / "manifest.json").write_text(json.dumps(man))


def _face_x(x, y0, y1, z0, z1):
    """A vertical kerb face along x = const."""
    return [[x, y0, z0], [x, y1, z0], [x, y1, z1], [x, y0, z1]], [[0, 1, 2], [0, 2, 3]]


def _tri_count(ue, name):
    man = json.loads((ue / "manifest.json").read_text())
    a = next(a for a in man["assets"] if a["asset"] == name)
    f = read_glb(ue / a["file"])["faces"]
    p = gltf_to_model(read_glb(ue / a["file"])["positions"].astype(float))[f.astype(int)]
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1)
    return int((area > 1e-9).sum())


def test_a_kerb_face_across_a_continuous_road_is_removed_and_a_real_kerb_stays(tmp_path):
    # two road pieces meet at x = 0 at the same height; the first one's old end kerb stands across the road (the
    # passage under Atlas); the road's edge kerb up to its pavement (y = 3.5) is a real one
    ue = _export(tmp_path, [("drivable", -20, 0, -3.5, 3.5, 16.26), ("drivable", 0, 20, -3.5, 3.5, 16.26),
                            ("sidewalk", -20, 20, 3.5, 5.5, 16.41)], ground_z=15.9)
    v, f = _face_x(0.0, -3.5, 3.5, 16.26, 16.41)
    _add(ue, "curb", "T_curb_across", v, f)
    v2 = [[-20, 3.5, 16.26], [20, 3.5, 16.26], [20, 3.5, 16.41], [-20, 3.5, 16.41]]
    _add(ue, "curb", "T_curb_edge", v2, [[0, 1, 2], [0, 2, 3]])
    found = surface_gaps.stray_kerbs(ue, json.loads((ue / "manifest.json").read_text()), fix=False,
                                     log=lambda *a: None)
    assert found["faces"] == 2 and all(abs(x) < 0.1 for x, _ in found["where"])
    rep = surface_gaps.apply(ue, log=lambda *a: None)
    assert rep["stray_kerbs"]["faces"] == 2
    assert _tri_count(ue, "T_curb_across") == 0 and _tri_count(ue, "T_curb_edge") == 2
    # a re-run starts from the export again (the face put back, then removed again)
    assert surface_gaps.apply(ue, log=lambda *a: None)["stray_kerbs"]["faces"] == 2
    assert (ue / "gaps_backup" / "meshes" / "T_curb_across.glb").exists()


def test_a_kerb_between_a_road_and_a_lower_road_is_not_stray(tmp_path):
    # a 15 cm step between two road pieces is a step the kerb face closes: kept
    ue = _export(tmp_path, [("drivable", -20, 0, -3.5, 3.5, 16.41), ("drivable", 0, 20, -3.5, 3.5, 16.26)])
    v, f = _face_x(0.0, -3.5, 3.5, 16.26, 16.41)
    _add(ue, "curb", "T_curb_step", v, f)
    found = surface_gaps.stray_kerbs(ue, json.loads((ue / "manifest.json").read_text()), fix=False,
                                     log=lambda *a: None)
    assert found["faces"] == 0


def _landing_tops(meshes):
    v, n, _uv, f = meshes["steps"].arrays()
    p = v[f]
    up = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])[:, 2] > 0
    return p[up]


def test_a_landing_to_a_door_off_the_flights_axis_never_lies_over_the_steps():
    # Atlas's north entrance: a 10.5 m wide flight up along -y, its door 1.3 m on and 0.5 m to the side
    hi, fwd = np.array([-269.5, -51.6]), np.array([0.0, -1.0])
    box = osm_detail.landing_box(hi, fwd, 10.5, np.array([-270.01, -52.91]))
    assert box is not None
    centre, w, d = box
    meshes = {"steps": Mesh()}
    osm_detail.oriented_box(meshes["steps"], centre, fwd, w, d, 15.6, 16.86)
    tops = _landing_tops(meshes)
    along = (tops[:, :, :2] - hi) @ fwd
    assert along.min() > -1e-6                  # starts at the top step, never back over the flight
    assert w >= 10.5 and d >= 1.3               # as wide as the flight, reaches the door
    # a door at the top step gets no landing; a door far to the side widens the landing to reach it
    assert osm_detail.landing_box(hi, fwd, 10.5, hi + fwd * 0.2) is None
    door = hi + fwd * 2.0 + np.array([4.0, 0.0])
    c2, w2, _ = osm_detail.landing_box(hi, fwd, 3.0, door)
    r = np.array([fwd[1], -fwd[0]])
    lat, mid = (door - hi) @ r, (c2 - hi) @ r
    assert mid - w2 / 2 <= min(-1.5, lat - osm_detail.DOOR_W / 2) + 1e-6
    assert mid + w2 / 2 >= max(1.5, lat + osm_detail.DOOR_W / 2) - 1e-6


def _steps_asset(ue, x0, x1, y0, n=4, run=0.35, z0=16.26, landing=None):
    """A flight up along +y from y0 (boxes as osm_detail makes them), optionally a landing box (cx, cy, w, d)."""
    m = Mesh()
    fwd = np.array([0.0, 1.0])
    for k in range(n):
        osm_detail.oriented_box(m, [(x0 + x1) / 2, y0 + run * (k + 0.5)], fwd, x1 - x0, run, z0 - 0.3,
                                z0 + 0.16 * (k + 1))
    if landing:
        cx, cy, w, d = landing
        osm_detail.oriented_box(m, [cx, cy], fwd, w, d, z0 - 0.3, z0 + 0.16 * n)
    v, nn, uv, f = m.arrays()
    man = json.loads((ue / "manifest.json").read_text())
    rel = "meshes/T_LM_osm_steps.glb"
    bbox = write_glb(ue / rel, "T_LM_osm_steps", v, nn, uv, f, "lm_steps")
    man["assets"].append({"file": rel, "asset": "T_LM_osm_steps", "layer": 0, "kind": "landmark",
                          "material": "building", "semantic": "Building", "tile": [0, 0], "vertices": len(v),
                          "triangles": len(f), "bbox_ue": bbox, "landmark": "osm"})
    (ue / "manifest.json").write_text(json.dumps(man))


def test_no_gap_patch_is_laid_on_steps(tmp_path):
    # two pavements 1.4 m apart with a flight of steps standing in the slot between them: no patch over the steps
    ue = _export(tmp_path, [("sidewalk", -10, 10, -6, -0.7, 16.26), ("sidewalk", -10, 10, 0.7, 6, 16.26)],
                 ground_z=15.9)
    _steps_asset(ue, -2, 2, -0.7, n=4)
    surface_gaps.apply(ue, log=lambda *a: None)
    man = json.loads((ue / "manifest.json").read_text())
    for a in [a for a in man["assets"] if a.get("gap_fill")]:
        v = gltf_to_model(read_glb(ue / a["file"])["positions"].astype(float))
        f = read_glb(ue / a["file"])["faces"].astype(int)
        c = v[f].mean(axis=1)
        assert not ((np.abs(c[:, 0]) < 2) & (np.abs(c[:, 1]) < 0.7)).any()


def _xodr(tmp_path, y=0.0, x0=-20.0, x1=20.0, z=16.26):
    p = tmp_path / "t.xodr"
    p.write_text(f"""<?xml version="1.0"?><OpenDRIVE><header/>
<road id="1" length="{x1 - x0}" junction="-1"><planView><geometry s="0" x="{x0}" y="{y}" hdg="0" length="{x1 - x0}">
<line/></geometry></planView><elevationProfile><elevation s="0" a="{z}" b="0" c="0" d="0"/></elevationProfile>
<lanes><laneSection s="0"><left><lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>
</left><center><lane id="0" type="none"/></center><right><lane id="-1" type="driving">
<width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></right></laneSection></lanes></road></OpenDRIVE>""")
    return p


def test_surface_check_finds_the_bar_across_the_road_and_the_plate_on_the_steps(tmp_path):
    ue = _export(tmp_path, [("drivable", -20, 0, -3.5, 3.5, 16.26), ("drivable", 0, 20, -3.5, 3.5, 16.26),
                            ("sidewalk", -20, 20, 3.5, 12, 16.41)], ground_z=15.9)
    v, f = _face_x(0.0, -3.5, 3.5, 16.26, 16.41)
    _add(ue, "curb", "T_curb_across", v, f)
    # steps on the pavement up along +y from y = 6, with a landing turned back over the top two steps
    _steps_asset(ue, -2, 2, 6.0, n=4, z0=16.41, landing=(0.0, 7.2, 4.0, 1.0))
    rep = surface_check.check(ue, _xodr(tmp_path), log=lambda *a: None)
    kinds = {d["kind"] for d in rep["defects"]}
    walls = [d for d in rep["defects"] if d["kind"] == "wall"]
    assert walls and all(abs(d["x"]) < 0.1 and abs(d["dz"] - 0.15) < 0.02 for d in walls)
    plates = [d for d in rep["defects"] if d["kind"] == "plate"]
    assert plates and abs(plates[0]["y"] - 6.9) < 0.6
    assert "step" not in kinds
    # fixed: the kerb face gone, a landing along the flight: nothing left
    surface_gaps.apply(ue, log=lambda *a: None)
    man = json.loads((ue / "manifest.json").read_text())
    man["assets"] = [a for a in man["assets"] if a["asset"] != "T_LM_osm_steps"]
    (ue / "manifest.json").write_text(json.dumps(man))
    _steps_asset(ue, -2, 2, 6.0, n=4, z0=16.41, landing=(0.0, 6.0 + 4 * 0.35 + 0.5, 4.0, 1.0))
    rep2 = surface_check.check(ue, _xodr(tmp_path), log=lambda *a: None)
    assert [d for d in rep2["defects"] if d["kind"] in ("wall", "bar", "step", "plate")] == []


class _Flat:
    """A ground at z = 16 everywhere with no road on it."""

    def z(self, x, y, default=None):
        return 16.0

    def on_carriageway(self, xy):
        return 0.0


def test_a_second_osm_way_over_the_same_flight_is_left_out():
    osm = {"steps": [{"id": 1, "line": np.array([[0.0, 0.0], [0.0, 2.0]]), "tags": {"step_count": "5",
                                                                              "incline": "up", "width": "4"}},
                     {"id": 2, "line": np.array([[0.5, 0.2], [0.5, 2.1]]), "tags": {"step_count": "5",
                                                                              "incline": "up", "width": "3"}},
                     {"id": 3, "line": np.array([[10.0, 0.0], [10.0, 2.0]]), "tags": {"step_count": "5",
                                                                               "incline": "up"}}],
           "below": []}
    meshes = {"steps": Mesh(), "rail": Mesh()}
    _floor, st = osm_detail.flights(osm, _Flat(), [], meshes, log=lambda *a: None)
    assert st["flights"] == 2 and st["overlapping"] == 1
