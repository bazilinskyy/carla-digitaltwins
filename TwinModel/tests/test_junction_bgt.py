"""tools/junction_bgt.py: a Dutch junction's road surface clipped to the BGT's carriageway."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import junction_bgt  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb, write_glb  # noqa: E402

LANES = ('<left><lane id="1" type="driving"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane></left>'
         '<center><lane id="0" type="none"/></center>'
         '<right><lane id="-1" type="driving"><width sOffset="0" a="3" b="0" c="0" d="0"/></lane></right>')


def _road(rid, j, x, y, hdg, length):
    return (f'<road id="{rid}" length="{length}" junction="{j}"><planView><geometry s="0" x="{x}" y="{y}" '
            f'hdg="{hdg}" length="{length}"><line/></geometry></planView>'
            f'<lanes><laneSection s="0">{LANES}</laneSection></lanes></road>')


XODR = ('<?xml version="1.0"?><OpenDRIVE><header revMajor="1" revMinor="4"/>'
        + _road(1, -1, 0, 10, 0, 20) + _road(2, 1, 20, 10, 0, 20) + _road(3, 1, 30, -10, 1.5707963267948966, 40)
        + "</OpenDRIVE>")


def _square(path, x0, y0, x1, y1, z, mat):
    v = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    return write_glb(path, path.stem, v, np.tile([0.0, 0.0, 1.0], (4, 1)), v[:, :2] * 0.1,
                     np.array([[0, 1, 2], [0, 2, 3]]), mat)


def _export(tmp_path):
    ue = tmp_path / "ue"
    (ue / "meshes").mkdir(parents=True)
    assets = []
    for name, kind, mat, sem, box, z in (("road", "drivable", "road", "Road", (0, -20, 60, 40), 1.0),
                                         ("walk", "sidewalk", "sidewalk", "SideWalk", (100, 0, 110, 10), 1.15),
                                         ("riser", "riser", "riser", "SideWalk", (100, 20, 110, 21), 1.0),
                                         ("ground", "ground", "ground", "Terrain", (120, 0, 130, 10), 0.9)):
        bb = _square(ue / "meshes" / f"T_{name}.glb", *box, z, mat)
        assets.append({"file": f"meshes/T_{name}.glb", "asset": f"T_{name}", "layer": 0, "kind": kind,
                       "material": mat, "semantic": sem, "tile": [0, 0], "bbox_ue": bb})
    man = {"name": "T", "country": "NL", "tile_m": 250.0, "bbox_wgs84": [51.39, 5.39, 51.41, 5.41],
           "geo_reference": "+proj=tmerc +lat_0=51.4 +lon_0=5.4 +k=1 +x_0=0 +y_0=0", "assets": assets}
    (ue / "manifest.json").write_text(json.dumps(man))
    (tmp_path / "m.xodr").write_text(XODR)
    return ue


def _bgt(monkeypatch):
    from shapely.geometry import box
    import shapely
    reg = {"carriageway": shapely.union_all([box(0, 7, 60, 13), box(27, -20, 33, 40)]),
           "island": box(34, 14, 37.5, 18), "footway": box(23.5, 18, 26, 24), "ground": box(34, 2, 38, 5)}
    monkeypatch.setattr(junction_bgt, "fetch", lambda *a, **k: [])
    monkeypatch.setattr(junction_bgt, "regions", lambda *a, **k: reg)
    return reg


def _area(ue, rel):
    g = read_glb(ue / rel)
    t = gltf_to_model(g["positions"].astype(float))[g["faces"]]
    return float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())


def _hash(ue):
    return {p.relative_to(ue).as_posix(): hashlib.sha1(p.read_bytes()).hexdigest() for p in ue.rglob("*") if p.is_file()}


def test_the_junction_outside_the_bgt_carriageway_becomes_island_pavement_and_ground(tmp_path, monkeypatch):
    ue = _export(tmp_path)
    _bgt(monkeypatch)
    rep = junction_bgt.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None)
    ch = rep["changed_m2"]
    assert abs(ch["island"] - 14.0) < 0.5 and abs(ch["ground"] - 12.0) < 0.5 and ch["footway"] > 5.0
    assert rep["gates"] == {"lane_m2_touched": 0.0, "island_kerb_m_on_lanes": 0.0}
    assert abs(_area(ue, "meshes/T_road.glb") - (3600.0 - sum(ch.values()))) < 0.5
    man = json.loads((ue / "manifest.json").read_text())
    new = {a["junction_bgt"]: a for a in man["assets"] if a.get("junction_bgt")}
    assert set(new) == {"island", "footway", "ground", "kerb"}
    zi = gltf_to_model(read_glb(ue / new["island"]["file"])["positions"].astype(float))[:, 2]
    assert np.allclose(zi, 1.0 + junction_bgt.ISLAND_H)                  # kerbed: above the road
    zf = gltf_to_model(read_glb(ue / new["footway"]["file"])["positions"].astype(float))[:, 2]
    assert np.allclose(zf, 1.0)                                          # flush pavement, no new kerb on a route
    assert new["island"]["material"] == "sidewalk" and new["footway"]["material"] == "sidewalk"
    assert new["ground"]["material"] == "ground" and new["kerb"]["material"] == "riser"
    kv = gltf_to_model(read_glb(ue / new["kerb"]["file"])["positions"].astype(float))
    assert kv[:, 2].min() > 0.99 and kv[:, 2].max() < 1.0 + junction_bgt.ISLAND_H + 1e-6
    # the riser material is the CurbDirty atlas: its stone face is only the band v CURB_TEX_V_TOP..V_BOTTOM; metric
    # (along, height) UVs sampled its dark upper part (DelftCentre 861/846 island kerbs were black, 2026-12-24)
    from twinmodel.export.ue import CURB_TEX_V_BOTTOM, CURB_TEX_V_TOP
    kuv = read_glb(ue / new["kerb"]["file"])["uvs"].astype(float)
    assert kuv[:, 1].min() >= CURB_TEX_V_TOP - 1e-6 and kuv[:, 1].max() <= CURB_TEX_V_BOTTOM + 1e-6
    assert kuv[:, 1].max() - kuv[:, 1].min() > 0.05                     # the face spans the band from top to bottom


def test_lanes_and_crossings_keep_their_surface(tmp_path, monkeypatch):
    from shapely.geometry import box
    ue = _export(tmp_path)
    reg = _bgt(monkeypatch)
    reg["carriageway"] = box(0, 7, 20, 13)                               # BGT knows only the street, not the junction
    reg["ground"] = box(-100, -100, 200, 200)                            # and grass all over it
    rep = junction_bgt.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None)
    assert rep["gates"]["lane_m2_touched"] == 0.0
    g = read_glb(ue / "meshes/T_road.glb")
    import shapely
    t = gltf_to_model(g["positions"].astype(float))[g["faces"]][:, :, :2]
    left = shapely.union_all(shapely.polygons(t))
    # both connecting roads' lanes are still road over their full width
    assert left.buffer(1e-6).covers(box(20, 7, 40, 13)) and left.buffer(1e-6).covers(box(27, -10, 33, 30))


def test_no_kerb_where_there_is_no_road_surface(tmp_path, monkeypatch):
    """The junction outline reaches past the road mesh (HULL_PAD, a pavement beside it): an island of the BGT there gets
    neither top nor kerb, and one half on the road gets its kerb round the half on the road only."""
    from shapely.geometry import box
    ue = _export(tmp_path)
    reg = _bgt(monkeypatch)
    _square(ue / "meshes/T_road.glb", 0, -20, 36, 40, 1.0, "road")       # the road ends at x = 36
    junction_bgt.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None)
    man = json.loads((ue / "manifest.json").read_text())
    new = {a["junction_bgt"]: a for a in man["assets"] if a.get("junction_bgt")}
    kv = gltf_to_model(read_glb(ue / new["kerb"]["file"])["positions"].astype(float))
    assert 33.9 < kv[:, 0].min() and kv[:, 0].max() < 36.05
    assert abs(_area(ue, new["island"]["file"]) - 8.0) < 0.3
    reg["island"] = box(36.5, 14, 39.5, 18)                              # wholly beside the road
    rep = junction_bgt.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None)
    man = json.loads((ue / "manifest.json").read_text())
    assert not {"island", "kerb"} & {a.get("junction_bgt") for a in man["assets"]} and "island" not in rep["planned_m2"]


def test_a_rerun_and_restore_start_from_the_export(tmp_path, monkeypatch):
    ue = _export(tmp_path)
    _bgt(monkeypatch)
    before = _hash(ue)
    r1 = junction_bgt.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None)
    r2 = junction_bgt.apply(ue, "NL", tmp_path / "m.xodr", log=lambda *_: None)
    assert r1["changed_m2"] == r2["changed_m2"]
    assert junction_bgt.restore(ue)
    man = json.loads((ue / "manifest.json").read_text())
    assert not any(a.get("junction_bgt") for a in man["assets"]) and "junction_bgt" not in man
    after = _hash(ue)
    assert {k: v for k, v in after.items() if k != "manifest.json"} == \
        {k: v for k, v in before.items() if k != "manifest.json"}


def test_only_dutch_twins_change_byte_for_byte(tmp_path, monkeypatch):
    ue = _export(tmp_path)
    _bgt(monkeypatch)
    before = _hash(ue)
    for region in ("CH", "ES", "FI", "JP", "US", "", None):
        assert "skipped" in junction_bgt.apply(ue, region, tmp_path / "m.xodr", log=lambda *_: None)
    assert "skipped" in junction_bgt.apply(ue, "NL", None, log=lambda *_: None)
    assert _hash(ue) == before


def test_bgt_parts_map_to_their_targets():
    t = junction_bgt.target_of
    assert t({"c": "wegdeel", "f": "rijbaan lokale weg", "s": ""}) == "carriageway"
    assert t({"c": "wegdeel", "f": "fietspad", "s": ""}) == "carriageway"     # cycle_paths paints it red
    assert t({"c": "wegdeel", "f": "voetpad", "s": ""}) == "footway"
    assert t({"c": "ondersteunendwegdeel", "f": "verkeerseiland", "s": "open verharding"}) == "island"
    assert t({"c": "ondersteunendwegdeel", "f": "berm", "s": "groenvoorziening"}) == "ground"
    assert t({"c": "ondersteunendwegdeel", "f": "berm", "s": "half verhard"}) is None
    assert t({"c": "begroeidterreindeel", "f": "", "s": "grasland overig"}) == "ground"


def test_island_kerbs_face_the_road_round_islands_and_holes():
    """Every kerb face looks out of its island, also round a hole (DelftCentre 861/846, net80 2026-12-24: all island
    kerbs looked into the island; from the road the culled face showed the shaded inner face under the plate, black)."""
    import shapely
    isl = shapely.box(0, 0, 10, 10).difference(shapely.box(4, 4, 6, 6))
    for poly in (isl, shapely.polygons([(0, 0), (0, 10), (10, 10), (10, 0)]).difference(shapely.box(4, 4, 6, 6))):
        quads = junction_bgt._kerb(poly, lambda x, y: 1.0, 0.12)
        assert len(quads) == 8
        for v, f, n in quads:
            mid = v.mean(0)[:2]
            probe = shapely.Point(*(mid + 0.05 * n[0, :2]))
            assert not poly.contains(probe), (mid, n[0])            # the normal points off the island
            fn = np.cross(v[f[0, 1]] - v[f[0, 0]], v[f[0, 2]] - v[f[0, 0]])
            assert fn[:2] @ n[0, :2] > 0                              # and the winding agrees


def test_fix_kerbs_turns_old_inward_kerbs_to_the_road(tmp_path):
    """Exports made before the fix: fix_kerbs turns the faces in place, once (a second run changes nothing)."""
    import shapely
    ue = tmp_path / "ue"
    (ue / "meshes/junctions").mkdir(parents=True)
    isl = shapely.box(0, 0, 10, 2)
    pv = np.array([[0, 0, 0.12], [10, 0, 0.12], [10, 2, 0.12], [0, 2, 0.12]], float)
    write_glb(ue / "meshes/junctions/T_jb_island_0_0_1.glb", "T_jb_island_0_0_1", pv, np.tile([0, 0, 1.0], (4, 1)),
              pv[:, :2], np.array([[0, 1, 2], [0, 2, 3]]), "sidewalk")
    vs, fs, ns, off = [], [], [], 0
    for v, f, n in junction_bgt._kerb(isl, lambda x, y: 0.12, 0.12):
        vs.append(v); fs.append(f[:, [0, 2, 1]] + off); ns.append(-n); off += 4     # the old, inward faces
    v, f, n = np.concatenate(vs), np.concatenate(fs), np.concatenate(ns)
    write_glb(ue / "meshes/junctions/T_jb_kerb_0_0_2.glb", "T_jb_kerb_0_0_2", v, n, v[:, :2], f, "riser")
    (ue / "manifest.json").write_text(json.dumps({"name": "T", "assets": [
        {"asset": "T_jb_island_0_0_1", "file": "meshes/junctions/T_jb_island_0_0_1.glb", "kind": "sidewalk"},
        {"asset": "T_jb_kerb_0_0_2", "file": "meshes/junctions/T_jb_kerb_0_0_2.glb", "kind": "riser", "material": "riser"}]}))
    rep = junction_bgt.fix_kerbs(ue, log=lambda *a: None)
    assert rep == {"assets": ["T_jb_kerb_0_0_2"], "faces": 8}
    g = read_glb(ue / "meshes/junctions/T_jb_kerb_0_0_2.glb")
    v = gltf_to_model(g["positions"].astype(float)); n = gltf_to_model(g["normals"].astype(float))
    t = v[g["faces"].astype(np.int64)]
    for k, tt in enumerate(t):
        fn = np.cross(tt[1] - tt[0], tt[2] - tt[0])
        assert not isl.contains(shapely.Point(*(tt.mean(0)[:2] + 0.05 * fn[:2] / np.linalg.norm(fn[:2]))))
        assert fn[:2] @ n[g["faces"][k][0]][:2] > 0
    assert junction_bgt.fix_kerbs(ue, log=lambda *a: None) == {"assets": [], "faces": 0}
