"""ue/paving_in_place.py: the cycle step into a baked level in place (its host-side parts)."""
import importlib.util
import json
from pathlib import Path

from twinmodel.export.ue import read_glb

from tests.test_cycle_paths import XODR, _square

TOOL = Path(__file__).resolve().parents[1] / "ue" / "paving_in_place.py"


def _tool():
    spec = importlib.util.spec_from_file_location("paving_in_place_tool", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _export(tmp_path):
    """Two tile columns: a road and a pavement in each (x 0-20 tile 0, x 20-40 tile 1), the biking lane of XODR
    (y 5-7) across both."""
    ue = tmp_path / "ue"
    (ue / "meshes").mkdir(parents=True)
    assets = []
    for t, (x0, x1) in enumerate(((0, 20), (20, 40))):
        for kind, sem, y0, y1 in (("drivable", "Road", 5, 20), ("sidewalk", "Sidewalk", 0, 4.99)):
            n = "T_%s_%d" % (kind, t)
            bb = _square(ue / "meshes" / (n + ".glb"), x0, y0, x1, y1)
            assets.append({"file": "meshes/%s.glb" % n, "asset": n, "layer": 0, "kind": kind, "material": kind,
                           "semantic": sem, "tile": [t, 0], "bbox_ue": bb})
    for n, kind, t, box in (("T_zebra_1", "crossing", 1, (24, 8, 28, 12)), ("T_curb_0", "curb", 0, (2, 4.99, 6, 5.0))):
        bb = _square(ue / "meshes" / (n + ".glb"), *box)
        assets.append({"file": "meshes/%s.glb" % n, "asset": n, "layer": 0, "kind": kind, "material": kind,
                       "semantic": "Road", "tile": [t, 0], "bbox_ue": bb})
    bb = _square(ue / "meshes" / "T_building.glb", 0, 30, 5, 35)
    assets.append({"file": "meshes/T_building.glb", "asset": "T_building", "layer": 0, "kind": "building",
                   "material": "building", "semantic": "Building", "tile": [0, 0], "bbox_ue": bb})
    man = {"name": "T", "country": "NL", "geo_reference": "+proj=tmerc +lat_0=51.4 +lon_0=5.4 +k=1 +x_0=0 +y_0=0",
           "bbox_wgs84": [51.39, 5.39, 51.41, 5.41], "textures": {}, "spawn_points": [], "assets": assets}
    (ue / "manifest.json").write_text(json.dumps(man))
    (ue / "ATTRIBUTION.md").write_text("# T\n")
    (ue / "textures").mkdir()
    (ue / "textures" / "T_building_d.png").write_bytes(b"building texture")
    (ue / "textures" / "T_T_paving_clinker_d.png").write_bytes(b"an older paving texture")
    (tmp_path / "m.xodr").write_bytes(XODR.replace("\n", "\r\n").encode())
    return ue


WALK = [[[(0.0, 1.0), (40.0, 1.0), (40.0, 4.95), (0.0, 4.95), (0.0, 1.0)]]]


def _fake_bgt(cp, monkeypatch):
    def fake(man, cache, log=print, timeout=120, functie="fietspad", surface="gesloten verharding", with_plus=False):
        w = WALK if functie == "voetpad" else []
        return (w, ["gebakken klinkers"] * len(w)) if with_plus else w
    monkeypatch.setattr(cp, "fetch_bgt", fake)


def _result(ue):
    man = json.loads((ue / "manifest.json").read_text())
    return {a["asset"]: (a.get("texture"), len(read_glb(ue / a["file"])["faces"])) for a in man["assets"]}


def test_tile_blocks_give_the_same_result_as_one_run(tmp_path, monkeypatch):
    """The cycle step split into tile blocks (each cuts only its own meshes against the same regions), merged:
    the same meshes, pieces and textures as one run over the whole export; the export itself is never written."""
    pip = _tool()
    cp = pip.cp_module()
    _fake_bgt(cp, monkeypatch)
    ue = _export(tmp_path)
    before = {p.name: p.read_bytes() for p in (ue / "meshes").iterdir()}
    tex_before = {p.name: p.read_bytes() for p in (ue / "textures").iterdir()}
    kinds = pip.cut_kinds(cp)
    one = tmp_path / "one"
    pip.link_copy(ue, one)
    cp.apply(one, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
    W = tmp_path / "w"
    x = W / "x"
    pip.link_copy(ue, x)
    man = json.loads((x / "manifest.json").read_text())
    blocks = pip.tile_blocks(man["assets"], kinds, 2)
    assert blocks == [{0}, {1}]
    dirs = []
    for k, cols in enumerate(blocks):
        d = W / ("b%d" % k)
        pip.link_copy(x, d)
        bm = pip.block_manifest(man, kinds, cols)
        assert sum(1 for a in bm["assets"] if a["kind"] in ("crossing", "curb")) == 1      # each in one block only
        (d / "manifest.json").write_text(json.dumps(bm))
        cp.apply(d, "NL", tmp_path / "m.xodr", log=lambda *_: None, tex_px=64)
        dirs.append(d)
    pip.merge_blocks(x, dirs, man, kinds)
    assert _result(x) == _result(one)
    assert {p.name: p.read_bytes() for p in (ue / "meshes").iterdir()} == before      # hard links never written
    assert not (ue / "cycle_backup").exists()
    assert {p.name: p.read_bytes() for p in (ue / "textures").iterdir()} == tex_before
    assert (x / "textures" / "T_building_d.png").stat().st_ino == (ue / "textures" / "T_building_d.png").stat().st_ino
    assert (x / "textures" / "T_T_paving_clinker_d.png").stat().st_ino != \
        (ue / "textures" / "T_T_paving_clinker_d.png").stat().st_ino            # paving textures: copies
    out = pip.finish_cycle(cp, W, x, tmp_path / "m.xodr")
    changed = (W / "changed.txt").read_text().split()
    assert sorted(changed) == ["T_drivable_0", "T_drivable_1", "T_sidewalk_0", "T_sidewalk_1"]
    pieces = json.loads((x / "pieces.json").read_text())
    assert out["pieces"] == len(pieces["assets"]) > 0
    assert {a.get("texture") for a in pieces["assets"]} == set(pieces["textures"])
    assert "paving_clinker" in pieces["textures"] and "paving_red_asphalt" in pieces["textures"]
    assert all(a["asset"] not in changed for a in pieces["assets"])
    ab = out["area_check"]          # each re-cut mesh: area before = after + its pieces
    assert ab["meshes"] == 4 and ab["bad"] == [] and ab["orphans"] == [] and ab["lost_m2"] > 0
    assert abs(ab["lost_m2"] - ab["pieces_m2"]) < 0.5
    one_piece = next(a for a in pieces["assets"] if pip.source_of(a["asset"]) == "T_sidewalk_1")
    _square(x / one_piece["file"], 20, 1, 21, 2)                    # a piece written short
    ab2 = pip.area_balance(x, json.loads((x / "manifest.json").read_text()), set(changed), pieces["assets"])
    assert [b[0] for b in ab2["bad"]] == ["T_sidewalk_1"]
    marked = (W / "marked.xodr").read_bytes().decode()
    assert 'twinPaving" value="clinker,red_asphalt"' in marked and "\r\n" in marked
    # pack: only what the editor step reads
    assert pip.phase_pack(type("A", (), {"work": str(W)})()) == 0
    files = {str(p.relative_to(W / "pack")) for p in (W / "pack").rglob("*") if p.is_file()}
    assert "x/manifest.json" in files and "x/pieces.json" in files and "marked.xodr" in files
    assert "x/meshes/T_building.glb" not in files and "x/meshes/T_drivable_0.glb" in files
    # ... with the re-cut meshes as they were, which its dry run compares the level with
    assert "x/cycle_backup/manifest.json" in files
    assert {"x/cycle_backup/meshes/%s.glb" % n for n in changed} <= files


def test_every_piece_suffix_leads_to_its_mesh():
    """The area check finds the mesh of a piece of every pass of tools/cycle_paths.py: a new pass's suffix must be in
    PIECE_SUFFIX (net80's default tiles and crossings were not)."""
    import re
    pip = _tool()
    src = (TOOL.parents[1] / "tools" / "cycle_paths.py").read_text()
    used = set(re.findall(r'_paint_pass\([^"]*?"(\w+)", log', src)) | set(pip.cp_module().FOOT_SUFFIX.values())
    assert {"fwd", "cx", "fw"} <= used
    for sfx in used:
        assert pip.source_of("T_sidewalk_0_" + sfx) == "T_sidewalk_0"


def test_restore_puts_the_tree_back(tmp_path):
    """The editor step's backup and restore: files it added are deleted, changed files come back from the tar."""
    pip = _tool()
    up = tmp_path / "proj" / "P.uproject"
    c = up.parent / "Content"
    lvl = c / "Carla/Maps/Twins/T"
    lvl.mkdir(parents=True)
    (lvl / "T.umap").write_bytes(b"level-before")
    (lvl / "OpenDrive").mkdir()
    (lvl / "OpenDrive" / "T.xodr").write_text("xodr-before")
    road = c / "Carla/Static/Road/Twins/T"
    road.mkdir(parents=True)
    (road / "T_drivable_0.uasset").write_bytes(b"mesh-before")
    (road / "T_other.uasset").write_bytes(b"other")
    up.write_text("{}")
    c2, dirs = pip.content_dirs(up, "T")
    W = tmp_path / "w"
    pip.do_backup(None, W, c2, dirs, [road / "T_drivable_0.uasset"])
    (lvl / "T.umap").write_bytes(b"level-after, longer")
    (lvl / "OpenDrive" / "T.xodr").write_text("xodr-after")
    (road / "T_drivable_0.uasset").write_bytes(b"mesh-after")
    (road / "T_drivable_0_cy.uasset").write_bytes(b"new piece")
    side = c / "Carla/Static/SideWalk/Twins/T"
    side.mkdir(parents=True)
    (side / "T_sidewalk_0_fw.uasset").write_bytes(b"new piece")
    _, dirs = pip.content_dirs(up, "T")
    assert pip.do_restore(W, c2, dirs) == 0
    assert (lvl / "T.umap").read_bytes() == b"level-before"
    assert (lvl / "OpenDrive" / "T.xodr").read_text() == "xodr-before"
    assert (road / "T_drivable_0.uasset").read_bytes() == b"mesh-before"
    assert (road / "T_other.uasset").read_bytes() == b"other"
    assert not (road / "T_drivable_0_cy.uasset").exists() and not (side / "T_sidewalk_0_fw.uasset").exists()
    # a second backup call keeps the first
    (lvl / "T.umap").write_bytes(b"changed again")
    pip.do_backup(None, W, c2, dirs, [])
    pip.do_restore(W, c2, dirs)
    assert (lvl / "T.umap").read_bytes() == b"level-before"


def test_windows_paths_for_the_editor():
    pip = _tool()
    assert pip.winpath("/mnt/c/cc58/x/manifest.json", True) == "C:/cc58/x/manifest.json"
    assert pip.winpath("/mnt/c/cc58/x/manifest.json", False) == "/mnt/c/cc58/x/manifest.json"
    assert pip.winpath("/home/a/b", True) == "/home/a/b"


def test_ground_gate_parts():
    """The ground phase's verdicts: a ray meeting the surface is ok, something above it covered, nothing or only
    something far below (the void of the tiles80 stills) a hole; points that met it before and nothing now."""
    pip = _tool()
    assert pip.classify(10.1, 10.0) == "ok" and pip.classify(14.0, 10.0) == "covered"
    assert pip.classify(None, 10.0) == "hole" and pip.classify(2.0, 10.0) == "hole"
    assert pip.source_of("T_L0_ground_2_m1_cy") == "T_L0_ground_2_m1"
    assert pip.source_of("T_L0_groundplane_0_0_fwk") == "T_L0_groundplane_0_0"
    before = [("a", 1.0, 2.0, 3.0, "ok"), ("b", 5.0, 6.0, 3.0, "ok"), ("c", 9.0, 9.0, 3.0, "hole")]
    after = [("a", 1.0, 2.0, 3.0, "ok"), ("b", 5.0, 6.0, 3.0, "hole"), ("c", 9.0, 9.0, 3.0, "hole")]
    s = pip.ground_summary(after, before)
    assert s["hole"] == 2 and s["hole_meshes"] == 2 and s["lost_since_before"] == 1
    cells = pip.cells_of([("a", 10.0, 10.0, 0.0), ("b", 260.0, 10.0, 0.0), ("c", -5.0, 10.0, 0.0)])
    assert sorted(cells) == [(-1, 0), (0, 0), (1, 0)]


def test_match_streaming_plan():
    """Appended actors follow the level: a whole-twin level (its older twin meshes always loaded) switches the
    spatially loaded new ones; a streamed level leaves them streaming."""
    spec = importlib.util.spec_from_file_location("match_streaming_tool", TOOL.parent / "match_streaming.py")
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    rows = [("SM_a", False), ("SM_b", False), ("SM_c", True), ("SM_a_cy", True), ("SM_b_fw", False)]
    p = ms.plan(rows, {"SM_a_cy", "SM_b_fw", "SM_gone_eb"})
    assert p["whole_twin"] and p["switch"] == ["SM_a_cy"] and p["added_missing"] == 1
    p = ms.plan([("SM_a", True), ("SM_b", True), ("SM_a_cy", True)], {"SM_a_cy"})
    assert not p["whole_twin"] and p["switch"] == []


def test_connect_world_new_client_per_try():
    """A client made before the server listens stays failed (rpclib): connect_world must make a new one per try."""
    pip = _tool()
    made = []

    class Map:
        name = "Carla/Maps/Twins/Lvl/Lvl"

    class World:
        def get_map(self):
            return Map()

    class Client:
        def __init__(self, host, port):
            made.append(self)
            self.n = len(made)

        def set_timeout(self, t):
            pass

        def get_world(self):
            if self.n < 3:                      # the server is not up for the first two clients ...
                raise RuntimeError("time-out")
            return World()                      # ... the third, made after it is up, connects

    class Carla:
        pass

    Carla.Client = Client
    t = [0.0]
    c, w = pip.connect_world(Carla, "h", 1, "Lvl", 600, sleep=lambda s: t.__setitem__(0, t[0] + s),
                             clock=lambda: t[0])
    assert w is not None and c is made[-1] and len(made) == 3
    made.clear()
    t[0] = 0.0
    c, w = pip.connect_world(Carla, "h", 1, "Other", 25, sleep=lambda s: t.__setitem__(0, t[0] + s),
                             clock=lambda: t[0])
    assert (c, w) == (None, None)
    made.clear()
    c, w = pip.connect_world(Carla, "h", 1, "Other", 600, alive=lambda: False, sleep=lambda s: None,
                             clock=lambda: 0.0)
    assert (c, w) == (None, None) and len(made) == 1     # a dead server ends the wait at once


def test_wait_port_free_and_stop_group():
    import subprocess
    import sys
    pip = _tool()
    t, seq = [0.0], [True, True, False]
    assert pip.wait_port_free("h", 1, taken=lambda h, p: seq.pop(0), sleep=lambda s: t.__setitem__(0, t[0] + s),
                              clock=lambda: t[0])
    assert not pip.wait_port_free("h", 1, timeout=10, taken=lambda h, p: True,
                                  sleep=lambda s: t.__setitem__(0, t[0] + s), clock=lambda: t[0])
    # a shell whose child outlives it: stop_group returns only when the whole group is gone
    srv = subprocess.Popen("sleep 300 & sleep 300", shell=True, start_new_session=True)
    pip.stop_group(srv, grace=20)
    import os
    try:
        os.killpg(srv.pid, 0)
        alive = True
    except ProcessLookupError:
        alive = False
    assert not alive


def _fake_carla(points_z, lag, real_holes=()):
    """A carla module whose server streams a 250 m cell in only after `lag` ray passes over it once the spectator
    arrived there (EhvCity 2026-12-23); points in real_holes never meet anything."""
    import types
    m = types.ModuleType("carla")

    class Location:
        def __init__(self, x=0.0, y=0.0, z=0.0):
            self.x, self.y, self.z = x, y, z

    class Rotation:
        def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
            self.pitch = pitch

    class Transform:
        def __init__(self, loc, rot=None):
            self.location = loc

    class Hit:
        def __init__(self, z):
            self.location = Location(0, 0, z)

    state = {"cell": None, "casts": {}}

    class Spectator:
        def set_transform(self, tf):
            state["cell"] = (int(tf.location.x // 250), int(tf.location.y // 250))
            state["casts"] = {}

    class Map:
        name = "Carla/Maps/Twins/Lvl/Lvl"

    class World:
        def get_map(self):
            return Map()

        def get_spectator(self):
            return Spectator()

        def cast_ray(self, a, b):
            key = (round(a.x, 2), round(a.y, 2))
            n = state["casts"][key] = state["casts"].get(key, 0) + 1
            if key in real_holes or (int(a.x // 250), int(a.y // 250)) != state["cell"] or n <= lag:
                return []
            return [Hit(points_z[key])]

    class Client:
        def __init__(self, host, port):
            pass

        def set_timeout(self, t):
            pass

        def get_world(self):
            return World()

    m.Location, m.Rotation, m.Transform, m.Client = Location, Rotation, Transform, Client
    return m


def _ground_work(tmp_path):
    w = tmp_path / "w"
    (w / "x").mkdir(parents=True)
    (w / "x" / "manifest.json").write_text(json.dumps({"assets": [{"asset": "A", "file": "meshes/A.glb"},
                                                                  {"asset": "B", "file": "meshes/B.glb"}]}))
    (w / "x" / "pieces.json").write_text(json.dumps({"assets": []}))
    (w / "changed.txt").write_text("A\nB\n")
    (w / "editor_state.json").write_text(json.dumps({"editor_done": "now"}))
    return w


def test_ground_gate_waits_for_streaming_cells_but_keeps_real_holes(tmp_path, monkeypatch):
    """Cells stream in over seconds after the spectator arrives: the gate re-casts its holes until they fill (the
    old fixed wait failed EhvCity on whole cells not yet loaded); a hole that stays is still a hole and fails."""
    import sys
    pip = _tool()
    pts = [("A", 10.0, 10.0, 1.0), ("A", 20.0, 30.0, 1.0), ("B", 260.0, 10.0, 2.0), ("B", 300.0, 40.0, 2.0)]
    monkeypatch.setattr(pip, "sample_points", lambda x, assets, per_mesh: pts)
    zs = {(round(x, 2), round(y, 2)): z for a, x, y, z in pts}
    w = _ground_work(tmp_path)
    monkeypatch.setattr(pip.time, "sleep", lambda s: None)
    # only options the old gate had: it cast once after a fixed wait and failed both cells
    argv = ["ground", "--work", str(w), "--uproject", str(tmp_path / "x.uproject"), "--name", "Lvl", "--port", "1",
            "--tag", "after", "--streaming", "cells", "--settle", "0", "--cell-settle", "0", "--no-restore"]
    monkeypatch.setitem(sys.modules, "carla", _fake_carla(zs, lag=1))
    assert pip.main(argv) == 0
    s = json.loads((w / "ground_after.json").read_text())["summary"]
    assert s["hole"] == 0 and s["ok"] == 4 and s["groups_waited"] == 2
    assert json.loads((w / "editor_state.json").read_text()).get("done")
    # a real hole in a streamed cell still fails the gate (after the wait)
    w2 = _ground_work(tmp_path / "2")
    argv2 = [v if v != str(w) else str(w2) for v in argv] + ["--hole-wait", "0.3"]
    monkeypatch.setitem(sys.modules, "carla", _fake_carla(zs, lag=2, real_holes={(300.0, 40.0)}))
    assert pip.main(argv2) == 7
    s = json.loads((w2 / "ground_after.json").read_text())["summary"]
    assert s["hole"] == 1 and s["ok"] == 3 and s["hole_wait_max_s"] >= 0.3


def test_cast_settled():
    pip = _tool()
    t, calls = [0.0], {}

    def cast(x, y, z):
        calls[x] = calls.get(x, 0) + 1
        return z if (x != 9.0 and t[0] >= 15.0) else None      # x 9 never fills; the rest after 15 s

    g = [("a", 1.0, 0.0, 5.0), ("b", 2.0, 0.0, 5.0), ("c", 9.0, 0.0, 5.0)]
    rows, waited, passes = pip.cast_settled(cast, g, 0.5, 120, step=5, sleep=lambda s: t.__setitem__(0, t[0] + s),
                                    clock=lambda: t[0])
    assert [r[4] for r in rows] == ["ok", "ok", "hole"] and waited >= 120
    assert calls[1.0] == 4 and calls[9.0] > 4          # the filled points are not cast again
    t[0], calls = 20.0, {}
    rows, waited, passes = pip.cast_settled(cast, g[:2], 0.5, 120, sleep=lambda s: None, clock=lambda: t[0])
    assert [r[4] for r in rows] == ["ok", "ok"] and waited == 0.0 and passes == 0 and calls == {1.0: 1, 2.0: 1}


def test_every_kind_the_cycle_step_changes_is_split_into_blocks(tmp_path):
    """95e5394 let the step paint zebra crossings ("crossing"), a kind the block split did not know: every block cut
    the same crossing mesh, its piece came three times and EhvCity's area check failed (42 meshes off). Every
    module-level *_KINDS list of cycle_paths is in cut_kinds, and merge_blocks refuses a mesh from two blocks."""
    import re
    import pytest
    pip = _tool()
    cp = pip.cp_module()
    src = Path(cp.__file__).read_text()
    lists = re.findall(r"^([A-Z_]+_KINDS) = ", src, flags=re.M)
    assert {"TARGET_KINDS", "FOOT_KINDS", "CROSSING_PAINT_KINDS", "RAMP_KINDS", "CARRIAGE_Z_KINDS"} <= set(lists)
    for name in lists:
        assert set(getattr(cp, name)) <= pip.cut_kinds(cp), name
    x = tmp_path
    man = {"assets": [{"file": "meshes/a_cx.glb", "asset": "a_cx", "kind": "crossing", "tile": [0, 0]}], "textures": {}}
    dirs = []
    for k in range(2):
        d = x / ("b%d" % k)
        (d / "meshes").mkdir(parents=True)
        (d / "meshes" / "a_cx.glb").write_bytes(b"piece")
        (d / "manifest.json").write_text(json.dumps(dict(man, cycle_paths={"files": ["meshes/a_cx.glb"]})))
        dirs.append(d)
    with pytest.raises(RuntimeError, match="a_cx comes from b0 and b1"):
        pip.merge_blocks(x, dirs, {"assets": [], "textures": {}}, pip.cut_kinds(cp))

