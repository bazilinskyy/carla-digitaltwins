"""ue/bake_level.py's chunked modes (ue/bake_city.py drives them) beside campus-landmarks' own steps (water, server
signs, far ring): the argument set and the far ring's choice, outside Unreal (a stand-in `unreal` module)."""
import argparse
import importlib.util
import inspect
import sys
import types
from pathlib import Path

UE = Path(__file__).resolve().parents[1] / "ue"


def _bake_level(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "unreal", types.ModuleType("unreal"))
    monkeypatch.syspath_prepend(str(UE))
    spec = importlib.util.spec_from_file_location("bake_level_modes_under_test", UE / "bake_level.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    said = []
    monkeypatch.setattr(mod, "log", said.append)
    monkeypatch.setattr(mod, "warn", lambda m: said.append("WARN " + m))
    return mod, said


def test_far_ring_choice(monkeypatch, tmp_path):
    bl, said = _bake_level(monkeypatch, tmp_path)
    (tmp_path / "far_ring.json").write_text("{}")
    man = {"_path": str(tmp_path / "manifest.json"), "far_ring": "far_ring.json"}
    a = argparse.Namespace
    assert bl.far_ring_path(a(far_ring="auto"), man) == str(tmp_path / "far_ring.json")
    assert bl.far_ring_path(a(far_ring="none"), man) is None
    assert bl.far_ring_path(a(far_ring="auto"), {"_path": man["_path"]}) is None
    assert bl.far_ring_path(a(far_ring=str(tmp_path / "gone.json")), man) is None
    assert any("WARN far ring" in s for s in said)


def test_chunk_modes_and_campus_steps_share_one_bake(monkeypatch, tmp_path):
    """A chunked bake (bake_city.py) gets the water kinds and the server-sign choice too: the finish step copies the
    OpenDRIVE with --server-signs, and the water surfaces keep their overlap collision in every chunk's place()."""
    bl, _ = _bake_level(monkeypatch, tmp_path)
    src = inspect.getsource(bl.finish_level)
    assert "args.server_signs" in src and "copy_place" in src and "far_ring_path" in src
    assert "WATER_KINDS" in inspect.getsource(bl.place) and "WATER_KINDS" in inspect.getsource(bl.finish_mesh)
    main_src = inspect.getsource(bl.main)
    for flag in ("--level-mode", "--xodr", "--far-ring", "--server-signs", "--no-windows"):
        assert flag in main_src
    # the chunks leave the far ring to the finish step
    spec = importlib.util.spec_from_file_location("bake_city_modes", UE / "bake_city.py")
    bc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bc)
    assert '"--far-ring", "none"' in inspect.getsource(bc.main)
    assert bc.main.__module__ and Path(bc.HERE, "bake_level.py").exists()
