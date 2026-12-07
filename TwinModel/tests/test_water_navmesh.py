"""The water beds out of the walker navigation mesh (bake_level.NAV_EXCLUDED_KINDS, ue/water_navmesh.py for levels
baked before), outside Unreal."""
import importlib.util
import inspect
import sys
import types
from pathlib import Path

UE = Path(__file__).resolve().parents[1] / "ue"


def _load(monkeypatch, fname, modname):
    monkeypatch.setitem(sys.modules, "unreal", types.ModuleType("unreal"))
    monkeypatch.syspath_prepend(str(UE))
    spec = importlib.util.spec_from_file_location(modname, UE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Mesh:
    def __init__(self, fail=False):
        self.props, self.fail = {"has_navigation_data": True}, fail

    def set_editor_property(self, k, v):
        if self.fail:
            raise AttributeError(k)
        self.props[k] = v

    def get_editor_property(self, k):
        return self.props[k]

    def get_name(self):
        return "EhvCentre_L0_waterbed_0_m1"


def test_the_bake_keeps_water_beds_off_the_navigation_mesh(monkeypatch):
    bl = _load(monkeypatch, "bake_level.py", "bake_level_nav_under_test")
    said = []
    monkeypatch.setattr(bl, "warn", said.append)
    assert bl.NAV_EXCLUDED_KINDS == {"waterbed"}
    assert not bl.NAV_EXCLUDED_KINDS & bl.WATER_KINDS          # the surfaces are overlap-only anyway
    src = inspect.getsource(bl.finish_mesh)
    assert "NAV_EXCLUDED_KINDS" in src and "keep_off_navmesh(mesh)" in src
    m = _Mesh()
    assert bl.keep_off_navmesh(m) is False and m.props["has_navigation_data"] is False
    assert bl.keep_off_navmesh(_Mesh(fail=True)) is None and said


def test_retrofit_finds_the_bed_meshes_by_name(monkeypatch):
    wn = _load(monkeypatch, "water_navmesh.py", "water_navmesh_under_test")
    assert wn.excluded_kinds() == ("waterbed",)                 # read from bake_level.py's source
    assert wn.kind_of("EhvCentre_L0_waterbed_0_m1", "EhvCentre") == "waterbed"
    assert wn.kind_of("EhvCentre_L0_water_still_m2_3", "EhvCentre") == "water_still"
    assert wn.kind_of("EhvCentre_L1_quay_10_m10", "EhvCentre") == "quay"
    assert wn.kind_of("EhvCity_L0_waterbed_0_0", "EhvCentre") is None
    assert wn.kind_of("SM_Something", "EhvCentre") is None


def test_retrofit_needs_an_editor_and_names(monkeypatch, tmp_path):
    wn = _load(monkeypatch, "water_navmesh.py", "water_navmesh_args_under_test")
    import pytest
    with pytest.raises(SystemExit):
        wn.main(["--name", "EhvCentre", "--work", str(tmp_path)])
