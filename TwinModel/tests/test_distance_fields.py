"""Distance fields of the twins' meshes at the engine's own resolution (bake_level.DISTANCE_FIELD_SCALE, and
ue/twin_distance_fields.py for levels baked before), outside Unreal."""
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest

UE = Path(__file__).resolve().parents[1] / "ue"


class Settings:
    def __init__(self, scale):
        self.scale = scale

    def get_editor_property(self, k):
        assert k == "distance_field_resolution_scale"
        return self.scale

    def set_editor_property(self, k, v):
        assert k == "distance_field_resolution_scale"
        self.scale = v


class StaticMesh:
    def __init__(self, scale):
        self.settings = Settings(scale)


def fake_unreal(assets, saved, log):
    u = types.ModuleType("unreal")
    u.StaticMesh, u.StaticMeshEditorSubsystem = StaticMesh, object
    u.EditorAssetLibrary = types.SimpleNamespace(
        list_assets=lambda root, recursive, include_folder: ["%s.%s" % (p, p.rsplit("/", 1)[-1]) for p in assets],
        load_asset=assets.get, save_asset=lambda p, only_if_is_dirty: saved.append(p) or True)
    sms = types.SimpleNamespace(get_lod_build_settings=lambda m, lod: Settings(m.settings.scale),
                                set_lod_build_settings=lambda m, lod, s: setattr(m, "settings", s))
    u.get_editor_subsystem = lambda cls: sms
    u.log = u.log_error = log.append
    return u


def load(monkeypatch, fname, unreal):
    monkeypatch.setitem(sys.modules, "unreal", unreal)
    monkeypatch.syspath_prepend(str(UE))
    spec = importlib.util.spec_from_file_location("under_test_" + fname[:-3], UE / fname)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_bake_uses_the_engines_resolution(monkeypatch):
    bl = load(monkeypatch, "bake_level.py", types.ModuleType("unreal"))
    assert bl.DISTANCE_FIELD_SCALE == 1.0
    src = inspect.getsource(bl.finish_mesh)
    assert '"distance_field_resolution_scale", DISTANCE_FIELD_SCALE' in src and "8.0" not in src


@pytest.mark.parametrize("dry", [False, True])
def test_retrofit_changes_only_the_named_twins_dense_meshes(monkeypatch, dry):
    b = "/Game/Carla/Static/"
    assets = {b + "Building/Twins/EhvCentre/SM_a": StaticMesh(8.0), b + "Roof/Twins/EhvCentre/SM_b": StaticMesh(1.0),
              b + "Building/Twins/EhvCentre/SM_far": StaticMesh(0.0),            # the far ring has none, on purpose
              b + "Building/Twins/EhvCity/SM_c": StaticMesh(8.0), b + "Car/SM_car": StaticMesh(8.0),
              b + "Building/Twins/EhvCentre/M_notamesh": object()}
    saved, log = [], []
    t = load(monkeypatch, "twin_distance_fields.py", fake_unreal(assets, saved, log))
    t.main(["EhvCentre"] + (["--dry-run"] if dry else []))
    scales = {p.rsplit("/", 1)[-1]: m.settings.scale for p, m in assets.items() if isinstance(m, StaticMesh)}
    assert scales == {"SM_a": 8.0 if dry else 1.0, "SM_b": 1.0, "SM_far": 0.0, "SM_c": 8.0, "SM_car": 8.0}
    assert saved == ([] if dry else [b + "Building/Twins/EhvCentre/SM_a"])
    assert "1 meshes to scale 1.0, 2 already so, 0 not saved" in log[-1]


def test_retrofit_needs_names(monkeypatch):
    saved, log = [], []
    load(monkeypatch, "twin_distance_fields.py", fake_unreal({}, saved, log)).main([])
    assert "name the twins" in log[-1]
