"""``twinmodel build`` / ``twinmodel validate`` on the cached Eixample fixture (no network)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from twinmodel import cli, profiles
from twinmodel.frame import LocalFrame
from twinmodel.ingest.osm import load_fixture
from twinmodel.lanegraph import build_lanegraph
from twinmodel.model import Elevation, TwinModel

FIX = Path(__file__).parent / "fixtures"
FIXTURE = FIX / "eixample_overpass.json"
BBOX = (41.3905, 2.1630, 41.3945, 2.1690)

carla = pytest.importorskip("carla")


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> tuple[Path, int]:
    out = tmp_path_factory.mktemp("build")
    # explicit profile: ``auto`` may consult ingest.osm.country_for_bbox (network) once it exists
    rc = cli.main(["-q", "build", "--fixture", str(FIXTURE), "--name", "eixcli", "--out", str(out),
                   "--no-imagery", "--no-dem", "--no-refine", "--cache", str(out / "cache"),
                   "--profile", "eu_dense"])
    return out, rc


def test_build_exit_code(built):
    _, rc = built
    assert rc == 0


def test_build_outputs_exist(built):
    out, _ = built
    for name in ("eixcli.xodr", "eixcli.obj", "eixcli.mtl", "eixcli_preview.png", "report.json",
                 "violations.geojson"):
        assert (out / name).exists(), name
    twin = out / "eixcli.twin"
    assert (twin / "model.json").exists() and (twin / "roads.geojson").exists()
    zooms = sorted(out.glob("eixcli_junction_*.png"))
    assert len(zooms) == 3
    assert (out / "eixcli.xodr").stat().st_size > 100_000
    assert (out / "eixcli.obj").stat().st_size > 100_000
    # no ortho -> no plain-preview duplicate, no mask/dem quicklooks
    assert not (out / "eixcli_preview_plain.png").exists()
    assert not (out / "eixcli_mask.png").exists()
    assert not (out / "eixcli_dem.png").exists()


def test_build_report_passes(built):
    out, _ = built
    rep = json.loads((out / "report.json").read_text())
    assert rep["topology"]["loaded"]
    assert rep["topology"]["waypoints"] > 5000
    assert rep["lane_in_drivable"]["pass"]
    assert rep["lane_in_drivable"]["fraction"] >= cli.LANE_IN_DRIVABLE_MIN
    assert rep["junction_containment"]["pass"]
    assert rep["lane_coverage"]["missing"] == []
    assert rep["z_error"]["elevation"] == "none"
    # build metadata is embedded in the report and in the saved model
    b = rep["build"]
    assert b["status"] == "ok"
    assert b["osm_source"].startswith("fixture:")
    for stage in ("osm", "lanegraph", "dem", "imagery", "surfaces", "refine", "export", "preview",
                  "validate"):
        assert stage in b["timings"]
    assert "refine: rejected" not in b["notes"]
    assert rep["refine"]["status"] == "skipped" and rep["refine"]["reason"] == "--no-refine"
    assert rep["elevation"]["source"] == "none"
    meta = json.loads((out / "eixcli.twin" / "model.json").read_text())["metadata"]
    assert meta["build"]["status"] == "ok"
    assert meta["build"]["timings"]["validate"] > 0
    assert "profile" in b["timings"]
    # the profile choice is recorded in the report, the build metadata and the saved model
    for prof in (rep["profile"], b["profile"], meta["profile"]):
        assert prof["name"] == "eu_dense" and prof["source"] == "cli" and prof["iso2"] is None
        assert 0.3 < prof["building_coverage"] < 0.8  # Eixample blocks: dense
    assert meta["surfaces"]["profile"] == "eu_dense"


def test_saved_model_reloads(built):
    out, _ = built
    m = TwinModel.load(out / "eixcli.twin")
    assert m.name == "eixcli"
    assert len(m.roads) > 100 and len(m.junctions) > 10
    assert m.surfaces_of("drivable") and m.surfaces_of("sidewalk")
    assert m.metadata["build"]["bbox_swne"] == list(BBOX)


def test_validate_subcommand_proxies(built, capsys):
    out, _ = built
    vout = out / "revalidate"
    rc = cli.main(["validate", str(out / "eixcli.twin"), str(out / "eixcli.xodr"), "--out", str(vout),
                   "--step", "5"])
    assert rc == 0
    rep = json.loads((vout / "report.json").read_text())
    assert rep["step"] == 5.0 and rep["lane_in_drivable"]["pass"]
    assert "PASS" in capsys.readouterr().out


def test_build_requires_bbox_or_fixture(tmp_path):
    # no --bbox and no --fixture -> default Eixample bbox would need the network; the parser
    # must at least accept the form and route to the default bbox
    args = cli._build_parser().parse_args(["build", "--out", str(tmp_path)])
    assert args.bbox is None and args.fixture is None
    assert args.profile == "auto"
    assert cli._build_parser().parse_args(["build", "--out", "x", "--profile", "us_urban"]).profile == "us_urban"
    with pytest.raises(SystemExit):
        cli._build_parser().parse_args(["build", "--out", "x", "--profile", "mars"])


# --------------------------------------------------------------------------- profile selection

@pytest.fixture(scope="module")
def osm_fixture():
    return load_fixture(FIXTURE), LocalFrame.from_bbox(*BBOX)


def test_building_coverage_from_osm(osm_fixture):
    osm, frame = osm_fixture
    cov = cli.building_coverage(osm, frame, BBOX)
    assert cov is not None and 0.3 < cov < 0.8


def test_select_profile_auto_without_country_lookup(osm_fixture, monkeypatch, tmp_path):
    """Before worker D2 lands ``ingest.osm.country_for_bbox`` the country is unknown -> EU_DENSE."""
    from twinmodel.ingest import osm as osm_mod
    monkeypatch.delattr(osm_mod, "country_for_bbox", raising=False)
    osm, frame = osm_fixture
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path)
    # the profile's street rules, with the data of an unknown country (twinmodel.regions: global fallbacks)
    assert p.name == "eu_dense" and p.lane == profiles.EU_DENSE.lane
    assert p.sources.dem == ("aws_terrain", "copernicus_aws")
    assert meta["source"] == "auto" and meta["iso2"] is None and meta["building_coverage"] > 0.3


def test_select_profile_auto_uses_country_and_density(osm_fixture, monkeypatch, tmp_path):
    from twinmodel.ingest import osm as osm_mod
    osm, frame = osm_fixture
    calls = []

    def fake_country(bbox, cache_dir):
        calls.append((tuple(bbox), Path(cache_dir)))
        return "us"

    monkeypatch.setattr(osm_mod, "country_for_bbox", fake_country, raising=False)
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path)
    assert calls == [(BBOX, tmp_path)]
    assert p.name == "us_urban" and p.lane == profiles.US_URBAN.lane  # Eixample density in the US -> downtown
    plan = meta.pop("region_plan")
    assert plan["iso2"] == "US" and plan["buildings"][0] == "nyc3d"
    assert meta == {"name": "us_urban", "source": "auto", "iso2": "US",
                    "building_coverage": pytest.approx(meta["building_coverage"])}
    monkeypatch.setattr(osm_mod, "country_for_bbox", lambda bbox: "ES", raising=False)  # 1-arg form
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path)
    assert p.name == "eu_dense" and meta["iso2"] == "ES" and p.sources.ortho[0] == "icgc"   # Barcelona
    assert p.signal_country == "ES"
    monkeypatch.setattr(osm_mod, "country_for_bbox", lambda bbox, cache_dir: 1 / 0, raising=False)
    with pytest.raises(cli.CountryUnknown):              # lookup failure: stop (2026-12-18), not the global data
        cli.select_profile("auto", osm, frame, BBOX, tmp_path)
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path, unknown_ok=True)
    assert p.name == "eu_dense" and meta["iso2"] is None  # --unknown-country-ok: unknown
    p, meta = cli.select_profile("us_suburban", osm, frame, BBOX, tmp_path)
    assert p is profiles.US_SUBURBAN and meta["source"] == "cli"


def test_signal_country_is_the_place_not_the_profile(osm_fixture, monkeypatch, tmp_path):
    """A German twin runs on eu_dense (calibrated in Barcelona): its OpenDRIVE signals must say DE, not ES, so the
    regional sign placement (ue/place_traffic_signs.py) and CARLA's landmarks see the right country. (The example was
    a Dutch twin until the Netherlands got nl_urban, 2026-11-13.)"""
    from twinmodel.ingest import osm as osm_mod
    osm, frame = osm_fixture
    country = {}
    monkeypatch.setattr(osm_mod, "country_for_bbox", lambda bbox, cache_dir: country["iso2"], raising=False)
    country["iso2"] = "de"
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path)
    assert p.name == "eu_dense" and p.signal_country == "DE" and meta["iso2"] == "DE"
    assert profiles.EU_DENSE.signal_country == "ES"             # the shared profile itself is untouched
    with profiles.use(p):
        assert profiles.get().signal_country == "DE"
    country["iso2"] = "nl"                                       # a country with a profile of its own
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path)
    assert p.name == "nl_urban" and p.signal_country == "NL" and meta["iso2"] == "NL"


def test_call_with_sources_before_and_after_ingest_kwarg():
    seen = {}

    def old(frame, bbox, cache_dir="data"):
        seen["old"] = cache_dir
        return "old"

    def new(frame, bbox, cache_dir="data", sources=None):
        seen["new"] = sources
        return "new"

    assert cli._call_with_sources(old, None, None, cache_dir="c", sources=("a", "b")) == "old"
    assert cli._call_with_sources(new, None, None, cache_dir="c", sources=("a", "b")) == "new"
    assert seen == {"old": "c", "new": ["a", "b"]}


def test_build_stays_under_selected_profile_and_restores_it(tmp_path, monkeypatch):
    """``build`` activates the chosen profile for the pipeline only; the caller's profile is
    untouched afterwards. A tiny synthetic fixture keeps this fast."""
    from twinmodel import surfaces as surfaces_mod
    seen = {}
    real = surfaces_mod.build_surfaces

    def spy(model, **kw):
        seen["profile"] = profiles.get().name
        return real(model, **kw)

    monkeypatch.setattr(surfaces_mod, "build_surfaces", spy)
    out = tmp_path / "b"
    rc = cli.main(["-q", "build", "--fixture", str(FIXTURE), "--name", "p", "--out", str(out),
                   "--no-imagery", "--no-dem", "--no-refine", "--cache", str(out / "cache"),
                   "--profile", "us_suburban", "--junction-zooms", "0"])
    assert seen["profile"] == "us_suburban"
    assert profiles.get() is profiles.EU_DENSE
    rep = json.loads((out / "report.json").read_text())
    assert rep["profile"]["name"] == "us_suburban" and rep["build"]["profile"]["source"] == "cli"
    assert rep["topology"]["loaded"]
    assert rc in (0, 1)  # US widths on Eixample geometry are not required to validate clean


# --------------------------------------------------------------------------- elevation glue

@pytest.fixture(scope="module")
def lanegraph_model() -> TwinModel:
    osm = load_fixture(FIXTURE)
    return build_lanegraph(osm, LocalFrame.from_bbox(*BBOX), BBOX, name="eixample")


def _synthetic_dem(slope_x: float = 0.01, slope_y: float = 0.02, noise: float = 0.3,
                   half: float = 400.0, res: float = 2.0) -> Elevation:
    n = int(2 * half / res) + 1
    xs = -half + np.arange(n) * res
    gx, gy = np.meshgrid(xs, xs)
    rng = np.random.default_rng(0)
    z = 20.0 + slope_x * gx + slope_y * gy + rng.normal(0, noise, gx.shape)
    return Elevation(z, -half, -half, res, res, source="synthetic")


def test_apply_elevation_continuity_and_smoothing(lanegraph_model):
    import copy
    m = copy.deepcopy(lanegraph_model)
    dem = _synthetic_dem()
    stats = cli.apply_elevation(m, dem)
    assert stats["applied"] and stats["source"] == "synthetic"
    assert stats["roads"] > 0 and stats["connecting_roads"] > 0
    assert stats["connecting_roads_dem_fallback"] == 0
    assert 1.5 < stats["slope_pct"] < 3.0
    roads = {r.id: r for r in m.roads}
    for r in m.roads:
        c = np.asarray(r.reference_line.coords)
        assert c.shape[1] == 3 and np.isfinite(c[:, 2]).all()
        assert 10 < c[:, 2].min() and c[:, 2].max() < 40
    # connecting roads start/end exactly at the z of the roads they link
    for r in m.roads:
        if r.junction_id is None:
            continue
        c = np.asarray(r.reference_line.coords)
        z0 = cli._contact_z(roads[r.predecessor.id], r.predecessor.contact)
        z1 = cli._contact_z(roads[r.successor.id], r.successor.contact)
        assert c[0, 2] == pytest.approx(z0, abs=1e-9)
        assert c[-1, 2] == pytest.approx(z1, abs=1e-9)
    # smoothing suppresses the 0.3 m DEM noise: the profile is closer to the underlying plane
    # than the raw (bilinear) DEM samples at the same vertices, at the ends included
    resid, raw = [], []
    for r in m.roads:
        if r.junction_id is not None:
            continue
        c = np.asarray(r.reference_line.coords)
        plane = 20.0 + 0.01 * c[:, 0] + 0.02 * c[:, 1]
        resid.extend(np.abs(c[:, 2] - plane))
        raw.extend(np.abs(np.asarray(dem.sample(c[:, 0], c[:, 1])) - plane))
    assert np.percentile(resid, 95) < 0.75 * np.percentile(raw, 95)
    assert np.percentile(resid, 95) < 0.3
    assert np.mean(resid) < 0.7 * np.mean(raw)
    # signals sit on their road's profile
    for s in m.signals[:20]:
        r = roads[s.road_id]
        p = r.reference_line.interpolate(min(max(s.s, 0.0), r.length))
        assert s.position.has_z and s.position.z == pytest.approx(p.z, abs=1e-9)


def test_apply_elevation_none_zeroes(lanegraph_model):
    import copy
    m = copy.deepcopy(lanegraph_model)
    stats = cli.apply_elevation(m, None)
    assert stats == {"source": "none", "applied": False}
    for r in m.roads:
        assert (np.asarray(r.reference_line.coords)[:, 2] == 0).all()
    assert all(s.position.has_z and s.position.z == 0.0 for s in m.signals)


def test_a_failed_country_lookup_stops_the_build(osm_fixture, monkeypatch, tmp_path):
    # EuropoortPort, 2026-12-14: an Overpass 502 left the country unknown and the twin got the global terrain and photo
    from twinmodel.ingest import osm as osm_mod
    osm, frame = osm_fixture
    monkeypatch.setattr(osm_mod, "OVERPASS_URL", "http://127.0.0.1:9/x")
    monkeypatch.setattr(osm_mod, "country_for_bbox",
                        lambda bbox, cache_dir, strict=False: (_ for _ in ()).throw(osm_mod.CountryLookupFailed("502"))
                        if strict else None)
    with pytest.raises(cli.CountryUnknown):
        cli.select_profile("auto", osm, frame, BBOX, tmp_path)
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path, unknown_ok=True)
    assert meta["iso2"] is None
    p, meta = cli.select_profile("auto", osm, frame, BBOX, tmp_path, country="nl")
    assert meta["iso2"] == "NL" and p.signal_country == "NL"


def test_the_strict_lookup_raises_and_open_sea_is_none(tmp_path, monkeypatch):
    from twinmodel.ingest import osm as osm_mod
    with pytest.raises(osm_mod.CountryLookupFailed):
        osm_mod.country_for_bbox(BBOX, cache_dir=tmp_path, url="http://127.0.0.1:9/x", retries=1, strict=True)
    assert osm_mod.country_for_bbox(BBOX, cache_dir=tmp_path, url="http://127.0.0.1:9/x", retries=1) is None

    class R:
        status_code = 200
        def raise_for_status(self): pass
        def json(self): return {"elements": []}
    monkeypatch.setattr(osm_mod.requests, "post", lambda *a, **k: R())
    assert osm_mod.country_for_bbox(BBOX, cache_dir=tmp_path / "sea", strict=True) is None
