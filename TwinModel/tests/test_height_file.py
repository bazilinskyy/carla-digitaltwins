"""A twin's own height file (``--dem-geotiff``, elevation ``geotiff:<path>``): warped onto the grid, the DEM chain
fills in around it shifted to meet it, its credit goes into the report and ATTRIBUTION (net80 2026-12-24,
HelsinkiSenate: aws_terrain north of 60 N stands ~24 m off the City of Helsinki's terrain model)."""
from __future__ import annotations

import json

import numpy as np
import pytest

rasterio = pytest.importorskip("rasterio")
from rasterio.transform import from_origin

from twinmodel import regions
from twinmodel.frame import LocalFrame
from twinmodel.ingest import elevation
from twinmodel.model import Elevation

BBOX = (60.1680, 24.9440, 60.1720, 24.9520)       # ~440 x 445 m
CREDIT = "(c) Example City, Survey Services, CC BY 4.0"


def _fallback(level):
    def fn(frame, bbox, grid, spacing):
        x0, y0, w, h, t = grid
        return Elevation(np.full((h, w), level), x0, y0, t.a, t.a, source="raw")
    return fn


def _height_file(tmp_path, frame, half_m, z_of, credit=CREDIT):
    """A GeoTIFF in the frame's own CRS, 1 m cells, covering +-half_m round the frame origin."""
    n = int(2 * half_m)
    xs = -half_m + 0.5 + np.arange(n)
    ys = half_m - 0.5 - np.arange(n)
    X, Y = np.meshgrid(xs, ys)
    d = tmp_path / "heights"
    d.mkdir()
    p = d / "terrain.tif"
    with rasterio.open(p, "w", driver="GTiff", width=n, height=n, count=1, dtype="float32", crs=frame.crs,
                       transform=from_origin(-half_m, half_m, 1.0, 1.0), nodata=-9999.0) as ds:
        ds.write(z_of(X, Y).astype("float32"), 1)
    (d / "SOURCE.txt").write_text(f"file: terrain.tif\nlicence: CC BY 4.0. Credit: {credit}\n")
    return p


def test_the_file_wins_and_the_chain_meets_it_without_a_step(monkeypatch, tmp_path):
    frame = LocalFrame.from_bbox(*BBOX)
    monkeypatch.setattr(elevation, "PROVIDERS", {"far": _fallback(30.0)})
    p = _height_file(tmp_path, frame, 100.0, lambda x, y: 6.0 + 0.02 * x)
    el = elevation.fetch_dem(frame, BBOX, cache_dir=tmp_path / "data", sources=(f"geotiff:{p}", "far"))
    assert el is not None and el.source == "geotiff"
    assert el.info["credit"] == CREDIT and el.info["fallback"] == "far"
    assert el.info["fallback_offset_m"] == pytest.approx(-24.0, abs=0.5)
    assert el.sample(np.array([0.0]), np.array([0.0]))[0] == pytest.approx(6.0, abs=0.05)
    assert el.sample(np.array([50.0]), np.array([-20.0]))[0] == pytest.approx(7.0, abs=0.05)
    # beyond the blend band: the chain, shifted onto the file (30 - 24 = 6), not 24 m above it
    far = el.sample(np.array([-215.0]), np.array([0.0]))[0]
    assert far == pytest.approx(6.0, abs=1.0)
    gy, gx = np.gradient(el.z, el.dy, el.dx)
    assert float(np.hypot(gx, gy).max()) < 0.1          # no wall at the file's edge: under 10 % anywhere
    # the cached grid (read by the later steps) is the file's, with its credit
    el2 = elevation.fetch_dem(frame, BBOX, cache_dir=tmp_path / "data", sources=(f"geotiff:{p}", "far"))
    assert el2.source == "geotiff" and el2.info["credit"] == CREDIT
    assert np.allclose(el2.z, el.z)
    # a plain request does not take the height-file grid from the cache
    plain = elevation.fetch_dem(frame, BBOX, cache_dir=tmp_path / "data", sources=("far",))
    assert plain.source == "far" and float(plain.z.mean()) == 30.0


def test_the_credit_goes_into_the_attribution(monkeypatch, tmp_path):
    frame = LocalFrame.from_bbox(*BBOX)
    monkeypatch.setattr(elevation, "PROVIDERS", {"aws_terrain": _fallback(30.0)})
    p = _height_file(tmp_path, frame, 100.0, lambda x, y: 6.0 + 0 * x)
    el = elevation.fetch_dem(frame, BBOX, cache_dir=tmp_path / "data", sources=(f"geotiff:{p}", "aws_terrain"))
    report = {"build": {"elevation": elevation.plane_fit(el)}}
    used = regions.used_sources(report, {})
    assert "credit:" + CREDIT in used and "aws_terrain" in used
    text = regions.attribution_text("T", report, {})
    assert f"Terrain heights: {CREDIT}." in text
    assert json.dumps(report)                          # the report stays JSON


def test_a_file_that_covers_the_whole_grid_needs_no_chain(monkeypatch, tmp_path):
    frame = LocalFrame.from_bbox(*BBOX)
    called = []
    monkeypatch.setattr(elevation, "PROVIDERS", {"far": lambda *a: (called.append(1), _fallback(30.0)(*a))[1]})
    p = _height_file(tmp_path, frame, 400.0, lambda x, y: 2.0 + 0 * x)
    el = elevation.fetch_dem(frame, BBOX, cache_dir=tmp_path / "data", sources=(f"geotiff:{p}", "far"))
    assert el.source == "geotiff" and el.info["cover_pct"] == 100.0 and not called
    assert float(np.abs(el.z - 2.0).max()) < 1e-3
