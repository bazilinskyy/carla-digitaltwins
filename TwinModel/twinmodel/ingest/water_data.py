"""Downloads for the water step (``twinmodel.water``): the water polygons, quay walls and measured beds of a place,
each disk cached next to the twin's other downloads.

* ``fetch_osm_water``: Overpass, everywhere: water areas (``natural=water``, ``waterway=riverbank|dock``,
  ``water=*``, ``landuse=reservoir|basin``, their multipolygons), ``natural=coastline`` (the sea), waterway lines
  (rivers, canals, streams; ditches and drains only with a ``width``) and ``man_made=quay``. Culverts, covered and
  underground water (``tunnel=*``, ``covered=yes``, ``layer`` < 0) are left out.
* ``fetch_bgt_water`` (the Netherlands): the BGT's current ``waterdeel`` at ground level (``relatieve_hoogteligging``
  0; dry ditches left out) and its quay walls (``scheiding_vlak`` / ``scheiding_lijn`` of type ``kademuur``,
  ``walbescherming``, ``damwand``), CC BY 4.0 via PDOK.
* ``fetch_rws_bed`` (the Netherlands): Rijkswaterstaat's measured bed levels (WCS bodemhoogte 1 m in NAP, then the
  20 m grid; CC0) on a 5 m grid over the box: the big rivers, canals and the sea; city water is not surveyed there.
* ``port_tile``: a coupled-carla port tile folder (``tools/port_water.py``: ``water.geojson``, ``water_5m.npz``):
  its water outlines (navigable water at NAP 0) and beds.

``gather(model, frame, cache_dir)`` runs whichever apply and returns what ``water.build_layer`` takes.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon, box, shape
from shapely.ops import polygonize, unary_union

from .. import water as W
from .osm import OVERPASS_MIRRORS, _USER_AGENT

log = logging.getLogger("twinmodel.ingest.water")

OSM_CREDIT = "Water: OpenStreetMap contributors (ODbL)"
BGT_CREDIT = "Water and quay walls: BGT via PDOK (CC BY 4.0)"
RWS_CREDIT = "Water beds: Rijkswaterstaat bodemhoogte (CC0)"
TILE_CREDIT = "Port water and beds: port tile (BGT CC BY 4.0, Rijkswaterstaat CC0)"
BGT_API = "https://api.pdok.nl/kadaster/bgt/ogc/v1/collections/{coll}/items"
RWS_WCS = {"bodemhoogte_1mtr": "https://geo.rijkswaterstaat.nl/services/ogc/gdr/bodemhoogte_1mtr/ows",
           "bodemhoogte_20mtr": "https://geo.rijkswaterstaat.nl/services/ogc/gdr/bodemhoogte_20mtr/ows"}
QUAY_TYPES = ("kademuur", "walbescherming", "damwand")
# a waterway line without an area: its width when OSM gives none (m); ditches and drains need a width tag
LINE_WIDTH = {"river": 12.0, "canal": 8.0, "stream": 2.0}
COVERED_PAD_M = 3.0      # a culvert's water is cut this much wider than the waterway (its walls, the mapping's slack)
HTTP_TIMEOUT = 120


# --------------------------------------------------------------------------- country

def is_netherlands(model) -> bool:
    """The twin is in the Netherlands: its profile's country, an ``nl_`` profile or AHN heights."""
    prof = (getattr(model, "metadata", {}) or {}).get("profile") or {}
    if (prof.get("iso2") or "").upper() == "NL" or (prof.get("name") or "").startswith("nl_"):
        return True
    el = getattr(model, "elevation", None)
    return el is not None and "ahn" in (el.source or "").lower()


# --------------------------------------------------------------------------- OSM

def osm_query(bbox_swne) -> str:
    s, w, n, e = bbox_swne
    bb = f"{s},{w},{n},{e}"
    return f"""[out:json][timeout:180];
(
  way["natural"="water"]({bb});
  relation["natural"="water"]({bb});
  way["waterway"~"^(riverbank|dock)$"]({bb});
  relation["waterway"~"^(riverbank|dock)$"]({bb});
  way["water"]({bb});
  relation["water"]({bb});
  way["landuse"~"^(reservoir|basin)$"]({bb});
  relation["landuse"~"^(reservoir|basin)$"]({bb});
  way["natural"="coastline"]({bb});
  way["waterway"~"^(river|canal|stream|ditch|drain)$"]({bb});
  way["man_made"="quay"]({bb});
);
out body;
>;
out skel qt;
"""


def _post_overpass(query: str, path: Path, retries: int = 2) -> dict:
    import requests
    if path.exists():
        return json.loads(path.read_text())
    last = None
    for attempt in range(retries * len(OVERPASS_MIRRORS)):
        url = OVERPASS_MIRRORS[attempt % len(OVERPASS_MIRRORS)]
        try:
            r = requests.post(url, data={"data": query}, timeout=240, headers={"User-Agent": _USER_AGENT})
            if r.status_code in (406, 429, 502, 503, 504):
                raise RuntimeError(f"overpass busy: HTTP {r.status_code}")
            r.raise_for_status()
            data = r.json()
            if "elements" not in data:
                raise RuntimeError("unexpected overpass payload")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(data))
            return data
        except Exception as exc:  # noqa: BLE001 - rotate the mirrors on any transport error
            last = exc
            log.warning("water overpass attempt %d (%s) failed: %s", attempt + 1, url, exc)
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"water overpass failed: {last}")


def fetch_osm_water(bbox_swne, cache_dir: Path) -> dict:
    q = osm_query(bbox_swne)
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    path = Path(cache_dir) / f"water_osm_{key}_{hashlib.sha1(q.encode()).hexdigest()[:8]}.json"
    return _post_overpass(q, path)


def _width(tags: dict) -> Optional[float]:
    v = (tags.get("width") or "").replace("m", "").replace(",", ".").strip()
    try:
        w = float(v.split(";")[0])
        return w if 0.3 <= w <= 500 else None
    except ValueError:
        return None


def osm_parts(data: dict, frame) -> dict:
    """{"cands": [Candidate], "quays": [geometry], "flow": [LineString], "coast": [LineString]} in model space."""
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node" and "lon" in e}
    ways = {e["id"]: e for e in data["elements"] if e["type"] == "way"}

    def coords(way) -> Optional[np.ndarray]:
        ll = [nodes[n] for n in way.get("nodes", []) if n in nodes]
        if len(ll) < 2:
            return None
        lon, lat = np.array(ll).T
        x, y = frame.to_local(lon, lat)
        return np.column_stack([x, y])

    out = {"cands": [], "quays": [], "flow": [], "coast": [], "covered": []}
    in_relation = set()
    for rel in (e for e in data["elements"] if e["type"] == "relation"):
        tags = rel.get("tags", {})
        kind = W.kind_of(tags)
        if kind is None:
            continue
        outer, inner = [], []
        for m in rel.get("members", []):
            if m.get("type") != "way" or m["ref"] not in ways:
                continue
            c = coords(ways[m["ref"]])
            if c is None:
                continue
            in_relation.add(m["ref"])
            (inner if m.get("role") == "inner" else outer).append(LineString(c))
        polys_out = [p for p in polygonize(unary_union(outer))] if outer else []
        polys_in = [p for p in polygonize(unary_union(inner))] if inner else []
        if not polys_out:
            continue
        g = unary_union(polys_out)
        if polys_in:
            g = g.difference(unary_union(polys_in))
        out["cands"].append(W.Candidate(g, kind, "osm", name=tags.get("name", "")))
    for wid, way in ways.items():
        tags = way.get("tags") or {}
        if not tags:
            continue
        c = coords(way)
        if c is None:
            continue
        closed = way["nodes"][0] == way["nodes"][-1] and len(c) >= 4
        if tags.get("natural") == "coastline":
            out["coast"].append(LineString(c))
            continue
        if tags.get("man_made") == "quay":
            out["quays"].append(Polygon(c) if closed else LineString(c))
            continue
        ww = tags.get("waterway")
        if ww in ("river", "canal", "stream", "ditch", "drain"):
            if W.kind_of(dict(tags, water=ww)) is None:   # culverts, covered, underground: no water there, even
                wdt = _width(tags) or LINE_WIDTH.get(ww, 2.0)   # where an area (BGT, OSM) runs over them
                out["covered"].append(LineString(c).buffer(wdt / 2.0 + COVERED_PAD_M))
                continue
            line = LineString(c)
            out["flow"].append(line)
            wdt = _width(tags) or LINE_WIDTH.get(ww)
            if wdt:
                out["cands"].append(W.Candidate(line.buffer(wdt / 2.0, cap_style="flat"),
                                                {"drain": "ditch"}.get(ww, ww), "osm line", name=tags.get("name", "")))
            continue
        if closed and (tags.get("amenity") == "fountain" or tags.get("water") == "fountain"):
            out["covered"].append(Polygon(c))     # a fountain stays dry, also where a BGT waterdeel covers it
            continue
        if wid in in_relation and not W.kind_of(tags):
            continue
        kind = W.kind_of(tags)
        if kind is None or not closed:
            continue
        out["cands"].append(W.Candidate(Polygon(c), kind, "osm", name=tags.get("name", "")))
    return out


# --------------------------------------------------------------------------- BGT (NL)

def _ogc_items(coll: str, bbox_swne, cql: str, cache: Path, keep: Optional[tuple[str, ...]] = None) -> list[dict]:
    """The features of a BGT collection over the bbox (cached). ``keep``: only these properties are kept (a city's
    full wegdeel is 0.9 GB with all of them)."""
    if cache.exists():
        return json.loads(cache.read_text())
    import requests
    s, w, n, e = bbox_swne
    url = BGT_API.format(coll=coll)
    params: Any = {"f": "json", "bbox": f"{w},{s},{e},{n}", "limit": 1000, "filter": cql, "filter-lang": "cql2-text"}
    feats: list[dict] = []
    while url:
        for attempt in range(4):
            try:
                r = requests.get(url, params=params, timeout=HTTP_TIMEOUT, headers={"User-Agent": _USER_AGENT})
                r.raise_for_status()
                page = r.json()
                break
            except Exception:  # noqa: BLE001
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        page_feats = page.get("features", [])
        if keep is not None:
            page_feats = [{"type": "Feature", "geometry": f.get("geometry"),
                           "properties": {k: (f.get("properties") or {}).get(k) for k in keep}} for f in page_feats]
        feats += page_feats
        url = next((lk["href"] for lk in page.get("links", []) if lk.get("rel") == "next"), None)
        params = None
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(feats, separators=(",", ":")))
    return feats


def _to_model(geom: dict, frame):
    import shapely
    g = shape(geom)
    return shapely.transform(g, lambda c: np.column_stack(frame.to_local(c[:, 0], c[:, 1])))


def fetch_bgt_water(bbox_swne, frame, cache_dir: Path) -> dict:
    """{"cands": [...], "quays": [...]} from the BGT (current objects at ground level only)."""
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    cache_dir = Path(cache_dir)
    cur = "eind_registratie IS NULL"
    water = _ogc_items("waterdeel", bbox_swne, cur, cache_dir / f"water_bgt_waterdeel_{key}.json")
    types = ",".join(f"'{t}'" for t in QUAY_TYPES)
    quays = []
    for coll in ("scheiding_vlak", "scheiding_lijn"):
        quays += _ogc_items(coll, bbox_swne, f"{cur} AND type IN ({types})",
                            cache_dir / f"water_bgt_{coll}_quay_{key}.json")
    out = {"cands": [], "quays": []}
    for f in water:
        p = f.get("properties") or {}
        if f.get("geometry") is None or (p.get("relatieve_hoogteligging") or 0) != 0 or p.get("eind_registratie"):
            continue
        kind = W.kind_of_bgt(p)
        if kind is None:
            continue
        out["cands"].append(W.Candidate(_to_model(f["geometry"], frame), kind, "bgt"))
    for f in quays:
        p = f.get("properties") or {}
        if f.get("geometry") is None or (p.get("relatieve_hoogteligging") or 0) != 0 or p.get("eind_registratie"):
            continue
        out["quays"].append(_to_model(f["geometry"], frame))
    return out


# --------------------------------------------------------------------------- Rijkswaterstaat beds (NL)

def _rd_box(bbox_swne):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True)
    s, w, n, e = bbox_swne
    xs, ys = tr.transform([w, e, w, e], [s, s, n, n])
    return min(xs), min(ys), max(xs), max(ys)


def _wcs_coverages(url: str) -> list[str]:
    import re
    import requests
    r = requests.get(url, params={"service": "WCS", "request": "GetCapabilities", "version": "2.0.1"},
                     timeout=HTTP_TIMEOUT, headers={"User-Agent": _USER_AGENT})
    r.raise_for_status()
    return re.findall(r"<wcs:CoverageId>([^<]+)", r.text)


def _wcs_tif(url: str, cov: str, rd, res: float, native: float, path: Path) -> bool:
    import requests
    x0, y0, x1, y1 = rd
    params = [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"), ("coverageId", cov),
              ("format", "image/tiff"), ("subset", f"X({x0},{x1})"), ("subset", f"Y({y0},{y1})"),
              ("scaleFactor", f"{native / res:g}")]
    r = requests.get(url, params=params, timeout=300, headers={"User-Agent": _USER_AGENT})
    if r.status_code != 200 or r.content[:4] not in (b"II*\x00", b"MM\x00*"):
        return False
    path.write_bytes(r.content)
    return True


def fetch_rws_bed(bbox_swne, frame, cache_dir: Path, res: float = 5.0) -> Optional[W.Measured]:
    """Rijkswaterstaat's measured beds (m NAP) on a model-space grid of ``res`` m over the box, best grid first (1 m
    NAP coverages, then the 20 m one; LAT coverages and shaded reliefs skipped); None where nothing is surveyed."""
    import rasterio
    from pyproj import Transformer
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    folder = Path(cache_dir) / f"water_rws_{key}_{res:g}m"
    done = folder / "done.json"
    rd = _rd_box(bbox_swne)
    if not done.exists():
        folder.mkdir(parents=True, exist_ok=True)
        got = []
        for svc, url in RWS_WCS.items():
            try:
                covs = _wcs_coverages(url)
            except Exception as exc:  # noqa: BLE001 - the survey is optional
                log.warning("rws %s: %s", svc, exc)
                continue
            for c in covs:
                short = c.replace(svc + "__", "")
                if "hillshade" in c or "LAT" in c.upper().split("_")[-1] or \
                        (svc.endswith("20mtr") and short != "bodemhoogte_20mtr"):
                    continue
                p = folder / f"{short}.tif"
                native = 1.0 if svc.endswith("1mtr") else 20.0
                try:
                    if _wcs_tif(url, c, rd, max(res, native), native, p):
                        with rasterio.open(p) as src:
                            a = src.read(1, masked=True)
                        if a.count() == 0:
                            p.unlink()
                        else:
                            got.append({"file": p.name, "native_m": native})
                except Exception as exc:  # noqa: BLE001
                    log.warning("rws %s: %s", c, exc)
        done.write_text(json.dumps({"grids": sorted(got, key=lambda g: g["native_m"])}))
    grids = json.loads(done.read_text())["grids"]
    if not grids:
        return None
    s, w, n, e = bbox_swne
    xs, ys = frame.to_local(np.array([w, e, w, e]), np.array([s, s, n, n]))
    x0, y0, x1, y1 = min(xs), min(ys), max(xs), max(ys)
    gx = np.arange(x0, x1 + res, res)
    gy = np.arange(y0, y1 + res, res)
    mx, my = np.meshgrid(gx, gy)
    lon, lat = frame.to_wgs84(mx.ravel(), my.ravel())
    rx, ry = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True).transform(lon, lat)
    z = np.full(mx.size, np.nan)
    for g in grids:
        with rasterio.open(folder / g["file"]) as src:
            a = src.read(1, masked=True).filled(np.nan).astype(float)
            a[(np.abs(a) > 1e4)] = np.nan
            rows, cols = rasterio.transform.rowcol(src.transform, rx, ry)
            rows, cols = np.asarray(rows), np.asarray(cols)
            ok = (rows >= 0) & (rows < a.shape[0]) & (cols >= 0) & (cols < a.shape[1]) & np.isnan(z)
            z[ok] = a[rows[ok], cols[ok]]
    if not np.isfinite(z).any():
        return None
    z = z.reshape(mx.shape)
    srcs = np.where(np.isfinite(z), W.SRC_MEASURED, 0).astype(np.uint8)
    return W.Measured(float(gx[0]), float(gy[0]), res, z, srcs, RWS_CREDIT)


# --------------------------------------------------------------------------- port tile (coupled-carla)

def port_tile(folder: Path, frame) -> dict:
    """{"cands": [...], "measured": Measured | None} from a port tile folder made by coupled-carla's
    tools/port_water.py: its BGT water outlines (navigable water, from ``water_5m.npz``, stands at NAP 0) and its
    beds (``source`` 2-4 measured, 5 estimated from the nearest measurement)."""
    import shapely
    from pyproj import Transformer
    folder = Path(folder).expanduser()
    to_ll = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True)

    def rd_to_model(c):
        lon, lat = to_ll.transform(c[:, 0], c[:, 1])
        return np.column_stack(frame.to_local(np.asarray(lon), np.asarray(lat)))

    out: dict = {"cands": [], "measured": None}
    npz = folder / "water_5m.npz"
    nav = None
    if npz.exists():
        d = np.load(npz)
        cell, x0, y1 = float(d["cell"]), float(d["x0"]), float(d["y1"])
        h, w = d["height"].shape
        nav = (d["navigable"], x0, y1, cell)
        # resample onto a model grid over the tile
        cx = x0 + (np.arange(w) + 0.5) * cell
        cy = y1 - (np.arange(h) + 0.5) * cell
        corners = rd_to_model(np.array([[cx[0], cy[-1]], [cx[-1], cy[-1]], [cx[0], cy[0]], [cx[-1], cy[0]]]))
        mx0, my0 = corners.min(axis=0)
        mx1, my1 = corners.max(axis=0)
        gx, gy = np.arange(mx0, mx1 + cell, cell), np.arange(my0, my1 + cell, cell)
        mx, my = np.meshgrid(gx, gy)
        lon, lat = frame.to_wgs84(mx.ravel(), my.ravel())
        rx, ry = Transformer.from_crs("EPSG:4326", "EPSG:28992", always_xy=True).transform(lon, lat)
        i = np.floor((np.asarray(rx) - x0) / cell).astype(int)
        j = np.floor((y1 - np.asarray(ry)) / cell).astype(int)
        ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        z = np.full(mx.size, np.nan)
        s = np.zeros(mx.size, np.uint8)
        src, hgt, wat = d["source"], d["height"].astype(float), d["water"]
        bed = ok.copy()
        bed[ok] = wat[j[ok], i[ok]] & (src[j[ok], i[ok]] >= 2)
        z[bed] = hgt[j[bed], i[bed]]
        s[bed] = np.where(src[j[bed], i[bed]] == 5, W.SRC_TILE_ESTIMATE, W.SRC_TILE_MEASURED)
        out["measured"] = W.Measured(float(gx[0]), float(gy[0]), cell, z.reshape(mx.shape), s.reshape(mx.shape),
                                     TILE_CREDIT)
    gj = folder / "water.geojson"
    if gj.exists():
        for f in json.loads(gj.read_text()).get("features", []):
            if not f.get("geometry"):
                continue
            g = shapely.transform(shape(f["geometry"]), rd_to_model)
            kind = W.kind_of_bgt(f.get("properties") or {}) or "water"
            navigable, level = False, None
            if nav is not None:
                a, x0, y1, cell = nav
                rp = shape(f["geometry"]).representative_point()
                i, j = int((rp.x - x0) // cell), int((y1 - rp.y) // cell)
                if 0 <= j < a.shape[0] and 0 <= i < a.shape[1] and a[j, i]:
                    navigable, level = True, W.SEA_LEVEL_M
            if navigable and kind in ("water", "canal"):
                kind = "harbour"
            out["cands"].append(W.Candidate(g, kind, "port tile", navigable=navigable, level=level))
    return out


# --------------------------------------------------------------------------- all of it

def gather(model, frame, cache_dir: Path, port_tile_dir: Optional[Path] = None, bgt: Optional[bool] = None,
           survey: Optional[bool] = None) -> dict:
    """Everything ``water.build_layer`` needs from the network for this twin: candidates, quay lines, flow lines,
    measured beds and credits. Each source that fails is logged and skipped (the water step never stops an export:
    with no data at all the twin is exported as before)."""
    s, w, n, e = model.bbox_wgs84
    cache_dir = Path(cache_dir)
    nl = is_netherlands(model)
    res: dict = {"cands": [], "quays": [], "flow": [], "measured": [], "credits": [], "sources": {}, "covered": []}
    if port_tile_dir:
        try:
            pt = port_tile(Path(port_tile_dir), frame)
            res["cands"] += pt["cands"]
            if pt["measured"] is not None:
                res["measured"].append(pt["measured"])
            res["credits"].append(TILE_CREDIT)
            res["sources"]["port tile"] = len(pt["cands"])
        except Exception as exc:  # noqa: BLE001
            log.warning("water: port tile %s unreadable: %s", port_tile_dir, exc)
    try:
        osm = osm_parts(fetch_osm_water((s, w, n, e), cache_dir), frame)
        res["cands"] += osm["cands"]
        res["quays"] += osm["quays"]
        res["flow"] += osm["flow"]
        res["covered"] += osm["covered"]
        if osm["coast"]:
            x = np.array([w, e, w, e])
            y = np.array([s, s, n, n])
            mx, my = frame.to_local(x, y)
            ext = box(min(mx) - 50, min(my) - 50, max(mx) + 50, max(my) + 50)
            sea = W.coastline_sea(osm["coast"], ext)
            if not sea.is_empty:
                res["cands"].append(W.Candidate(sea, "sea", "osm coastline", level=W.SEA_LEVEL_M))
        res["credits"].append(OSM_CREDIT)
        res["sources"]["osm"] = len(osm["cands"])
    except Exception as exc:  # noqa: BLE001
        log.warning("water: OSM water unavailable: %s", exc)
    if bgt if bgt is not None else nl:
        try:
            b = fetch_bgt_water((s, w, n, e), frame, cache_dir)
            res["cands"] += b["cands"]
            res["quays"] += b["quays"]
            res["credits"].append(BGT_CREDIT)
            res["sources"]["bgt"] = len(b["cands"])
            res["sources"]["bgt quays"] = len(b["quays"])
        except Exception as exc:  # noqa: BLE001
            log.warning("water: BGT unavailable: %s", exc)
    if survey if survey is not None else nl:
        try:
            m = fetch_rws_bed((s, w, n, e), frame, cache_dir)
            if m is not None:
                res["measured"].append(m)
                res["credits"].append(RWS_CREDIT)
                res["sources"]["rws bed cells"] = int(np.isfinite(m.z).sum())
        except Exception as exc:  # noqa: BLE001
            log.warning("water: Rijkswaterstaat beds unavailable: %s", exc)
    return res
