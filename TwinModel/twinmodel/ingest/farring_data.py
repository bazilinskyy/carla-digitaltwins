"""Open data for the far landscape ring (twinmodel.farring; tools/far_ring.py): coarse terrain, aerial photos,
land cover and building footprints over tens of kilometres, keyless and openly licensed, cached.

Terrain (``dem_layer``): the national terrain model where one can be asked for coarse (the Netherlands: AHN through
PDOK's WCS with SCALESIZE, one request per layer; Japan: GSI DEM tiles), else the AWS Terrain Tiles (Terrarium,
global) at a zoom that matches the layer's cell. Holes (buildings and water in a terrain model, the land beyond a
border) are filled from the next coarser layer (farring.fill_from).

Aerial photo (``photo_layer``): the twin's own national providers (twinmodel.ingest.imagery, at the layer's
resolution; GSI tiles at a matching zoom), pixel by pixel in plan order, then the Sentinel-2 cloudless mosaic of
2016 by EOX (CC BY 4.0; the later years are CC BY-NC-SA and are never used) for what is left (the land beyond a
border, the far apron), its colours matched to the national photo where both have data.

Land cover (``tree_mask``): ESA WorldCover 2021 v200 (10 m, CC BY 4.0), read by window from the public COGs on AWS;
class 10 (tree cover) is the canopy.

Buildings (``ring_buildings``): the Netherlands from the 3DBAG WFS (LoD 1.2 footprint, 70th-percentile roof height
and ground height per building, CC BY 4.0); elsewhere Overture Maps (twinmodel.ingest.buildings_overture, needs
duckdb), else OpenStreetMap through Overpass (footprints with height or building:levels).

Each source declines (returns None / []) with a warning when it fails; the ring then uses the next one.
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import logging
import math
import time
from pathlib import Path
from typing import Optional

import numpy as np

from ..farring import FarBuilding, Layer
from ..frame import LocalFrame

log = logging.getLogger("twinmodel.ingest.farring_data")

UA = {"User-Agent": "twinmodel (carla-digitaltwins) far-ring"}
TERRARIUM_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
GSI_DEM_URL = "https://cyberjapandata.gsi.go.jp/xyz/dem_png/{z}/{x}/{y}.png"       # z <= 14 (10 m)
GSI_PHOTO_URL = "https://cyberjapandata.gsi.go.jp/xyz/seamlessphoto/{z}/{x}/{y}.jpg"
S2_URL = "https://tiles.maps.eox.at/wmts/1.0.0/s2cloudless_3857/default/g/{z}/{y}/{x}.jpg"   # the 2016 mosaic
S2_MAX_ZOOM = 14
AHN_WCS = "https://service.pdok.nl/rws/ahn/wcs/v1_0"
AHN_CRS = "EPSG:28992"
WORLDCOVER = ("https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/"
              "ESA_WorldCover_10m_2021_v200_{ns}{lat:02d}{ew}{lon:03d}_Map.tif")
BAG3D_WFS = "https://data.3dbag.nl/api/BAG3D/wfs"
OVERPASS = "https://overpass-api.de/api/interpreter"
WEB_MERC_WORLD = 2 * 20037508.342789244
TREE_CLASS = 10
WATER_CLASS = 80

# provider -> (what, licence, home page); merged into twinmodel.regions.SOURCES for the ATTRIBUTION file
SOURCES = {
    "eox_s2cloudless_2016": ("Sentinel-2 cloudless 2016 by EOX IT Services GmbH (contains modified Copernicus "
                             "Sentinel data 2016), https://s2maps.eu", "CC BY 4.0", "https://s2maps.eu"),
    "esa_worldcover": ("ESA WorldCover 10 m 2021 v200 (ESA WorldCover project; contains modified Copernicus Sentinel "
                       "data 2021 processed by the ESA WorldCover consortium)", "CC BY 4.0",
                       "https://esa-worldcover.org"),
    "3dbag_wfs": ("3DBAG LoD 1.2 footprints and heights (TU Delft 3D geoinformation; BAG + AHN), WFS", "CC BY 4.0",
                  "https://3dbag.nl"),
    "osm_overpass": ("OpenStreetMap contributors (building footprints, heights and levels, via Overpass)",
                     "ODbL 1.0", "https://www.openstreetmap.org/copyright"),
}


# --------------------------------------------------------------------------- helpers

def model_box_to_swne(frame: LocalFrame, box) -> tuple:
    """(s, w, n, e) WGS84 of a model-frame box (densified outline)."""
    x0, y0, x1, y1 = box
    t = np.linspace(0, 1, 21)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full(21, x1), x1 - (x1 - x0) * t, np.full(21, x0)])
    ys = np.concatenate([np.full(21, y0), y0 + (y1 - y0) * t, np.full(21, y1), y1 - (y1 - y0) * t])
    lon, lat = frame.to_wgs84(xs, ys)
    return (float(np.min(lat)), float(np.min(lon)), float(np.max(lat)), float(np.max(lon)))


def grid_for(box, res: float):
    """imagery-style grid tuple (x0c, y0c, width, height, north_up_transform) for a model box at ``res``."""
    from rasterio.transform import from_origin
    x0, y0, x1, y1 = box
    w = int(math.ceil((x1 - x0) / res)); h = int(math.ceil((y1 - y0) / res))
    return (x0 + res / 2, y1 - h * res + res / 2, w, h, from_origin(x0, y1, res, res))


def _cache_key(*parts) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


def _cached_npz(cache: Optional[Path], key: str, fn):
    if cache is not None:
        p = Path(cache) / f"farring_{key}.npz"
        if p.exists():
            try:
                d = np.load(p, allow_pickle=False)
                return {k: d[k] for k in d.files}
            except Exception as exc:  # noqa: BLE001 - refetch
                log.warning("cache %s unreadable (%s)", p, exc)
    out = fn()
    if out is not None and cache is not None:
        Path(cache).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(cache) / f"farring_{key}.npz", **out)
    return out


def _session():
    import requests
    s = requests.Session()
    s.headers.update(UA)
    return s


def _get(session, url, tries: int = 4, timeout: float = 90.0, **kw):
    last = None
    for i in range(tries):
        try:
            r = session.get(url, timeout=timeout, **kw)
            if r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except Exception as exc:  # noqa: BLE001 - retry
            last = exc
            time.sleep(2.0 * (i + 1))
    raise last


def xyz_zoom(lat: float, res_m: float, box_m: float, max_tiles: int = 450, zmin: int = 3, zmax: int = 18) -> int:
    """The finest zoom whose pixel is not much finer than ``res_m`` and that needs at most ``max_tiles`` tiles."""
    best = zmin
    for z in range(zmin, zmax + 1):
        px = WEB_MERC_WORLD / (2 ** z) / 256 * math.cos(math.radians(lat))
        n = (box_m / (px * 256) + 2) ** 2
        if n > max_tiles:
            break
        best = z
        if px <= res_m:
            break
    return best


def xyz_layer(frame: LocalFrame, box, res: float, url: str, zoom: int, decode, bands: int, name: str,
              session=None, max_tiles: int = 900):
    """XYZ tiles over a model box warped into a north-up model grid: (bands, H, W) array, or None."""
    from rasterio.warp import Resampling, reproject
    from rasterio.transform import from_origin
    swne = model_box_to_swne(frame, box)
    s, w, n, e = swne
    x0t, y0t = _tile_xy(n, w, zoom)
    x1t, y1t = _tile_xy(s, e, zoom)
    nx, ny = x1t - x0t + 1, y1t - y0t + 1
    if nx * ny > max_tiles:
        raise RuntimeError(f"{nx * ny} tiles at zoom {zoom} for {name}: too many")
    session = session or _session()
    out = None
    got = 0
    for ty in range(y0t, y1t + 1):
        for tx in range(x0t, x1t + 1):
            r = _get(session, url.format(z=zoom, x=tx, y=ty))
            if r.status_code == 404:
                continue
            a = decode(r.content)
            if out is None:
                out = np.full((a.shape[0], ny * 256, nx * 256), np.nan if a.dtype.kind == "f" else 0, dtype=a.dtype)
            out[:, (ty - y0t) * 256:(ty - y0t + 1) * 256, (tx - x0t) * 256:(tx - x0t + 1) * 256] = a
            got += 1
    if out is None:
        return None
    px = WEB_MERC_WORLD / (2 ** zoom) / 256
    src_tf = from_origin(-WEB_MERC_WORLD / 2 + x0t * 256 * px, WEB_MERC_WORLD / 2 - y0t * 256 * px, px, px)
    _, _, W, H, dst_tf = grid_for(box, res)
    floaty = out.dtype.kind == "f"
    dst = np.full((out.shape[0], H, W), np.nan if floaty else 0, dtype=np.float32 if floaty else out.dtype)
    reproject(out, dst, src_transform=src_tf, src_crs="EPSG:3857", dst_transform=dst_tf, dst_crs=frame.crs,
              resampling=Resampling.bilinear, src_nodata=np.nan if floaty else None,
              dst_nodata=np.nan if floaty else 0)
    log.info("%s: %d of %d tiles at zoom %d -> %dx%d @ %.1f m", name, got, nx * ny, zoom, W, H, res)
    return dst


def _tile_xy(lat, lon, zoom):
    nt = 2 ** zoom
    x = (lon + 180.0) / 360.0 * nt
    y = (1.0 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2.0 * nt
    return int(x), int(y)


def decode_terrarium(data: bytes) -> np.ndarray:
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.float32)
    return ((a[..., 0] * 256.0 + a[..., 1] + a[..., 2] / 256.0) - 32768.0)[None]


def decode_gsi_dem(data: bytes) -> np.ndarray:
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.int64)
    v = a[..., 0] * 65536 + a[..., 1] * 256 + a[..., 2]
    z = np.where(v < 2 ** 23, v, v - 2 ** 24).astype(np.float32) * 0.01
    z[v == 2 ** 23] = np.nan
    return z[None]


def decode_rgb(data: bytes) -> np.ndarray:
    from PIL import Image
    return np.moveaxis(np.asarray(Image.open(io.BytesIO(data)).convert("RGB"), dtype=np.uint8), -1, 0)


# --------------------------------------------------------------------------- terrain

def terrarium_layer(frame: LocalFrame, box, res: float, cache=None) -> Optional[Layer]:
    lat = frame.origin_lat
    z = xyz_zoom(lat, res, box[2] - box[0], max_tiles=400, zmax=14)

    def fetch():
        a = xyz_layer(frame, box, res, TERRARIUM_URL, z, decode_terrarium, 1, "terrarium")
        return None if a is None else {"z": a[0]}
    d = _cached_npz(cache, _cache_key("terrarium", frame.origin_lat, frame.origin_lon, box, res, z), fetch)
    if d is None:
        return None
    zz = d["z"].astype(np.float32)
    zz[(zz < -500) | (zz > 9000)] = np.nan
    return Layer(zz, box[0], box[3], res, "aws_terrain")


def gsi_dem_layer(frame: LocalFrame, box, res: float, cache=None) -> Optional[Layer]:
    z = xyz_zoom(frame.origin_lat, res, box[2] - box[0], max_tiles=400, zmax=14)

    def fetch():
        a = xyz_layer(frame, box, res, GSI_DEM_URL, z, decode_gsi_dem, 1, "gsi_dem")
        return None if a is None else {"z": a[0]}
    d = _cached_npz(cache, _cache_key("gsi_dem", frame.origin_lat, frame.origin_lon, box, res, z), fetch)
    return None if d is None else Layer(d["z"].astype(np.float32), box[0], box[3], res, "gsi_dem")


def ahn_layer(frame: LocalFrame, box, res: float, cache=None, max_px: int = 3000) -> Optional[Layer]:
    """AHN DTM via PDOK's WCS, downsampled by the server (SCALESIZE), in pieces of at most ``max_px``."""

    def fetch():
        import rasterio
        from rasterio.io import MemoryFile
        from rasterio.warp import Resampling, reproject, transform_bounds
        sess = _session()
        _, _, W, H, dst_tf = grid_for(box, res)
        dst = np.full((H, W), np.nan, dtype=np.float32)
        sx0, sy0, sx1, sy1 = transform_bounds(frame.crs, AHN_CRS, *box, densify_pts=21)
        n = max(1, int(math.ceil(max((sx1 - sx0), (sy1 - sy0)) / res / max_px)))
        stepx, stepy = (sx1 - sx0) / n, (sy1 - sy0) / n
        for j in range(n):
            for i in range(n):
                bx0, by0 = sx0 + i * stepx, sy0 + j * stepy
                bx1, by1 = bx0 + stepx, by0 + stepy
                wpx, hpx = int(math.ceil(stepx / res)), int(math.ceil(stepy / res))
                params = [("SERVICE", "WCS"), ("VERSION", "2.0.1"), ("REQUEST", "GetCoverage"),
                          ("COVERAGEID", "dtm_05m"), ("FORMAT", "image/tiff"),
                          ("SUBSET", f"x({bx0:.1f},{bx1:.1f})"), ("SUBSET", f"y({by0:.1f},{by1:.1f})"),
                          ("SCALESIZE", f"x({wpx}),y({hpx})")]
                r = _get(sess, AHN_WCS, params=params, timeout=180)
                if not r.headers.get("content-type", "").startswith("image/tiff"):
                    raise RuntimeError(f"AHN WCS answered {r.headers.get('content-type')}: {r.text[:200]}")
                with MemoryFile(r.content) as mem, mem.open() as src:
                    a = src.read(1).astype(np.float32)
                    nod = src.nodata
                    if nod is not None:
                        a[a == nod] = np.nan
                    a[(a > 1e30) | (a < -100)] = np.nan
                    tile = np.full((H, W), np.nan, dtype=np.float32)
                    reproject(a, tile, src_transform=src.transform, src_crs=src.crs or AHN_CRS,
                              dst_transform=dst_tf, dst_crs=frame.crs, resampling=Resampling.bilinear,
                              src_nodata=np.nan, dst_nodata=np.nan)
                ok = np.isfinite(tile)
                dst[ok] = tile[ok]
        log.info("ahn_wcs: %d pieces -> %dx%d @ %.0f m (%.0f %% with data)", n * n, W, H, res,
                 100.0 * np.isfinite(dst).mean())
        return {"z": dst}
    try:
        d = _cached_npz(cache, _cache_key("ahn", frame.origin_lat, frame.origin_lon, box, res), fetch)
    except Exception as exc:  # noqa: BLE001
        log.warning("ahn_wcs failed: %s", exc)
        return None
    if d is None or not np.isfinite(d["z"]).any():
        return None
    return Layer(d["z"].astype(np.float32), box[0], box[3], res, "ahn_wcs")


NATIONAL_DEM = {"NL": ahn_layer, "JP": gsi_dem_layer}


def dem_layer(frame: LocalFrame, box, res: float, iso2: Optional[str], cache=None,
              coarse: Optional[Layer] = None) -> Optional[Layer]:
    """The terrain over ``box`` at ``res``: the national model (holes filled from Terrarium / ``coarse``), else
    Terrarium (holes filled from ``coarse``)."""
    from ..farring import fill_from
    terr = None
    try:
        terr = terrarium_layer(frame, box, res, cache)
    except Exception as exc:  # noqa: BLE001
        log.warning("terrarium failed: %s", exc)
    fn = NATIONAL_DEM.get((iso2 or "").upper())
    nat = None
    if fn is not None:
        try:
            nat = fn(frame, box, res, cache)
        except Exception as exc:  # noqa: BLE001
            log.warning("%s terrain failed: %s", iso2, exc)
    base = terr if terr is not None else coarse
    if terr is not None and coarse is not None and np.isnan(terr.z).any():
        terr = fill_from(terr, coarse)
        base = terr
    if nat is not None:
        return fill_from(nat, base)
    if terr is not None:
        return terr
    return None


# --------------------------------------------------------------------------- aerial photo

def blank_mask(rgb: np.ndarray) -> np.ndarray:
    """Pixels a service left empty: pure white, pure black (also a hole of zeros from the warp)."""
    return (rgb.min(axis=-1) >= 250) | (rgb.max(axis=-1) <= 3)


def nodata_mask(rgb: np.ndarray, min_px: int = 4000) -> np.ndarray:
    """Blank pixels that form areas of at least ``min_px`` pixels: a service's "no data here" (outside its country)
    rather than a white roof or a black shadow in the photo."""
    from scipy import ndimage
    b = blank_mask(rgb)
    if not b.any():
        return b
    lab, n = ndimage.label(b)
    if n == 0:
        return b
    sizes = ndimage.sum(b, lab, index=np.arange(1, n + 1))
    big = 1 + np.nonzero(sizes >= min_px)[0]
    return np.isin(lab, big)


def colour_match(src: np.ndarray, ref: np.ndarray, both: np.ndarray) -> np.ndarray:
    """``src`` (H, W, 3 uint8) shifted to ``ref``'s per-channel mean and spread where ``both`` is True."""
    if both.sum() < 500:
        return src
    out = src.astype(np.float64)
    for ch in range(3):
        a = src[..., ch][both].astype(np.float64)
        b = ref[..., ch][both].astype(np.float64)
        sa, sb = max(a.std(), 1.0), max(b.std(), 1.0)
        gain = float(np.clip(sb / sa, 0.6, 1.6))
        out[..., ch] = (out[..., ch] - a.mean()) * gain + b.mean()
    return np.clip(out, 0, 255).astype(np.uint8)


def national_photo(frame: LocalFrame, box, res: float, providers: list, cache=None):
    """The national aerial photos over ``box`` (north-up HxWx3 uint8, blank where none answered), providers used."""
    from . import imagery
    from ..regions import covers
    swne = model_box_to_swne(frame, box)
    grid = grid_for(box, res)
    W, H = grid[2], grid[3]
    out = np.zeros((H, W, 3), dtype=np.uint8)
    todo = np.ones((H, W), dtype=bool)
    used = []
    for name in providers:
        if name == "osm_tiles":
            continue
        key = _cache_key("photo", name, frame.origin_lat, frame.origin_lon, box, res)
        cpath = Path(cache) / f"farring_{key}.jpg" if cache is not None else None
        arr = None
        if cpath is not None and cpath.exists():
            from PIL import Image
            arr = np.asarray(Image.open(cpath).convert("RGB"))
        else:
            try:
                if name == "gsi_photo":
                    z = xyz_zoom(frame.origin_lat, res, box[2] - box[0], max_tiles=450, zmax=18)
                    a = xyz_layer(frame, box, res, GSI_PHOTO_URL, z, decode_rgb, 3, "gsi_photo")
                    arr = None if a is None else np.moveaxis(a, 0, -1)
                else:
                    if not _covers_any(name, swne):
                        continue
                    img = imagery.PROVIDERS[name](frame, swne, res, grid)
                    arr = None if img is None else np.ascontiguousarray(img.array[::-1])
            except Exception as exc:  # noqa: BLE001 - the next provider
                log.warning("photo %s failed: %s", name, exc)
                arr = None
            if arr is not None and cpath is not None:
                from PIL import Image
                Path(cache).mkdir(parents=True, exist_ok=True)
                Image.fromarray(arr).save(cpath, quality=92)
        if arr is None:
            continue
        arr = arr[:H, :W]
        ok = ~nodata_mask(arr) & todo
        if ok.sum() < 0.001 * todo.size:
            continue
        out[ok] = arr[ok]
        todo &= ~ok
        used.append(name)
        log.info("photo %s: %.1f %% of the layer", name, 100.0 * ok.mean())
        if not todo.any():
            break
    return out, todo, used


def _covers_any(name: str, swne) -> bool:
    """True when the provider's coverage meets the box at all (the ring is larger than a country's edge allows)."""
    from ..regions import COVERAGE
    boxes = COVERAGE.get(name)
    if not boxes:
        return True
    s, w, n, e = swne
    return any(not (n < bs or s > bn or e < bw or w > be) for bs, bw, bn, be in boxes)


def s2_photo(frame: LocalFrame, box, res: float, cache=None, max_tiles: int = 400) -> Optional[np.ndarray]:
    """The EOX Sentinel-2 cloudless 2016 mosaic over ``box`` (north-up HxWx3), or None."""
    z = min(S2_MAX_ZOOM, xyz_zoom(frame.origin_lat, res, max(box[2] - box[0], box[3] - box[1]),
                                  max_tiles=max_tiles, zmax=S2_MAX_ZOOM))
    key = _cache_key("s2", frame.origin_lat, frame.origin_lon, box, res, z)
    cpath = Path(cache) / f"farring_{key}.jpg" if cache is not None else None
    from PIL import Image
    if cpath is not None and cpath.exists():
        return np.asarray(Image.open(cpath).convert("RGB"))
    try:
        a = xyz_layer(frame, box, res, S2_URL, z, decode_rgb, 3, "s2cloudless", max_tiles=max_tiles * 2)
    except Exception as exc:  # noqa: BLE001
        log.warning("s2cloudless failed: %s", exc)
        return None
    if a is None:
        return None
    arr = np.ascontiguousarray(np.moveaxis(a, 0, -1))
    if cpath is not None:
        Path(cache).mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(cpath, quality=92)
    return arr


def photo_layer(frame: LocalFrame, box, res: float, providers: list, cache=None, ref: Optional[tuple] = None,
                national: bool = True):
    """The ring photo over ``box`` at ``res``: national providers, then Sentinel-2 cloudless (colour-matched to the
    national photo, or to ``ref`` = (rgb, box) of a finer layer). Returns (rgb HxWx3, providers used)."""
    grid = grid_for(box, res)
    W, H = grid[2], grid[3]
    if national and providers:
        out, todo, used = national_photo(frame, box, res, providers, cache)
    else:
        out, todo, used = np.zeros((H, W, 3), dtype=np.uint8), np.ones((H, W), dtype=bool), []
    s2_used = False
    if todo.any():
        # only the part of the box still empty
        rr, cc = np.nonzero(todo)
        sub = (box[0] + cc.min() * res, box[3] - (rr.max() + 1) * res, box[0] + (cc.max() + 1) * res,
               box[3] - rr.min() * res)
        s2 = s2_photo(frame, sub, max(res, 10.0), cache)
        if s2 is not None:
            from PIL import Image
            sw = int(round((sub[2] - sub[0]) / res)); sh = int(round((sub[3] - sub[1]) / res))
            s2 = np.asarray(Image.fromarray(s2).resize((max(sw, 1), max(sh, 1)), Image.BILINEAR))
            r0, c0 = rr.min(), cc.min()
            patch = np.zeros((H, W, 3), dtype=np.uint8)
            hh, ww = min(sh, H - r0), min(sw, W - c0)
            patch[r0:r0 + hh, c0:c0 + ww] = s2[:hh, :ww]
            both = ~todo & ~blank_mask(patch)
            refimg = out
            if ref is not None and both.sum() < 500:
                rimg, rbox = ref
                refimg, both = _ref_on(rimg, rbox, box, res, patch)
            patch = colour_match(patch, refimg, both)
            fill = todo & ~nodata_mask(patch, 50)
            if fill.any():
                out[fill] = patch[fill]
                todo &= ~fill
                s2_used = True
    if todo.any():                                          # nothing at all: the mean colour (no black)
        mean = out[~todo].mean(axis=0) if (~todo).any() else np.array([110, 120, 95])
        out[todo] = mean.astype(np.uint8)
    return out, used + (["eox_s2cloudless_2016"] if s2_used else [])


def _ref_on(rimg: np.ndarray, rbox, box, res, patch):
    """A finer layer's photo resampled onto this layer's grid (for colour matching), and where both have data."""
    from PIL import Image
    H, W = patch.shape[:2]
    out = np.zeros_like(patch)
    # where the finer box lies in this grid
    c0 = int(round((rbox[0] - box[0]) / res)); c1 = int(round((rbox[2] - box[0]) / res))
    r0 = int(round((box[3] - rbox[3]) / res)); r1 = int(round((box[3] - rbox[1]) / res))
    if c1 <= c0 or r1 <= r0:
        return out, np.zeros((H, W), dtype=bool)
    small = np.asarray(Image.fromarray(rimg).resize((c1 - c0, r1 - r0), Image.BILINEAR))
    cc0, rr0 = max(c0, 0), max(r0, 0)
    cc1, rr1 = min(c1, W), min(r1, H)
    out[rr0:rr1, cc0:cc1] = small[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0]
    both = ~blank_mask(out) & ~blank_mask(patch)
    return out, both


# --------------------------------------------------------------------------- land cover

def tree_mask(frame: LocalFrame, box, res: float, cache=None) -> Optional[np.ndarray]:
    """ESA WorldCover tree cover over ``box`` on a north-up grid of ``res`` (share of tree pixels per cell,
    float32 0..1), or None."""
    return class_share(frame, box, res, (TREE_CLASS,), "worldcover", "tree cover", cache)


def water_mask(frame: LocalFrame, box, res: float, cache=None) -> Optional[np.ndarray]:
    """ESA WorldCover permanent water, as ``tree_mask``. No data inside a tile (class 0) is open sea: the map has
    every tile with land in it and leaves the sea far off the coast empty."""
    return class_share(frame, box, res, (WATER_CLASS, 0), "worldcover_water", "water", cache)


def class_share(frame: LocalFrame, box, res: float, classes: tuple, key: str, what: str,
                cache=None) -> Optional[np.ndarray]:
    """Share of WorldCover pixels of ``classes`` per cell of a north-up grid of ``res`` over ``box``, or None."""

    def fetch():
        import rasterio
        from rasterio.warp import Resampling, reproject
        _, _, W, H, dst_tf = grid_for(box, res)
        dst = np.zeros((H, W), dtype=np.float32)
        s, w, n, e = model_box_to_swne(frame, box)
        hit = 0
        for lat0 in range(int(math.floor(s / 3.0)) * 3, int(math.floor(n / 3.0)) * 3 + 1, 3):
            for lon0 in range(int(math.floor(w / 3.0)) * 3, int(math.floor(e / 3.0)) * 3 + 1, 3):
                url = WORLDCOVER.format(ns="N" if lat0 >= 0 else "S", lat=abs(lat0), ew="E" if lon0 >= 0 else "W",
                                        lon=abs(lon0))
                try:
                    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_USE_HEAD="NO"):
                        with rasterio.open("/vsicurl/" + url) as src:
                            from rasterio.windows import from_bounds
                            win = from_bounds(max(w, src.bounds.left), max(s, src.bounds.bottom),
                                              min(e, src.bounds.right), min(n, src.bounds.top), src.transform)
                            win = win.round_offsets().round_lengths()
                            if win.width <= 0 or win.height <= 0:
                                continue
                            # read at about res (overviews), as 0/1
                            deg = res / 111320.0
                            ow = max(1, int(win.width * src.res[0] / deg))
                            oh = max(1, int(win.height * src.res[1] / deg))
                            a = src.read(1, window=win, out_shape=(oh, ow), resampling=Resampling.mode)
                            tf = rasterio.windows.transform(win, src.transform) * \
                                rasterio.Affine.scale(win.width / ow, win.height / oh)
                            hit_px = np.isin(a, classes).astype(np.float32)
                            tile = np.full((H, W), np.nan, dtype=np.float32)
                            reproject(hit_px, tile, src_transform=tf, src_crs=src.crs, dst_transform=dst_tf,
                                      dst_crs=frame.crs, resampling=Resampling.average, dst_nodata=np.nan)
                            ok = np.isfinite(tile)
                            dst[ok] = tile[ok]
                            hit += 1
                except Exception as exc:  # noqa: BLE001
                    log.warning("worldcover %s: %s", url.rsplit("/", 1)[-1], exc)
        if not hit:
            return None
        log.info("esa_worldcover: %d tiles -> %dx%d @ %.0f m, %.1f %% %s", hit, W, H, res,
                 100.0 * dst.mean(), what)
        return {"t": dst}
    d = _cached_npz(cache, _cache_key(key, frame.origin_lat, frame.origin_lon, box, res), fetch)
    return None if d is None else d["t"]


# --------------------------------------------------------------------------- buildings

def bag3d_buildings(frame: LocalFrame, box, cache=None, page: int = 10000) -> list:
    """3DBAG LoD 1.2 footprints with roof (70th percentile) minus ground height, over a model box (NL only)."""
    from pyproj import Transformer
    from rasterio.warp import transform_bounds
    from shapely.geometry import Polygon
    sx0, sy0, sx1, sy1 = transform_bounds(frame.crs, AHN_CRS, *box, densify_pts=21)
    key = _cache_key("bag3d", round(sx0), round(sy0), round(sx1), round(sy1))
    cpath = Path(cache) / f"farring_{key}.json.gz" if cache is not None else None
    if cpath is not None and cpath.exists():
        feats = json.loads(gzip.decompress(cpath.read_bytes()))
    else:
        sess = _session()
        feats = []
        # in strips (the WFS pages slowly through a big box)
        n = max(1, int(math.ceil((sx1 - sx0) / 2000.0)))
        step = (sx1 - sx0) / n
        for i in range(n):
            bx0, bx1 = sx0 + i * step, sx0 + (i + 1) * step
            start = 0
            while True:
                params = {"service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": "BAG3D:lod12",
                          "outputFormat": "application/json", "count": page, "startIndex": start,
                          "propertyName": "geom,identificatie,b3_h_70p,b3_h_maaiveld",
                          "bbox": f"{bx0:.1f},{sy0:.1f},{bx1:.1f},{sy1:.1f},EPSG:28992", "sortBy": "fid"}
                r = _get(sess, BAG3D_WFS, params=params, timeout=300)
                fs = r.json().get("features", [])
                for f in fs:
                    g = f.get("geometry") or {}
                    p = f.get("properties") or {}
                    if g.get("type") != "Polygon" or p.get("b3_h_70p") is None:
                        continue
                    # a building on a strip border comes twice: keep it in the strip of its first vertex
                    x0 = g["coordinates"][0][0][0]
                    if not (bx0 <= x0 < bx1):
                        continue
                    h = float(p["b3_h_70p"]) - float(p.get("b3_h_maaiveld") or 0.0)
                    feats.append([p.get("identificatie"), round(h, 2),
                                  [[[round(c[0], 2), round(c[1], 2)] for c in ring] for ring in g["coordinates"]]])
                log.info("3dbag wfs strip %d/%d: %d so far", i + 1, n, len(feats))
                if len(fs) < page:
                    break
                start += page
        if cpath is not None:
            Path(cache).mkdir(parents=True, exist_ok=True)
            cpath.write_bytes(gzip.compress(json.dumps(feats).encode()))
    tr = Transformer.from_crs(AHN_CRS, frame.crs, always_xy=True)
    out = []
    for bid, h, rings in feats:
        rr = []
        for ring in rings:
            a = np.asarray(ring, dtype=np.float64)
            x, y = tr.transform(a[:, 0], a[:, 1])
            rr.append(np.column_stack([x, y]))
        try:
            poly = Polygon(rr[0], rr[1:])
        except Exception:  # noqa: BLE001
            continue
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.geom_type != "Polygon" or poly.area < 4.0 or h < 1.5:
            continue
        out.append(FarBuilding(poly, max(2.5, min(h, 300.0)), "3dbag_wfs"))
    return out


def guess_height(levels, height, area: float, region: str = "eu") -> float:
    """Height in metres from a tag, else the levels, else a guess by footprint area and region."""
    try:
        if height:
            return float(str(height).split()[0].replace(",", "."))
    except ValueError:
        pass
    try:
        if levels:
            return 3.1 * float(levels) + 1.0
    except ValueError:
        pass
    base = {"jp": 9.0, "us": 9.0, "south": 11.0, "central": 11.0}.get(region, 8.0)
    if area > 2000:
        return base * 1.4
    if area < 60:
        return 3.5
    return base


def overture_buildings(frame: LocalFrame, box, region: str = "eu", cache=None) -> list:
    from shapely.geometry import Polygon
    from . import buildings_overture as ov
    swne = model_box_to_swne(frame, box)
    key = _cache_key("overture", *[round(v, 5) for v in swne])
    cpath = Path(cache) / f"farring_{key}.json.gz" if cache is not None else None
    if cpath is not None and cpath.exists():
        raw = json.loads(gzip.decompress(cpath.read_bytes()))
    else:
        raw = ov.fetch(swne)
        if cpath is not None:
            Path(cache).mkdir(parents=True, exist_ok=True)
            cpath.write_bytes(gzip.compress(json.dumps(raw).encode()))
    out = []
    for rec in raw["buildings"]:
        if rec.get("is_underground") or (rec.get("class") or "").lower() in ov.SKIP_CLASSES:
            continue
        for rings in rec["polys"]:
            rr = []
            for ring in rings:
                a = np.asarray(ring, dtype=np.float64)
                x, y = frame.to_local(a[:, 0], a[:, 1])
                rr.append(np.column_stack([x, y]))
            if not rr or len(rr[0]) < 3:
                continue
            poly = Polygon(rr[0], rr[1:])
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.geom_type != "Polygon" or poly.area < 4.0:
                continue
            out.append(FarBuilding(poly, guess_height(rec.get("num_floors"), rec.get("height"), poly.area, region),
                                   "overture"))
    return out


def overpass_buildings(frame: LocalFrame, box, region: str = "eu", cache=None) -> list:
    from shapely.geometry import Polygon
    s, w, n, e = model_box_to_swne(frame, box)
    key = _cache_key("overpass", round(s, 5), round(w, 5), round(n, 5), round(e, 5))
    cpath = Path(cache) / f"farring_{key}.json.gz" if cache is not None else None
    if cpath is not None and cpath.exists():
        els = json.loads(gzip.decompress(cpath.read_bytes()))
    else:
        sess = _session()
        els = []
        k = 4
        for j in range(k):
            for i in range(k):
                bs, bn = s + (n - s) * j / k, s + (n - s) * (j + 1) / k
                bw, be = w + (e - w) * i / k, w + (e - w) * (i + 1) / k
                q = (f"[out:json][timeout:300];way[building]({bs:.6f},{bw:.6f},{bn:.6f},{be:.6f});"
                     "out tags geom qt;")
                r = sess.post(OVERPASS, data={"data": q}, timeout=400)
                r.raise_for_status()
                for el in r.json().get("elements", []):
                    g = el.get("geometry") or []
                    if len(g) < 4:
                        continue
                    c = g[0]
                    if not (bs <= c["lat"] < bn and bw <= c["lon"] < be):
                        continue
                    t = el.get("tags") or {}
                    els.append([t.get("height"), t.get("building:levels"),
                                [[round(p["lon"], 7), round(p["lat"], 7)] for p in g]])
                time.sleep(1.0)
        if cpath is not None:
            Path(cache).mkdir(parents=True, exist_ok=True)
            cpath.write_bytes(gzip.compress(json.dumps(els).encode()))
    out = []
    for height, levels, ring in els:
        a = np.asarray(ring, dtype=np.float64)
        x, y = frame.to_local(a[:, 0], a[:, 1])
        poly = Polygon(np.column_stack([x, y]))
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.geom_type != "Polygon" or poly.area < 4.0:
            continue
        out.append(FarBuilding(poly, guess_height(levels, height, poly.area, region), "osm_overpass"))
    return out


def ring_buildings(frame: LocalFrame, box, iso2: Optional[str], region: str = "eu", cache=None):
    """Footprints with heights over a model box: (list[FarBuilding], provider name)."""
    order = (["3dbag_wfs"] if (iso2 or "").upper() == "NL" else []) + ["overture", "osm_overpass"]
    for name in order:
        try:
            if name == "3dbag_wfs":
                b = bag3d_buildings(frame, box, cache)
            elif name == "overture":
                b = overture_buildings(frame, box, region, cache)
            else:
                b = overpass_buildings(frame, box, region, cache)
        except Exception as exc:  # noqa: BLE001 - the next provider
            log.warning("ring buildings %s failed: %s", name, exc)
            continue
        if b:
            log.info("ring buildings: %d from %s", len(b), name)
            return b, name
    return [], None
