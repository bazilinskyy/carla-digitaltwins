"""Which surface a twin's aerial-photo ground is, per ground tile, from OpenStreetMap (realism round 73).

The lawn master (ue/twin_lawn.py) puts street-scale detail into the photo part of the ground: red clinker where the
photo is red-brown, grey concrete pavers elsewhere (round 72), and since round 73 a jointless asphalt grain where
the ground is asphalt (car parks, service yards, asphalt squares and paths). An aerial photo cannot tell grey
asphalt from grey pavers (round 73, seven twins: the best photo rule of luma and local contrast, held out per twin,
had a balanced accuracy of 0.62 and an asphalt precision of 0.63), so the choice comes from OSM:

    asphalt   surface = asphalt, chipseal, concrete, concrete:lanes (jointless)
    units     surface = paving_stones*, sett, cobblestone, unhewn_cobblestone, bricks, concrete:plates, tiles, ...
    unknown   anything else, or no surface tag (the material then keeps round 72's rule: pavers or clinker)

taken from areas (closed ways and multipolygons with a surface: amenity=parking, area:highway, highway=pedestrian
areas, place=square, ...) and from highway lines buffered to their width (``width`` or a default per highway type).
Larger areas are painted first, lines last, so the smaller, more specific feature wins; a feature without a known
surface paints nothing (it never erases a known one under it).

Per ground tile it writes T_<Name>_ground_<x>_<y>_s.png (``SURFACE_PX`` square, row 0 north like the photo): R = 255
where asphalt, G = 255 where the surface is known (asphalt or units). The tile's lawn instance samples it with the
photo's UVs (texture parameter "Ground Surface", twin_materials.SURFACE_PARAM); a tile without one (or a level baked
before round 73) gets the master's default, all unknown: the round-72 look.

    # into an export (ground_photo.py calls this; sets each ground tile's "surface" texture slot)
    python tools/ground_surface.py EXPORT/ue
    # for an already baked level (ue/twin_ground_detail.py --surface DIR imports them): DIR/<Name>/surface.json
    python tools/ground_surface.py EXPORT/ue --out DIR
    # a world raster for offline what-ifs (model frame, 0.5 m): --world PATH.npz

The OSM answer is cached beside the outputs (ground_surface_osm_<bbox>_<hash>.json); credit "OpenStreetMap
contributors (ODbL)" is already part of every twin's attribution.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SURFACE_PX = 512            # 49 cm per texel on a 250 m tile: OSM outlines are not finer than that
ASPHALT = frozenset({"asphalt", "chipseal", "concrete", "concrete:lanes", "tarmac", "bitumen", "rubber"})
UNITS = frozenset({"paving_stones", "paving_stones:30", "paving_stones:20", "paving_stones:lanes", "sett",
                   "cobblestone", "unhewn_cobblestone", "cobblestone:flattened", "bricks", "brick", "clinker",
                   "concrete:plates", "tiles", "grass_paver", "stone", "granite", "pebblestone:paved"})
# default widths (m) of highway lines without a width tag (the outline OSM does not draw)
LINE_WIDTH = {"motorway": 11.0, "trunk": 10.0, "primary": 9.0, "secondary": 8.0, "tertiary": 7.0,
              "unclassified": 5.5, "residential": 5.5, "living_street": 5.0, "service": 4.5, "busway": 6.5,
              "pedestrian": 5.0, "track": 3.0, "cycleway": 2.5, "footway": 2.0, "path": 1.5, "bridleway": 2.0,
              "platform": 3.0, "corridor": 2.0}
LINE_SKIP = {"steps", "elevator", "proposed", "construction", "raceway", "escalator"}
AREA_KEYS = ("amenity", "area:highway", "landuse", "leisure", "place", "man_made", "highway", "parking")
UA = {"User-Agent": "twinmodel-ground-surface/0.1"}
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.openstreetmap.fr/api/interpreter")


def surface_class(tags: dict) -> int:
    """1 asphalt, 2 units (pavers, setts, bricks), 0 unknown."""
    s = (tags.get("surface") or "").strip().lower()
    if s in ASPHALT:
        return 1
    if s in UNITS or s.startswith("paving_stones"):
        return 2
    return 0


def osm_query(bbox_swne) -> str:
    s, w, n, e = bbox_swne
    bb = f"{s},{w},{n},{e}"
    return f"""[out:json][timeout:180];
(
  way["surface"]({bb});
  relation["surface"]({bb});
  way["amenity"="parking"]({bb});
  relation["amenity"="parking"]({bb});
  way["area:highway"]({bb});
  way["highway"]({bb});
  way["place"="square"]({bb});
  relation["place"="square"]({bb});
);
out body;
>;
out skel qt;
"""


def fetch_osm(bbox_swne, cache_dir: Path, retries: int = 2) -> dict:
    import requests
    q = osm_query(bbox_swne)
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    path = Path(cache_dir) / f"ground_surface_osm_{key}_{hashlib.sha1(q.encode()).hexdigest()[:8]}.json"
    if path.exists():
        return json.loads(path.read_text())
    last = None
    for attempt in range(retries * len(OVERPASS)):
        url = OVERPASS[attempt % len(OVERPASS)]
        try:
            r = requests.post(url, data={"data": q}, timeout=240, headers=UA)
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
            print("ground surface overpass attempt %d (%s) failed: %s" % (attempt + 1, url, exc), flush=True)
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"ground surface overpass failed: {last}")


def _width(tags: dict, hw: str):
    v = (tags.get("width") or tags.get("est_width") or "").replace("m", "").replace(",", ".").strip()
    try:
        w = float(v.split(";")[0])
        if 0.5 <= w <= 60:
            return w
    except ValueError:
        pass
    return LINE_WIDTH.get(hw)


def _is_area(tags: dict, closed: bool) -> bool:
    if not closed:
        return False
    if tags.get("area") == "no":
        return False
    if tags.get("area") == "yes" or "area:highway" in tags or tags.get("amenity") == "parking":
        return True
    if "highway" in tags:           # a closed highway is a loop of road unless area=yes
        return False
    return any(k in tags for k in AREA_KEYS) or "surface" in tags


def surface_shapes(data: dict, to_model) -> list:
    """[(shapely geometry in the model frame, class 1|2, order)] from an Overpass answer, in painting order (big
    areas first, then lines widest first). ``to_model(lon, lat) -> (x, y)`` (arrays)."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node" and "lon" in e}
    ways = {e["id"]: e for e in data["elements"] if e["type"] == "way"}

    def xy(way):
        ll = [nodes[n] for n in way.get("nodes", []) if n in nodes]
        if len(ll) < 2:
            return None
        lon, lat = np.array(ll, float).T
        x, y = to_model(lon, lat)
        return np.column_stack([x, y])

    areas, lines = [], []
    for w in ways.values():
        tags = w.get("tags") or {}
        cls = surface_class(tags)
        if not cls:
            continue
        p = xy(w)
        if p is None:
            continue
        closed = len(w.get("nodes", [])) > 3 and w["nodes"][0] == w["nodes"][-1]
        if _is_area(tags, closed):
            g = Polygon(p).buffer(0)
            if not g.is_empty:
                areas.append((g, cls))
        elif tags.get("highway") and tags["highway"] not in LINE_SKIP:
            wd = _width(tags, tags["highway"])
            if wd:
                lines.append((LineString(p).buffer(wd / 2.0, cap_style=2), cls, wd))
    for r in (e for e in data["elements"] if e["type"] == "relation"):
        tags = r.get("tags") or {}
        cls = surface_class(tags)
        if not cls or tags.get("type") not in ("multipolygon", None):
            continue
        outer, inner = [], []
        for m in r.get("members", []):
            if m.get("type") != "way" or m.get("ref") not in ways:
                continue
            p = xy(ways[m["ref"]])
            if p is not None:
                (inner if m.get("role") == "inner" else outer).append(LineString(p))
        if not outer:
            continue
        g = unary_union(list(polygonize(unary_union(outer))))
        if inner:
            g = g.difference(unary_union(list(polygonize(unary_union(inner)))))
        if not g.is_empty:
            areas.append((g.buffer(0), cls))
    areas.sort(key=lambda t: -t[0].area)
    lines.sort(key=lambda t: -t[2])
    return [(g, c, k) for k, (g, c) in enumerate(areas)] + \
           [(g, c, len(areas) + k) for k, (g, c, _) in enumerate(lines)]


def model_frame(man):
    """lon, lat -> model x, y (m) of a twin export's manifest."""
    from pyproj import CRS, Transformer
    proj = " ".join(t for t in man["geo_reference"].split() if not t.startswith(("+geoidgrids", "+vunits")))
    tr = Transformer.from_crs("EPSG:4326", CRS.from_proj4(proj), always_xy=True)
    return lambda lon, lat: tr.transform(np.asarray(lon), np.asarray(lat))


def raster(shapes, x0, y1, res, w, h) -> np.ndarray:
    """Class raster (uint8, 0 unknown, 1 asphalt, 2 units; row 0 at y1, north) of painted shapes."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import box
    cell = box(x0, y1 - h * res, x0 + w * res, y1)
    todo = [(g, c) for g, c, _ in shapes if g.intersects(cell)]
    if not todo:
        return np.zeros((h, w), np.uint8)
    return rasterize(todo, out_shape=(h, w), transform=from_origin(x0, y1, res, res), fill=0, dtype="uint8")


def tile_raster(shapes, tile, tile_m, px=SURFACE_PX) -> np.ndarray:
    return raster(shapes, tile[0] * tile_m, (tile[1] + 1) * tile_m, tile_m / px, px, px)


def pack(cls: np.ndarray) -> np.ndarray:
    """The tile's surface texture (RGB uint8): R asphalt, G known, B 0."""
    out = np.zeros(cls.shape + (3,), np.uint8)
    out[..., 0] = np.where(cls == 1, 255, 0)
    out[..., 1] = np.where(cls > 0, 255, 0)
    return out


def ground_tiles(man) -> dict:
    """tile tag "x_y" -> (tile, texture key) of the export's photo ground tiles."""
    out = {}
    for k in man.get("textures", {}):
        if k.startswith("ground_"):
            try:
                x, y = (int(v) for v in k[len("ground_"):].split("_"))
            except ValueError:
                continue
            out["%d_%d" % (x, y)] = ((x, y), k)
    return out


def write_tiles(man, tiles: dict, dest: Path, px: int = SURFACE_PX, data: dict | None = None,
                cache: Path | None = None):
    """Write T_<Name>_ground_<tag>_s.png for ``tiles`` (tag -> tile) into dest; returns (tag -> file name, stats,
    shapes)."""
    from PIL import Image
    name, tile_m = man["name"], float(man["tile_m"])
    dest.mkdir(parents=True, exist_ok=True)
    if data is None:
        data = fetch_osm(tuple(man["bbox_wgs84"]), Path(cache) if cache else dest)
    shapes = surface_shapes(data, model_frame(man))
    files, counts = {}, np.zeros(3)
    for tag, tile in sorted(tiles.items()):
        cls = tile_raster(shapes, tile, tile_m, px)
        counts += np.bincount(cls.ravel(), minlength=3)[:3]
        fn = f"T_{name}_ground_{tag}_s.png"
        Image.fromarray(pack(cls), "RGB").save(dest / fn, optimize=True)
        files[tag] = fn
    tot = max(counts.sum(), 1.0)
    stats = {"tiles": len(files), "px": px, "shapes": len(shapes), "asphalt": round(counts[1] / tot, 4),
             "units": round(counts[2] / tot, 4), "unknown": round(counts[0] / tot, 4), "source": "OpenStreetMap"}
    print("ground surface %s: %d tiles, %d shapes; asphalt %.1f %%, units %.1f %%, unknown %.1f %%" % (
        name, len(files), len(shapes), 100 * stats["asphalt"], 100 * stats["units"], 100 * stats["unknown"]))
    return files, stats, shapes


def build_into(out: Path, man: dict, textured: dict, cache: Path | None = None, px: int = SURFACE_PX,
               data: dict | None = None) -> dict:
    """ground_photo.py's step: the surface textures of the tiles in ``textured`` (tile -> texture entry) into the
    export's textures/, each entry's "surface" slot set; the stats into man["stats"]["ground_surface"]."""
    tiles = {"%d_%d" % t: t for t in textured}
    files, stats, _ = write_tiles(man, tiles, Path(out) / "textures", px, data, cache)
    for tag, t in tiles.items():
        textured[t]["surface"] = f"textures/{files[tag]}"
    man.setdefault("stats", {})["ground_surface"] = stats
    return stats


def build(ue_dir: Path, out_dir: Path | None = None, px: int = SURFACE_PX, world: Path | None = None,
          cache: Path | None = None, data: dict | None = None) -> dict:
    """Write the surface textures of an export's ground tiles; returns the stats (shares per class over the
    tiles). Without ``out_dir`` they go into the export (textures/, manifest "surface" slots, stats
    ground_surface); with it into out_dir/<Name>/ with surface.json (tile tag -> file) for baked levels."""
    ue_dir = Path(ue_dir)
    man = json.loads((ue_dir / "manifest.json").read_text())
    tiles = ground_tiles(man)
    dest = (Path(out_dir) / man["name"]) if out_dir else ue_dir / "textures"
    files, stats, shapes = write_tiles(man, {tag: t for tag, (t, _) in tiles.items()}, dest, px, data, cache)
    if out_dir:
        (dest / "surface.json").write_text(json.dumps({"name": man["name"], "tiles": files, "stats": stats},
                                                      indent=1))
    else:
        for tag, (_, key) in tiles.items():
            man["textures"][key]["surface"] = f"textures/{files[tag]}"
        man.setdefault("stats", {})["ground_surface"] = stats
        (ue_dir / "manifest.json").write_text(json.dumps(man, indent=1))
    tile_m = float(man["tile_m"])
    if world is not None and tiles:
        xs = [t[0][0] for t in tiles.values()]
        ys = [t[0][1] for t in tiles.values()]
        res = 0.5
        x0, y1 = min(xs) * tile_m, (max(ys) + 1) * tile_m
        w, h = int(round((max(xs) + 1 - min(xs)) * tile_m / res)), int(round((max(ys) + 1 - min(ys)) * tile_m / res))
        np.savez_compressed(world, cls=raster(shapes, x0, y1, res, w, h), x0=x0, y1=y1, res=res, name=man["name"])
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue", help="the twin export's ue/ folder (manifest.json)")
    ap.add_argument("--out", default=None, help="write into OUT/<Name>/ (baked levels) instead of the export")
    ap.add_argument("--px", type=int, default=SURFACE_PX)
    ap.add_argument("--world", default=None, help="also a world class raster (npz, model frame, 0.5 m)")
    ap.add_argument("--cache", default=None, help="where the Overpass answer is kept (default: beside the outputs)")
    args = ap.parse_args(argv)
    build(Path(args.ue), Path(args.out) if args.out else None, args.px,
          Path(args.world) if args.world else None, Path(args.cache) if args.cache else None)
    return 0


if __name__ == "__main__":
    sys.exit(main())
