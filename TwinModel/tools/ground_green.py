"""Measured green on a twin's aerial-photo ground: where a register or OSM says the ground is planted, the lawn
mask draws grass even when the aerial photo cannot see it (realism round 77, roadwidth77).

The lawn mask (twinmodel.export.lawn) finds grass by its colour in the aerial photo. Under tree crowns, in the
shade of buildings and in leaf-off spring photos (PDOK's are flown February to April) a lawn is grey-brown, so the
mask leaves it out and the lawn master draws pavers or clinker there. Measured on the realism round r76b with the
BGT: only 42 % (EhvCentre) and 45 % (TUeCampus) of the BGT's planted ground outside the twins' roads, pavements and
buildings was lawn in the twin. Round 77 looked at it because of the realism sheets' most common complaint, "road too
wide": in 132 of 164 such spots CARLA's lanes were no wider than the photo's road and the ground beside them was
read as road. A what-if (grass laid on r76b's renders over the BGT's planted ground) showed that the score's
segmenter reads most flat ground under a street camera as road even when it is grass, so this alone does not move
that complaint; it makes the ground what the register says.

Sources, by country (the lawn mask takes their union with the photo's own lawns):

    NL         BGT via PDOK (CC BY 4.0): every current ``begroeidterreindeel`` at ground level (grass, planting,
               shrubs, woods, ...), and ``ondersteunendwegdeel`` (verges, traffic islands) whose surface is planted.
               Paths are separate ``wegdeel`` parts in the BGT, so they stay paved.
    elsewhere  OpenStreetMap areas (ODbL): landuse grass, meadow, village_green, flowerbed, forest, orchard;
               natural grassland, heath, scrub, wood; leisure=pitch with surface=grass. A surface tag that says paved
               drops the area; highway lines across it (footways, cycleways, service roads) are cut out at their
               width (``width`` or ground_surface.LINE_WIDTH), and paved areas (squares, parking, pedestrian areas)
               too.

Never lawn: buildings and the twin's own surfaces (roads, sidewalks, kerbs, crossings, islands: ground_photo's hard
covers). ground_photo.py calls ``tile_raster`` for each tile (``--no-green`` turns it off); a baked level gets new
lawn masks without a rebake:

    # outside the editor: the export's lawn masks with the measured green added, changed tiles only
    python tools/ground_green.py EXPORT/ue --out DIR          # DIR/<Name>/T_<Name>_ground_<x>_<y>_l.png, changes.json
    python tools/ground_green.py EXPORT/ue --measure          # planted ground, and how much of it is lawn now / after
    # inside the editor (one editor at a time): import them over the level's lawn masks
    UnrealEditor-Cmd <uproject> -run=pythonscript -script="<abs>/ue/twin_ground_retile.py --tiles DIR Name"

Downloads are cached beside the outputs (or ``--cache``): ``ground_green_bgt_<bbox>.json`` /
``ground_green_osm_<bbox>_<hash>.json``. Fails soft: no source, no green (the photo's lawns as before).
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

BGT_KEEP = ("fysiek_voorkomen", "relatieve_hoogteligging", "eind_registratie")
# planted surfaces of a BGT ondersteunendwegdeel (berm, verkeerseiland): its fysiek_voorkomen contains one of these
BGT_PLANTED = ("groen", "gras", "struik", "bos", "heide", "riet")
OSM_GREEN = {"landuse": {"grass", "meadow", "village_green", "flowerbed", "forest", "orchard"},
             "natural": {"grassland", "heath", "scrub", "wood"}}
OSM_PAVED_AREA = {"amenity": {"parking"}, "place": {"square"}, "highway": {"pedestrian", "footway", "service"},
                  "leisure": {"playground"}}
UA = {"User-Agent": "twinmodel-ground-green/0.1"}
CREDIT_BGT = "bgt_begroeid"
CREDIT_OSM = "osm"


# ------------------------------------------------------------------------------------------------- sources

def bgt_planted(coll: str, props: dict) -> bool:
    """A BGT part is measured green: current, at ground level, and planted (every begroeidterreindeel; a verge or
    island only when its surface is planted)."""
    if (props.get("relatieve_hoogteligging") or 0) != 0 or props.get("eind_registratie"):
        return False
    if coll == "begroeidterreindeel":
        return True
    v = str(props.get("fysiek_voorkomen") or "").lower()
    return coll == "ondersteunendwegdeel" and any(k in v for k in BGT_PLANTED)


def fetch_bgt(bbox_swne, cache_dir: Path) -> list[dict]:
    """[{"c": collection, "geometry": GeoJSON (lon, lat)}] of the BGT's measured green over the bbox (cached)."""
    from twinmodel.ingest.water_data import _ogc_items
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    out = []
    for coll in ("begroeidterreindeel", "ondersteunendwegdeel"):
        feats = _ogc_items(coll, bbox_swne, "eind_registratie IS NULL",
                           Path(cache_dir) / f"ground_green_bgt_{coll}_{key}.json", keep=BGT_KEEP)
        out += [{"c": coll, "geometry": f.get("geometry")} for f in feats
                if f.get("geometry") and bgt_planted(coll, f.get("properties") or {})]
    return out


def osm_query(bbox_swne) -> str:
    s, w, n, e = bbox_swne
    bb = f"{s},{w},{n},{e}"
    green = "".join(f'  way["{k}"~"^({"|".join(sorted(v))})$"]({bb});\n  relation["{k}"~"^({"|".join(sorted(v))})$"]({bb});\n'
                    for k, v in OSM_GREEN.items())
    return f"""[out:json][timeout:180];
(
{green}  way["leisure"="pitch"]["surface"="grass"]({bb});
  way["highway"]({bb});
  way["amenity"="parking"]({bb});
  way["place"="square"]({bb});
  way["leisure"="playground"]({bb});
);
out body;
>;
out skel qt;
"""


def fetch_osm(bbox_swne, cache_dir: Path, retries: int = 2) -> dict:
    import requests
    from ground_surface import OVERPASS
    q = osm_query(bbox_swne)
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    path = Path(cache_dir) / f"ground_green_osm_{key}_{hashlib.sha1(q.encode()).hexdigest()[:8]}.json"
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
            print("ground green overpass attempt %d (%s) failed: %s" % (attempt + 1, url, exc), flush=True)
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"ground green overpass failed: {last}")


# ------------------------------------------------------------------------------------------------- shapes

def bgt_shapes(feats: list[dict], to_model) -> list:
    """Shapely polygons in the model frame of fetch_bgt's features. ``to_model(lon, lat) -> (x, y)`` (arrays)."""
    from shapely.geometry import Polygon
    out = []
    for f in feats:
        g = f["geometry"]
        polys = [g["coordinates"]] if g.get("type") == "Polygon" else (
            g["coordinates"] if g.get("type") == "MultiPolygon" else [])
        for rings in polys:
            try:
                rr = []
                for ring in rings:
                    a = np.asarray(ring, float)[:, :2]
                    x, y = to_model(a[:, 0], a[:, 1])
                    rr.append(np.column_stack([x, y]))
                p = Polygon(rr[0], rr[1:]).buffer(0)
            except Exception:  # noqa: BLE001 - a broken ring: skip that part
                continue
            if not p.is_empty and p.area > 0.5:
                out.append(p)
    return out


def _is_green(tags: dict) -> bool:
    from ground_surface import surface_class
    if surface_class(tags):              # surface=asphalt / paving_stones / ...: not planted whatever the landuse
        return False
    if tags.get("leisure") == "pitch":
        return tags.get("surface") == "grass"
    return any(tags.get(k) in v for k, v in OSM_GREEN.items())


def _is_paved_area(tags: dict, closed: bool) -> bool:
    if not closed or tags.get("area") == "no":
        return False
    if "area:highway" in tags:
        return True
    if "highway" in tags and tags.get("area") != "yes":
        return False
    return any(tags.get(k) in v for k, v in OSM_PAVED_AREA.items())


def osm_shapes(data: dict, to_model):
    """(green polygons, cut-outs) in the model frame from fetch_osm's answer: the green areas, and the highway
    lines (buffered to their width) and paved areas that are never lawn."""
    from shapely.geometry import LineString, Polygon
    from shapely.ops import polygonize, unary_union
    from ground_surface import LINE_SKIP, _width
    nodes = {e["id"]: (e["lon"], e["lat"]) for e in data.get("elements", []) if e["type"] == "node" and "lon" in e}
    ways = {e["id"]: e for e in data.get("elements", []) if e["type"] == "way"}

    def xy(way):
        ll = [nodes[n] for n in way.get("nodes", []) if n in nodes]
        if len(ll) < 2:
            return None
        lon, lat = np.array(ll, float).T
        x, y = to_model(lon, lat)
        return np.column_stack([x, y])

    green, cut = [], []
    for w in ways.values():
        tags = w.get("tags") or {}
        if not tags:
            continue
        p = xy(w)
        if p is None:
            continue
        closed = len(w.get("nodes", [])) > 3 and w["nodes"][0] == w["nodes"][-1]
        if closed and _is_green(tags):
            g = Polygon(p).buffer(0)
            if not g.is_empty:
                green.append(g)
        elif _is_paved_area(tags, closed):
            g = Polygon(p).buffer(0)
            if not g.is_empty:
                cut.append(g)
        elif tags.get("highway") and tags["highway"] not in LINE_SKIP:
            wd = _width(tags, tags["highway"])
            if wd:
                cut.append(LineString(p).buffer(wd / 2.0, cap_style=2))
    for r in (e for e in data.get("elements", []) if e["type"] == "relation"):
        tags = r.get("tags") or {}
        if tags.get("type") not in ("multipolygon", None) or not _is_green(tags):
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
            green.append(g.buffer(0))
    return green, cut


def in_nl(man) -> bool:
    from ground_photo import in_nl as _in_nl
    return (man.get("country") or "").upper() == "NL" or _in_nl(man["bbox_wgs84"])


def load(man: dict, cache: Path):
    """(green, cut, providers) of an export (manifest): BGT in the Netherlands, OSM elsewhere. Never raises: a
    failed download gives no green."""
    from ground_surface import model_frame
    to_model = model_frame(man)
    bbox = tuple(man["bbox_wgs84"])
    try:
        if in_nl(man):
            green = bgt_shapes(fetch_bgt(bbox, cache), to_model)
            print("ground green: %d BGT planted parts" % len(green))
            return green, [], [CREDIT_BGT]
        green, cut = osm_shapes(fetch_osm(bbox, cache), to_model)
        print("ground green: %d OSM green areas, %d cut-outs" % (len(green), len(cut)))
        return green, cut, [CREDIT_OSM]
    except Exception as exc:  # noqa: BLE001 - network: the photo's lawns only
        print("ground green unavailable (%s): lawns from the photo only" % exc)
        return [], [], []


def tile_raster(green, cut, tile, tile_m, px) -> np.ndarray:
    """Measured green (bool, px x px, row 0 north) on a tile: the green shapes minus the cut-outs."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import box
    x0, y1 = tile[0] * tile_m, (tile[1] + 1) * tile_m
    cell = box(x0 - 1, y1 - tile_m - 1, x0 + tile_m + 1, y1 + 1)
    tr = from_origin(x0, y1, tile_m / px, tile_m / px)
    g = [(s, 1) for s in green if s.intersects(cell)]
    if not g:
        return np.zeros((px, px), bool)
    m = rasterize(g, out_shape=(px, px), transform=tr, fill=0, dtype="uint8").astype(bool)
    c = [(s, 1) for s in cut if s.intersects(cell)]
    if c:
        m &= ~rasterize(c, out_shape=(px, px), transform=tr, fill=0, dtype="uint8").astype(bool)
    return m


# ------------------------------------------------------------------------------------------------- baked levels

def relawn(old_rgba: np.ndarray, measured: np.ndarray, never: np.ndarray, px_m: float) -> np.ndarray:
    """A lawn texture (RGBA uint8, as lawn.pack) with the measured green added: A = max(old mask, the measured
    green feathered like lawn_mask's edge), 0 where ``never`` (buildings, the twin's hard surfaces); RGB (the tint)
    kept, as lawn_tint already falls back to the base tint away from measured lawn."""
    from scipy import ndimage
    from twinmodel.export import lawn
    add = (measured & ~never).astype(np.float32)
    s = lawn.FEATHER_M / px_m / 2.0
    if s > 0.3:
        add = np.clip(ndimage.gaussian_filter(add, s), 0.0, 1.0)
    add[never] = 0.0
    out = np.array(old_rgba, copy=True)
    a = np.maximum(out[..., 3].astype(np.float32) / 255.0, add)
    out[..., 3] = np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8)
    return out


def _tiles(man) -> dict:
    """tag -> (tile, lawn texture file) of an export's lawn ground tiles."""
    out = {}
    for k, e in (man.get("textures") or {}).items():
        if k.startswith("ground_") and e.get("lawn"):
            x, y = (int(v) for v in k[len("ground_"):].split("_"))
            out["%d_%d" % (x, y)] = ((x, y), e["lawn"])
    return out


def run(ue: Path, out_dir: Path | None = None, measure: bool = False, cache: Path | None = None,
        min_change_m2: float = 1.0) -> dict:
    """The baked-level step (``--out``) and/or the measurement (``--measure``) of an export; returns the stats."""
    from PIL import Image
    import ground_photo as gp
    ue = Path(ue)
    man = json.loads((ue / "manifest.json").read_text())
    name, tile_m = man["name"], float(man["tile_m"])
    cache = Path(cache) if cache else (Path(out_dir) / name if out_dir else ue.parent / "ground_photo")
    cache.mkdir(parents=True, exist_ok=True)
    green, cut, providers = load(man, cache)
    tiles = _tiles(man)
    hard = tuple(k for k in gp.COVER_KINDS if k != "verge")
    st = {"name": name, "tiles": len(tiles), "providers": providers, "green_m2": 0.0, "lawn_before_m2": 0.0,
          "lawn_after_m2": 0.0, "green_lawn_before_m2": 0.0, "green_lawn_after_m2": 0.0, "changed": []}
    dest = Path(out_dir) / name if out_dir else None
    if dest:
        dest.mkdir(parents=True, exist_ok=True)
    for tag, (tile, rel) in sorted(tiles.items()):
        f = ue / rel
        if not f.exists():
            continue
        old = np.asarray(Image.open(f).convert("RGBA"))
        px = old.shape[0]
        px_m = tile_m / px
        meas = tile_raster(green, cut, tile, tile_m, px)
        never = gp.building_raster(man, tile, tile_m, px) | gp.cover_raster(man, ue, tile, tile_m, px, kinds=hard)
        new = relawn(old, meas, never, px_m)
        a0, a1 = old[..., 3] > 127, new[..., 3] > 127
        g = meas & ~never
        cell = px_m * px_m
        st["green_m2"] += float(g.sum()) * cell
        st["lawn_before_m2"] += float(a0.sum()) * cell
        st["lawn_after_m2"] += float(a1.sum()) * cell
        st["green_lawn_before_m2"] += float((g & a0).sum()) * cell
        st["green_lawn_after_m2"] += float((g & a1).sum()) * cell
        if float((a1 & ~a0).sum()) * cell >= min_change_m2:
            st["changed"].append(tag)
            if dest:
                Image.fromarray(new, "RGBA").save(dest / f"T_{name}_ground_{tag}_l.png", optimize=True)
    for k in [k for k in st if k.endswith("_m2")]:
        st[k] = round(st[k])
    gm = max(st["green_m2"], 1)
    st["green_lawn_share_before"] = round(st["green_lawn_before_m2"] / gm, 3)
    st["green_lawn_share_after"] = round(st["green_lawn_after_m2"] / gm, 3)
    if dest:
        (dest / "changes.json").write_text(json.dumps({"name": name, "suffix": "l", "tiles": st["changed"],
                                                       "stats": {k: v for k, v in st.items() if k != "changed"}},
                                                      indent=1))
    print("ground green %s: planted ground off the twin's surfaces %.0f m2, lawn there %.0f %% -> %.0f %%; lawn "
          "%.0f -> %.0f m2; %d of %d tiles change" % (
              name, st["green_m2"], 100 * st["green_lawn_share_before"], 100 * st["green_lawn_share_after"],
              st["lawn_before_m2"], st["lawn_after_m2"], len(st["changed"]), len(tiles)))
    return st


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue", help="the twin export's ue/ folder (manifest.json, its lawn masks)")
    ap.add_argument("--out", default=None, help="write the changed lawn masks into OUT/<Name>/ with changes.json "
                    "(for ue/twin_ground_retile.py on a baked level)")
    ap.add_argument("--measure", action="store_true", help="only report: planted ground and its lawn share")
    ap.add_argument("--cache", default=None, help="download cache (default: OUT/<Name> or the export's ground_photo/)")
    args = ap.parse_args(argv)
    if not args.out and not args.measure:
        ap.error("--out DIR or --measure")
    st = run(Path(args.ue), Path(args.out) if args.out else None, args.measure,
             Path(args.cache) if args.cache else None)
    print(json.dumps({k: v for k, v in st.items() if k != "changed"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
