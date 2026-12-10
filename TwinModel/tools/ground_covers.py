"""Where something stands over a twin's aerial-photo ground: roofs, canopies, bridges, covered platforms and car parks
(realism round 74).

An aerial photo sees the top of whatever is highest. tools/ground_photo.py already takes the twin's buildings (their
footprints are filled with ground) and, in the Netherlands, anything AHN measures more than 2 m above the terrain
(trees, vans: groundphoto.object_mask) out of the ground texture. Two kinds of overhead structure slipped through and
were drawn flat on the ground as a photo of their roof (EhvCentre, round 73: the station's solar-panel platform roof
and the bus station's canopies lay on the ground of the car and bike parks under them):

  * structures that are not buildings of the twin: roofs without walls (building=roof, carport, canopy), platform
    and bus-stop canopies, bridges and footbridges, covered car and bike parks, building parts that overhang;
  * where AHN has no terrain: under a roof AHN's DTM has a gap (no ground points), so DSM minus DTM was unknown
    (NaN) there and object_mask never saw the canopy.

This module finds both, generically for every twin and generated map:

  OSM (everywhere)   building=* (any value but no/proposed/demolished/...), building:part=*, man_made=canopy|bridge,
                     amenity=shelter, bridge=* areas, covered=yes areas (platforms, car parks, passages),
                     amenity=parking with parking=multi-storey|carports|rooftop, amenity=bicycle_parking with
                     bicycle_parking=shed|building, and highway/railway lines on a bridge or covered (bridge=*, covered=yes),
                     buffered to their width; never anything underground (location=underground, layer < 0, tunnel=*)
  height (NL)        AHN 0.5 m: where the DSM has a surface but the DTM has a gap, the surface stands more than
                     COVER_MIN_H above the twin's own ground (groundphoto.gap_cover_mask); not where the photo
                     is mostly green (a wood's crowns), and along the twin's footprints only wider than SLIVER_M
  decks              bridges and covered ways count only where they stand above the twin's ground: AHN's DSM in
                     the Netherlands, else a deck the twin draws, or a railway bridge with no road tunnel under it

and groundphoto.process_tile fills these areas with plain ground (groundphoto.fill_plain: the colour of the ground
around each covered area, the photo's own grain, blended into the photo at the edge) instead of the roof. The
material then draws the area's paving as it does elsewhere: asphalt where OSM says asphalt (tools/ground_surface.py),
else pavers or clinker by the fill's colour. Buildings of the twin keep their own fill; roads, sidewalks and kerbs lie
over the ground and are not changed.

    # into an export: ground_photo.py calls this (--no-covers: without)
    # baked levels (no rebake): fix the level's own tiles, extracted from its .uasset files, offline
    python tools/ground_covers.py EXPORT --extract CONTENT/Carla/Maps/Twins/<Name>/Textures --out DIR
    python tools/ground_covers.py EXPORT --baked DIR [--out DIR2] [--preview AREA.jpg --box x0,y0,x1,y1]
    # counts only (m2 per feature kind over the twin's ground tiles)
    python tools/ground_covers.py EXPORT --stats

EXPORT is a twin build folder (EXPORT/ue/manifest.json; EXPORT/ground_photo/ holds the caches). The OSM answer is
cached there as ground_covers_osm_<bbox>_<hash>.json; AHN's DSM and DTM per tile as ahn_<tag>.npz.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

GROW_M = 0.75               # covered areas grow by this (roof edges, the photo's lean against the outline)
BUILDING_SKIP = frozenset({"no", "proposed", "demolished", "razed", "destroyed", "construction", "disused:no"})
UNDERGROUND = frozenset({"underground", "underwater", "indoor"})
COVERED_NO = frozenset({"no", "partial", "booth"})
PARKING_COVERED = frozenset({"multi-storey", "carports", "rooftop", "sheds"})
BIKE_COVERED = frozenset({"shed", "building", "lockers"})
MAN_MADE = frozenset({"canopy", "bridge"})
# widths (m) of railway lines on a bridge or covered (one track; ground_surface.LINE_WIDTH has the highways)
RAIL_WIDTH = {"rail": 4.0, "light_rail": 3.6, "tram": 3.0, "subway": 4.0, "narrow_gauge": 3.0, "monorail": 2.5,
              "funicular": 3.0, "platform": 3.0}
SLIVER_M = 3.0              # an OSM building beside the twin's footprints counts where it is wider than this
DECK_SHARE = 0.2            # without a surface model: a bridge counts when the twin draws a deck over this share
WATER_KINDS = ("water", "water_still", "waterbed", "quay")   # the ground is cut out under them: never seen
UA = {"User-Agent": "twinmodel-ground-covers/0.1"}
OVERPASS = ("https://overpass-api.de/api/interpreter", "https://overpass.kumi.systems/api/interpreter",
            "https://overpass.openstreetmap.fr/api/interpreter")


def _layer(tags: dict) -> float:
    try:
        return float(str(tags.get("layer", "0")).split(";")[0])
    except ValueError:
        return 0.0


def underground(tags: dict) -> bool:
    """Below the ground: never seen in an aerial photo, so never a cover."""
    t = tags.get("tunnel")
    return (tags.get("location") in UNDERGROUND or _layer(tags) < 0 or (t is not None and t != "no")
            or tags.get("parking") == "underground" or tags.get("building") == "underground")


DECK_KINDS = ("bridge", "man_made:bridge")   # kinds (and line kinds starting so) that need height evidence


def is_deck(kind: str) -> bool:
    """A bridge or a covered way: its top may be the twin's ground itself (a station square over a road tunnel, the
    tracks over an underpass), so it is a cover only where something shows it stands above the twin's ground
    (cover_mask). Roofs, canopies, shelters and covered areas always are."""
    return kind in DECK_KINDS or kind.startswith(("bridge:", "covered:"))


def area_kind(tags: dict):
    """The cover kind of a closed way or multipolygon, or None (not over the ground)."""
    if underground(tags):
        return None
    b = tags.get("building")
    if b and b not in BUILDING_SKIP:
        return "building:" + b if b in ("roof", "carport", "canopy", "train_station", "transportation", "parking",
                                         "bridge", "shelter", "kiosk", "service") else "building"
    bp = tags.get("building:part")
    if bp and bp != "no":
        return "building:part"
    if tags.get("man_made") in MAN_MADE:
        return "man_made:" + tags["man_made"]
    if tags.get("amenity") == "shelter":
        return "shelter"
    br = tags.get("bridge")
    if br and br != "no":
        return "bridge"
    cov = tags.get("covered")
    if cov and cov not in COVERED_NO:
        return "covered"
    if tags.get("amenity") == "parking" and tags.get("parking") in PARKING_COVERED:
        return "parking:" + tags["parking"]
    if tags.get("amenity") == "bicycle_parking" and tags.get("bicycle_parking") in BIKE_COVERED:
        return "bicycle_parking:" + tags["bicycle_parking"]
    return None


def line_kind(tags: dict):
    """(kind, width m) of an open highway/railway way that runs over the ground (bridge or covered), or None."""
    if underground(tags):
        return None
    br, cov = tags.get("bridge"), tags.get("covered")
    on_bridge = br is not None and br != "no"
    covered = cov is not None and cov not in COVERED_NO
    if not (on_bridge or covered):
        return None
    import ground_surface
    w = None
    if tags.get("highway") and tags["highway"] not in ground_surface.LINE_SKIP:
        w = ground_surface._width(tags, tags["highway"])
    elif tags.get("railway") in RAIL_WIDTH:
        w = ground_surface._width(tags, "") or RAIL_WIDTH[tags["railway"]]
    elif tags.get("man_made") == "bridge" or tags.get("waterway"):
        return None
    if not w:
        return None
    return ("bridge" if on_bridge else "covered") + ":" + (tags.get("highway") or tags.get("railway")), w


def osm_query(bbox_swne) -> str:
    s, w, n, e = bbox_swne
    bb = f"{s},{w},{n},{e}"
    return f"""[out:json][timeout:180];
(
  way["building"]({bb});
  relation["building"]({bb});
  way["building:part"]({bb});
  relation["building:part"]({bb});
  way["man_made"~"^(canopy|bridge)$"]({bb});
  relation["man_made"="bridge"]({bb});
  way["amenity"="shelter"]({bb});
  way["bridge"]({bb});
  way["covered"]({bb});
  relation["covered"]({bb});
  way["amenity"="parking"]["parking"]({bb});
  relation["amenity"="parking"]["parking"]({bb});
  way["amenity"="bicycle_parking"]["bicycle_parking"]({bb});
  way["highway"]["tunnel"]({bb});
);
out body;
>;
out skel qt;
"""


def fetch_osm(bbox_swne, cache_dir: Path, retries: int = 2) -> dict:
    import requests
    q = osm_query(bbox_swne)
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    path = Path(cache_dir) / f"ground_covers_osm_{key}_{hashlib.sha1(q.encode()).hexdigest()[:8]}.json"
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
            print("ground covers overpass attempt %d (%s) failed: %s" % (attempt + 1, url, exc), flush=True)
            time.sleep(4 * (attempt + 1))
    raise RuntimeError(f"ground covers overpass failed: {last}")


def cover_shapes(data: dict, to_model) -> list:
    """[(shapely geometry in the model frame, kind)] of everything over the ground in an Overpass answer.
    ``to_model(lon, lat) -> (x, y)`` (arrays)."""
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

    out = []
    for w in ways.values():
        tags = w.get("tags") or {}
        if not tags:
            continue
        nd = w.get("nodes", [])
        closed = len(nd) > 3 and nd[0] == nd[-1]
        is_line = tags.get("area") == "no" or (("highway" in tags or "railway" in tags) and tags.get("area") != "yes"
                                                and "area:highway" not in tags and "building" not in tags)
        if closed and not is_line:
            kind = area_kind(tags)
            if kind:
                p = xy(w)
                if p is not None and len(p) >= 4:
                    g = Polygon(p).buffer(0)
                    if not g.is_empty:
                        out.append((g, kind))
            continue
        lk = line_kind(tags)
        if lk:
            p = xy(w)
            if p is not None:
                out.append((LineString(p).buffer(lk[1] / 2.0, cap_style=2), lk[0]))
        if tags.get("highway") and ((tags.get("tunnel") or "no") != "no" or
                                    (tags.get("covered") or "no") not in COVERED_NO):
            p = xy(w)        # a road under something (a tunnel, a covered road): kind "under", never a cover
            if p is not None:
                out.append((LineString(p).buffer(2.0), "under"))
    for r in (e for e in data["elements"] if e["type"] == "relation"):
        tags = r.get("tags") or {}
        kind = area_kind(tags)
        if not kind or tags.get("type") not in ("multipolygon", "building", None):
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
            out.append((g.buffer(0), kind))
    return out


def tile_cover(shapes, tile, tile_m, px, grow_m: float = GROW_M, kinds: bool = False, select=None):
    """Boolean cover mask of one tile (px x px, row 0 north) of the shapes whose kind passes ``select`` (default:
    all but "under"). With ``kinds``: also {kind: mask} (ungrown)."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    from shapely.geometry import box
    select = select or (lambda k: k != "under")
    x0, y1 = tile[0] * tile_m, (tile[1] + 1) * tile_m
    cell = box(x0 - grow_m - 1, y1 - tile_m - grow_m - 1, x0 + tile_m + grow_m + 1, y1 + grow_m + 1)
    tf = from_origin(x0, y1, tile_m / px, tile_m / px)
    here = [(g, k) for g, k in shapes if select(k) and g.intersects(cell)]
    todo = [(g.buffer(grow_m) if grow_m > 0 else g, k) for g, k in here]
    if not todo:
        return (np.zeros((px, px), bool), {}) if kinds else np.zeros((px, px), bool)
    m = rasterize([(g, 1) for g, _ in todo], out_shape=(px, px), transform=tf, fill=0, dtype="uint8").astype(bool)
    if not kinds:
        return m
    per = defaultdict(list)
    for g, k in here:
        per[k].append(g)
    return m, {k: rasterize([(g, 1) for g in gs], out_shape=(px, px), transform=tf, fill=0,
                            dtype="uint8").astype(bool) for k, gs in per.items()}


def mesh_height(man, out: Path, tile, tile_m, px, kinds, reduce=np.fmax) -> np.ndarray:
    """Height (model z, metres; NaN where none) of the twin's meshes of ``kinds`` on the tile grid (px x px, row 0
    north): each up-facing triangle interpolated over its pixels; ``reduce`` combines overlapping surfaces (the
    highest by default: what is seen from above)."""
    from twinmodel.export.ue import gltf_to_model, read_glb
    x0, y1 = tile[0] * tile_m, (tile[1] + 1) * tile_m
    res = tile_m / px
    z = np.full((px, px), np.nan, np.float32)
    for a in man["assets"]:
        if a["kind"] not in kinds:
            continue
        b = a.get("bbox_ue") or {}
        if b and (b["max"][0] / 100 < x0 - 1 or b["min"][0] / 100 > x0 + tile_m + 1 or
                  -b["min"][1] / 100 < y1 - tile_m - 1 or -b["max"][1] / 100 > y1 + 1):
            continue
        try:
            g = read_glb(out / a["file"])
        except Exception:  # noqa: BLE001
            continue
        p = gltf_to_model(g["positions"])
        tri = p[g["faces"].astype(np.int64)]
        u = np.column_stack([(tri[..., 0] - x0) / res, (y1 - tri[..., 1]) / res])      # (m, 6): cols then rows
        cx, cy = u[:, :3], u[:, 3:]
        den = (cy[:, 1] - cy[:, 2]) * (cx[:, 0] - cx[:, 2]) + (cx[:, 2] - cx[:, 1]) * (cy[:, 0] - cy[:, 2])
        ok = (np.abs(den) > 1e-9) & (cx.max(1) >= 0) & (cx.min(1) < px) & (cy.max(1) >= 0) & (cy.min(1) < px)
        for k in np.flatnonzero(ok):
            c0, c1 = max(int(np.floor(cx[k].min())), 0), min(int(np.ceil(cx[k].max())), px - 1)
            r0, r1 = max(int(np.floor(cy[k].min())), 0), min(int(np.ceil(cy[k].max())), px - 1)
            if c1 < c0 or r1 < r0:
                continue
            cc, rr = np.meshgrid(np.arange(c0, c1 + 1) + 0.5, np.arange(r0, r1 + 1) + 0.5)
            l0 = ((cy[k, 1] - cy[k, 2]) * (cc - cx[k, 2]) + (cx[k, 2] - cx[k, 1]) * (rr - cy[k, 2])) / den[k]
            l1 = ((cy[k, 2] - cy[k, 0]) * (cc - cx[k, 2]) + (cx[k, 0] - cx[k, 2]) * (rr - cy[k, 2])) / den[k]
            l2 = 1.0 - l0 - l1
            inside = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not inside.any():
                continue
            zz = (l0 * tri[k, 0, 2] + l1 * tri[k, 1, 2] + l2 * tri[k, 2, 2]).astype(np.float32)
            sub = z[r0:r1 + 1, c0:c1 + 1]
            sub[inside] = reduce(sub[inside], zz[inside])
    return z


def ahn_offset(dsm, dtm, ground_z) -> float:
    """AHN heights (NAP) minus the twin's model z, measured where AHN sees open terrain and the twin has ground."""
    ok = np.isfinite(dtm) & np.isfinite(ground_z) & np.isfinite(dsm) & (np.abs(dsm - dtm) < 0.3)
    return float(np.median(dtm[ok] - ground_z[ok])) if ok.sum() > 200 else 0.0


def beside_buildings(mask, building, px_m, grow_m: float = GROW_M):
    """``mask`` outside the twin's buildings, without the rim its growth leaves around them (an OSM outline of the
    same building is a little larger than the twin's): an opening as wide as the growth."""
    from scipy import ndimage
    m = np.asarray(mask, bool) & ~np.asarray(building, bool)
    k = int(round(grow_m / px_m))
    if k > 0 and m.any():
        m = ndimage.binary_opening(m, iterations=k)
    return m


# --------------------------------------------------------------------------- AHN (Netherlands): DSM and DTM apart

def fetch_ahn_tile(session, crs, tile, tile_m, shape):
    """AHN 0.5 m DSM and DTM (metres, NaN no data) on the tile grid: (dsm, dtm)."""
    import ground_photo as gp
    x0, y0, x1, y1 = gp._rd_bounds(crs, tile, tile_m, 2.0)
    dst_tf = gp.tile_transform(tile, tile_m, shape[0])
    out = []
    for cov in ("dsm_05m", "dtm_05m"):
        tif = gp._get(session, gp.AHN_WCS, [("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"),
                                            ("coverageId", cov), ("format", "image/tiff"),
                                            ("subset", "x(%.2f,%.2f)" % (x0, x1)), ("subset", "y(%.2f,%.2f)" % (y0, y1))])
        out.append(gp._warp(tif, shape, dst_tf, crs, bands=1)[0])
    return out[0], out[1]


def ahn_tile(cache: Path, session, crs, tile, tile_m, shape):
    """(dsm, dtm) of a tile, cached as cache/ahn_<tag>.npz."""
    tag = "%d_%d" % tuple(tile)
    p = Path(cache) / f"ahn_{tag}.npz"
    if p.exists():
        z = np.load(p)
        return z["dsm"], z["dtm"]
    dsm, dtm = fetch_ahn_tile(session, crs, tile, tile_m, shape)
    p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, dsm=dsm.astype(np.float32), dtm=dtm.astype(np.float32))
    return dsm, dtm


# --------------------------------------------------------------------------- one twin

def load_export(build: Path):
    build = Path(build)
    man = json.loads((build / "ue" / "manifest.json").read_text())
    return man, build / "ue", build / "ground_photo"


def osm_covers(man, cache: Path, data: dict | None = None) -> list:
    import ground_surface
    if data is None:
        data = fetch_osm(tuple(man["bbox_wgs84"]), cache)
    return cover_shapes(data, ground_surface.model_frame(man))


def tile_masks(man, out: Path, shapes, tile, tile_m, px, ahn=None, kinds=False, photo=None):
    """The tile's masks on the photo grid (booleans): ``building``, ``covered`` (roads, sidewalks, kerbs, water),
    ``osm`` (OSM covers: roofs always, decks where they stand above the twin's ground), ``gap`` (AHN: a surface over
    a gap in the terrain, above the twin's ground) and ``fill`` (what is filled), plus ``osm_kinds`` with
    ``kinds``. ``ahn``: (dsm, dtm) on any square grid (resampled), or None outside the Netherlands. ``photo``: the
    tile's photo (any size): terrain gaps that are mostly vegetation in it (a wood's crowns) are not covers."""
    import ground_photo as gp
    from twinmodel.export import groundphoto
    from shapely.geometry import box
    hpx = 500                                     # heights at 0.5 m
    bld = gp.building_raster(man, tile, tile_m, px)
    cov = gp.cover_raster(man, out, tile, tile_m, px, kinds=gp.COVER_KINDS + WATER_KINDS)
    res = {"building": bld, "covered": cov}
    # plain buildings and building parts are mostly the twin's own buildings with another outline (PLATEAU, 3DBAG,
    # Overture vs OSM): only what is wider than SLIVER_M beside the twin's footprints counts
    plain = tile_cover(shapes, tile, tile_m, px, select=lambda k: k in ("building", "building:part"))
    roof = tile_cover(shapes, tile, tile_m, px,
                      select=lambda k: k not in ("under", "building", "building:part") and not is_deck(k))
    deck = tile_cover(shapes, tile, tile_m, px, select=is_deck)
    above = None                                  # where something stands > COVER_MIN_H over the twin's ground
    gap = np.zeros((px, px), bool)
    gz = None
    if deck.any() or ahn is not None:
        gz = mesh_height(man, out, tile, tile_m, hpx, gp.KINDS)
    if ahn is not None:
        dsm, dtm = (groundphoto.resample(a, (hpx, hpx)) if a.shape[0] != hpx else a for a in ahn)
        off = ahn_offset(dsm, dtm, gz)
        base = np.where(np.isfinite(gz), gz + off, groundphoto._fill_nan(dtm))
        g = groundphoto.gap_cover_mask(dsm, dtm, tile_m / hpx, base=base)
        gap = groundphoto.resample(g.astype(np.float32), (px, px)) > 0.5
        if photo is not None:
            gap = groundphoto.drop_vegetation(gap, photo)
        above = groundphoto.resample(((np.nan_to_num(dsm, nan=-1e9) - base) > groundphoto.COVER_MIN_H)
                                     .astype(np.float32), (px, px)) > 0.5
    if deck.any():
        if above is None:          # no surface model: a deck counts where the twin draws its deck above the ground
            above = np.zeros((px, px), bool)
            top = mesh_height(man, out, tile, tile_m, hpx, gp.COVER_KINDS)
            high = (top - gz) > groundphoto.COVER_MIN_H
            x0, y1 = tile[0] * tile_m, (tile[1] + 1) * tile_m
            cell = box(x0, y1 - tile_m, x0 + tile_m, y1)
            unders = [g for g, k in shapes if k == "under" and g.intersects(cell)]
            for g, k in shapes:
                if not is_deck(k) or not g.intersects(cell):
                    continue
                fm = tile_cover([(g, k)], tile, tile_m, hpx, grow_m=0.0, select=is_deck)
                if not fm.any():
                    continue
                share = float(high[fm].mean())
                rail = ":" in k and k.split(":", 1)[1] in RAIL_WIDTH and not any(g.intersects(u) for u in unders)
                if share >= DECK_SHARE or rail:
                    above |= groundphoto.resample(fm.astype(np.float32), (px, px)) > 0.5
            above = ndimage_dilate(above, int(round(GROW_M / (tile_m / px))))
        deck &= above
    # AHN's terrain gaps reach a metre or two past the walls (and a roof's lean in the photo): next to the twin's
    # footprints only what is wider than SLIVER_M counts, away from them every gap (bus and platform canopies)
    near = ndimage_dilate(bld, int(round(SLIVER_M / (tile_m / px))))
    res["gap"] = (gap & ~near & ~bld) | (beside_buildings(gap, bld, tile_m / px, grow_m=SLIVER_M / 2.0) & near)
    if kinds:
        _, res["osm_kinds"] = tile_cover(shapes, tile, tile_m, px, kinds=True)
    res["osm"] = beside_buildings(roof | deck, bld, tile_m / px) | \
        beside_buildings(plain, bld, tile_m / px, grow_m=SLIVER_M / 2.0)
    # what is filled: the covers' seen ground (not the twin's buildings, roads, sidewalks, kerbs or water)
    res["fill"] = groundphoto.close_covers(res["osm"] | res["gap"], tile_m / px) & ~bld & ~cov
    inside = twin_box_mask(man, tile, tile_m, px)
    if inside is not None:          # outside its box the twin draws no buildings: there the photo stands in for them
        res["fill"] &= inside
    return res


def twin_box_mask(man, tile, tile_m, px):
    """Where the tile lies inside the twin's box (bbox_wgs84 in the model frame), or None when unknown."""
    bb = man.get("bbox_wgs84")
    if not bb or not man.get("geo_reference") or bb[0] == bb[2]:
        return None
    import ground_surface
    from shapely.geometry import Polygon
    s, w, n, e = bb
    k = np.linspace(0.0, 1.0, 21)
    lon = np.concatenate([w + (e - w) * k, np.full(21, e), e - (e - w) * k, np.full(21, w)])
    lat = np.concatenate([np.full(21, s), s + (n - s) * k, np.full(21, n), n - (n - s) * k])
    x, y = ground_surface.model_frame(man)(lon, lat)
    return tile_cover([(Polygon(np.column_stack([x, y])), "box")], tile, tile_m, px, grow_m=0.0,
                      select=lambda k: True)


def ndimage_dilate(mask, k):
    from scipy import ndimage
    return ndimage.binary_dilation(mask, iterations=k) if k > 0 and mask.any() else mask


def baked_tile_fix(img, masks, px_m, seed=0):
    """A baked level's ground tile (already filled and balanced) with the covers filled: (uint8 image, changed m2)."""
    from twinmodel.export import groundphoto
    over = masks["fill"]
    src = ~(masks["osm"] | masks["gap"] | over) & ~masks["building"] & ~masks["covered"]
    if not over.any():
        return np.asarray(img), 0.0
    out = groundphoto.fill_plain(np.asarray(img, np.float32), over, src, px_m, seed=seed)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8), float(over.sum()) * px_m * px_m


def jpeg_from_uasset(path: Path) -> bytes:
    """The JPEG an Unreal texture asset was imported from (UE keeps a JPEG source as the file's bytes)."""
    d = Path(path).read_bytes()
    i = d.find(b"\xff\xd8\xff")
    j = d.rfind(b"\xff\xd9")
    if i < 0 or j < i:
        raise ValueError("%s: no JPEG source in the asset" % path)
    return d[i:j + 2]


def extract(content_tex: Path, name: str, dest: Path, tags=None) -> dict:
    """Write each T_<Name>_ground_<tag>_d.uasset's JPEG source into dest as T_<Name>_ground_<tag>_d.jpg."""
    from PIL import Image
    dest.mkdir(parents=True, exist_ok=True)
    got = {}
    for p in sorted(Path(content_tex).glob(f"T_{name}_ground_*_d.uasset")):
        tag = p.name[len(f"T_{name}_ground_"):-len("_d.uasset")]
        if tags and tag not in tags:
            continue
        b = jpeg_from_uasset(p)
        f = dest / f"T_{name}_ground_{tag}_d.jpg"
        f.write_bytes(b)
        with Image.open(f) as im:
            im.verify()
        got[tag] = str(f)
    return got


def twin_stats(build: Path, ahn: bool = True, tags=None, photos=None) -> dict:
    """m2 of visible ground (not under the twin's buildings, roads, sidewalks or kerbs) under covers, per kind.
    ``photos``: a folder of the tiles' photos (default: the export's textures) for the vegetation test."""
    man, out, cache = load_export(build)
    import ground_photo as gp
    shapes = osm_covers(man, cache)
    tile_m = float(man["tile_m"])
    px = 1024
    px_m = tile_m / px
    import ground_surface
    tiles = sorted(t for t, _ in ground_surface.ground_tiles(man).values())      # the photo tiles
    use_ahn = ahn and gp.in_nl(man["bbox_wgs84"])
    session = None
    if use_ahn:
        import requests
        session = requests.Session()
    crs = gp.model_crs(man)
    per = defaultdict(float)
    tot = {"osm": 0.0, "gap": 0.0, "gap_only": 0.0, "any": 0.0, "tiles": 0}
    for t in tiles:
        tag = "%d_%d" % t
        if tags and tag not in tags:
            continue
        a = ahn_tile(cache, session, crs, t, tile_m, (1024, 1024)) if use_ahn else None
        f = Path(photos or out / "textures") / f"T_{man['name']}_ground_{tag}_d.jpg"
        ph = np.asarray(_small(f)) if f.exists() else None
        m = tile_masks(man, out, shapes, t, tile_m, px, a, kinds=True, photo=ph)
        a2 = px_m * px_m
        fill = m["fill"]
        for k, km in m["osm_kinds"].items():
            per[k] += float((km & m["osm"] & fill).sum()) * a2
        tot["osm"] += float((m["osm"] & fill).sum()) * a2
        tot["gap"] += float((m["gap"] & fill).sum()) * a2
        tot["gap_only"] += float((m["gap"] & ~m["osm"] & fill).sum()) * a2
        tot["any"] += float(fill.sum()) * a2
        tot["tiles"] += 1
    return {"name": man["name"], "ahn": use_ahn, "features": len(shapes),
            "m2": {k: round(v) for k, v in tot.items()},
            "m2_by_kind": {k: round(v) for k, v in sorted(per.items(), key=lambda kv: -kv[1])}}


def _small(path, n=1024):
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    with Image.open(path) as im:
        return im.convert("RGB").resize((n, n))


def fix_baked(build: Path, src: Path, dest: Path, ahn: bool = True, tags=None, quality: int = 95) -> dict:
    """Fill the covers in a baked level's extracted ground tiles (src/T_<Name>_ground_<tag>_d.jpg); writes the
    changed tiles into dest with changes.json (tag -> m2). Tiles without a visible cover are not written."""
    import ground_photo as gp
    man, out, cache = load_export(build)
    name, tile_m = man["name"], float(man["tile_m"])
    shapes = osm_covers(man, cache)
    use_ahn = ahn and gp.in_nl(man["bbox_wgs84"])
    session = None
    if use_ahn:
        import requests
        session = requests.Session()
    crs = gp.model_crs(man)
    dest.mkdir(parents=True, exist_ok=True)
    changes = {}
    for f in sorted(Path(src).glob(f"T_{name}_ground_*_d.jpg")):
        tag = f.name[len(f"T_{name}_ground_"):-len("_d.jpg")]
        if tags and tag not in tags:
            continue
        t = tuple(int(v) for v in tag.split("_"))
        img = gp._load_jpg(f)
        px = img.shape[0]
        a = ahn_tile(cache, session, crs, t, tile_m, (1024, 1024)) if use_ahn else None
        m = tile_masks(man, out, shapes, t, tile_m, px, a, photo=img[::4, ::4])
        new, m2 = baked_tile_fix(img, m, tile_m / px, seed=zlib.crc32(tag.encode()))
        if m2 <= 0.5:
            continue
        gp._save_jpg(dest / f.name, new, quality=quality)
        changes[tag] = round(m2, 1)
        print("%s %s: %.0f m2 of covers filled" % (name, tag, m2), flush=True)
    (dest / "changes.json").write_text(json.dumps({"name": name, "tiles": changes,
                                                   "m2": round(sum(changes.values()))}, indent=1))
    return changes


def area_image(build: Path, tiles_dir: Path, box, px_out: int = 1600, name=None, fallback=None) -> "np.ndarray":
    """A top-down image of the model-frame box (x0, y0, x1, y1, metres) from the ground tiles in tiles_dir
    (T_<Name>_ground_<tag>_d.jpg; for tiles not there, the folder ``fallback``, then the export's textures)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = None
    man, out, _ = load_export(build)
    name = name or man["name"]
    tile_m = float(man["tile_m"])
    x0, y0, x1, y1 = box
    res = (x1 - x0) / px_out
    h = int(round((y1 - y0) / res))
    canvas = np.zeros((h, px_out, 3), np.uint8)
    for tx in range(int(np.floor(x0 / tile_m)), int(np.floor((x1 - 1e-6) / tile_m)) + 1):
        for ty in range(int(np.floor(y0 / tile_m)), int(np.floor((y1 - 1e-6) / tile_m)) + 1):
            tag = "%d_%d" % (tx, ty)
            f = Path(tiles_dir) / f"T_{name}_ground_{tag}_d.jpg"
            if not f.exists() and fallback:
                f = Path(fallback) / f.name
            if not f.exists():
                f = out / "textures" / f"T_{name}_ground_{tag}_d.jpg"
            if not f.exists():
                continue
            im = Image.open(f).convert("RGB")
            n = im.size[0]
            # the part of the tile inside the box, in tile pixels (row 0 north)
            ax0, ax1 = max(x0, tx * tile_m), min(x1, (tx + 1) * tile_m)
            ay0, ay1 = max(y0, ty * tile_m), min(y1, (ty + 1) * tile_m)
            if ax1 <= ax0 or ay1 <= ay0:
                continue
            crop = im.crop((int((ax0 - tx * tile_m) / tile_m * n), int(((ty + 1) * tile_m - ay1) / tile_m * n),
                            int((ax1 - tx * tile_m) / tile_m * n), int(((ty + 1) * tile_m - ay0) / tile_m * n)))
            cw, ch = int(round((ax1 - ax0) / res)), int(round((ay1 - ay0) / res))
            cx, cy = int(round((ax0 - x0) / res)), int(round((y1 - ay1) / res))
            part = np.asarray(crop.resize((cw, ch), Image.LANCZOS))
            hh, ww = min(ch, h - cy), min(cw, px_out - cx)
            canvas[cy:cy + hh, cx:cx + ww] = part[:hh, :ww]
    return canvas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export", help="twin build folder (EXPORT/ue/manifest.json)")
    ap.add_argument("--stats", action="store_true", help="print the covered ground per kind (m2) as JSON")
    ap.add_argument("--extract", default=None, help="a level's Textures folder: write its ground tiles' JPEG "
                    "sources into --out")
    ap.add_argument("--baked", default=None, help="folder of a level's extracted ground tiles: fill their covers "
                    "into --out (only the changed tiles, plus changes.json); with --stats: their photos")
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="only these tiles, e.g. -1_0,-2_0")
    ap.add_argument("--no-ahn", action="store_true", help="OSM only (no AHN gaps in the Netherlands)")
    ap.add_argument("--preview", default=None, help="with --box: write a top-down JPEG of that box from --out's "
                    "tiles (or --baked's when no --out)")
    ap.add_argument("--box", default=None, help="x0,y0,x1,y1 in the model frame (metres)")
    args = ap.parse_args(argv)
    build = Path(args.export)
    tags = set(args.only.split(",")) if args.only else None
    man, _, _ = load_export(build)
    if args.extract:
        got = extract(Path(args.extract), man["name"], Path(args.out), tags)
        print("extracted %d tiles into %s" % (len(got), args.out))
    if args.stats:
        print(json.dumps(twin_stats(build, ahn=not args.no_ahn, tags=tags, photos=args.baked), indent=1))
    if args.baked and args.out:
        ch = fix_baked(build, Path(args.baked), Path(args.out), ahn=not args.no_ahn, tags=tags)
        print("%s: %d tiles changed, %.0f m2" % (man["name"], len(ch), sum(ch.values())))
    if args.preview and args.box:
        from PIL import Image
        box = tuple(float(v) for v in args.box.split(","))
        Image.fromarray(area_image(build, Path(args.out or args.baked), box,
                                   fallback=args.baked if args.out else None)).save(args.preview, quality=90)
        print("preview %s" % args.preview)
    return 0


if __name__ == "__main__":
    sys.exit(main())
