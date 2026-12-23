"""Red cycle paths in a twin's ``ue/`` export: painted into the surface meshes themselves, cut at the paths' edges.

Dutch cycle paths (fietspaden) are red asphalt. Until 2026-11-29 coupled-carla laid them at run time as overlay
strips (a 1 x 6 m red plank scaled to the path's width, turned to the main direction of each BGT polygon): on the
EhvCentre twin they lay as big flat slabs at wrong angles across the carriageway and, from a drone, as a jagged
staircase (twin_eindhoven / twin_drones, refilm45). Now the red is part of the level's own surface, as the brick
roads are (tools/road_paving.py):

* where: the real cycle paths (on the carriageway meshes only the OpenDRIVE's biking lanes). In the Netherlands the BGT's ``wegdeel`` with function ``fietspad`` and a closed
  surface (``gesloten verharding``: asphalt; tiled paths stay as they are), fetched from PDOK's OGC API and cached
  in ``ue/bgt_cycle.json``; everywhere the OpenDRIVE's own ``biking`` lanes (twinmodel.xodrlanes); never on the
  OpenDRIVE's car lanes (driving, parking, bidirectional): where the twin's carriageway is wider than the real one
  the car lanes win;
* how: every surface mesh (road, parking, sidewalk, island, median, verge, ground, ground plane) is cut along the
  outline: triangles inside become a red piece (its own asset, kind and semantic of the mesh it came from, texture
  ``paving_red_asphalt`` from tools/paving_textures.py, metric UVs), triangles across the edge are split (heights,
  normals and the original UVs interpolated in the triangle), the rest keeps its mesh and material. Nothing is laid
  on top: the red is exactly as smooth and as high as the surface it replaces.

The OpenDRIVE header then says ``<userData code="twinPaving" value="...,red_asphalt"/>`` (``--xodr IN OUT``), and a
simulator that would lay its own red overlays (coupled-carla streetlook) leaves them out.

Regions: red paths in RED_REGIONS (the Netherlands); elsewhere the tool does nothing (Spanish, Japanese, Swiss,
Finnish and US cycle lanes are painted lines or plain asphalt). Run after tools/road_paving.py and
tools/ground_photo.py (it splits their meshes and keeps their UVs); re-running restores from ``cycle_backup/``.

    python tools/cycle_paths.py <build>/ue [--region NL] [--xodr XODR] [--xodr-out OUT] [--no-footway-tiles]
                                [--restore]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import paving_textures  # noqa: E402
from twinmodel import xodrlanes  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb, write_glb  # noqa: E402

BACKUP = "cycle_backup"
STYLE = "red_asphalt"
KEY = f"paving_{STYLE}"
RED_REGIONS = {"NL"}
TARGET_KINDS = ("drivable", "parking", "sidewalk", "island", "median", "verge", "ground", "groundplane")
CAR_LANES = ("driving", "parking", "bidirectional", "entry", "exit", "onRamp", "offRamp", "connectingRamp")
MIN_FLAT = 0.5          # |normal z| below this: a kerb face or a wall, never painted
MIN_PIECE_M2 = 0.02     # a side of a cut smaller than this (and than MIN_PIECE_FRAC of its triangle) is not cut off
MIN_PIECE_FRAC = 0.02   # (the whole triangle goes to the other side: no sliver, and never a hole)
SNAP_M = 0.005          # ... and only when it is no thicker than this (2 x area / perimeter: a triangle's inradius, a
                        # strip's width). A long thin triangle's tip is under 2 % of it and went whole to the other side:
                        # red spikes 0.2 m out of the path, ground slivers 1 m into it, the 0.12 m edge band left out of
                        # long terrain triangles -> gaps (tiles80, TUeCampusWin 2026-12-23)
MIN_TRI_M2 = 1e-7       # triangles of a cut piece below this are degenerate (zero area) and left out
# Leaner cuts (tiles80, real74 2026-12-23: EhvCity's tiles step grew its 3236 re-cut meshes from 6.1M to 18.0M
# triangles and added 18.7M in pieces, 2.15x the twin, while its frame rate and video memory are the problem). The BGT
# draws its arcs at centimetre steps (EhvCity: median segment 1-3 cm, 1.4M cycle path + 6.7M footway vertices), and a
# cut's triangles follow its outline vertex by vertex; every pass then re-cut the small triangles of the pass before.
BGT_SIMPLIFY_M = 0.01   # BGT outlines simplified by this much (far below the BGT's own accuracy) in the model frame
MERGE_Z_M = 5e-4        # coplanar merge: a triangle joins a group when its corners are this close to the group's plane,
MERGE_UV = 5e-4         # its uvs to the group's uv map
MERGE_N = 1e-3          # and its normals to the group's normal map (the cut meshes went through float32 in between)
MERGE_SIMPLIFY_M = 3e-4  # collinear outline points (cut crossings of older edges) within this are dropped
TILE_M = paving_textures.TILE_M
BGT_API = "https://api.pdok.nl/kadaster/bgt/ogc/v1/collections/wegdeel/items"
BGT_CREDIT = "BGT via PDOK (CC BY 4.0)"
PROVENANCE = "red cycle paths: BGT fietspad / OpenDRIVE biking lanes, procedural red asphalt (tools/cycle_paths.py)"


# --------------------------------------------------------------------------- where

def _model_proj(man: dict) -> str:
    return re.sub(r"\s*\+geoidgrids=\S+|\s*\+vunits=\S+", "", man["geo_reference"])


def simplify_rings(rings, tol=None):
    """A polygon's rings (model metres) simplified by BGT_SIMPLIFY_M: the BGT's centimetre arc steps would each become
    a triangle corner in every mesh the outline cuts. Rings that do not make a valid polygon are returned as they are."""
    import shapely
    from shapely.geometry import Polygon
    tol = BGT_SIMPLIFY_M if tol is None else tol
    try:
        p = Polygon(rings[0], rings[1:])
        q = shapely.simplify(p, tol, preserve_topology=True)
    except Exception:  # noqa: BLE001
        return rings
    if q.is_empty or q.geom_type != "Polygon" or not q.is_valid and p.is_valid:
        return rings
    return [list(q.exterior.coords)] + [list(r.coords) for r in q.interiors]


def fetch_bgt(man: dict, cache: Path, log=print, timeout=120, functie: str = "fietspad",
              surface: str = "gesloten verharding", with_plus: bool = False):
    """The BGT's road parts of one function and surface over the twin's box (default: the closed-surface cycle
    paths): [ring, ...] in the model frame (cached). With ``with_plus`` also each polygon's finer surface
    (``plus_fysiek_voorkomen``: "gebakken klinkers", "tegels", ..., or None): (rings, plus)."""
    data = json.loads(cache.read_text()) if cache.exists() else None
    if data is not None and with_plus and data.get("version", 1) < 2:
        data = None             # an older cache without the finer surface: fetch again
    if data is None:
        import requests
        from pyproj import Transformer
        s, w, n, e = man["bbox_wgs84"]
        params = {"f": "json", "bbox": f"{w},{s},{e},{n}", "limit": 1000, "crs": "http://www.opengis.net/def/crs/EPSG/0/28992",
                  "filter": f"eind_registratie IS NULL AND functie = '{functie}'", "filter-lang": "cql2-text"}
        url, feats = BGT_API, []
        while url:
            for attempt in range(4):
                try:
                    r = requests.get(url, params=params, timeout=timeout,
                                     headers={"User-Agent": "twinmodel-cycle-paths/0.1"})
                    r.raise_for_status()
                    page = r.json()
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(5 * (attempt + 1))
            feats += page.get("features", [])
            url = next((lk["href"] for lk in page.get("links", []) if lk.get("rel") == "next"), None)
            params = None
        to_ll = Transformer.from_crs("EPSG:28992", "EPSG:4326", always_xy=True)
        rings, plus = [], []
        for f in feats:
            p, g = f.get("properties") or {}, f.get("geometry")
            if g is None or (p.get("relatieve_hoogteligging") or 0) != 0:
                continue
            if (p.get("fysiek_voorkomen") or "") != surface:
                continue
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]] \
                if g["type"] == "Polygon" else []
            for poly in polys:
                out = []
                for ring in poly:
                    lon, lat = to_ll.transform([c[0] for c in ring], [c[1] for c in ring])
                    out.append([[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)])
                rings.append(out)
                plus.append(p.get("plus_fysiek_voorkomen") or None)
        data = {"version": 2, "fetched": time.strftime("%Y-%m-%d"), "source": BGT_CREDIT, "polygons": rings,
                "plus": plus}
        cache.write_text(json.dumps(data, separators=(",", ":")))
        log(f"cycle paths: BGT {len(rings)} {functie} polygons ({surface}) fetched")
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", _model_proj(man), always_xy=True)
    out = []
    for poly in data["polygons"]:
        rr = []
        for ring in poly:
            xs, ys = tr.transform([c[0] for c in ring], [c[1] for c in ring])
            rr.append(list(zip(xs, ys)))
        out.append(simplify_rings(rr))
    if with_plus:
        return out, list(data.get("plus") or [None] * len(out))
    return out


CARRIAGEWAY_KINDS = ("drivable", "parking")
CROSSING_PAINT_KINDS = CARRIAGEWAY_KINDS + ("crossing",)   # a zebra crossing's mesh over the band takes the
                                                          # red too: left out it cut notches into it (j2179)

# The footway beside a Dutch cycle path (cycle77, 2026-12-12): the ground beyond the red was plain grey, with no
# edge between path and footway, so walkers seemed to share the path and a sign standing on the real verge looked
# mid-walkway (Pavlo's review of twin_eindhoven; signals77: the E1 sign is 0.3 m past the red's outer edge). Now a
# light concrete edge band (opsluitband) runs along every edge of the red that is not a car lane, cut into the
# surface meshes like the red (never on the carriageway meshes). The BGT's tiled footways (wegdeel voetpad, open
# verharding) are painted as 30 x 30 cm footway tiles too (default in FOOTWAY_TILE_REGIONS; --no-footway-tiles).
BAND_M = 0.12           # edge band width (an opsluitband is 10-12 cm)
FOOT_KINDS = ("sidewalk", "island", "verge", "ground", "groundplane")
FOOT_STYLE, BAND_STYLE = "tiles", "concrete_band"
# Footway tiles are on by default where the data says which footways are tiled: the Dutch BGT (wegdeel voetpad,
# fysiek voorkomen "open verharding" = tiles or bricks; "gesloten verharding" = asphalt or concrete, left as it is).
# Pavlo, 2026-12-22 ("Turn them on"), once tiles80 had closed their cut-edge gaps. --no-footway-tiles: off.
FOOTWAY_TILE_REGIONS = {"NL"}
FOOT_SURFACE = "open verharding"
# The BGT's finer surface of a tiled footway (plus_fysiek_voorkomen) picks its paving: brick footways (gebakken
# klinkers: Delft's are 57 % of its tiled footway area) get the clinker paving of the brick streets (road_paving),
# concrete paving blocks the grey pavers; tiles, decorative paving (sierbestrating) and footways without a finer value
# (Eindhoven records none) the 30 x 30 cm tiles. (tiles80, 2026-12-22)
FOOT_STYLE_OF_PLUS = {"gebakken klinkers": "clinker", "betonstraatstenen": "pavers"}
FOOT_SUFFIX = {"tiles": "fw", "clinker": "fwk", "pavers": "fwp"}
# The rest of a Dutch twin's pavements (net80, 2026-12-23): where the BGT has no tiled footway under the twin's
# pavement (it lies on a yard (erf), a paved verge (berm), a pedestrian area or the BGT's own carriageway: EhvCentre's
# Augustijnendreef and the ehv_follow corner), the pavement kept the level's generic checkerboard sidewalk next to
# the new tiles. A plain 30 x 30 cm grey tile is what a Dutch pavement looks like, so in DEFAULT_TILE_REGIONS every
# sidewalk / island / median surface left over after the red, the edge band and the BGT's footways gets the tiles.
DEFAULT_TILE_REGIONS = {"NL"}
DEFAULT_TILE_KINDS = ("sidewalk", "island", "median")
# Cycle crossings (net80, real74 2026-12-23, EhvCentre ehv_follow_4s): a Dutch cycle path with priority carries on
# across a side street's mouth (the BGT's fietspad band runs on over the carriageway), but the twin raised the path
# up to the street's kerb, ended it there with a square 15 cm kerb face and left its crossing plain road. A crossing
# is a part of the BGT band under the OpenDRIVE's car lanes that the band continues from on two sides or more (a BGT
# path that runs along the road into a misplaced twin carriageway touches it on one side only: the red spill of
# twin_eindhoven 2026-11-29 stays out). The crossing and the band within RAMP_M of it are painted red on the
# carriageway, and the raised surfaces within RAMP_M of the crossing ramp down to it, flush at its edge.
CROSS_MIN_M2 = 1.0          # smaller parts of the band under a car lane: slivers, not crossings
CROSS_MAX_M2 = 150.0        # larger: a band along a road under a too wide twin lane, not a mouth
CROSS_TOUCH_M2 = 0.3        # the band beyond a crossing counts as a side when this much of it is within 0.3 m
MOUTH_M = 15.0              # a crossing lies at a junction's mouth: this near a junction's lanes or a road's end
CROSS_ANGLE = 45.0          # and runs across the road: its long axis at least this many degrees off the lane's
CROSS_SPILL_M = 6.0         # the band on the carriageway beside a crossing but off the car lanes (a junction corner's
                            # asphalt) is red too this far from it: cut at RAMP_M, its red ended mid-band in a notch
KERB_EDGE_M = 0.2           # a kerb across a crossing's band drops within this of the band's edge (its own vertices)
RAMP_M = 1.5                # the raised cycle path ramps down over this length ...
FLUSH_M = 0.5               # ... after lying flush with the road this far from the crossing (the kerb line's offset)                # the raised path, kerb and pavement ramp down to the crossing over this distance
RAMP_KINDS = ("sidewalk", "island", "median", "verge", "ground", "groundplane", "curb", "riser")
RAMP_DZ = (0.03, 0.40)      # only vertices this high above the road beside them ramp (kerb height, never walls)
CARRIAGE_Z_KINDS = ("drivable", "parking", "crossing")
# every mesh kind the step may cut or change (paving_in_place splits the export into tile blocks by these: each such
# mesh in one block only, else a crossing's red is cut once per block and its pieces listed thrice; tiles80 2026-12-23)
CUT_KINDS = tuple(sorted(set(TARGET_KINDS) | set(FOOT_KINDS) | set(CROSSING_PAINT_KINDS) | set(RAMP_KINDS)
                         | set(CARRIAGE_Z_KINDS)))


def foot_style(plus) -> str:
    return FOOT_STYLE_OF_PLUS.get((plus or "").strip().lower(), FOOT_STYLE)
FOOT_KEY, BAND_KEY = f"paving_{FOOT_STYLE}", f"paving_{BAND_STYLE}"


def footway_regions(walk_polys, red, xodr=None):
    """(edge band, footway tiles) to paint beside the red region: the band BAND_M wide along the red's edges, the
    tiles on the BGT footways beyond it; neither on the OpenDRIVE's car lanes. Either may be None."""
    band, by = footway_regions_by_style({FOOT_STYLE: walk_polys or []}, red, xodr)
    return band, by.get(FOOT_STYLE)


def footway_regions_by_style(groups, red, xodr=None):
    """(edge band, {style: footway region}) for footway polygons grouped by paving style (see footway_regions)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    walk_polys = [r for g in groups.values() for r in g]
    no_red = red is None or red.is_empty
    if no_red and not walk_polys:
        return None, {}
    cars = None
    if xodr:
        road_list = xodrlanes.roads(xodr)
        if road_list is not None:
            cars = xodrlanes.lane_union(xodr, CAR_LANES, road_list=road_list)
    if no_red:
        halo, band = None, None
    else:
        halo = red.buffer(BAND_M, join_style=2)
        band = halo.difference(red)
    cb = cars.buffer(0.02) if cars is not None and not cars.is_empty else None
    if band is not None and cb is not None:
        band = band.difference(cb)
    band = band.buffer(0) if band is not None and not band.is_empty else None
    out = {}
    for style, polys in groups.items():
        walk = []
        for rings in polys or []:
            try:
                p = Polygon(rings[0], rings[1:]).buffer(0)
            except Exception:  # noqa: BLE001
                continue
            if not p.is_empty and p.area > 0.5:
                walk.append(p)
        if not walk:
            continue
        foot = unary_union(walk)
        foot = foot.difference(halo) if halo is not None else foot
        foot = foot.difference(cb) if cb is not None else foot
        foot = foot.buffer(0)
        if not foot.is_empty:
            out[style] = foot
    return band, out


def _paint_pass(ue, man, region, kinds, key, style, suffix, log, extra=None):
    """Cut every surface mesh of `kinds` along `region` and give the pieces inside their own asset with texture `key`
    (as the red is painted). Returns (new assets, m2 by kind)."""
    import shapely
    if region is None or region.is_empty:
        return [], {}
    shapely.prepare(region)
    rx0, ry0, rx1, ry1 = region.bounds
    new_assets, area = [], {}
    for a in [a for a in man["assets"] if a["kind"] in kinds and not a.get("cycle_path")]:
        bb = a.get("bbox_ue") or {}
        if bb:
            x0, x1 = bb["min"][0] / 100.0, bb["max"][0] / 100.0
            y0, y1 = -bb["max"][1] / 100.0, -bb["min"][1] / 100.0
            if x1 < rx0 or x0 > rx1 or y1 < ry0 or y0 > ry1 or not region.intersects(shapely.box(x0, y0, x1, y1)):
                continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if len(f) == 0:
            continue
        v = gltf_to_model(g["positions"].astype(float))
        nrm = gltf_to_model(g["normals"].astype(float))
        uv = g["uvs"].astype(float)
        loc = local_region(region, v)
        if loc is None:
            continue
        rest, part, m2 = split_mesh(v, nrm, uv, f, loc, prepared=True)
        if len(part[2]) == 0:
            continue
        _backup(ue, a["file"])
        asset = f"{a['asset']}_{suffix}"
        rel = f"meshes/cycle/{asset}.glb"
        (ue / rel).parent.mkdir(parents=True, exist_ok=True)
        bbox = write_glb(ue / rel, asset, part[0], part[1], paving_textures.tile_uv(part[0])[0], part[2], key)
        new_assets.append({"file": rel, "asset": asset, "layer": a.get("layer", 0), "kind": a["kind"],
                           "material": a.get("material", "road"), "semantic": a.get("semantic", "Sidewalk"),
                           "tile": list(a.get("tile", [0, 0])), "vertices": int(len(part[0])),
                           "triangles": int(len(part[2])), "bbox_ue": bbox, "texture": key, "surface": style,
                           "cycle_path": True, **(extra or {}), "provenance": PROVENANCE})
        rv, rn, ruv, rf = rest
        if len(rf) == 0:
            rv, rn, ruv, rf = v[:1].repeat(3, 0), nrm[:1].repeat(3, 0), uv[:1].repeat(3, 0), np.array([[0, 1, 2]])
        tmp = ue / (a["file"] + ".tmp")
        bbox = write_glb(tmp, a["asset"], rv, rn, ruv, rf, g["material"])
        tmp.replace(ue / a["file"])
        a.update(vertices=int(len(rv)), triangles=int(len(rf)), bbox_ue=bbox)
        area[a["kind"]] = area.get(a["kind"], 0.0) + m2
    return new_assets, area


def red_region(bgt_polys, xodr=None, log=print, carriageway=False):
    """The area painted red: the BGT cycle paths and the OpenDRIVE's biking lanes, without its car lanes. With
    ``carriageway`` the area painted on the twin's carriageway meshes (drivable, parking): the biking lanes only. The
    BGT's real paths and the twin's roads (from OSM, refined to the photo) do not line up to the decimetre, and where a
    BGT path ran into the twin's carriageway (cycle crossings over side streets, junction mouths not covered by a car
    lane polygon) it spilled red onto the road (twin_eindhoven 18-20 s, 2026-11-29)."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    parts = []
    if not carriageway:
        for rings in bgt_polys or []:
            try:
                p = Polygon(rings[0], rings[1:]).buffer(0)
            except Exception:  # noqa: BLE001
                continue
            if not p.is_empty and p.area > 0.5:
                parts.append(p)
    road_list = xodrlanes.roads(xodr) if xodr else None
    n_bike = 0
    if road_list is not None:
        bike = [ln.polygon for ln in xodrlanes.lanes(xodr, {"biking"}, road_list=road_list)
                if not ln.polygon.is_empty and ln.polygon.area > 0.2]
        n_bike = len(bike)
        parts += bike
    if not parts:
        return None, {"bgt": 0, "biking_lanes": n_bike}
    red = unary_union(parts)
    if road_list is not None:
        cars = xodrlanes.lane_union(xodr, CAR_LANES, road_list=road_list)
        if cars is not None and not cars.is_empty:
            red = red.difference(cars.buffer(0.02))
    red = red.buffer(0)
    if red.is_empty:
        return None, {"bgt": len(parts) - n_bike, "biking_lanes": n_bike}
    log(f"cycle paths{' (carriageway)' if carriageway else ''}: {len(parts) - n_bike} BGT polygons, {n_bike} OpenDRIVE "
        f"biking lanes: {red.area:.0f} m2")
    return red, {"bgt": len(parts) - n_bike, "biking_lanes": n_bike, "area_m2": round(red.area, 1)}


# --------------------------------------------------------------------------- how

def _bary(p, a, b, c):
    """Barycentric weights (N, 3) of 2D points p (N, 2) in triangle a, b, c (each (2,))."""
    v0, v1 = b - a, c - a
    v2 = p - a
    d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
    den = d00 * d11 - d01 * d01
    if abs(den) < 1e-12:
        return np.tile([1.0, 0.0, 0.0], (len(p), 1))
    d20, d21 = v2 @ v0, v2 @ v1
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    return np.column_stack([1.0 - v - w, v, w])


def _polygons(geom):
    """The polygons of any shapely result (a polygon, a multi-polygon or a collection, nested or not)."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _polygons(g)]
    return []


def _area(geom):
    return float(sum(p.area for p in _polygons(geom)))


def _triangles(geom):
    """Triangles [(3, 2) arrays] covering a polygonal shapely geometry (constrained Delaunay). Every polygon of it is
    covered, however small: dropping the small ones left holes along the cut (tiles80, below); only zero-area
    triangles (collinear corners) are left out."""
    import shapely
    out = []
    for poly in _polygons(geom):
        if poly.area <= MIN_TRI_M2:
            continue
        if not poly.is_valid:
            poly = shapely.make_valid(poly)
            out += _triangles(poly) if poly.geom_type != "Polygon" else _triangles_one(poly)
            continue
        out += _triangles_one(poly)
    return out


def _triangles_one(poly):
    import shapely
    out = []
    for t in shapely.constrained_delaunay_triangles(poly).geoms:
        co = np.asarray(t.exterior.coords)[:3]
        if len(co) == 3 and 0.5 * abs((co[1, 0] - co[0, 0]) * (co[2, 1] - co[0, 1])
                                     - (co[1, 1] - co[0, 1]) * (co[2, 0] - co[0, 0])) > MIN_TRI_M2:
            out.append(co)
    return out


def _side(inter_m2, diff_m2, tri_m2):
    """Where a triangle across the outline goes: "red" or "rest" whole (the other side is a negligible sliver), or
    "split". A sliver is below MIN_PIECE_M2 and below MIN_PIECE_FRAC of the triangle; until tiles80 (2026-12-22) the
    pieces below MIN_PIECE_M2 were dropped from BOTH sides, and since each pass re-cuts the small triangles of the pass
    before along the same edge (red, then its edge band, then the footway tiles), rows of them vanished: black
    sawtooth slits along the red's edge band and the tiles (floor79's A/B, EhvCentre 43 slits in 50 x 50 m)."""
    small = min(MIN_PIECE_M2, MIN_PIECE_FRAC * tri_m2)
    if inter_m2 < small or diff_m2 < small:
        return "red" if inter_m2 >= diff_m2 else "rest"
    return "split"



def _thickness(geom):
    """How thick the small side of a cut is (m, 2 x area / perimeter of its thickest polygon): what leaving it to the
    other side would show. A 1 mm sliver along the outline is invisible; a tip 2 cm wide or a 0.12 m band is not."""
    return max((2.0 * p.area / p.length for p in _polygons(geom) if p.length > 0), default=0.0)


def local_region(region, v, margin=1.0):
    """The region clipped to the box of the vertices v (model metres) plus a margin, prepared: what a mesh is cut
    against. A city's region (EhvCity: the band along 2,266 cycle paths) is one huge multipolygon, and every
    triangle across its outline was intersected with all of it (the band pass ran at ~4 meshes/min); the clip gives
    the same cut, as no triangle of the mesh reaches the box's edge."""
    import shapely
    x0, y0 = v[:, 0].min() - margin, v[:, 1].min() - margin
    x1, y1 = v[:, 0].max() + margin, v[:, 1].max() + margin
    loc = shapely.clip_by_rect(region, x0, y0, x1, y1)
    if loc.is_empty:
        return None
    if not loc.is_valid:
        loc = loc.buffer(0)
    shapely.prepare(loc)
    return loc

def split_mesh(v, n, uv, f, red, prepared=None, merge=True):
    """Cut a mesh (model-space vertices v, normals n, uvs, faces f) along the red region.
    Returns ((v, n, uv, f) of the rest, (v, n, f) of the red part, red m2): flat triangles inside go red, those across
    the outline are split, steep ones (kerb faces) stay."""
    import shapely
    if prepared is None:
        shapely.prepare(red)
    tri = v[f]                                           # (F, 3, 3)
    fn = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    ln = np.linalg.norm(fn, axis=1)
    nz = np.abs(fn[:, 2]) / np.maximum(ln, 1e-12)
    flat = (nz >= MIN_FLAT) & (ln > 1e-9)
    polys = shapely.polygons(tri[:, :, :2])
    hit = np.zeros(len(f), bool)
    hit[flat] = shapely.intersects(polys[flat], red)
    inside = np.zeros(len(f), bool)
    inside[hit] = shapely.covered_by(polys[hit], red)
    across = hit & ~inside
    keep_f = ~hit                                         # untouched
    rest_v, rest_n, rest_uv, rest_f = [], [], [], []
    red_v, red_n, red_f = [], [], []
    red_area = 0.0

    def emit(vs, ns, fs, uvs=None, bucket="rest"):
        if bucket == "rest":
            base = sum(len(x) for x in rest_v)
            rest_v.append(vs); rest_n.append(ns); rest_uv.append(uvs); rest_f.append(fs + base)
        else:
            base = sum(len(x) for x in red_v)
            red_v.append(vs); red_n.append(ns); red_f.append(fs + base)
    # the untouched triangles: the original vertices they use
    if keep_f.any():
        ff = f[keep_f]
        used, inv = np.unique(ff.reshape(-1), return_inverse=True)
        emit(v[used], n[used], inv.reshape(-1, 3), uv[used], "rest")
    if inside.any():
        ff = f[inside]
        used, inv = np.unique(ff.reshape(-1), return_inverse=True)
        emit(v[used], n[used], inv.reshape(-1, 3), None, "red")
        t = v[ff]
        red_area += float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())
    whole_red, whole_rest = [], []
    for i in np.nonzero(across)[0]:
        ids = f[i]
        a, b, c = v[ids[0]], v[ids[1]], v[ids[2]]
        tp = polys[i]
        gi, gd = tp.intersection(red), tp.difference(red)
        side = _side(_area(gi), _area(gd), tp.area)
        if side != "split":
            if _thickness(gd if side == "red" else gi) > SNAP_M:
                side = "split"
        if side != "split":
            (whole_red if side == "red" else whole_rest).append(i)
            continue
        for bucket, geom in (("red", gi), ("rest", gd)):
            for co in _triangles(geom):
                w = _bary(co, a[:2], b[:2], c[:2])
                vs = w @ v[ids]
                ns = w @ n[ids]
                ns /= np.maximum(np.linalg.norm(ns, axis=1, keepdims=True), 1e-9)
                # keep the source winding: orient the piece like the source triangle (CCW seen from its normal)
                pn = np.cross(vs[1] - vs[0], vs[2] - vs[0])
                order = np.array([0, 1, 2]) if pn @ fn[i] >= 0 else np.array([0, 2, 1])
                fs = order.reshape(1, 3)
                if bucket == "red":
                    emit(vs, ns, fs, None, "red")
                    red_area += 0.5 * float(np.linalg.norm(pn))
                else:
                    emit(vs, ns, fs, w @ uv[ids], "rest")
    if whole_rest:
        ff = f[whole_rest]
        used, inv = np.unique(ff.reshape(-1), return_inverse=True)
        emit(v[used], n[used], inv.reshape(-1, 3), uv[used], "rest")
    if whole_red:
        ff = f[whole_red]
        used, inv = np.unique(ff.reshape(-1), return_inverse=True)
        emit(v[used], n[used], inv.reshape(-1, 3), None, "red")
        t = v[ff]
        red_area += float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())

    def cat(lst, w):
        return np.concatenate(lst) if lst else np.zeros((0, w))
    rest = (cat(rest_v, 3), cat(rest_n, 3), cat(rest_uv, 2), cat(rest_f, 3).astype(np.int64))
    redp = (cat(red_v, 3), cat(red_n, 3), cat(red_f, 3).astype(np.int64))
    if merge and across.any():
        rest = merge_coplanar(*rest)
        rv, rn, _, rf = merge_coplanar(redp[0], redp[1], np.zeros((len(redp[0]), 2)), redp[2])
        redp = (rv, rn, rf)
        if len(rf):
            t = rv[rf]
            red_area = float(0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum())
    return rest, redp, red_area


def merge_coplanar(v, n, uv, f, ztol=None, uvtol=None, ntol=None, simplify=None):
    """Fewer triangles for the same surface: flat triangles that share a corner and lie in one plane with one uv map
    and one normal map are joined, their outline simplified by MERGE_SIMPLIFY_M (the collinear points where a cut
    crossed older edges) and triangulated again (constrained Delaunay); position, uv and normal of every new corner
    come from the group's maps, so the surface, its texture and its shading stay as they were. A group is checked
    against its largest triangle's maps and kept only when its area comes out the same; steep triangles (kerb faces,
    walls) are never touched. -> (v, n, uv, f)"""
    import shapely
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    ztol = MERGE_Z_M if ztol is None else ztol
    uvtol = MERGE_UV if uvtol is None else uvtol
    ntol = MERGE_N if ntol is None else ntol
    if simplify is None:
        # only the points float32 cannot tell apart (2 ulp of the coordinates: the glb between passes): a corner the
        # cut put there stays, else the piece beside it keeps it and a hairline opens between them (0.3 mm at most)
        m = float(np.abs(v[:, :2]).max()) if len(v) else 1.0
        simplify = min(MERGE_SIMPLIFY_M, 2.0 * 2.0 ** (np.floor(np.log2(max(m, 1.0))) - 23))
    F = len(f)
    if F < 3:
        return v, n, uv, f
    t = v[f]
    t2 = t[:, :, :2]
    d1, d2 = t2[:, 1] - t2[:, 0], t2[:, 2] - t2[:, 0]
    a2 = 0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])                   # plan area
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(fn, axis=1)
    flat = (np.abs(fn[:, 2]) >= MIN_FLAT * np.maximum(ln, 1e-12)) & (a2 > MIN_TRI_M2)
    vals = np.concatenate([t[:, :, 2:3], uv[f], n[f]], axis=2)                    # (F, 3, 6): z, u, v, nx, ny, nz
    A = np.concatenate([t2, np.ones((F, 3, 1))], axis=2)
    C = np.zeros((F, 3, 6))
    good = flat & (np.abs(np.linalg.det(A)) > 1e-12)
    C[good] = np.linalg.solve(A[good], vals[good])                                # affine maps (x, y, 1) -> vals
    tol = np.array([ztol, uvtol, uvtol, ntol, ntol, ntol])

    def fits(maps_of, tri):                    # do the corners of triangles `tri` fit the maps of `maps_of`?
        pred = np.einsum("tij,tjk->tik", A[tri], C[maps_of])
        return (np.abs(pred - vals[tri]) <= tol).all(axis=(1, 2))
    # corners shared by position (the cut emits each piece with its own vertices)
    key = np.round(v[:, :2] / 1e-5).astype(np.int64)
    _, vid = np.unique(key, axis=0, return_inverse=True)
    tv = vid.reshape(-1)[f]
    cand = np.nonzero(good)[0]
    if len(cand) < 3:
        return v, n, uv, f
    # a coarse key of each triangle's plane and uv map: at a corner, triangles pair with the largest of their own kind
    # (the largest there may lie in a neighbouring plane); every pair is checked against the maps below
    grad = np.concatenate([C[:, 0, :3], C[:, 1, :3]], axis=1)                      # dz/dx, du/dx, dv/dx, dz/dy, ...
    _, kind = np.unique(np.round(grad / 0.02).astype(np.int64), axis=0, return_inverse=True)
    kind = kind.reshape(-1)
    rows = np.repeat(cand, 3)
    cols = tv[cand].reshape(-1)
    order = np.lexsort((-a2[rows], kind[rows], cols))   # by corner and kind, the largest triangle first
    rows, cols = rows[order], cols[order]
    first = np.r_[True, (cols[1:] != cols[:-1]) | (kind[rows[1:]] != kind[rows[:-1]])]
    big = rows[first][np.cumsum(first) - 1]    # each triangle with the largest one at that corner
    sel = rows != big
    pa, pb = big[sel], rows[sel]
    if not len(pa):
        return v, n, uv, f
    ok = fits(pa, pb)
    pa, pb = pa[ok], pb[ok]
    g = coo_matrix((np.ones(len(pa)), (pa, pb)), shape=(F, F))
    ncomp, lab = connected_components(g, directed=False)
    keep = np.ones(F, bool)
    nv, nn, nuv, nf, base = [], [], [], [], 0
    lc = lab[cand]
    order = np.argsort(lc, kind="stable")
    cuts = np.nonzero(np.diff(lc[order]))[0] + 1
    for mem in np.split(cand[order], cuts):
        if len(mem) < 3:
            continue
        seed = mem[np.argmax(a2[mem])]
        mem = mem[fits(np.full(len(mem), seed), mem)]
        if len(mem) < 3:
            continue
        u = shapely.union_all(shapely.polygons(t2[mem]))
        perim = float(u.length)
        if simplify:
            u = shapely.simplify(u, simplify, preserve_topology=True)
        tris = np.asarray(_triangles(u)) if not u.is_empty else np.zeros((0, 3, 2))
        if len(tris) == 0 or len(tris) >= len(mem):
            continue
        e1, e2 = tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]
        a_new = float(0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]).sum())
        a_old = float(a2[mem].sum())
        if abs(a_new - a_old) > 1e-6 * a_old + perim * simplify:   # dropping points within `simplify` of the outline
            continue
        p2 = tris.reshape(-1, 2)
        val = np.column_stack([p2, np.ones(len(p2))]) @ C[seed]
        nrm = val[:, 3:] / np.maximum(np.linalg.norm(val[:, 3:], axis=1, keepdims=True), 1e-9)
        ff = np.arange(len(p2)).reshape(-1, 3)
        # the source winding: CCW seen from the group's normal side
        e1 = np.column_stack([e1, np.zeros(len(e1))]); e2 = np.column_stack([e2, np.zeros(len(e2))])
        up = np.cross(e1, e2)[:, 2] * np.sign(fn[seed, 2]) < 0
        ff[up] = ff[up][:, [0, 2, 1]]
        nv.append(np.column_stack([p2, val[:, 0]])); nn.append(nrm); nuv.append(val[:, 1:3]); nf.append(ff + base)
        base += len(p2)
        keep[mem] = False
    if not nf:
        return v, n, uv, f
    kf = f[keep]
    used, inv = np.unique(kf.reshape(-1), return_inverse=True)
    v2 = np.concatenate([v[used]] + nv)
    n2 = np.concatenate([n[used]] + nn)
    uv2 = np.concatenate([uv[used]] + nuv)
    f2 = np.concatenate([inv.reshape(-1, 3)] + [x + len(used) for x in nf]).astype(np.int64)
    return v2, n2, uv2, f2


# --------------------------------------------------------------------------- export

def _backup(ue: Path, rel: str):
    src, dst = ue / rel, ue / BACKUP / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def restore(ue: Path) -> bool:
    """Undo a previous run: the touched meshes and the manifest from the backup, the red pieces deleted."""
    ue = Path(ue)
    bk = ue / BACKUP
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    if not bk.exists() and not man.get("cycle_paths"):
        return False
    for a in [a for a in man["assets"] if a.get("cycle_path")]:
        (ue / a["file"]).unlink(missing_ok=True)
    if bk.exists():
        for p in bk.rglob("*"):
            if p.is_file():
                dst = ue / p.relative_to(bk)
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".tmp")
                shutil.copy2(p, tmp)
                tmp.replace(dst)
        shutil.rmtree(bk)
        # what later steps added to the manifest since the backup stays (road_paving.keep_later)
        from road_paving import keep_later
        man = keep_later(json.loads(mp.read_text()), man, own=("cycle_paths",),
                         own_textures=("paving_red", FOOT_KEY, BAND_KEY))
        man["assets"] = [a for a in man["assets"] if not a.get("cycle_path")]
        mp.write_text(json.dumps(man, indent=1))
    else:
        man["assets"] = [a for a in man["assets"] if not a.get("cycle_path")]
        man.pop("cycle_paths", None)
        mp.write_text(json.dumps(man, indent=1))
    return True


def cycle_crossings(bgt_polys, xodr, road_list=None):
    """(the crossings, the BGT band) in the model frame: the parts of the BGT cycle paths under the OpenDRIVE's car
    lanes that the band carries on from on two sides or more (see CROSS_*). (None, band) when there are none."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    parts = []
    for rings in bgt_polys or []:
        try:
            p = Polygon(rings[0], rings[1:]).buffer(0)
        except Exception:  # noqa: BLE001
            continue
        if not p.is_empty and p.area > 0.5:
            parts.append(p)
    if not parts or not xodr:
        return None, None
    band = unary_union(parts)
    road_list = road_list if road_list is not None else xodrlanes.roads(xodr)
    cars = xodrlanes.lane_union(xodr, CAR_LANES, road_list=road_list) if road_list is not None else None
    if cars is None or cars.is_empty:
        return None, band
    import math
    from shapely.geometry import Point
    under = band.intersection(cars)
    beyond = [o for o in _polygons(band.difference(cars.buffer(0.02))) if o.area >= CROSS_TOUCH_M2]
    lanes = [ln for ln in xodrlanes.lanes(xodr, CAR_LANES, road_list=road_list) if not ln.polygon.is_empty]
    mouths = [ln.polygon for ln in lanes if ln.junction not in (None, -1, "-1")]
    for rd in road_list:
        for s_ in (0.0, rd.length):
            x_, y_, _h = rd.ref(s_)
            mouths.append(Point(x_, y_))
    mouth = unary_union(mouths).buffer(MOUTH_M) if mouths else None
    roads = {rd.id: rd for rd in road_list}
    keep = []
    for c in _polygons(under):
        if not CROSS_MIN_M2 <= c.area <= CROSS_MAX_M2:
            continue
        if mouth is None or not mouth.intersects(c):
            continue                                   # mid-block: not a junction mouth
        near = c.buffer(0.3)
        if sum(1 for o in beyond if o.intersects(near) and o.intersection(near).area >= CROSS_TOUCH_M2) < 2:
            continue
        p = c.representative_point()
        ln = next((q for q in lanes if q.polygon.contains(p)), None)
        if ln is not None and ln.road in roads:        # across the road, not along it
            rd = roads[ln.road]
            ss = np.linspace(0.0, rd.length, max(2, int(rd.length) + 1))
            h = min((rd.ref(t) for t in ss), key=lambda r_: (r_[0] - p.x) ** 2 + (r_[1] - p.y) ** 2)[2]
            rr = np.asarray(c.minimum_rotated_rectangle.exterior.coords)[:4]
            e1, e2 = rr[1] - rr[0], rr[2] - rr[1]
            ax = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
            long_side, short_side = max(np.hypot(*e1), np.hypot(*e2)), min(np.hypot(*e1), np.hypot(*e2))
            ang = abs((math.degrees(math.atan2(ax[1], ax[0]) - math.degrees(h)) + 90.0) % 180.0 - 90.0)
            if long_side > 1.5 * short_side and ang < CROSS_ANGLE:
                continue
        keep.append(c)
    return (unary_union(keep) if keep else None), band


def crossing_paint(cross, band, xodr=None, cars=None):
    """The red of the crossings on the carriageway meshes: the band within RAMP_M of a crossing (over its car lanes and
    the ramps), and the band off the car lanes within CROSS_SPILL_M of it (the asphalt of a junction corner that the
    carriageway mesh spreads under the cycle path). A cut at RAMP_M alone left the band beyond it grey and the red's
    end followed the crossing's lane-edge shape: a zigzag notch across the band (EhvCentre crossing j2179, real74
    2026-12-23)."""
    if cars is None and xodr:
        cars = xodrlanes.lane_union(xodr, CAR_LANES)
    near = cross.buffer(RAMP_M)
    if cars is not None and not cars.is_empty:
        near = near.union(cross.buffer(CROSS_SPILL_M).difference(cars.buffer(0.02)))
    return band.intersection(near).buffer(0)


def _nearest_z(q, pts):
    """z of the nearest point of pts (N, 3) to each of q (M, 2), in chunks."""
    out = np.empty(len(q))
    for i in range(0, len(q), 512):
        d = ((q[i:i + 512, None, :] - pts[None, :, :2]) ** 2).sum(-1)
        out[i:i + 512] = pts[d.argmin(1), 2]
    return out


def _densify(ue, assets, rings, zone):
    """Cut the raised meshes (RAMP_KINDS: the red cycle-path pieces, and kerbs and pavements reaching into `zone`)
    along each region of `rings` and keep the pieces in the same asset, so a ramp has vertices at its foot and top and
    a kerb across the band at the band's edge (a big triangle would tilt as one). Others than red pieces are backed up
    first (restore puts them back)."""
    import shapely
    zb = zone.bounds
    for a in assets:
        if a["kind"] not in RAMP_KINDS or a.get("cycle_crossing"):
            continue
        bb = a.get("bbox_ue") or {}
        if bb and (bb["max"][0] / 100.0 < zb[0] or bb["min"][0] / 100.0 > zb[2] or -bb["min"][1] / 100.0 < zb[1]
                   or -bb["max"][1] / 100.0 > zb[3]):
            continue
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        if a.get("cycle_path"):
            if not shapely.contains_xy(zone, v[:, 0], v[:, 1]).any():
                continue
        else:   # a kerb or pavement left out of the red (no vertex inside the zone when it spans the band in one face)
            if not shapely.intersects(zone, shapely.MultiPoint(v[:, :2]).convex_hull):
                continue
        nrm, uv, f = gltf_to_model(g["normals"].astype(float)), g["uvs"].astype(float), g["faces"].astype(np.int64)
        cut = False
        # a paving piece keeps the UV offset it was written with (paving_textures.tile_uv); others get none, as before
        off = np.round(v[0, :2] / TILE_M - uv[0]) if a.get("cycle_path") and len(v) else np.zeros(2)
        for r in rings:
            loc = local_region(r, v)
            if loc is None:
                continue
            (rv, rn, ruv, rf), part, _m2 = split_mesh(v, nrm, uv, f, loc, prepared=True, merge=False)   # the rows stay
            if len(part[2]) == 0 or len(rf) == 0:
                continue
            v = np.concatenate([rv, part[0]]); nrm = np.concatenate([rn, part[1]])
            uv = np.concatenate([ruv, paving_textures.tile_uv(part[0], off)[0]]); f = np.concatenate([rf, part[2] + len(rv)])
            cut = True
        if not cut:
            continue
        if not a.get("cycle_path"):
            _backup(ue, a["file"])
        tmp = ue / (a["file"] + ".tmp")
        bbox = write_glb(tmp, a["asset"], v, nrm, uv, f, g["material"])
        tmp.replace(ue / a["file"])
        a.update(vertices=int(len(v)), triangles=int(len(f)), bbox_ue=bbox)


def ramp_down(ue, man, crossings, assets, log=print, ramp_m=RAMP_M, band=None, flush_m=FLUSH_M):
    """Lower every raised surface vertex (RAMP_KINDS, RAMP_DZ above the road beside it) on the cycle path `band` near
    a crossing: flush with the road within flush_m of the crossing, then rising linearly to its own height over
    ramp_m. The height is a function of the position only, so meshes that share an edge (a pavement and its kerb
    face) stay joined; the pavement beside the band keeps its kerb. -> (assets changed, vertices lowered)."""
    import shapely
    zone = crossings.buffer(flush_m + ramp_m)
    if band is not None:
        zone = zone.intersection(band.buffer(0.3))
        # vertex rows at the ramp's foot and top, and along the band's edge: a kerb across the band (one long face,
        # no vertex on the band) stayed up there and tilted into corners at its ends (EhvCentre j2227/j2179)
        near = crossings.buffer(flush_m + ramp_m + 1.0)
        edges = [band.buffer(0.3 - KERB_EDGE_M).intersection(near), band.buffer(0.31).intersection(near)]
        _densify(ue, assets, [crossings.buffer(flush_m), crossings.buffer(flush_m + ramp_m)] + edges, zone)
    shapely.prepare(zone)
    shapely.prepare(crossings)
    zx0, zy0, zx1, zy1 = zone.bounds

    def boxed(a):
        bb = a.get("bbox_ue") or {}
        if not bb:
            return True
        x0, x1 = bb["min"][0] / 100.0, bb["max"][0] / 100.0
        y0, y1 = -bb["max"][1] / 100.0, -bb["min"][1] / 100.0
        return not (x1 < zx0 or x0 > zx1 or y1 < zy0 or y0 > zy1) and zone.intersects(shapely.box(x0, y0, x1, y1))
    road = []
    wide = crossings.buffer(flush_m + ramp_m + 3.0)
    shapely.prepare(wide)
    for a in assets:
        if a["kind"] in CARRIAGE_Z_KINDS and boxed(a):
            v = gltf_to_model(read_glb(ue / a["file"])["positions"].astype(float))
            road.append(v[shapely.contains_xy(wide, v[:, 0], v[:, 1])])
    road = np.concatenate(road) if road else np.zeros((0, 3))
    if not len(road):
        return 0, 0
    n_assets = n_vert = 0
    for a in assets:
        if a["kind"] not in RAMP_KINDS or not boxed(a):
            continue
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        sel = np.nonzero(shapely.contains_xy(zone, v[:, 0], v[:, 1]))[0]
        if not len(sel):
            continue
        zr = _nearest_z(v[sel, :2], road)
        dz = v[sel, 2] - zr
        up = (dz > RAMP_DZ[0]) & (dz < RAMP_DZ[1])
        if not up.any():
            continue
        sel, zr, dz = sel[up], zr[up], dz[up]
        d = shapely.distance(crossings, shapely.points(v[sel, :2]))
        v[sel, 2] = zr + dz * np.clip((d - flush_m) / ramp_m, 0.0, 1.0)
        if not a.get("cycle_path"):
            _backup(ue, a["file"])
        tmp = ue / (a["file"] + ".tmp")
        bbox = write_glb(tmp, a["asset"], v, gltf_to_model(g["normals"].astype(float)), g["uvs"].astype(float),
                         g["faces"].astype(np.int64), g["material"])
        tmp.replace(ue / a["file"])
        a.update(bbox_ue=bbox)
        n_assets += 1
        n_vert += int(len(sel))
    log(f"cycle crossings: {n_vert} raised vertices of {n_assets} meshes flush within {flush_m:g} m, ramp over {ramp_m:g} m")
    return n_assets, n_vert


def _model_box(man: dict):
    """The export's box in the model frame (manifest bbox_ue: UE cm, x east, y south)."""
    import shapely
    boxes = [man["bbox_ue"]] if man.get("bbox_ue") else [a["bbox_ue"] for a in man.get("assets", []) if a.get("bbox_ue")]
    if not boxes:
        return None
    x0 = min(b["min"][0] for b in boxes) / 100.0
    x1 = max(b["max"][0] for b in boxes) / 100.0
    y0 = -max(b["max"][1] for b in boxes) / 100.0
    y1 = -min(b["min"][1] for b in boxes) / 100.0
    return shapely.box(x0 - 1, y0 - 1, x1 + 1, y1 + 1)


def apply(ue: Path, region: str = "NL", xodr=None, bgt=True, log=print, tex_px: int = 2048,
          band: bool = True, tiles=None, default_tiles=None) -> dict:
    """tiles: footway tiles on the BGT's tiled footways; None = the region's default (on in FOOTWAY_TILE_REGIONS).
    default_tiles: the same tiles on every other pavement surface (DEFAULT_TILE_KINDS); None = on with the tiles in
    DEFAULT_TILE_REGIONS."""
    ue = Path(ue)
    if tiles is None:
        tiles = region.upper() in FOOTWAY_TILE_REGIONS
    if default_tiles is None:
        default_tiles = bool(tiles) and region.upper() in DEFAULT_TILE_REGIONS
    restore(ue)
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    if region.upper() not in RED_REGIONS:
        log(f"cycle paths: {region} paints its cycle paths no colour; nothing to do")
        return {"area_m2": 0.0, "region": region}
    polys = []
    if bgt and region.upper() == "NL":
        try:
            polys = fetch_bgt(man, ue / "bgt_cycle.json", log)
        except Exception as exc:  # noqa: BLE001
            log(f"cycle paths: BGT unavailable ({exc}); the OpenDRIVE's biking lanes only")
    red, where = red_region(polys, xodr, log)
    red_cw, _ = red_region(polys, xodr, log, carriageway=True)
    no_red = red is None or red.is_empty
    if no_red and not tiles:
        log("cycle paths: none")
        return {"area_m2": 0.0, "region": region, **where}
    import shapely
    if not no_red:
        shapely.prepare(red)
    if red_cw is not None:
        shapely.prepare(red_cw)
    (ue / BACKUP).mkdir(exist_ok=True)
    shutil.copy2(mp, ue / BACKUP / "manifest.json")
    rx0, ry0, rx1, ry1 = red.bounds if not no_red else (0.0, 0.0, -1.0, -1.0)
    new_assets, area, t0 = [], {}, time.time()
    for a in [a for a in man["assets"] if a["kind"] in TARGET_KINDS] if not no_red else []:
        paint = red_cw if a["kind"] in CARRIAGEWAY_KINDS else red
        if paint is None:
            continue
        bb = a.get("bbox_ue") or {}
        if bb:      # quick reject by the asset's box (UE cm: x east, y south)
            x0, x1 = bb["min"][0] / 100.0, bb["max"][0] / 100.0
            y0, y1 = -bb["max"][1] / 100.0, -bb["min"][1] / 100.0
            if x1 < rx0 or x0 > rx1 or y1 < ry0 or y0 > ry1:
                continue
            if not paint.intersects(shapely.box(x0, y0, x1, y1)):
                continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if len(f) == 0:
            continue
        v = gltf_to_model(g["positions"].astype(float))
        nrm = gltf_to_model(g["normals"].astype(float))
        uv = g["uvs"].astype(float)
        loc = local_region(paint, v)
        if loc is None:
            continue
        rest, redp, m2 = split_mesh(v, nrm, uv, f, loc, prepared=True)
        if len(redp[2]) == 0:
            continue
        _backup(ue, a["file"])
        asset = f"{a['asset']}_cy"
        rel = f"meshes/cycle/{asset}.glb"
        (ue / rel).parent.mkdir(parents=True, exist_ok=True)
        bbox = write_glb(ue / rel, asset, redp[0], redp[1], paving_textures.tile_uv(redp[0])[0], redp[2], KEY)
        new_assets.append({"file": rel, "asset": asset, "layer": a.get("layer", 0), "kind": a["kind"],
                           "material": a.get("material", "road"), "semantic": a.get("semantic", "Road"),
                           "tile": list(a.get("tile", [0, 0])), "vertices": int(len(redp[0])),
                           "triangles": int(len(redp[2])), "bbox_ue": bbox, "texture": KEY, "surface": STYLE,
                           "cycle_path": True, "provenance": PROVENANCE})
        rv, rn, ruv, rf = rest
        if len(rf) == 0:      # all of it red: keep one degenerate triangle so the asset stays valid
            rv, rn, ruv, rf = v[:1].repeat(3, 0), nrm[:1].repeat(3, 0), uv[:1].repeat(3, 0), np.array([[0, 1, 2]])
        tmp = ue / (a["file"] + ".tmp")
        bbox = write_glb(tmp, a["asset"], rv, rn, ruv, rf, g["material"])
        tmp.replace(ue / a["file"])           # a new file: never writes through a hard link into another export
        a.update(vertices=int(len(rv)), triangles=int(len(rf)), bbox_ue=bbox)
        area[a["kind"]] = area.get(a["kind"], 0.0) + m2
    foot_report = {}
    if (band and new_assets) or tiles:
        walk, plus = [], []
        if tiles and bgt and region.upper() == "NL":
            try:
                walk, plus = fetch_bgt(man, ue / "bgt_footway.json", log, functie="voetpad", surface=FOOT_SURFACE,
                                       with_plus=True)
            except Exception as exc:  # noqa: BLE001
                log(f"cycle paths: BGT footways unavailable ({exc}); the edge band only")
        groups = {}
        for rings, pl in zip(walk, plus):
            groups.setdefault(foot_style(pl), []).append(rings)
        band_reg, feet = footway_regions_by_style(groups, red, xodr)
        passes = [(band_reg if band else None, BAND_KEY, BAND_STYLE, "eb", {"edge_band": True})]
        for style in sorted(feet):
            passes.append((feet[style] if tiles else None, f"paving_{style}", style, FOOT_SUFFIX[style],
                           {"footway": True}))
        if FOOT_STYLE not in feet:          # (the report always has a tiles entry)
            passes.append((None, FOOT_KEY, FOOT_STYLE, "fw", {"footway": True}))
        foot_report["footway_styles"] = {st: len(g) for st, g in sorted(groups.items())}
        for reg, key, style, suffix, extra in passes:
            got, m2 = _paint_pass(ue, man, reg, FOOT_KINDS, key, style, suffix, log, extra)
            if got:
                new_assets += got
                man.setdefault("textures", {})[key] = paving_textures.write(style, ue / "textures", man["name"],
                                                                           tex_px)
            foot_report[style] = {"assets": len(got), "m2": round(sum(m2.values()), 1)}
        foot_report["bgt_footways"] = len(walk)
        if default_tiles:           # every pavement surface the passes above left: plain tiles
            reg = _model_box(man)
            if reg is not None and xodr:
                road_list = xodrlanes.roads(xodr)
                cars = xodrlanes.lane_union(xodr, CAR_LANES, road_list=road_list) if road_list is not None else None
                if cars is not None and not cars.is_empty:
                    reg = reg.difference(cars.buffer(0.02))
            got, m2 = _paint_pass(ue, man, reg, DEFAULT_TILE_KINDS, FOOT_KEY, FOOT_STYLE, "fwd", log,
                                  {"footway": True, "default_tiles": True})
            if got:
                new_assets += got
                if FOOT_KEY not in man.setdefault("textures", {}):
                    man["textures"][FOOT_KEY] = paving_textures.write(FOOT_STYLE, ue / "textures", man["name"], tex_px)
            foot_report["default_tiles"] = {"assets": len(got), "m2": round(sum(m2.values()), 1)}
    cross_report = {}
    if polys and xodr:              # cycle crossings: red across the mouth, the raised path ramps down to it
        cross, band_all = cycle_crossings(polys, xodr)
        if cross is not None:
            paint = crossing_paint(cross, band_all, xodr)
            got, m2 = _paint_pass(ue, man, paint, CROSSING_PAINT_KINDS, KEY, STYLE, "cx", log, {"cycle_crossing": True})
            new_assets += got
            n_a, n_v = ramp_down(ue, man, cross, man["assets"] + new_assets, log, band=band_all)
            cross_report = {"crossings": len(_polygons(cross)), "m2": round(cross.area, 1),
                            "painted_m2": round(sum(m2.values()), 1), "ramp_meshes": n_a, "ramp_vertices": n_v}
            log(f"cycle crossings: {cross_report}")
    foot_report["tiles_on"] = bool(tiles)
    n_walk = foot_report.get("bgt_footways", 0)
    man["assets"].extend(new_assets)
    if any(x.get("texture") == KEY for x in new_assets):
        man.setdefault("textures", {})[KEY] = paving_textures.write(STYLE, ue / "textures", man["name"], tex_px)
    report = {"region": region, **where, "painted_m2": {k: round(x, 1) for k, x in sorted(area.items())},
              "assets": len(new_assets), "seconds": round(time.time() - t0, 1), "footway": foot_report,
              "crossings": cross_report}
    man["cycle_paths"] = {"version": 1, "report": report, "files": [x["file"] for x in new_assets],
                          "credit": [BGT_CREDIT] if where.get("bgt") or n_walk else []}
    mp.write_text(json.dumps(man, indent=1))
    if where.get("bgt") or n_walk:
        att = ue / (man.get("attribution") or "ATTRIBUTION.md")
        if att.exists() and BGT_CREDIT not in att.read_text(encoding="utf-8"):
            what = "Red cycle paths and footway tiles" if n_walk else "Red cycle paths"
            with att.open("a", encoding="utf-8") as fh:
                fh.write(f"\n- {what}: {BGT_CREDIT}, wegdeel fietspad/voetpad (tools/cycle_paths.py)\n")
    log(f"cycle paths: {report}")
    return report


def mark_xodr(src: Path, dst: Path, add: str = STYLE) -> str:
    """Copy the OpenDRIVE with ``add`` in its header's twinPaving user data (kept with the styles already there)."""
    with open(src, encoding="utf-8", newline="") as fh:      # keep the file's own line ends (a Windows tree's CRLF)
        text = fh.read()
    nl = "\r\n" if "\r\n" in text[:4000] else "\n"
    old = xodrlanes.read_user_data(src, "twinPaving") or ""
    styles = sorted({s for s in old.split(",") if s} | {add})
    text = re.sub(r'[ \t]*<userData code="twinPaving"[^>]*/>\r?\n?', "", text)
    tag = f'<userData code="twinPaving" value="{",".join(styles)}"/>'
    m = re.search(r"<header\b[^>]*?(/?)>", text)
    if m is None:
        raise ValueError("no <header> in " + str(src))
    if m.group(1) == "/":
        text = text[:m.start()] + m.group(0)[:-2] + ">" + nl + "        " + tag + nl + "    </header>" + text[m.end():]
    else:
        text = text[:m.end()] + nl + "        " + tag + text[m.end():]
    with open(dst, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return ",".join(styles)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue")
    ap.add_argument("--region", default=None, help="ISO country (default: the manifest's)")
    ap.add_argument("--xodr", help="the level's OpenDRIVE (biking lanes in, car lanes out)")
    ap.add_argument("--xodr-out", help="write a copy of --xodr with red_asphalt in its twinPaving header")
    ap.add_argument("--no-bgt", action="store_true")
    ap.add_argument("--no-edge-band", action="store_true", help="no concrete edge band along the red")
    ft = ap.add_mutually_exclusive_group()
    ft.add_argument("--footway-tiles", dest="footway_tiles", action="store_true", default=None,
                    help="paint the BGT's tiled footways (voetpad, open verharding) as footway tiles (the default in "
                         "the Netherlands; EhvCentre +250 assets, about +12 min)")
    ft.add_argument("--no-footway-tiles", dest="footway_tiles", action="store_false",
                    help="no footway tiles: the footways keep the pavement's own paving")
    dt = ap.add_mutually_exclusive_group()
    dt.add_argument("--default-tiles", dest="default_tiles", action="store_true", default=None,
                    help="the footway tiles on every other pavement too (the default with the tiles in the Netherlands)")
    dt.add_argument("--no-default-tiles", dest="default_tiles", action="store_false",
                    help="pavements without a BGT tiled footway keep the level's own sidewalk material")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args(argv)
    ue = Path(args.ue)
    if args.restore:
        print("restored" if restore(ue) else "nothing to restore")
        return 0
    man = json.loads((ue / "manifest.json").read_text())
    region = (args.region or man.get("country") or "").upper()
    rep = apply(ue, region, args.xodr, bgt=not args.no_bgt, band=not args.no_edge_band, tiles=args.footway_tiles,
                default_tiles=args.default_tiles)
    if args.xodr and args.xodr_out and rep.get("painted_m2"):     # red painted (footway tiles alone: no mark)
        print("twinPaving: " + mark_xodr(Path(args.xodr), Path(args.xodr_out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
