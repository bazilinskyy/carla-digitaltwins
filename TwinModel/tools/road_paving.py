"""Brick and sett roads in a twin's ``ue/`` export: the road surface itself, not overlays on it.

OSM tags many carriageways ``surface=paving_stones`` (Dutch klinkers), ``bricks`` or ``sett``. The export paints
every road with asphalt; this splits the road meshes (kinds drivable, parking, crossing) by the surface of the road
each triangle belongs to and gives the paved pieces their own textured material (tools/paving_textures.py):

* ``clinker``: red-brown fired clay bricks in herringbone (paving_stones / bricks / clinker in the Netherlands);
* ``pavers``: grey concrete paving blocks in herringbone (paving_stones elsewhere, or ``colour=grey``);
* ``sett``: granite setts in courses (sett, cobblestone).

The geometry is the export's own road surface, so the paving is as smooth as the asphalt it replaces (overlays laid
on the road showed their edges, steps and seams). The road surface belongs to the **built OpenDRIVE road and lane it
lies in** (lane_regions, net80 2026-12-23): each road of the twin's OpenDRIVE takes the surface of the OSM way it was
built from (the model's ``roads.geojson``: twin road id -> OSM way ids; else the nearest OSM car way along its
reference line), a junction's connecting road the paving of the road it continues when both ends agree, else asphalt;
asphalt lanes win where lanes overlap, the road mesh just outside every lane (up to LANE_REACH_M) goes with the
nearest paved lane, road mesh no lane reaches (squares, parking areas) keeps the OSM regions below, and a junction's
corners beyond every lane's reach take the paving of the junction's nearest lane; an asphalt OSM car way the model
folded into a paved road (no road of its own, at least half of it inside the paved lanes) keeps its carriageway. Until then the regions came from OSM buffers with class-default half widths (style_regions, still
the fallback without an OpenDRIVE): where a road was built wider than its estimate (Delft's Coenderstraat at j30), the
nearest brick way took its edge, and a brick way between two asphalt carriageways left strips in the asphalt. The
meshes are cut along those outlines (cycle_paths.split_mesh): until 2026-11-29 whole triangles went by their centre,
and a brick street's paving ended in a sawtooth reaching into the junction (twin_eindhoven 19 s).

The Netherlands (``--region NL``; real74's decision 2026-12-23): the BGT's road parts (``wegdeel`` rijbaan, parkeervlak,
inrit, woonerf, OV-baan, at the road's own level, PDOK OGC API, cached in ``bgt_wegdeel_roads.json``) decide first. Every
OpenDRIVE road is taken in SEG_M stretches; where BGT road parts of a known surface cover at least BGT_MIN_COVER of the
stretch's lanes, the larger of ``gesloten verharding`` (asphalt, concrete: no paving) and ``open verharding`` (bricks,
blocks, tiles: paved) wins, the open kind by BGT's finer type (``plus_fysiek_voorkomen``, BGT_PLUS) or, without
one, by OSM's material when OSM has an open one, else NL_BRICK; elsewhere OSM's surface as above (bgt_stretch_styles).
Where the carriageway parts cover too little, the BGT's other road parts (footways, pedestrian areas: bgt_others, from
tools/junction_bgt.py's cache) count too, and a junction's connecting road takes, on stretches the BGT does not decide,
the surface of its nearest BGT-decided stretch instead of OSM's junction fallback (asphalt).
OSM alone disagreed with BGT on 7-20 % of the carriageway of the four Dutch twins (net80, 2026-12-23: brick on BGT
asphalt 0.5-6.5k m2, asphalt on BGT paving 7-40k m2 per twin). Other countries are untouched.

UVs are metres / TILE_M (2 m) in world axes (less whole UV units: paving_textures.tile_uv); herringbone reads the same in every direction. The bake needs no change:
the new assets keep their kind, material and semantic and carry a ``texture`` key (bake_level.asset_key). With
``--xodr IN OUT`` the OpenDRIVE header gets ``<userData code="twinPaving" value="clinker,sett"/>`` so a simulator
that lays its own paving overlays (coupled-carla) knows the level has them built in.

Run after tools/landmarks.py (its passage fill is part of the road meshes); re-running landmarks restores the road
meshes it touched, so run this again after it. Re-running this restores from ``paving_backup/`` first.

    python tools/road_paving.py <build>/ue [--region NL] [--xodr IN OUT] [--restore]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shapely import STRtree  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

import osm_detail  # noqa: E402
import paving_textures  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb, write_glb  # noqa: E402

BACKUP = "paving_backup"
# the OpenDRIVE lanes the road meshes (drivable, parking, crossing) cover, and how far past them a paved lane claims
# the mesh no lane covers (gap patches, junction corners)
LANE_TYPES = ("driving", "parking", "bidirectional", "entry", "exit", "onRamp", "offRamp", "connectingRamp", "bus",
              "taxi", "shoulder", "stop", "restricted", "HOV", "roadWorks")
LANE_REACH_M = 1.5
MIN_PAVED_M = 2.0     # a paved region's pieces narrower than this stay asphalt (open_narrow)
ROAD_KINDS = ("drivable", "parking", "crossing")
BGT_API = "https://api.pdok.nl/kadaster/bgt/ogc/v1/collections/wegdeel/items"
BGT_CACHE = "bgt_wegdeel_roads.json"
BGT_ROADS = ("rijbaan", "parkeervlak", "inrit", "woonerf", "OV-baan")   # wegdeel functions of a carriageway
BGT_MIN_COVER = 0.5   # share of a stretch's lanes BGT road parts of a known surface must cover to decide it
BGT_OPEN, BGT_CLOSED = "open verharding", "gesloten verharding"
BGT_PLUS = {"gebakken klinkers": "clinker", "betonstraatstenen": "pavers", "sierbestrating": "pavers",
            "tegels": "pavers", "grasbetonstenen": "pavers", "grasbetontegels": "pavers",
            "betonstraatstenen gekleurd": "pavers", "natuursteen": "sett", "kinderkopjes": "sett", "keien": "sett"}
OPEN_STYLES = ("clinker", "pavers", "sett")
NL_BRICK = "clinker"  # the Dutch twins' usual street brick
TILE_M = paving_textures.TILE_M
PROVENANCE = "road paving: OSM surface of the carriageway, procedural texture (tools/road_paving.py)"

# car roads by class (higher wins in a junction) and their default half width (m) when OSM has no lanes/width
CAR_ROADS = {"motorway": (9, 7.0), "trunk": (8, 6.0), "primary": (7, 5.0), "secondary": (6, 4.5),
             "tertiary": (5, 3.8), "unclassified": (4, 3.2), "residential": (4, 3.2), "busway": (4, 3.2),
             "living_street": (3, 3.0), "service": (2, 2.8), "pedestrian": (1, 3.0), "road": (3, 3.0),
             "track": (0, 2.0)}
for _k in ("motorway", "trunk", "primary", "secondary", "tertiary"):
    CAR_ROADS[_k + "_link"] = (CAR_ROADS[_k][0], CAR_ROADS[_k][1] * 0.7)
BRICKS = {"paving_stones", "bricks", "brick", "clinker", "paved:bricks", "paving_stones:30"}
SETT = {"sett", "cobblestone", "unhewn_cobblestone", "cobblestone:flattened"}


def style_of(tags: dict, region: str) -> str | None:
    """The paving style of a road from its OSM tags, or None (asphalt, concrete, unpaved, untagged)."""
    s = (tags.get("surface") or "").strip()
    if s in SETT:
        return "sett"
    if s in BRICKS:
        colour = (tags.get("surface:colour") or tags.get("colour") or "").lower()
        if colour in ("grey", "gray", "#808080", "black", "white"):
            return "pavers"
        if colour in ("red", "brown", "#a52a2a") or region == "NL" or s in ("bricks", "brick", "clinker"):
            return "clinker"
        return "pavers"
    return None


def half_width(tags: dict, default: float) -> float:
    w = osm_detail._num(tags.get("width"), 0.0)
    if w > 0:
        return w / 2
    lanes = osm_detail._num(tags.get("lanes"), 0.0)
    return max(default, lanes * 1.6) if lanes else default


def car_roads(data: dict, to_xy, region: str) -> list:
    """[{line, style, rank, half, layer}] of the car roads in the OSM elements."""
    out = []
    for e in data["elements"]:
        t = e.get("tags", {})
        hw = t.get("highway")
        if e["type"] != "way" or hw not in CAR_ROADS or len(e.get("geometry") or []) < 2:
            continue
        if t.get("area") == "yes":
            continue
        rank, dh = CAR_ROADS[hw]
        line = LineString([to_xy(p["lat"], p["lon"]) for p in e["geometry"]])
        out.append({"id": e["id"], "line": line, "style": style_of(t, region), "rank": rank,
                    "half": half_width(t, dh), "layer": street_layer(t)})
    return out


def street_layer(tags: dict) -> int:
    """The OSM layer of a way as the road meshes have it: a passage through a building (tunnel=building_passage,
    covered=yes) is mapped on layer -1 only to pass under the building, but it lies at street level, on the same
    road mesh as the street it continues. Read as layer -1, De Zaale's paving stopped at the passage under Atlas in a
    round end cap, and the rest of the passage's road stayed grey asphalt around a red half disc
    (twin_tue_campus, 2026-12-12)."""
    layer = int(osm_detail._num(tags.get("layer"), 0))
    if layer < 0 and (tags.get("tunnel") == "building_passage" or tags.get("covered") == "yes"):
        return 0
    return layer


def model_roads(xodr: Path) -> dict:
    """{twin road id: [OSM way ids]} from the model next to the OpenDRIVE (<out>/<Name>.twin/roads.geojson), or {}."""
    xodr = Path(xodr)
    for p in (xodr.parent / f"{xodr.stem}.twin" / "roads.geojson",):
        if p.exists():
            try:
                feats = json.loads(p.read_text())["features"]
            except (ValueError, KeyError):
                return {}
            return {f["properties"]["id"]: list(f["properties"].get("osm_way_ids") or []) for f in feats
                    if f.get("properties", {}).get("id")}
    return {}


SEG_M = 2.0       # a road built from OSM ways of different surfaces takes them stretch by stretch, every SEG_M


def _segments(rd, cand: list) -> list:
    """[(s0, s1, style)] along OpenDRIVE road ``rd``: every SEG_M the style of the nearest of ``cand`` (the car ways
    the road was built from), runs of one style merged."""
    import math
    n = max(1, int(math.ceil(rd.length / SEG_M)))
    out = []
    for k in range(n):
        s0, s1 = rd.length * k / n, rd.length * (k + 1) / n
        p = Point(*rd.ref(0.5 * (s0 + s1))[:2])
        st = min(cand, key=lambda r: r["line"].distance(p))["style"]
        if out and out[-1][2] == st:
            out[-1] = (out[-1][0], s1, st)
        else:
            out.append((s0, s1, st))
    return out


def road_styles(xodr: Path, roads: list, ways: dict | None = None) -> dict:
    """{OpenDRIVE road id: (style or None, OSM layer, segments or None)} for every road of the file.

    A road takes the style of the OSM car ways it was built from (``ways``: twin road id -> OSM way ids,
    model_roads); when those ways differ in surface (one model road often joins several OSM ways: Helsinki's
    Aleksanterinkatu, sett and pavers), ``segments`` [(s0, s1, style)] give it stretch by stretch (_segments) and the
    style is None. Without a mapping, the nearest car way along its reference line (within its half width + 3 m). A
    junction's connecting road takes the style its two ends share (the incoming roads' style at the contact end), else
    asphalt (None): a brick side street's mouth is its own road and stays brick, the junction keeps the main road's
    asphalt."""
    import xml.etree.ElementTree as ET
    from twinmodel import xodrlanes
    ways = ways or {}
    by_id = {r["id"]: r for r in roads}
    root = ET.parse(str(xodr)).getroot()
    geo = {rd.id: rd for rd in xodrlanes.roads(xodr)}
    out, links = {}, {}
    for el in root.iter("road"):
        rid = int(el.get("id"))
        lk = el.find("link")

        def end(tag):
            e = lk.find(tag) if lk is not None else None
            if e is None or e.get("elementType") != "road":
                return None
            return int(e.get("elementId")), e.get("contactPoint", "start")
        links[rid] = (int(el.get("junction", "-1") or -1), end("predecessor"), end("successor"))
        if links[rid][0] != -1:
            continue
        tw = el.find("userData/twin")
        cand = [by_id[i] for i in ways.get(tw.get("roadId") if tw is not None else None, []) if i in by_id]
        if cand:
            sts = {r["style"] for r in cand}
            if len(sts) == 1 or rid not in geo:
                out[rid] = (sts.pop() if len(sts) == 1 else None, cand[0]["layer"], None)
            else:
                segs = _segments(geo[rid], cand)
                out[rid] = ((segs[0][2] if len(segs) == 1 else None), cand[0]["layer"], segs if len(segs) > 1 else None)
            continue
        rd = geo.get(rid)
        if rd is None or not roads:
            out[rid] = (None, 0, None)
            continue
        pts = [Point(*rd.ref(rd.length * k / 4.0)[:2]) for k in range(5)]
        best = min(roads, key=lambda r: sum(r["line"].distance(p) for p in pts))
        d = sum(best["line"].distance(p) for p in pts) / len(pts)
        out[rid] = (best["style"] if d <= best["half"] + 3.0 else None, best["layer"], None)

    def at(ref):
        if ref is None or ref[0] not in out:
            return None, None
        st, layer, segs = out[ref[0]]
        if segs:
            st = segs[0][2] if ref[1] == "start" else segs[-1][2]
        return st, layer
    for rid, (j, pr, su) in links.items():
        if j == -1:
            continue
        (a, la), (b, lb) = at(pr), at(su)
        out[rid] = (a if a == b else None, la if la is not None else (lb or 0), None)
    return out


def bgt_roads(man: dict, cache: Path, log=print, timeout: int = 120) -> list:
    """The BGT's current road parts (BGT_ROADS) over the twin's box: [(polygon in the model frame, fysiek_voorkomen,
    plus_fysiek_voorkomen, relatieve_hoogteligging)], fetched from PDOK once and cached at ``cache``."""
    import time
    from pyproj import Transformer
    from shapely.geometry import shape
    data = json.loads(cache.read_text()) if cache.exists() else None
    if data is None:
        import requests
        s, w, n, e = man["bbox_wgs84"]
        params = {"f": "json", "bbox": f"{w},{s},{e},{n}", "limit": 1000,
                  "crs": "http://www.opengis.net/def/crs/EPSG/0/28992",
                  "filter": "eind_registratie IS NULL", "filter-lang": "cql2-text"}
        url, feats = BGT_API, []
        while url:
            for attempt in range(4):
                try:
                    r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": "twinmodel-road-paving/0.1"})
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
        keep = []
        for f in feats:
            p = f.get("properties") or {}
            if f.get("geometry") and str(p.get("functie") or "").startswith(BGT_ROADS):
                keep.append({"g": f["geometry"], "s": p.get("fysiek_voorkomen"), "p": p.get("plus_fysiek_voorkomen"),
                             "h": int(p.get("relatieve_hoogteligging") or 0)})
        data = {"version": 1, "fetched": time.strftime("%Y-%m-%d"), "source": "BGT via PDOK (CC BY 4.0)",
                "crs": "EPSG:28992", "parts": keep}
        cache.write_text(json.dumps(data, separators=(",", ":")))
        log(f"road paving: BGT {len(keep)} road parts fetched")
    proj = re.sub(r"\s*\+geoidgrids=\S+|\s*\+vunits=\S+", "", man["geo_reference"])
    tr = Transformer.from_crs(data.get("crs", "EPSG:28992"), proj, always_xy=True)
    import shapely
    out = []
    for q in data["parts"]:
        g = shape(q["g"]).buffer(0)
        if g.is_empty:
            continue
        g = shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        out.append((g, q["s"], q["p"], q["h"]))
    return out


JUNCTION_CACHE = "bgt_junction_parts.json"   # tools/junction_bgt.py's cache: every wegdeel function, no finer type


def bgt_others(man: dict, ue: Path) -> list:
    """The BGT's other road parts (wegdeel functions outside BGT_ROADS: voetpad, voetgangersgebied, fietspad, ...)
    of a known surface, from tools/junction_bgt.py's cache when the export has it (it runs before this step), in
    bgt_roads' form with no finer type. [] without that cache: the carriageway parts alone decide, as before."""
    from pyproj import Transformer
    from shapely.geometry import shape
    import shapely
    cache = Path(ue) / JUNCTION_CACHE
    if not cache.exists():
        return []
    data = json.loads(cache.read_text())
    proj = re.sub(r"\s*\+geoidgrids=\S+|\s*\+vunits=\S+", "", man["geo_reference"])
    tr = Transformer.from_crs(data.get("crs", "EPSG:28992"), proj, always_xy=True)
    out = []
    for q in data.get("parts", []):
        if q.get("c") != "wegdeel" or str(q.get("f") or "").startswith(BGT_ROADS):
            continue
        if q.get("s") not in (BGT_OPEN, BGT_CLOSED):
            continue
        g = shape(q["g"]).buffer(0)
        if g.is_empty:
            continue
        g = shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1])))
        out.append((g, q["s"], None, int(q.get("h") or 0)))
    return out


def bgt_for(region: str, man: dict, ue: Path, xodr, log=print):
    """The BGT road parts for a Dutch twin with an OpenDRIVE (bgt_roads), else None: the data source goes by country,
    every other twin is paved from OSM alone, as before."""
    if (region or "").upper() != "NL" or xodr is None or not Path(xodr).exists():
        return None
    try:
        return bgt_roads(man, Path(ue) / BGT_CACHE, log)
    except Exception as err:  # noqa: BLE001 - the BGT is a refinement: OSM alone without it
        log(f"road paving: no BGT ({type(err).__name__}: {err}): OSM only")
        return None


def _style_at(st, segs, s: float):
    if not segs:
        return st
    for s0, s1, sst in segs:
        if s0 <= s <= s1:
            return sst
    return segs[-1][2]


def bgt_stretch_styles(xodr: Path, styles: dict, bgt: list, others: list | None = None) -> tuple:
    """road_styles with the BGT first (see the module doc): every road in SEG_M stretches; a stretch whose lanes BGT
    road parts of a known surface cover for at least BGT_MIN_COVER takes BGT's surface, else OSM's. -> (styles, report
    {"bgt_m", "osm_m", "changed_m", "filled_m"}: metres of road decided by BGT, by OSM, where BGT changed OSM's
    surface, and of connecting road filled from its own BGT-decided stretches).

    ``others`` (bgt_others: footways, pedestrian areas, cycle tracks) count where the carriageway parts alone cover too
    little: a junction's connecting lanes crossing a paved pedestrian area take its paving. A junction's connecting
    road keeps no OSM fallback on stretches nothing in the BGT decides (a passage under a building): they take the
    surface of the nearest stretch of the same road the BGT decided (DelftCentre j109, net80 2026-12-24: the lanes
    through a brick plaza and its passage, BGT voetgangersgebied / open verharding, were built as an asphalt piece)."""
    import math
    import shapely
    from twinmodel import xodrlanes
    rlist = xodrlanes.roads(xodr)
    geo = {rd.id: rd for rd in rlist}
    by_road, junction_of = {}, {}
    for ln in xodrlanes.lanes(xodr, LANE_TYPES, road_list=rlist):
        if not ln.polygon.is_empty and ln.polygon.area > 1e-3:
            by_road.setdefault(ln.road, []).append(ln.polygon)
            junction_of[ln.road] = ln.junction
    trees = {}
    for h in sorted({b[3] for b in bgt}):
        items = [b for b in bgt if b[3] == h and b[1] in (BGT_OPEN, BGT_CLOSED)]
        if items:
            trees[h] = (STRtree([b[0] for b in items]), items)
    otrees = {}
    for h in sorted({b[3] for b in others or []}):
        items = [b for b in others if b[3] == h and b[1] in (BGT_OPEN, BGT_CLOSED)]
        if items:
            otrees[h] = (STRtree([b[0] for b in items]), items)
    out, rep = dict(styles), {"bgt_m": 0.0, "osm_m": 0.0, "changed_m": 0.0, "filled_m": 0.0}
    for rid, polys in sorted(by_road.items()):
        rd = geo.get(rid)
        if rd is None or rd.length <= 0:
            continue
        st, layer, segs = (tuple(styles.get(rid) or (None, 0)) + (None,))[:3]
        tree, otree = trees.get(layer), otrees.get(layer)
        region = shapely.union_all(polys)
        n = max(1, int(math.ceil(rd.length / SEG_M)))
        rows = []
        for k in range(n):
            s0, s1 = rd.length * k / n, rd.length * (k + 1) / n
            osm_st = _style_at(st, segs, 0.5 * (s0 + s1))
            pick, by_bgt = osm_st, False
            piece = region.intersection(_cell(rd, s0, s1)) if (tree or otree) is not None else None
            if piece is not None and piece.area > 1e-3:
                cov, plus = {BGT_OPEN: 0.0, BGT_CLOSED: 0.0}, {}
                for t_ in [x for x in (tree, otree) if x is not None]:
                    if t_ is otree and cov[BGT_OPEN] + cov[BGT_CLOSED] >= BGT_MIN_COVER * piece.area:
                        break       # the carriageway parts decide alone where they cover enough
                    for q in t_[0].query(piece):
                        g, surf, pl, _h = t_[1][int(q)]
                        a = g.intersection(piece).area
                        if a > 0:
                            cov[surf] += a
                            if surf == BGT_OPEN:
                                plus[pl] = plus.get(pl, 0.0) + a
                if cov[BGT_OPEN] + cov[BGT_CLOSED] >= BGT_MIN_COVER * piece.area:
                    by_bgt = True
                    if cov[BGT_CLOSED] >= cov[BGT_OPEN]:
                        pick = None
                    else:
                        known = {k_: v_ for k_, v_ in plus.items() if k_}
                        pl = max(known, key=known.get) if known else None
                        pick = BGT_PLUS.get(str(pl or "").lower()) or (osm_st if osm_st in OPEN_STYLES else NL_BRICK)
            rows.append([s0, s1, pick, by_bgt, osm_st])
        if junction_of.get(rid, -1) != -1 and any(r[3] for r in rows):
            done = [r for r in rows if r[3]]
            for r in rows:
                if not r[3]:
                    mid = 0.5 * (r[0] + r[1])
                    r[2] = min(done, key=lambda d: abs(0.5 * (d[0] + d[1]) - mid))[2]
                    rep["filled_m"] += r[1] - r[0]
        new = []
        for s0, s1, pick, by_bgt, osm_st in rows:
            rep["bgt_m" if by_bgt else "osm_m"] += s1 - s0
            if pick != osm_st:
                rep["changed_m"] += s1 - s0
            if new and new[-1][2] == pick:
                new[-1] = (new[-1][0], s1, pick)
            else:
                new.append((s0, s1, pick))
        out[rid] = (new[0][2], layer, None) if len(new) == 1 else (None, layer, new)
    return out, {k: round(v, 1) for k, v in rep.items()}


def _pieces(lanes: list, styles: dict) -> list:
    """[(polygon, style, layer, junction)]: each lane, cut stretch by stretch where its road has segments."""
    out = []
    for ln in lanes:
        v = tuple(styles.get(ln.road) or (None, 0))
        st, layer, segs = (v + (None,))[:3]
        if not segs:
            out.append((ln.polygon, st, layer, ln.junction))
            continue
        for s0, s1, sst in segs:
            if s1 <= ln.s0 or s0 >= ln.s1:
                continue
            a, b = max(s0, ln.s0), min(s1, ln.s1)
            cell = _cell(styles["__roads__"][ln.road], a, b)
            piece = ln.polygon.intersection(cell)
            if not piece.is_empty and piece.area > 1e-3:
                out.append((piece, sst, layer, ln.junction))
    return out


def _cell(rd, s0: float, s1: float, w: float = 25.0):
    """The band across road ``rd`` between s0 and s1 (w metres to each side of its reference line)."""
    import math
    from shapely.geometry import Polygon as _P
    import numpy as _np
    n = max(2, int(math.ceil((s1 - s0) / 0.5)) + 1)
    left, right = [], []
    for s in _np.linspace(s0, s1, n):
        x, y, h = rd.ref(s)
        nx, ny = -math.sin(h), math.cos(h)
        left.append((x + nx * w, y + ny * w))
        right.append((x - nx * w, y - ny * w))
    g = _P(left + right[::-1])
    return g if g.is_valid else g.buffer(0)


def lane_regions(xodr: Path, roads: list, layer: int, ways: dict | None = None, styles: dict | None = None,
                 reach: float = None) -> dict:
    """{style: (multi)polygon} of the paved road surface on this OSM layer from the built OpenDRIVE's lanes (see the
    module doc): the lanes of each paved road (road_styles, stretch by stretch where it has segments) minus every
    asphalt lane, plus the band up to ``reach`` (LANE_REACH_M) around them that no lane covers, plus style_regions
    beyond every lane's reach and outside every junction's outline, where a junction's corners take the paving of its
    nearest lane, without pieces narrower than MIN_PAVED_M (open_narrow)."""
    import shapely
    from twinmodel import xodrlanes
    reach = LANE_REACH_M if reach is None else reach
    styles = dict(road_styles(xodr, roads, ways) if styles is None else styles)
    rlist = xodrlanes.roads(xodr)
    styles["__roads__"] = {rd.id: rd for rd in rlist}
    lanes = [ln for ln in xodrlanes.lanes(xodr, LANE_TYPES, road_list=rlist)
             if not ln.polygon.is_empty and ln.polygon.area > 1e-3]
    on = [p for p in _pieces(lanes, styles) if p[2] == layer]
    if not on:
        return style_regions(roads, layer)
    by = {}
    for poly, st, _l, _j in on:
        by.setdefault(st, []).append(poly.buffer(0.01))
    every = shapely.union_all([p for ps in by.values() for p in ps])
    # asphalt wins where lanes overlap, except a junction's connecting lanes over a paved street's own lanes: a brick
    # side street's mouth stays brick where the main road's connecting lanes reach over it (Helsinki's Snellmaninkatu)
    a_road = [p[0].buffer(0.01) for p in on if p[1] is None and p[3] == -1]
    a_junc = [p[0].buffer(0.01) for p in on if p[1] is None and p[3] != -1]
    b_road = [p[0].buffer(0.01) for p in on if p[1] and p[3] == -1]
    asphalt = shapely.union_all(a_road) if a_road else None
    if a_junc:
        aj = shapely.union_all(a_junc)
        if b_road:
            aj = aj.difference(shapely.union_all(b_road))
        asphalt = aj if asphalt is None else asphalt.union(aj)
    # road mesh no lane reaches (squares, parking areas, plazas the OpenDRIVE has no lanes for) keeps the OSM regions;
    # a junction's outline (the hull of its connecting lanes) goes by its lanes, never by OSM buffers
    junc = {}
    for poly, _s, _l, j in on:
        if j != -1:
            junc.setdefault(j, []).append(poly)
    near = every.buffer(reach, join_style="mitre")
    hulls = [shapely.union_all(ps).convex_hull for ps in junc.values()]
    cover = shapely.union_all([near] + hulls)
    osm = {st: g.difference(cover) for st, g in style_regions(roads, layer).items()}
    # a junction's corners beyond every lane's reach take the paving of the nearest lane of that junction
    if hulls:
        tree = shapely.STRtree([p[0] for p in on])
        rest = shapely.union_all(hulls).difference(near)
        for piece in getattr(rest, "geoms", [rest]):
            if piece.is_empty or piece.area < 0.05:
                continue
            st = on[int(tree.nearest(piece.representative_point()))][1]
            if st:
                osm[st] = osm[st].union(piece) if st in osm else piece
    # an asphalt OSM car way the model did not build as a road of its own but folded into a paved road (at least half
    # its length inside the paved lanes: Amsterdam's Damrak busway inside the klinker Damrak) keeps its carriageway
    carve = None
    built = {w for ids in (ways or {}).values() for w in ids}
    if built:
        paved = shapely.union_all([p for st, ps in by.items() if st for p in ps]) if any(st for st in by) else None
        folded = [r["line"].buffer(r["half"], cap_style="flat") for r in roads
                  if paved is not None and r["style"] is None and r["layer"] == layer and r["id"] not in built
                  and r["line"].length > 0 and r["line"].intersection(paved).length >= 0.5 * r["line"].length]
        carve = shapely.union_all(folded) if folded else None
    out, claimed = {}, None
    for st in sorted({st for st in by if st} | set(osm)):
        g = shapely.union_all(by[st]) if by.get(st) else shapely.Polygon()
        if asphalt is not None:
            g = g.difference(asphalt)
        if claimed is not None:
            g = g.difference(claimed)
        g = g.union(g.buffer(reach, join_style="mitre").difference(every)) if not g.is_empty else g
        if claimed is not None:
            g = g.difference(claimed)
        claimed = g if claimed is None else claimed.union(g)
        if st in osm and not osm[st].is_empty:
            g = g.union(osm[st])
        if carve is not None:
            g = g.difference(carve)
        g = open_narrow(g)
        if not g.is_empty:
            out[st] = g
    return out


def style_regions(roads: list, layer: int, reach: float = 12.0) -> dict:
    """{style: (multi)polygon} of the paved surface on this OSM layer (see the module doc): the carriageways (half
    width + 0.5 m, round ends: no wedge where two ways meet at an angle) claimed by road class, highest first, then
    a 12 m reach around them (flat ends) for what is left. Within a class asphalt claims first. Pieces and spurs
    narrower than MIN_PAVED_M stay asphalt (open_narrow)."""
    import shapely
    same = [r for r in roads if r["layer"] == layer] or roads    # a level fill over a layer -1 way: any layer
    ranks = sorted({r["rank"] for r in same}, reverse=True)
    claimed, out = None, {}
    for extra, cap in ((0.5, "round"), (reach, "flat")):
        for rk in ranks:
            grp = [r for r in same if r["rank"] == rk]
            for st in [None] + sorted({r["style"] for r in grp if r["style"]}):
                geoms = [r["line"].buffer(r["half"] + extra, cap_style=cap) for r in grp if r["style"] == st]
                if not geoms:
                    continue
                u = shapely.union_all(geoms)
                claim = u if claimed is None else u.difference(claimed)
                claimed = u if claimed is None else shapely.union_all([claimed, u])
                if st and not claim.is_empty:
                    out[st] = claim if st not in out else shapely.union_all([out[st], claim])
    return {st: g for st, g in ((st, open_narrow(g)) for st, g in out.items()) if not g.is_empty}


def open_narrow(g, width: float = None):
    """The paved region without its pieces and spurs narrower than ``width`` (MIN_PAVED_M): what the claims leave
    between two asphalt carriageways is a strip no car drives on. A brick side street's way along Delft's
    Phoenixstraat, between its asphalt carriageways, left a 1 m strip of clinkers in the middle of the asphalt at
    j24 and a stepped clinker patch in front of it (net80, 2026-12-23). Mitred buffers: corners stay square."""
    w = (MIN_PAVED_M if width is None else width) / 2
    if g.is_empty:
        return g
    o = g.buffer(-w, join_style="mitre").buffer(w, join_style="mitre")
    return o.intersection(g).buffer(0)


def classify(points: np.ndarray, layer: int, roads: list, tree: STRtree, reach: float = 12.0) -> list:
    """The paving style (or None) at each point (model x, y) of a road mesh on this OSM layer."""
    out = []
    for x, y in points:
        p = Point(x, y)
        cand = [roads[i] for i in tree.query(p.buffer(reach))]
        if not cand:
            out.append(None)
            continue
        same = [r for r in cand if r["layer"] == layer] or cand     # a level fill over a layer -1 way: any layer
        d = [(r["line"].distance(p), r) for r in same]
        inside = [(r["rank"], -dd, r) for dd, r in d if dd <= r["half"] + 0.5]
        if inside:
            out.append(max(inside, key=lambda z: (z[0], z[1]))[2]["style"])
        else:
            dd, r = min(d, key=lambda z: z[0])
            out.append(r["style"] if dd <= reach else None)
    return out


def _backup(ue: Path, rel: str):
    src, dst = ue / rel, ue / BACKUP / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def keep_later(saved: dict, current: dict, own=(), own_textures=()) -> dict:
    """The backed-up manifest ``saved`` with what later steps added to ``current`` since the backup: top-level keys
    and texture entries it lacks, and fields of its textures it lacks (a restore that put the whole old manifest back
    dropped ground_photo's lawn masks and lawn_material: bake47's lawns were photo, 2026-11-29). ``own`` (top-level
    keys) and ``own_textures`` (texture key prefixes) are the restoring step's own and are not carried."""
    man = dict(saved)
    for k, v in current.items():
        if k not in man and k not in own:
            man[k] = v
    tex = dict(man.get("textures") or {})
    for k, v in (current.get("textures") or {}).items():
        if any(k.startswith(p) for p in own_textures):
            continue
        if k not in tex:
            tex[k] = v
        elif isinstance(v, dict) and isinstance(tex[k], dict):
            tex[k] = dict(tex[k], **{kk: vv for kk, vv in v.items() if kk not in tex[k]})
    if tex:
        man["textures"] = tex
    return man


def restore(ue: Path) -> bool:
    """Undo a previous run: the road meshes from the backup, paving assets and textures out of the manifest (what
    later steps added to the manifest stays: keep_later)."""
    bk = ue / BACKUP
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    if not bk.exists() and not man.get("paving"):
        return False
    if bk.exists():
        for p in bk.rglob("*"):
            if p.is_file() and p.name != "manifest.json":
                dst = ue / p.relative_to(bk)
                shutil.copy2(p, dst)
        saved = bk / "manifest.json"
        if saved.exists():
            man = keep_later(json.loads(saved.read_text()), man, own=("paving",), own_textures=("paving_",))
    for a in [a for a in man["assets"] if a.get("paving")]:
        (ue / a["file"]).unlink(missing_ok=True)
    man["assets"] = [a for a in man["assets"] if not a.get("paving")]
    for k in [k for k in man.get("textures", {}) if k.startswith("paving_")]:
        del man["textures"][k]
    man.pop("paving", None)
    mp.write_text(json.dumps(man, indent=1))
    if bk.exists():
        shutil.rmtree(bk)
    return True


def _subset(v, n, f, keep):
    """Vertices, normals and re-indexed faces of the kept triangles."""
    ff = f[keep]
    used, inv = np.unique(ff.reshape(-1), return_inverse=True)
    return v[used], n[used], inv.reshape(-1, 3)


def apply(ue: Path, region: str = "NL", log=print, xodr: Path | None = None) -> dict:
    ue = Path(ue)
    restore(ue)
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    (ue / BACKUP).mkdir(exist_ok=True)
    shutil.copy2(mp, ue / BACKUP / "manifest.json")
    data = osm_detail.fetch(man, ue / "osm_detail.json", log)
    roads = car_roads(data, osm_detail.project(man), region)
    paved = [r for r in roads if r["style"]]
    bgt = bgt_for(region, man, ue, xodr, log)
    if not paved and not (bgt and any(b[1] == BGT_OPEN for b in bgt)):
        log("road paving: no paved car roads in OSM")
        return {"paved_m2": {}}
    import shapely
    from shapely.geometry import box as _box
    from cycle_paths import split_mesh
    regions_by_layer = {}
    name = man["name"]
    if xodr is None and man.get("xodr") and Path(man["xodr"]).exists():
        xodr = Path(man["xodr"])
    styles = ways = None
    if xodr is not None and Path(xodr).exists():
        ways = model_roads(Path(xodr))
        styles = road_styles(Path(xodr), roads, ways)
        log(f"road paving: regions from the OpenDRIVE's lanes ({Path(xodr).name}: {len(styles)} roads, "
            f"{sum(1 for v in styles.values() if v[0])} paved; {len(ways)} roads mapped to OSM ways by the model)")
        if bgt:
            styles, bgt_rep = bgt_stretch_styles(Path(xodr), styles, bgt, bgt_others(man, ue))
            log(f"road paving: BGT first: {bgt_rep['bgt_m']:.0f} m of road by BGT, {bgt_rep['osm_m']:.0f} m by OSM, "
                f"{bgt_rep['changed_m']:.0f} m where BGT changed OSM's surface, {bgt_rep['filled_m']:.0f} m of "
                f"connecting road from its BGT-decided stretches")
    else:
        log("road paving: no OpenDRIVE: regions from OSM buffers")
    styles_used, area, new_assets = set(), {}, []
    for a in [a for a in man["assets"] if a["kind"] in ROAD_KINDS]:
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        nrm = gltf_to_model(g["normals"].astype(float))
        f = g["faces"].astype(np.int64)
        if len(f) == 0:
            continue
        c = v[f].mean(axis=1)
        # quick reject: no paved road near this mesh at all
        x0, y0 = c[:, 0].min() - 15, c[:, 1].min() - 15
        x1, y1 = c[:, 0].max() + 15, c[:, 1].max() + 15
        if bgt is None and not any(r["line"].bounds[0] < x1 and r["line"].bounds[2] > x0 and r["line"].bounds[1] < y1
                                   and r["line"].bounds[3] > y0 for r in paved):
            continue
        if a["layer"] not in regions_by_layer:
            regions_by_layer[a["layer"]] = (lane_regions(Path(xodr), roads, a["layer"], ways, styles) if styles is not None
                                            else style_regions(roads, a["layer"]))
        bb = _box(x0, y0, x1, y1)
        parts = {st: shapely.intersection(reg, bb) for st, reg in regions_by_layer[a["layer"]].items()
                 if reg.intersects(bb)}
        parts = {st: p for st, p in parts.items() if not p.is_empty and p.area > 0}
        if not parts:
            continue
        rest = (v, nrm, g["uvs"].astype(float), f)
        cut = {}
        for st in sorted(parts):
            shapely.prepare(parts[st])
            rest, (vs, ns, fs), m2 = split_mesh(*rest, parts[st], prepared=True)
            if len(fs):
                cut[st] = (vs, ns, fs, m2)
        if not cut:
            continue
        _backup(ue, a["file"])
        for s in sorted(cut):
            vs, ns, fs, m2 = cut[s]
            uv = paving_textures.tile_uv(vs)[0]
            asset = f"{a['asset']}_pv_{s}"
            rel = f"meshes/paving/{asset}.glb"
            key = f"paving_{s}"
            (ue / rel).parent.mkdir(parents=True, exist_ok=True)
            bbox = write_glb(ue / rel, asset, vs, ns, uv, fs, key)
            new_assets.append({"file": rel, "asset": asset, "layer": a["layer"], "kind": a["kind"],
                               "material": a.get("material", "road"), "semantic": a.get("semantic", "Road"),
                               "tile": list(a["tile"]), "vertices": int(len(vs)), "triangles": int(len(fs)),
                               "bbox_ue": bbox, "texture": key, "paving": s, "provenance": PROVENANCE})
            styles_used.add(s)
            area[s] = area.get(s, 0.0) + float(m2)
        vr, nr, uvr, fr = rest
        if len(fr) == 0:    # every triangle is paved: keep one degenerate triangle so the asset stays valid
            vr, nr, fr, uvr = v[:1], nrm[:1], np.zeros((1, 3), np.int64), g["uvs"].astype(float)[:1]
        bbox = write_glb(ue / a["file"], a["asset"], vr, nr, uvr, fr, g["material"])
        a.update(vertices=int(len(vr)), triangles=int(len(fr)), bbox_ue=bbox)
    man["assets"].extend(new_assets)
    tex_dir = ue / "textures"
    for s in sorted(styles_used):
        man.setdefault("textures", {})[f"paving_{s}"] = paving_textures.write(s, tex_dir, name)
    report = {"paved_m2": {k: round(v_, 1) for k, v_ in sorted(area.items())}, "assets": len(new_assets),
              "region": region, "roads": {s: sum(1 for r in paved if r["style"] == s) for s in sorted(styles_used)},
              "regions": "opendrive lanes" if styles is not None else "osm buffers"}
    if bgt and styles is not None:
        report["bgt"] = bgt_rep
    man["paving"] = {"version": 1, "report": report, "files": [a["file"] for a in new_assets]}
    mp.write_text(json.dumps(man, indent=1))
    log(f"road paving: {report}")
    return report


def mark_xodr(src: Path, dst: Path, styles) -> None:
    """Copy the OpenDRIVE with <userData code="twinPaving" value="..."/> in its header."""
    text = Path(src).read_text(encoding="utf-8")
    text = re.sub(r'[ \t]*<userData code="twinPaving"[^>]*/>\r?\n?', "", text)
    tag = f'<userData code="twinPaving" value="{",".join(sorted(styles))}"/>'
    m = re.search(r"<header\b[^>]*?(/?)>", text)
    if m is None:
        raise ValueError("no <header> in " + str(src))
    if m.group(1) == "/":       # <header .../> -> <header ...>tag</header>
        text = text[:m.start()] + m.group(0)[:-2] + ">\n        " + tag + "\n    </header>" + text[m.end():]
    else:
        text = text[:m.end()] + "\n        " + tag + text[m.end():]
    Path(dst).write_text(text, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue")
    ap.add_argument("--region", default="NL", help="ISO country of the twin (NL: paving_stones are red klinkers)")
    ap.add_argument("--xodr", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args(argv)
    if args.restore:
        print("restored" if restore(Path(args.ue)) else "nothing to restore")
        return
    rep = apply(Path(args.ue), args.region, xodr=Path(args.xodr[0]) if args.xodr else None)
    if args.xodr and rep.get("paved_m2"):
        mark_xodr(Path(args.xodr[0]), Path(args.xodr[1]), rep["paved_m2"].keys())
        print("xodr marked:", args.xodr[1])


if __name__ == "__main__":
    main()
