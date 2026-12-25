"""Junctions no wider than the street: a Dutch twin's junction road surface clipped to the BGT's carriageway.

A junction's road surface is the hull of its connecting lanes (twinmodel.surfaces.junction_polygon), so where the
real junction has grass between its arms, a traffic island or a pavement corner, the twin laid one asphalt plane:
TUeCampus j38 is 6,672 m2 of asphalt where the aerial photo shows two crossings with large lawns between them
(net80, 2026-12-23). Measured against the BGT, 17-32 % of the four Dutch twins' junction surface is not carriageway
(TUe 11.6k m2, EhvCentre 24.0k, DelftCentre 6.8k, AmsterdamDam 2.1k).

Here (the Netherlands only; data source by country, every other twin is untouched) the road surface (kinds drivable,
parking) inside each junction's outline that lies more than CW_TOL beyond the BGT's carriageway (``wegdeel`` rijbaan,
parkeervlak, inrit, woonerf, OV-baan, fietspad, at the road's level) takes the BGT's own part there:

* ``ondersteunendwegdeel`` verkeerseiland: a kerbed island (ISLAND_H high, the tile's island material, kerb faces in
  the riser material), only where the BGT has the island;
* ``wegdeel`` voetpad, voetgangersgebied, ruiterpad: pavement at the road's height (the tile's sidewalk material);
* planted ground (``begroeidterreindeel``, a planted verge): the tile's photo ground at the road's height, so the lawn
  master shows it as the twin's other lawns;
* nothing in the BGT there (or a part of another kind, a building, water): the road stays.

Where the BGT is older than the road (a junction rebuilt since), the lanes the twin was built with stay whole anyway:
Never touched: any OpenDRIVE lane (driving, biking, sidewalk, parking, ...) with LANE_PAD around it, so no lane loses
its surface over any part of its width; the crossings (kind crossing) with CROSSING_PAD; pieces smaller than MIN_M2.
An island is cut back from both, so no walker or cyclist route meets a new kerb.

Gates (report_only=True measures, apply() reports before and after): the area changed by target, how much of each
lane polygon the road surface still covers (must stay whole), kerb length crossing a lane or a crossing (must be 0).

Run after tools/surface_gaps.py and before tools/road_paving.py (the paving splits the clipped road meshes).

    python tools/junction_bgt.py <build>/ue --region NL --xodr X.xodr [--report-only] [--restore]

Downloads are cached in ``bgt_junction_parts.json`` beside the manifest. Re-running restores from ``junction_backup/``.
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

from twinmodel.export.ue import _tile_index, gltf_to_model, read_glb, write_glb  # noqa: E402

BACKUP = "junction_backup"
CACHE = "bgt_junction_parts.json"
API = "https://api.pdok.nl/kadaster/bgt/ogc/v1/collections/{coll}/items"
COLLECTIONS = ("wegdeel", "ondersteunendwegdeel", "begroeidterreindeel")
CARRIAGEWAY = ("rijbaan", "parkeervlak", "inrit", "woonerf", "OV-baan", "fietspad", "overweg")
FOOTWAY = ("voetpad", "voetgangersgebied", "ruiterpad")
ISLAND = "verkeerseiland"
PLANTED = ("groen", "gras", "struik", "bos", "heide", "riet")
CW_TOL = 0.5          # m beyond the BGT carriageway the road surface may reach (edge registration)
LANE_PAD = 0.3        # m around every OpenDRIVE lane that is never touched
CROSSING_PAD = 1.0    # m around every crossing surface that is never touched
HULL_PAD = 2.0        # m around a junction's connecting lanes: its outline
MIN_M2 = 2.0          # smaller pieces stay road
ISLAND_H = 0.12       # m an island stands above the road
ROAD_KINDS = ("drivable", "parking")
PROVENANCE = "junction surface from the BGT: carriageway clipped, the rest island/pavement/ground (tools/junction_bgt.py)"


def in_nl(region) -> bool:
    return (region or "").upper() == "NL"


# --------------------------------------------------------------------------- data

def fetch(man: dict, cache: Path, log=print, timeout: int = 120) -> list:
    """The BGT's current parts of COLLECTIONS over the twin's box, cached: [{"c", "f", "s", "h", "t", "g"}]
    (collection, functie, fysiek_voorkomen, relatieve_hoogteligging, registration date, geometry in EPSG:28992)."""
    if cache.exists():
        return json.loads(cache.read_text())["parts"]
    import requests
    s, w, n, e = man["bbox_wgs84"]
    parts = []
    for coll in COLLECTIONS:
        params = {"f": "json", "bbox": f"{w},{s},{e},{n}", "limit": 1000,
                  "crs": "http://www.opengis.net/def/crs/EPSG/0/28992",
                  "filter": "eind_registratie IS NULL", "filter-lang": "cql2-text"}
        url = API.format(coll=coll)
        while url:
            for attempt in range(4):
                try:
                    r = requests.get(url, params=params, timeout=timeout,
                                     headers={"User-Agent": "twinmodel-junction-bgt/0.1"})
                    r.raise_for_status()
                    page = r.json()
                    break
                except Exception:  # noqa: BLE001
                    if attempt == 3:
                        raise
                    time.sleep(5 * (attempt + 1))
            for f in page.get("features", []):
                p = f.get("properties") or {}
                if f.get("geometry"):
                    parts.append({"c": coll, "f": p.get("functie") or "", "s": p.get("fysiek_voorkomen") or "",
                                  "h": int(p.get("relatieve_hoogteligging") or 0),
                                  "t": str(p.get("tijdstip_registratie") or p.get("creatiedatum") or "")[:10],
                                  "g": f["geometry"]})
            url = next((lk["href"] for lk in page.get("links", []) if lk.get("rel") == "next"), None)
            params = None
    cache.write_text(json.dumps({"version": 1, "fetched": time.strftime("%Y-%m-%d"),
                                 "source": "BGT via PDOK (CC BY 4.0)", "crs": "EPSG:28992", "parts": parts},
                                separators=(",", ":")))
    log(f"junctions: BGT {len(parts)} parts fetched ({', '.join(COLLECTIONS)})")
    return parts


def target_of(part: dict):
    """What a BGT part makes of road surface over it: "carriageway", "island", "footway", "ground" or None."""
    c, f, s = part["c"], part["f"], part["s"].lower()
    if c == "wegdeel":
        if f.startswith(CARRIAGEWAY):
            return "carriageway"
        if f.startswith(FOOTWAY):
            return "footway"
        return None
    if c == "ondersteunendwegdeel":
        if f == ISLAND:
            return "island"
        return "ground" if any(k in s for k in PLANTED) else None
    if c == "begroeidterreindeel":
        return "ground"
    return None


def regions(man: dict, parts: list, layer: int = 0) -> dict:
    """{target: (multi)polygon in the model frame} of the BGT parts at ``layer`` (relatieve_hoogteligging)."""
    import shapely
    from pyproj import Transformer
    from shapely.geometry import shape
    proj = re.sub(r"\s*\+geoidgrids=\S+|\s*\+vunits=\S+", "", man["geo_reference"])
    tr = Transformer.from_crs("EPSG:28992", proj, always_xy=True)
    by = {}
    for p in parts:
        t = target_of(p)
        if t is None or p["h"] != layer:
            continue
        g = shape(p["g"]).buffer(0)
        if g.is_empty:
            continue
        by.setdefault(t, []).append(shapely.transform(g, lambda xy: np.column_stack(tr.transform(xy[:, 0], xy[:, 1]))))
    return {t: shapely.union_all(gs) for t, gs in by.items()}


# --------------------------------------------------------------------------- where

def protected(xodr: Path, man: dict, ue: Path):
    """(junction outlines, never-touch region, lane polygons): the hull of each junction's connecting lanes plus
    HULL_PAD; every OpenDRIVE lane plus LANE_PAD and every crossing surface plus CROSSING_PAD."""
    import shapely
    from twinmodel import xodrlanes
    lanes = [ln for ln in xodrlanes.lanes(xodr) if ln.type not in ("none",) and not ln.polygon.is_empty
             and ln.polygon.area > 1e-3]
    junc = {}
    for ln in lanes:
        if ln.junction != -1:
            junc.setdefault(ln.junction, []).append(ln.polygon)
    hulls = shapely.union_all([shapely.union_all(ps).convex_hull.buffer(HULL_PAD) for ps in junc.values()]) \
        if junc else shapely.Polygon()
    keep = [ln.polygon.buffer(LANE_PAD) for ln in lanes]
    for a in man["assets"]:
        if a["kind"] == "crossing":
            g = read_glb(ue / a["file"])
            f = g["faces"].astype(np.int64)
            if len(f):
                p = gltf_to_model(g["positions"].astype(float))[f][:, :, :2]
                keep.append(shapely.union_all(shapely.polygons(p)).buffer(CROSSING_PAD))
    return hulls, shapely.union_all(keep), lanes


def road_footprint(man: dict, ue: Path, hulls):
    """The ground plan of the layer 0 road meshes (ROAD_KINDS) near the junction outlines: outside it there is no road
    surface to change, and an island planned there would leave a kerb round nothing (a wall 0.12 m high on a pavement
    or lawn beside the junction)."""
    import shapely
    shapely.prepare(hulls)
    tris = []
    for a in man["assets"]:
        if a["kind"] not in ROAD_KINDS or a["layer"] != 0:
            continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        t = shapely.polygons(gltf_to_model(g["positions"].astype(float))[f][:, :, :2])
        t = t[shapely.intersects(hulls, t) & (shapely.area(t) > 1e-6)]
        if len(t):
            tris.append(shapely.union_all(t, grid_size=0.001))
    if not tris:
        return shapely.Polygon()
    return shapely.union_all(tris).buffer(0.01, join_style="mitre").buffer(-0.01, join_style="mitre")   # seams between triangles


def plan(bgt: dict, hulls, keep, road=None):
    """{target: region} to change: inside a junction outline and on road surface (``road``: road_footprint), beyond the
    carriageway (CW_TOL), outside ``keep``, over a BGT part of that target, pieces of MIN_M2 or more."""
    import shapely
    cw = bgt.get("carriageway")
    zone = hulls if road is None else hulls.intersection(road)
    zone = zone.difference(cw.buffer(CW_TOL)) if cw is not None else zone
    zone = zone.difference(keep)
    out, claimed = {}, None
    for t in ("island", "footway", "ground"):        # an island over a verge is an island
        g = bgt.get(t)
        if g is None or zone.is_empty:
            continue
        r = zone.intersection(g)
        if claimed is not None:
            r = r.difference(claimed)
        r = shapely.union_all([p for p in getattr(r, "geoms", [r]) if p.geom_type == "Polygon" and p.area >= MIN_M2]) \
            if not r.is_empty else r
        if not r.is_empty:
            out[t] = r
            claimed = r if claimed is None else claimed.union(r)
    return out


# --------------------------------------------------------------------------- mesh

def _sibling(man: dict, kinds, tile):
    cand = [a for a in man["assets"] if a["kind"] in kinds and list(a["tile"]) == list(tile) and not a.get("junction_bgt")]
    if not cand:
        cand = [a for a in man["assets"] if a["kind"] in kinds and not a.get("junction_bgt")]
    cand.sort(key=lambda a: (kinds.index(a["kind"]), -a.get("triangles", 0)))
    return cand[0] if cand else None


def _fit_uv(v, uv):
    a = np.column_stack([v[:, 0], v[:, 1], np.ones(len(v))])
    coef, *_ = np.linalg.lstsq(a, uv, rcond=None)
    return coef


def _kerb(region, v_top_z, h):
    """Kerb faces round an island: [(v, f, n)] quads from the road (z - h) up to the island's top z, outward normals."""
    out = []
    for poly in getattr(region, "geoms", [region]):
        # (shapely 2 makes a new ring object on every .exterior: 'ring is not poly.exterior' was always true and
        # turned every kerb face into its island, DelftCentre 861/846 black: the road side culled, the shaded inner
        # face seen under the plate; net80 2026-12-24)
        for hole, ring in [(False, poly.exterior)] + [(True, r) for r in poly.interiors]:
            c = np.asarray(ring.coords)[:, :2]
            ccw = ring.is_ccw
            for (x0, y0), (x1, y1) in zip(c[:-1], c[1:]):
                L = float(np.hypot(x1 - x0, y1 - y0))
                if L < 1e-3:
                    continue
                z0, z1 = v_top_z(x0, y0), v_top_z(x1, y1)
                nx, ny = (y1 - y0) / L, -(x1 - x0) / L            # right of the edge: outward for a CCW exterior
                if not ccw:
                    nx, ny = -nx, -ny
                if hole:
                    nx, ny = -nx, -ny
                v = np.array([[x0, y0, z0 - h], [x1, y1, z1 - h], [x1, y1, z1], [x0, y0, z0]])
                f = np.array([[0, 1, 2], [0, 2, 3]])
                # orient the faces to the outward normal
                fn = np.cross(v[1] - v[0], v[2] - v[0])
                if fn[0] * nx + fn[1] * ny < 0:
                    f = f[:, [0, 2, 1]]
                out.append((v, f, np.tile([nx, ny, 0.0], (4, 1))))
    return out


def _kerb_uv(q, along0):
    """UVs of one kerb quad of :func:`_kerb` (bottom 0-1, top 2-3): the risers' CurbDirty mapping
    (twinmodel.export.ue._curb_band_uv), so the face samples the atlas's stone band and not its dark
    upper part (DelftCentre 861/846 island kerbs were black with metric (along, height) UVs)."""
    from twinmodel.export.ue import _curb_band_uv
    a1 = along0 + float(np.hypot(*(q[1, :2] - q[0, :2])))
    return np.array([_curb_band_uv(along0, q[3, 2], q[0, 2]), _curb_band_uv(a1, q[2, 2], q[1, 2]),
                     _curb_band_uv(a1, q[2, 2], q[2, 2]), _curb_band_uv(along0, q[3, 2], q[3, 2])])


def apply(ue: Path, region: str = "NL", xodr: Path | None = None, report_only: bool = False, log=print) -> dict:
    """Clip the junctions (see the module doc). -> report."""
    import shapely
    from cycle_paths import split_mesh
    ue = Path(ue)
    if not in_nl(region) or xodr is None or not Path(xodr).exists():
        return {"skipped": "not a Dutch twin with an OpenDRIVE"}
    restore(ue)
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    try:
        parts = fetch(man, ue / CACHE, log)
    except Exception as err:  # noqa: BLE001 - a refinement: the junctions stay as built without the BGT
        log(f"junctions: no BGT ({type(err).__name__}: {err}): junctions stay as built")
        return {"skipped": f"no BGT: {err}"}
    bgt = regions(man, parts, 0)
    hulls, keep, lanes = protected(Path(xodr), man, ue)
    todo = plan(bgt, hulls, keep, road_footprint(man, ue, hulls))
    rep = {"region": "NL", "planned_m2": {t: round(g.area, 1) for t, g in todo.items()}}
    if report_only or not todo:
        log(f"junctions: {rep}")
        return rep
    allr = shapely.union_all(list(todo.values()))
    shapely.prepare(allr)
    (ue / BACKUP).mkdir(exist_ok=True)
    shutil.copy2(mp, ue / BACKUP / "manifest.json")
    made = {t: [] for t in todo}          # target -> [(v, f, tile)] pieces at the road's height
    for a in [a for a in man["assets"] if a["kind"] in ROAD_KINDS and a["layer"] == 0]:
        bb = a.get("bbox_ue") or {}
        if bb:
            x0, x1 = sorted([bb["min"][0] / 100.0, bb["max"][0] / 100.0])
            y0, y1 = sorted([-bb["min"][1] / 100.0, -bb["max"][1] / 100.0])
            if not allr.intersects(shapely.box(x0, y0, x1, y1)):
                continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        v = gltf_to_model(g["positions"].astype(float))
        n = gltf_to_model(g["normals"].astype(float))
        uv = g["uvs"].astype(float)
        cut_any = False
        rest = (v, n, uv, f)
        for t, reg in todo.items():
            rv, rn, ruv, rf = rest
            if not len(rf):
                break
            rest, red, m2 = split_mesh(rv, rn, ruv, rf, reg)
            if m2 > 0 and len(red[2]):
                cut_any = True
                made[t].append((red[0], red[2], tuple(a["tile"])))
        if not cut_any:
            continue
        _backup(ue, a["file"])
        vr, nr, uvr, fr = rest
        if len(fr) == 0:
            vr, nr, fr, uvr = v[:1], n[:1], np.zeros((1, 3), np.int64), uv[:1]
        bbox = write_glb(ue / a["file"], a["asset"], vr, nr, uvr, fr, g["material"])
        a.update(vertices=int(len(vr)), triangles=int(len(fr)), bbox_ue=bbox)
    new, area = [], {}
    name = man["name"]
    kinds = {"island": ("sidewalk",), "footway": ("sidewalk",), "ground": ("ground", "groundplane")}
    for t, pieces in made.items():
        by_tile = {}
        for v, f, tile in pieces:
            by_tile.setdefault(tile, []).append((v, f))
        for tile, ps in sorted(by_tile.items()):
            sib = _sibling(man, kinds[t], tile)
            if sib is None:
                continue
            vs, fs, off = [], [], 0
            for v, f in ps:
                vs.append(v)
                fs.append(f + off)
                off += len(v)
            v, f = np.concatenate(vs), np.concatenate(fs)
            lift = ISLAND_H if t == "island" else 0.0
            v = v + np.array([0.0, 0.0, lift])
            sg = read_glb(ue / sib["file"])
            coef = _fit_uv(gltf_to_model(sg["positions"].astype(float)), sg["uvs"].astype(float))
            uvn = np.column_stack([v[:, 0], v[:, 1], np.ones(len(v))]) @ coef
            nrm = np.tile([0.0, 0.0, 1.0], (len(v), 1))
            asset = f"{name}_jb_{t}_{tile[0]}_{tile[1]}_{len(new)}".replace("-", "m")
            rel = f"meshes/junctions/{asset}.glb"
            (ue / rel).parent.mkdir(parents=True, exist_ok=True)
            bbox = write_glb(ue / rel, asset, v, nrm, uvn, f, sg["material"])
            e = {kk: vv for kk, vv in sib.items() if kk in ("material", "semantic", "texture")}
            e.update(kind=sib["kind"], file=rel, asset=asset, layer=0, tile=list(tile), vertices=int(len(v)),
                     triangles=int(len(f)), bbox_ue=bbox, junction_bgt=t, provenance=PROVENANCE)
            new.append(e)
            tri = v[f]
            area[t] = area.get(t, 0.0) + float(0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0],
                                                                                tri[:, 2] - tri[:, 0]), axis=1).sum())
            if t == "island":
                # kerb faces round the island pieces of this tile, from the road up to the island top
                reg = todo["island"].intersection(shapely.box(tile[0] * man["tile_m"], tile[1] * man["tile_m"],
                                                              (tile[0] + 1) * man["tile_m"], (tile[1] + 1) * man["tile_m"]))
                if reg.is_empty:
                    continue
                pts = v[:, :2]

                def ztop(x, y, pts=pts, v=v):
                    return float(v[int(np.argmin((pts[:, 0] - x) ** 2 + (pts[:, 1] - y) ** 2)), 2])
                quads = _kerb(reg, ztop, ISLAND_H)
                if not quads:
                    continue
                kv, kf, kn, kuv, off, run = [], [], [], [], 0, 0.0
                for qv, qf, qn in quads:
                    kv.append(qv)
                    kf.append(qf + off)
                    kn.append(qn)
                    kuv.append(_kerb_uv(qv, run))
                    run += float(np.hypot(*(qv[1, :2] - qv[0, :2])))
                    off += 4
                kv, kf, kn, kuv = np.concatenate(kv), np.concatenate(kf), np.concatenate(kn), np.concatenate(kuv)
                ksib = _sibling(man, ("riser", "curb"), tile)
                asset = f"{name}_jb_kerb_{tile[0]}_{tile[1]}_{len(new)}".replace("-", "m")
                rel = f"meshes/junctions/{asset}.glb"
                mat = (ksib or {}).get("material", "riser")
                bbox = write_glb(ue / rel, asset, kv, kn, kuv, kf, mat)
                e = {kk: vv for kk, vv in (ksib or {}).items() if kk in ("material", "semantic", "texture")}
                e.update(kind=(ksib or {}).get("kind", "riser"), file=rel, asset=asset, layer=0, tile=list(tile),
                         vertices=int(len(kv)), triangles=int(len(kf)), bbox_ue=bbox, junction_bgt="kerb",
                         provenance=PROVENANCE)
                e.setdefault("material", "riser")
                new.append(e)
    man["assets"].extend(new)
    rep.update(changed_m2={t: round(m, 1) for t, m in sorted(area.items())}, assets=len(new),
               gates=gates(todo, lanes))
    man["junction_bgt"] = {"version": 1, "report": rep, "files": [a["file"] for a in new]}
    mp.write_text(json.dumps(man, indent=1))
    log(f"junctions: {rep}")
    return rep


def gates(todo: dict, lanes: list) -> dict:
    """Lane area the change reaches (must be 0) and island kerb metres across a lane (must be 0)."""
    import shapely
    allr = shapely.union_all(list(todo.values())) if todo else shapely.Polygon()
    lane_u = shapely.union_all([ln.polygon for ln in lanes]) if lanes else shapely.Polygon()
    isl = todo.get("island")
    kerb_in = isl.boundary.intersection(lane_u).length if isl is not None and not isl.is_empty else 0.0
    return {"lane_m2_touched": round(allr.intersection(lane_u).area, 2), "island_kerb_m_on_lanes": round(kerb_in, 2)}


def _backup(ue: Path, rel: str):
    src, dst = ue / rel, ue / BACKUP / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def restore(ue: Path) -> bool:
    """Undo a previous run: the road meshes from the backup, this step's assets out of the manifest."""
    ue = Path(ue)
    bk, mp = ue / BACKUP, ue / "manifest.json"
    man = json.loads(mp.read_text())
    if not bk.exists() and not man.get("junction_bgt"):
        return False
    if bk.exists():
        for p in bk.rglob("*"):
            if p.is_file() and p.name != "manifest.json":
                shutil.copy2(p, ue / p.relative_to(bk))
    gone = {a["file"] for a in man["assets"] if a.get("junction_bgt")}
    man["assets"] = [a for a in man["assets"] if not a.get("junction_bgt")]
    if bk.exists() and (bk / "manifest.json").exists():
        old = {a["file"]: a for a in json.loads((bk / "manifest.json").read_text())["assets"]}
        for a in man["assets"]:      # the road meshes' counts and boxes as before the cut
            o = old.get(a["file"])
            if o is not None and a["kind"] in ROAD_KINDS:
                a.update({k: o[k] for k in ("vertices", "triangles", "bbox_ue") if k in o})
    for rel in gone:
        (ue / rel).unlink(missing_ok=True)
    man.pop("junction_bgt", None)
    mp.write_text(json.dumps(man, indent=1))
    if bk.exists():
        shutil.rmtree(bk)
    return True


def fix_kerbs(ue: Path, log=print) -> dict:
    """Turn island kerb faces that look into their island (exports made before the _kerb fix of 2026-12-24) to
    face the road, in place: winding reversed, normals negated. -> {"assets": [changed asset names], "faces": n}.
    The baked level then needs ue/reimport_meshes.py with those assets."""
    import shapely
    ue = Path(ue)
    man = json.loads((ue / "manifest.json").read_text())
    tri = []
    for a in man["assets"]:
        if "_jb_island_" in a["asset"] and (ue / a["file"]).exists():
            g = read_glb(ue / a["file"])
            tri.append(gltf_to_model(g["positions"].astype(float))[g["faces"].astype(np.int64)])
    if not tri:
        return {"assets": [], "faces": 0}
    tree = shapely.STRtree(shapely.polygons(np.concatenate(tri)[:, :, :2]))
    changed, faces = [], 0
    for a in man["assets"]:
        if "_jb_kerb_" not in a["asset"] or not (ue / a["file"]).exists():
            continue
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        n = gltf_to_model(g["normals"].astype(float)) if g.get("normals") is not None else None
        f = g["faces"].astype(np.int64).copy()
        if n is None or not len(f):
            continue
        t = v[f]
        fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        L = np.linalg.norm(fn[:, :2], axis=1)
        ok = L > 1e-9
        d = np.zeros((len(f), 2))
        d[ok] = fn[ok, :2] / L[ok, None]
        c = t.mean(1)[:, :2]
        qf, qb = c + 0.1 * d, c - 0.1 * d
        inf = np.zeros(len(f), bool); inb = np.zeros(len(f), bool)
        i, _ = tree.query(shapely.points(qf[:, 0], qf[:, 1]), predicate="intersects"); inf[i] = True
        i, _ = tree.query(shapely.points(qb[:, 0], qb[:, 1]), predicate="intersects"); inb[i] = True
        bad = ok & inf & ~inb
        if not bad.any():
            continue
        f[bad] = f[bad][:, [0, 2, 1]]
        verts = np.unique(f[bad])
        n[verts] = -n[verts]
        write_glb(ue / a["file"], a["asset"], v, n, g["uvs"], f, a.get("material", "riser"))
        changed.append(a["asset"])
        faces += int(bad.sum())
    log(f"island kerbs turned to the road: {faces} faces in {len(changed)} meshes")
    return {"assets": changed, "faces": faces}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue")
    ap.add_argument("--region", default="NL")
    ap.add_argument("--xodr")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--fix-kerbs", action="store_true", help="turn island kerbs that look into their island (exports "
                                                              "before 2026-12-24) to the road, in place; prints the assets")
    a = ap.parse_args(argv)
    if a.fix_kerbs:
        print(json.dumps(fix_kerbs(Path(a.ue))))
        return
    if a.restore:
        print("restored" if restore(Path(a.ue)) else "nothing to restore")
        return
    rep = apply(Path(a.ue), a.region, Path(a.xodr) if a.xodr else None, report_only=a.report_only)
    print(json.dumps(rep))


if __name__ == "__main__":
    main()
