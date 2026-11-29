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

    python tools/cycle_paths.py <build>/ue [--region NL] [--xodr XODR] [--xodr-out OUT] [--restore]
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
MIN_PIECE_M2 = 0.02     # split pieces smaller than this are dropped (slivers)
TILE_M = paving_textures.TILE_M
BGT_API = "https://api.pdok.nl/kadaster/bgt/ogc/v1/collections/wegdeel/items"
BGT_CREDIT = "BGT via PDOK (CC BY 4.0)"
PROVENANCE = "red cycle paths: BGT fietspad / OpenDRIVE biking lanes, procedural red asphalt (tools/cycle_paths.py)"


# --------------------------------------------------------------------------- where

def _model_proj(man: dict) -> str:
    return re.sub(r"\s*\+geoidgrids=\S+|\s*\+vunits=\S+", "", man["geo_reference"])


def fetch_bgt(man: dict, cache: Path, log=print, timeout=120) -> list:
    """The BGT's closed-surface cycle paths over the twin's box: [ring, ...] in the model frame (cached)."""
    if cache.exists():
        data = json.loads(cache.read_text())
    else:
        import requests
        from pyproj import Transformer
        s, w, n, e = man["bbox_wgs84"]
        params = {"f": "json", "bbox": f"{w},{s},{e},{n}", "limit": 1000, "crs": "http://www.opengis.net/def/crs/EPSG/0/28992",
                  "filter": "eind_registratie IS NULL AND functie = 'fietspad'", "filter-lang": "cql2-text"}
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
        rings = []
        for f in feats:
            p, g = f.get("properties") or {}, f.get("geometry")
            if g is None or (p.get("relatieve_hoogteligging") or 0) != 0:
                continue
            if (p.get("fysiek_voorkomen") or "") != "gesloten verharding":
                continue
            polys = g["coordinates"] if g["type"] == "MultiPolygon" else [g["coordinates"]] \
                if g["type"] == "Polygon" else []
            for poly in polys:
                out = []
                for ring in poly:
                    lon, lat = to_ll.transform([c[0] for c in ring], [c[1] for c in ring])
                    out.append([[round(a, 7), round(b, 7)] for a, b in zip(lon, lat)])
                rings.append(out)
        data = {"version": 1, "fetched": time.strftime("%Y-%m-%d"), "source": BGT_CREDIT, "polygons": rings}
        cache.write_text(json.dumps(data, separators=(",", ":")))
        log(f"cycle paths: BGT {len(rings)} closed-surface cycle path polygons fetched")
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", _model_proj(man), always_xy=True)
    out = []
    for poly in data["polygons"]:
        rr = []
        for ring in poly:
            xs, ys = tr.transform([c[0] for c in ring], [c[1] for c in ring])
            rr.append(list(zip(xs, ys)))
        out.append(rr)
    return out


CARRIAGEWAY_KINDS = ("drivable", "parking")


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


def _triangles(geom):
    """Triangles [(3, 2) arrays] covering a polygonal shapely geometry (constrained Delaunay)."""
    import shapely
    out = []
    if geom is None or geom.is_empty:
        return out
    for poly in getattr(geom, "geoms", [geom]):
        if poly.geom_type != "Polygon" or poly.area < MIN_PIECE_M2:
            continue
        for t in shapely.constrained_delaunay_triangles(poly).geoms:
            co = np.asarray(t.exterior.coords)[:3]
            if len(co) == 3:
                out.append(co)
    return out


def split_mesh(v, n, uv, f, red, prepared=None):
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
    for i in np.nonzero(across)[0]:
        ids = f[i]
        a, b, c = v[ids[0]], v[ids[1]], v[ids[2]]
        tp = polys[i]
        for bucket, geom in (("red", tp.intersection(red)), ("rest", tp.difference(red))):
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

    def cat(lst, w):
        return np.concatenate(lst) if lst else np.zeros((0, w))
    rest = (cat(rest_v, 3), cat(rest_n, 3), cat(rest_uv, 2), cat(rest_f, 3).astype(np.int64))
    redp = (cat(red_v, 3), cat(red_n, 3), cat(red_f, 3).astype(np.int64))
    return rest, redp, red_area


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
        man = keep_later(json.loads(mp.read_text()), man, own=("cycle_paths",), own_textures=("paving_red",))
        man["assets"] = [a for a in man["assets"] if not a.get("cycle_path")]
        mp.write_text(json.dumps(man, indent=1))
    else:
        man["assets"] = [a for a in man["assets"] if not a.get("cycle_path")]
        man.pop("cycle_paths", None)
        mp.write_text(json.dumps(man, indent=1))
    return True


def apply(ue: Path, region: str = "NL", xodr=None, bgt=True, log=print, tex_px: int = 2048) -> dict:
    ue = Path(ue)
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
    if red is None or red.is_empty:
        log("cycle paths: none")
        return {"area_m2": 0.0, "region": region, **where}
    import shapely
    shapely.prepare(red)
    if red_cw is not None:
        shapely.prepare(red_cw)
    (ue / BACKUP).mkdir(exist_ok=True)
    shutil.copy2(mp, ue / BACKUP / "manifest.json")
    rx0, ry0, rx1, ry1 = red.bounds
    new_assets, area, t0 = [], {}, time.time()
    for a in [a for a in man["assets"] if a["kind"] in TARGET_KINDS]:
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
        rest, redp, m2 = split_mesh(v, nrm, uv, f, paint, prepared=True)
        if len(redp[2]) == 0:
            continue
        _backup(ue, a["file"])
        asset = f"{a['asset']}_cy"
        rel = f"meshes/cycle/{asset}.glb"
        (ue / rel).parent.mkdir(parents=True, exist_ok=True)
        bbox = write_glb(ue / rel, asset, redp[0], redp[1], redp[0][:, :2] / TILE_M, redp[2], KEY)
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
    man["assets"].extend(new_assets)
    if new_assets:
        man.setdefault("textures", {})[KEY] = paving_textures.write(STYLE, ue / "textures", man["name"], tex_px)
    report = {"region": region, **where, "painted_m2": {k: round(x, 1) for k, x in sorted(area.items())},
              "assets": len(new_assets), "seconds": round(time.time() - t0, 1)}
    man["cycle_paths"] = {"version": 1, "report": report, "files": [x["file"] for x in new_assets],
                          "credit": [BGT_CREDIT] if where.get("bgt") else []}
    mp.write_text(json.dumps(man, indent=1))
    if where.get("bgt"):
        att = ue / (man.get("attribution") or "ATTRIBUTION.md")
        if att.exists() and BGT_CREDIT not in att.read_text(encoding="utf-8"):
            with att.open("a", encoding="utf-8") as fh:
                fh.write(f"\n- Red cycle paths: {BGT_CREDIT}, wegdeel fietspad (tools/cycle_paths.py)\n")
    log(f"cycle paths: {report}")
    return report


def mark_xodr(src: Path, dst: Path, add: str = STYLE) -> str:
    """Copy the OpenDRIVE with ``add`` in its header's twinPaving user data (kept with the styles already there)."""
    text = Path(src).read_text(encoding="utf-8")
    old = xodrlanes.read_user_data(src, "twinPaving") or ""
    styles = sorted({s for s in old.split(",") if s} | {add})
    text = re.sub(r'[ \t]*<userData code="twinPaving"[^>]*/>\r?\n?', "", text)
    tag = f'<userData code="twinPaving" value="{",".join(styles)}"/>'
    m = re.search(r"<header\b[^>]*?(/?)>", text)
    if m is None:
        raise ValueError("no <header> in " + str(src))
    if m.group(1) == "/":
        text = text[:m.start()] + m.group(0)[:-2] + ">\n        " + tag + "\n    </header>" + text[m.end():]
    else:
        text = text[:m.end()] + "\n        " + tag + text[m.end():]
    Path(dst).write_text(text, encoding="utf-8")
    return ",".join(styles)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue")
    ap.add_argument("--region", default=None, help="ISO country (default: the manifest's)")
    ap.add_argument("--xodr", help="the level's OpenDRIVE (biking lanes in, car lanes out)")
    ap.add_argument("--xodr-out", help="write a copy of --xodr with red_asphalt in its twinPaving header")
    ap.add_argument("--no-bgt", action="store_true")
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args(argv)
    ue = Path(args.ue)
    if args.restore:
        print("restored" if restore(ue) else "nothing to restore")
        return 0
    man = json.loads((ue / "manifest.json").read_text())
    region = (args.region or man.get("country") or "").upper()
    rep = apply(ue, region, args.xodr, bgt=not args.no_bgt)
    if args.xodr and args.xodr_out and rep.get("assets"):
        print("twinPaving: " + mark_xodr(Path(args.xodr), Path(args.xodr_out)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
