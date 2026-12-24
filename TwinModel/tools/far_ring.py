"""Far landscape ring for a twin export: the real land around it out to the horizon (twinmodel.farring).

    python tools/far_ring.py <export>/ue                    # writes <export>/ue/far_ring/ and names it in the manifest
    python tools/far_ring.py <export>/ue --out ~/farring/ehv_centre --no-record   # an export kept as it is

    # a generated map (coupled-carla): no twin meshes, the seam at the scenery ground's height
    python tools/far_ring.py --name Hoek --origin 51.98 4.13 --inner -600 -500 700 650 --seam-z 0.0 --out maps/hoek/far_ring

Writes ``far_ring.json`` (schema twinmodel-farring/1: the assets with kind, semantic, material and bbox; the textures;
the haze settings; the providers; the numbers), ``meshes/*.glb``, ``textures/*`` and ``ATTRIBUTION_far_ring.md``
(every source with its licence), plus ``preview.jpg`` (the mid photo with the twin's outline). ue/bake_far_ring.py
puts it into the baked level (or bake_level.py does, when the manifest names a ``far_ring``).

The ring's inner edge is the twin's ground extent (its ``groundplane`` tiles; else every ground-ish asset) and its
seam height the twin's lowest ground vertex near each perimeter point. Data are cached in ``--cache`` (default
<export>/data/far_ring_cache), so a second run is offline.
"""
from __future__ import annotations

import argparse
import datetime as _dt
import json
import logging
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from twinmodel import farring as fr  # noqa: E402
from twinmodel import farwater as fw  # noqa: E402
from twinmodel.frame import LocalFrame  # noqa: E402

GROUND_KINDS = ("groundplane", "ground", "verge", "drivable", "sidewalk", "parking", "crossing")
SEMANTIC = {"farring_ground": "Terrain", "farring_roofs": "Building", "farring_walls": "Building",
            "farring_canopy": "Vegetation", "farring_water": "Water", "farring_shore": "Terrain",
            "farring_marker": "Other"}
SHADOWS = {"farring_ground": False, "farring_roofs": True, "farring_walls": True, "farring_canopy": True,
           "farring_water": False, "farring_shore": False, "farring_marker": False}
# (only in the near photo tiles: beyond 2.5 km shadows add cost and nothing a camera can see through the haze)


def say(msg):
    print(f"[far_ring] {msg}", flush=True)


# --------------------------------------------------------------------------- the twin's side

def twin_extent(man: dict, ue_dir: Path):
    """(inner rect in model metres, seam points (N, 3)) from the export's ground tiles."""
    from twinmodel.export.ue import gltf_to_model, read_glb
    assets = [a for a in man.get("assets", []) if a.get("kind") == "groundplane"]
    if not assets:
        assets = [a for a in man.get("assets", []) if a.get("kind") in GROUND_KINDS]
    if not assets:
        b = man["bbox_ue"]
        rect = (b["min"][0] / 100, -b["max"][1] / 100, b["max"][0] / 100, -b["min"][1] / 100)
        return rect, None
    # the twin's water counts too: at EuropoortPort it goes 57 m further than any ground, and the ring's water, begun at
    # the ground's edge, lay in the same plane over it (2026-12-17)
    ext = assets + [a for a in man.get("assets", []) if a.get("kind") in ("water", "water_still")]
    mins = np.array([a["bbox_ue"]["min"] for a in ext]); maxs = np.array([a["bbox_ue"]["max"] for a in ext])
    rect = (float(mins[:, 0].min()) / 100, float(-maxs[:, 1].max()) / 100,
            float(maxs[:, 0].max()) / 100, float(-mins[:, 1].min()) / 100)
    band = 40.0
    pts = []
    for a in assets:
        bb = a["bbox_ue"]
        x0, x1 = bb["min"][0] / 100, bb["max"][0] / 100
        y0, y1 = -bb["max"][1] / 100, -bb["min"][1] / 100
        if x0 > rect[0] + band and x1 < rect[2] - band and y0 > rect[1] + band and y1 < rect[3] - band:
            continue
        try:
            g = read_glb(ue_dir / a["file"])
        except Exception as exc:  # noqa: BLE001
            say(f"cannot read {a['file']}: {exc}")
            continue
        p = gltf_to_model(g["positions"])
        d = np.minimum(np.minimum(p[:, 0] - rect[0], rect[2] - p[:, 0]), np.minimum(p[:, 1] - rect[1], rect[3] - p[:, 1]))
        pts.append(p[d < band])
    pts = np.concatenate(pts) if pts else None
    return rect, pts


def water_edge(man: dict, ue_dir: Path, rect, tol: float = 1.0):
    """(N, 3) model-frame vertices of the twin's water surfaces on its outer edge, or None."""
    from twinmodel.export.ue import gltf_to_model, read_glb
    pts = []
    for a in man.get("assets", []):
        if a.get("kind") not in ("water", "water_still"):
            continue
        bb = a["bbox_ue"]
        if (bb["min"][0] / 100 > rect[0] + tol and bb["max"][0] / 100 < rect[2] - tol
                and -bb["max"][1] / 100 > rect[1] + tol and -bb["min"][1] / 100 < rect[3] - tol):
            continue
        p = gltf_to_model(read_glb(ue_dir / a["file"])["positions"])
        d = np.minimum(np.minimum(p[:, 0] - rect[0], rect[2] - p[:, 0]), np.minimum(p[:, 1] - rect[1], rect[3] - p[:, 1]))
        pts.append(p[d < tol])
    pts = np.concatenate(pts) if pts else np.zeros((0, 3))
    return pts if len(pts) else None


def ring_water(args, frame, spec, rect, iso2, raw_surface, dem, edge_pts, cache, mid_box):
    """(RingWater or None, near water polygons, credits): where the ring's water is and how high it stands."""
    from types import SimpleNamespace
    from twinmodel.ingest import farring_data as fd
    from twinmodel.ingest.water_data import gather
    m = spec.near_km * 1000
    box = (rect[0] - m, rect[1] - m, rect[2] + m, rect[3] + m)
    stub = SimpleNamespace(bbox_wgs84=fd.model_box_to_swne(frame, box), elevation=None,
                           metadata={"profile": {"iso2": iso2}})
    data = gather(stub, frame, cache, port_tile_dir=args.water_tile, survey=False)
    geom = fw.near_water(data["cands"], box, data.get("covered"))
    credits = list(data["credits"]) if not geom.is_empty else []
    if not data["sources"]:                       # every source failed: land cover near the twin too
        say("water: no water outlines: land cover's 10 m water near the twin")
        t = fd.water_mask(frame, box, 10.0, cache)
        if t is not None:
            g = fw.WaterGrid(fw.drop_small(t >= 0.5, 10.0, fw.NEAR_MIN_M2), box, 10.0, lambda b, s: 0.0, 0)
            geom = fw.mask_polygons(g, 8.0)
    twin_level = fw.edge_levels(edge_pts)
    known = fw.near_water([c for c in data["cands"] if c.level is not None], box)
    kmask = fw.rasterize(known, box, fw.NEAR_CELL_M)

    def near_level(body, shore):
        lv = twin_level(*body)
        if lv is not None:
            return lv
        c = ((body[0] - box[0]) / fw.NEAR_CELL_M).astype(int); r = ((box[3] - body[1]) / fw.NEAR_CELL_M).astype(int)
        if kmask[r, c].mean() > 0.3:
            return args.z_offset                  # navigable port water and the sea: 0 m
        return fw.shore_level(raw_surface, shore)
    near = fw.WaterGrid(fw.rasterize(geom, box, fw.NEAR_CELL_M), box, fw.NEAR_CELL_M, near_level)
    mid, cell = None, args.water_cell
    t = fd.water_mask(frame, mid_box, cell, cache)
    if t is not None:
        def mid_level(body, shore):
            on = near.distance(*body)             # runs on from a near water: its level
            j = np.isfinite(on) & (on > 0)
            if j.any():
                return float(np.median(near.level(body[0][j], body[1][j])))
            k = max(1, len(body[0]) // 20000)
            z = float(np.nanpercentile(dem(body[0][::k], body[1][::k]), 30))
            return args.z_offset if abs(z - args.z_offset) < 1.0 else z
        mid = fw.WaterGrid(fw.drop_small(t >= 0.5, cell, fw.MID_MIN_M2), mid_box, cell, mid_level)
        credits.append("esa_worldcover")
    if not near.mask.any() and (mid is None or not mid.mask.any()):
        return None, geom, []
    say(f"water: near {near.mask.mean() * 100:.1f} % in {len(near.levels)} bodies "
        f"{[(b['area_m2'], b['level_m']) for b in sorted(near.levels, key=lambda b: -b['area_m2'])[:6]]}, "
        f"beyond {0 if mid is None else round(mid.mask.mean() * 100, 1)} % in {0 if mid is None else len(mid.levels)}")
    return fw.RingWater(spec, near, mid), geom, credits


def facade_means(man: dict, ue_dir: Path) -> list:
    from PIL import Image
    out = []
    for key, t in (man.get("textures") or {}).items():
        if not key.startswith("facade_") or not t.get("base_color"):
            continue
        try:
            im = Image.open(ue_dir / t["base_color"]).convert("RGB").resize((32, 32))
            out.append(tuple(np.asarray(im, dtype=np.float64).reshape(-1, 3).mean(axis=0)))
        except Exception:  # noqa: BLE001
            continue
    return out


def country(man: dict, ue_dir: Path, given):
    if given:
        return given.upper()
    for f in (ue_dir / "place.json",):
        try:
            c = json.loads(f.read_text()).get("country")
            if c:
                return str(c).upper()
        except Exception:  # noqa: BLE001
            pass
    try:
        from twinmodel.export.realbuildings import twin_iso2
        return twin_iso2(ue_dir.parent, man)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- writing

def save_jpg(path: Path, rgb: np.ndarray, quality: int = 90):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb)).save(path, quality=quality)


def save_png(path: Path, rgb: np.ndarray):
    from PIL import Image
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.ascontiguousarray(rgb)).save(path)


def crop_region(photo: np.ndarray, pbox, res: float, rbox, px: int) -> np.ndarray:
    """The part of a north-up photo (extent ``pbox`` at ``res``) under ``rbox``, resampled to px x px; outside the
    photo the edge pixels continue."""
    from PIL import Image
    H, W = photo.shape[:2]
    c0 = (rbox[0] - pbox[0]) / res; c1 = (rbox[2] - pbox[0]) / res
    r0 = (pbox[3] - rbox[3]) / res; r1 = (pbox[3] - rbox[1]) / res
    im = Image.fromarray(photo)
    return np.asarray(im.transform((px, px), Image.EXTENT, (c0, r0, c1, r1), Image.BILINEAR))


def photo_grid(photo: np.ndarray, pbox, res: float, box, cell: float, shape) -> np.ndarray:
    """The photo averaged onto a canopy grid (north-up cells of ``cell`` m from box's top-left, ``shape`` (H, W)):
    H x W x 3 float, the photo's edge colours outside it."""
    from PIL import Image
    H, W = shape
    c0 = (box[0] - pbox[0]) / res; c1 = (box[0] + W * cell - pbox[0]) / res
    r0 = (pbox[3] - box[3]) / res; r1 = (pbox[3] - (box[3] - H * cell)) / res
    k = max(1, min(8, int(round(cell / res))))         # k x k bilinear samples per cell, averaged
    im = Image.fromarray(photo)
    a = np.asarray(im.transform((W * k, H * k), Image.EXTENT, (c0, r0, c1, r1), Image.BILINEAR), dtype=np.float32)
    return a.reshape(H, k, W, k, 3).mean(axis=(1, 3))


CANOPY_DARK = 0.62       # a canopy is seen from the side and in its own shade: its photo texture this much darker
CANOPY_TEX_PX = 2048


# the far woods' other looks (2026-12-18), switched with the near trees by coupled-carla's season.far_trees: autumn
# yellow-ochre and brown as the near maples' tints (bake_far_ring.AUTUMN_TINTS), bare the grey-brown of twigs and
# trunks, lighter than a leafy crown's shade; multipliers on the canopy's green copy's grey, with its photo's detail
CANOPY_LOOKS = {"autumn": (1.17, 1.00, 0.64), "bare": (1.02, 0.93, 0.82)}
CANOPY_LOOK_GAIN = {"autumn": 1.06, "bare": 1.18}
CANOPY_LOOK_CHROMA = {"autumn": 0.45, "bare": 0.25}      # how much of the photo's own colour stays


def canopy_texture(img: np.ndarray, look: str = "green") -> np.ndarray:
    """The canopy's copy of a region photo: darker, a little greener (crowns from the side, not from above), at most
    CANOPY_TEX_PX (the same UVs as the photo). look autumn / bare (CANOPY_LOOKS): the same woods in that season."""
    from PIL import Image
    a = np.asarray(img, dtype=np.float32)
    if a.shape[0] > CANOPY_TEX_PX:
        a = np.asarray(Image.fromarray(img).resize((CANOPY_TEX_PX, CANOPY_TEX_PX), Image.BOX), dtype=np.float32)
    g = a.mean(axis=-1, keepdims=True)
    a = g + 1.15 * (a - g)                       # a little more saturated
    a = a * CANOPY_DARK * np.array([0.92, 1.0, 0.85], np.float32)
    if look in CANOPY_LOOKS:
        g = a.mean(axis=-1, keepdims=True)
        a = g * CANOPY_LOOK_GAIN[look] * np.array(CANOPY_LOOKS[look], np.float32) + CANOPY_LOOK_CHROMA[look] * (a - g)
    return np.clip(a + 0.5, 0, 255).astype(np.uint8)


def write_part(out: Path, name: str, part: fr.MeshPart, material: str, kind: str, region_key: str, assets: list,
               look: str | None = None):
    from twinmodel.export.ue import write_glb
    if part is None or part.n_tris == 0:
        return
    nrm = part.normals if part.normals is not None else fr.vertex_normals(part.positions, part.faces)
    rel = f"meshes/{name}.glb"
    bbox = write_glb(out / rel, name, part.positions, nrm, part.uvs, part.faces, material)
    assets.append({"file": rel, "asset": name, "kind": kind, "semantic": SEMANTIC[kind], "material": material,
                   "region": region_key, "vertices": int(len(part.positions)), "triangles": part.n_tris,
                   "cast_shadow": SHADOWS[kind] and region_key.startswith("fr_n"), "bbox_ue": bbox,
                   **({"look": look} if look else {})})


def attribution(name: str, providers: list, extra_lines=()) -> str:
    from twinmodel import regions
    from twinmodel.ingest.farring_data import SOURCES as FR_SOURCES
    lines = [f"## {name}: far landscape ring (data sources and licences)", "",
             f"The landscape around the twin out to the horizon was generated on {_dt.date.today().isoformat()} by "
             "carla-digitaltwins (tools/far_ring.py) from open data. Credit these sources when you publish pictures "
             "or videos that show it:", ""]
    for p in providers:
        if p in FR_SOURCES:
            what, lic, url = FR_SOURCES[p]
            lines.append(f"- {what}. Licence: {lic}. {url}")
        else:
            lines.append(regions.source_line(p))
    lines += list(extra_lines)
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------- main

def terrain_shift(args, ue_dir) -> float:
    """Metres added to the ring's DEM layers (not to the sea): --terrain-shift, else, for a twin built on its own
    height file, the offset its build found between the file and the DEM chain round it (report.json
    elevation.height_file.fallback_offset_m; HelsinkiSenate: the global tiles stand ~24 m above the city's
    terrain model), so the ring meets the twin's ground instead of rising 24 m beside it."""
    if getattr(args, "terrain_shift", None) is not None:
        return float(args.terrain_shift)
    if ue_dir is None:
        return 0.0
    try:
        rep = json.loads((Path(ue_dir).parent / "report.json").read_text())
    except (OSError, ValueError):
        return 0.0
    el = rep.get("elevation") or (rep.get("build") or {}).get("elevation") or {}
    off = (el.get("height_file") or {}).get("fallback_offset_m") if isinstance(el, dict) else None
    return float(off) if off else 0.0


def build(args) -> int:
    t0 = time.time()
    logging.basicConfig(level=logging.INFO, format="[far_ring] %(name)s: %(message)s")
    from twinmodel import regions
    from twinmodel.ingest import farring_data as fd
    if args.ue:
        ue_dir = Path(args.ue).expanduser().resolve()
        man = json.loads((ue_dir / "manifest.json").read_text())
        name = args.name or man["name"]
        origin = (man["origin"]["lat"], man["origin"]["lon"])
        rect, twin_pts = twin_extent(man, ue_dir)
        iso2 = country(man, ue_dir, args.country)
        walls_src = facade_means(man, ue_dir)
        out = Path(args.out).expanduser().resolve() if args.out else ue_dir / "far_ring"
        cache = Path(args.cache).expanduser() if args.cache else ue_dir.parent / "data" / "far_ring_cache"
    else:
        if not (args.name and (args.origin or args.georef) and args.inner):
            raise SystemExit("without an export give --name, --origin LAT LON (or --georef) and --inner "
                             "XMIN YMIN XMAX YMAX")
        ue_dir, man = None, None
        name = args.name
        rect = tuple(args.inner)
        twin_pts = np.asarray(json.loads(Path(args.seam_points).read_text()), dtype=np.float64) \
            if args.seam_points else None
        if args.georef:
            from twinmodel.frame import ProjFrame
            pf = ProjFrame.from_georef(args.georef, args.offset)
            origin = (pf.origin_lat, pf.origin_lon)
        else:
            origin = tuple(args.origin)
        iso2 = (args.country or "").upper() or None
        walls_src = []
        out = Path(args.out).expanduser().resolve()
        cache = Path(args.cache).expanduser() if args.cache else out.parent / "far_ring_cache"
    if args.georef and not args.ue:
        from twinmodel.frame import ProjFrame
        frame = ProjFrame.from_georef(args.georef, args.offset)
    else:
        frame = LocalFrame(*origin)
    plan = regions.plan_for(iso2)
    if man is None:                  # a generated map's ring is meshes only: no instances
        args.trees_near = 0.0
    say(f"{name}: twin ground {rect[2] - rect[0]:.0f} x {rect[3] - rect[1]:.0f} m, country {iso2}, "
        f"photo {list(plan.ortho)}, out {out}")
    # bounded texture memory: at most max_near_tiles near tiles (a city-sized twin gets a coarser near photo)
    side = max(rect[2] - rect[0], rect[3] - rect[1]) + 2000 * args.near_km
    per_side = max(1, int(math.floor(math.sqrt(args.max_near_tiles))))
    near_res = max(args.near_res, 1.01 * side / (per_side * args.tex_px * 0.97))
    if near_res > args.near_res:
        say(f"near photo at {near_res:.2f} m/px (at most {per_side * per_side} near tiles of {args.tex_px} px)")
    # bounded ground: at most max_columns perimeter columns (a city-sized twin gets a coarser seam spacing)
    perim = 2 * ((rect[2] - rect[0]) + (rect[3] - rect[1]))
    seam_step = max(args.seam_step, perim / args.max_columns)
    if seam_step > args.seam_step:
        say(f"seam columns every {seam_step:.0f} m (at most {args.max_columns})")
    spec = fr.RingSpec(inner=rect, radius_m=args.radius_km * 1000, apron_m=args.apron_km * 1000,
                       horizon_m=args.horizon_km * 1000,
                       near_km=args.near_km, near_res_m=near_res, tex_px=args.tex_px, mid_px=args.mid_px,
                       apron_px=args.apron_px, buildings_km=args.buildings_km, trees_km=args.trees_km,
                       trees_near_m=args.trees_near, max_trees=args.max_trees,
                       seam_step_m=seam_step, max_buildings=args.max_buildings)
    cx, cy = spec.centre
    # ---- terrain: apron (coarse), mid, near; each filled from the one coarser
    a = spec.apron_m + 5000
    apron_box = (cx - a, cy - a, cx + a, cy + a)
    hz = max(spec.horizon_m, spec.apron_m) + 5000
    horizon_box = (cx - hz, cy - hz, cx + hz, cy + hz)
    r = spec.radius_m + 3000
    mid_box = (cx - r, cy - r, cx + r, cy + r)
    m = spec.near_km * 1000 + 1500
    near_box = (rect[0] - m, rect[1] - m, rect[2] + m, rect[3] + m)
    dem_horizon = fd.dem_layer(frame, horizon_box, max(400.0, hz / 160.0), None, cache)
    dem_apron = fd.dem_layer(frame, apron_box, 400.0, None, cache, coarse=dem_horizon)
    dem_mid = fd.dem_layer(frame, mid_box, 60.0, iso2, cache, coarse=dem_apron)
    dem_near = fd.dem_layer(frame, near_box, 15.0, iso2, cache, coarse=dem_mid)
    layers = [l for l in (dem_near, dem_mid, dem_apron, dem_horizon) if l is not None]
    shift = terrain_shift(args, ue_dir)
    if args.z_offset or shift:
        layers = [fr.Layer(l.z + args.z_offset + shift, l.x0, l.y1, l.res, l.name) for l in layers]
    seam_default = float(np.median(twin_pts[:, 2])) if twin_pts is not None and len(twin_pts) else args.seam_z
    dem = fr.Layers(layers, blend_m=1000.0, default=seam_default if seam_default is not None else 0.0)
    dem_providers = []
    for l in layers:
        if l.name not in dem_providers:
            dem_providers.append(l.name)
    say(f"terrain: {dem_providers}")
    # ---- seam and ground
    grid = fr.star_grid(spec)
    seam_z = fr.seam_heights(grid.perim, twin_pts, radius=max(25.0, 1.5 * spec.seam_step_m),
                             default=args.seam_z if args.seam_z is not None else seam_default)
    regs = fr.regions_for(spec)
    z = fr.ring_heights(grid, spec, dem, seam_z)
    surface = fr.RingSurface(spec, dem, seam_z)
    # ---- water (farwater): its surfaces, the bed in the ground and the fine shore strip
    water, near_geom, water_credits, wet, shore = None, None, [], {}, {}
    if args.water == "on" or (args.water == "auto" and man is not None):
        try:
            water, near_geom, water_credits = ring_water(
                args, frame, spec, rect, iso2, surface, dem,
                water_edge(man, ue_dir, rect) if man is not None else None, cache, mid_box)
        except Exception as exc:  # noqa: BLE001
            if args.water == "on":
                raise
            say(f"WARNING: no water in the ring (the photo stays): {exc}")
    if water is not None:
        from shapely.geometry import box as sbox
        from shapely.ops import unary_union
        rho = np.hypot(grid.xy[:, 0] - cx, grid.xy[:, 1] - cy)
        cell_at = np.maximum(spec.seam_step_m, 2 * np.pi * rho / max(len(grid.perim), 1))
        z = water.carve(grid.xy[:, 0], grid.xy[:, 1], z, cell_at, raise_land=grid.off > 0.0)
        twin_box = fw.twin_cut(rect)        # the ring's water laps SEAM_LAP_M under the twin's, SEAM_DROP_M lower
        nbox = sbox(*water.near.box)
        near_wet = near_geom.simplify(0.5).buffer(fw.SHORE_LAP_M).intersection(nbox).difference(twin_box)
        parts = [fw.surface_mesh(near_wet, 100.0, water, fw.SEAM_DROP_M)]
        if water.mid is not None:
            r_m = spec.radius_m
            far_wet = unary_union([p.buffer(args.water_cell) for p in fw.polygons(
                fw.mask_polygons(water.mid, 0.6 * args.water_cell))])
            far_wet = far_wet.intersection(sbox(cx - r_m, cy - r_m, cx + r_m, cy + r_m)).difference(nbox)
            parts.append(fw.surface_mesh(far_wet, 500.0, water, fw.SEAM_DROP_M))
        wet = {k: fr.MeshPart(p, f, uv, np.tile([0.0, 0.0, 1.0], (len(p), 1)))
               for k, (p, f, uv) in zip(("near", "mid"), parts) if len(f)}
        sp, sf = fw.shore_strip(water, surface, rect)
        shore = fr.split_mesh(sp, sf, regs) if len(sf) else {}
        say(f"water: surfaces {sum(p.n_tris for p in wet.values())} triangles, shore strip {len(sf)}")
    pos = np.column_stack([grid.xy, z])
    ground = fr.split_mesh(pos, grid.faces, regs)
    say(f"ground: {len(grid.perim)} columns x {grid.n_rows} rows, {len(grid.faces)} triangles, "
        f"seam z {seam_z.min():.1f}..{seam_z.max():.1f} m")
    # ---- photos
    near_regs = [rg for rg in regs if rg.kind == "near"]
    nb = (min(rg.tex[0] for rg in near_regs), min(rg.tex[1] for rg in near_regs),
          max(rg.tex[2] for rg in near_regs), max(rg.tex[3] for rg in near_regs))
    photo_providers = []
    near_photo, used = fd.photo_layer(frame, nb, spec.near_res_m, list(plan.ortho), cache)
    photo_providers += [u for u in used if u not in photo_providers]
    mid_reg = next(rg for rg in regs if rg.kind == "mid")
    ap_reg = next(rg for rg in regs if rg.kind == "apron")
    mid_photo, used = fd.photo_layer(frame, mid_reg.tex, mid_reg.res, list(plan.ortho), cache,
                                     ref=(near_photo, nb))
    photo_providers += [u for u in used if u not in photo_providers]
    ap_photo, used = fd.photo_layer(frame, ap_reg.tex, ap_reg.res, [], cache, ref=(mid_photo, mid_reg.tex),
                                    national=False)
    photo_providers += [u for u in used if u not in photo_providers]
    say(f"photos: {photo_providers}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "meshes").mkdir(exist_ok=True)
    tex = {}
    flat = "textures/T_FR_flat_n.png"
    save_png(out / flat, fr.flat_normal())
    gorm = "textures/T_FR_ground_orm.png"
    save_png(out / gorm, fr.ground_orm())
    evergreen = abs(origin[0]) >= 60        # the far woods' family (trees below): pine keeps one look
    for rg in regs:
        if rg.kind == "near":
            img = crop_region(near_photo, nb, spec.near_res_m, rg.tex, rg.px)
        elif rg.kind == "mid":
            img = mid_photo if mid_photo.shape[0] == rg.px else crop_region(mid_photo, rg.tex, rg.res, rg.tex, rg.px)
        else:
            img = ap_photo if ap_photo.shape[0] == rg.px else crop_region(ap_photo, rg.tex, rg.res, rg.tex, rg.px)
        if rg.kind in ("mid", "apron"):          # the air's haze over the far land (farring.bake_haze)
            img = fr.bake_haze(img, rg.tex, spec.centre)
        rel = f"textures/T_{name}_{rg.key}_d.jpg"
        save_jpg(out / rel, img)
        tex[rg.key] = {"base_color": rel, "normal": flat, "orm": gorm, "address": "clamp", "px": rg.px,
                       "m_per_px": round(rg.res, 3), "extent_model_m": [round(v, 2) for v in rg.tex]}
        if rg.kind != "apron" and spec.trees_km > 0:      # the canopy's darker copy (same UVs)
            ctex = canopy_texture(img)
            crel = f"textures/T_{name}_{rg.key}_canopy_d.jpg"
            save_jpg(out / crel, ctex)
            tex[rg.key + "_canopy"] = dict(tex[rg.key], base_color=crel, px=int(ctex.shape[0]))
            if not evergreen:
                for look in CANOPY_LOOKS:
                    ltex = canopy_texture(img, look)
                    lrel = f"textures/T_{name}_{rg.key}_canopy_{look}_d.jpg"
                    save_jpg(out / lrel, ltex)
                    tex[f"{rg.key}_canopy_{look}"] = dict(tex[rg.key], base_color=lrel, px=int(ltex.shape[0]))
    # ---- buildings
    region = plan.facade_region
    walls = fr.wall_colours(walls_src, region, n=3)
    wall_keys = []
    for i, col in enumerate(walls):
        rgb, orm = fr.facade_texture(col, seed=i)
        key = f"fr_wall_{i}"
        save_jpg(out / f"textures/T_{name}_{key}_d.jpg", rgb, 92)
        save_png(out / f"textures/T_{name}_{key}_orm.png", orm)
        tex[key] = {"base_color": f"textures/T_{name}_{key}_d.jpg", "normal": flat,
                    "orm": f"textures/T_{name}_{key}_orm.png", "address": "wrap", "px": rgb.shape[0],
                    "wall_rgb": list(col)}
        wall_keys.append(key)
    blds, bsrc = [], None
    if spec.buildings_km > 0:
        from shapely.geometry import box as sbox
        bk = spec.buildings_km * 1000
        bbox_b = (rect[0] - bk, rect[1] - bk, rect[2] + bk, rect[3] + bk)
        raw, bsrc = fd.ring_buildings(frame, bbox_b, iso2, region, cache)
        keep_out = sbox(rect[0] - 1, rect[1] - 1, rect[2] + 1, rect[3] + 1)
        cand = []
        for b in raw:
            if b.poly.intersects(keep_out):
                continue
            p = fr.simplify_footprint(b.poly)
            if p is None:
                continue
            c = p.centroid
            d = max(rect[0] - c.x, c.x - rect[2], rect[1] - c.y, c.y - rect[3], 0.0)
            cand.append((d, fr.FarBuilding(p, b.height, b.source)))
        cand.sort(key=lambda t: t[0])
        blds = [b for _, b in cand[:spec.max_buildings]]
        say(f"buildings: {len(blds)} of {len(raw)} from {bsrc} (cap {spec.max_buildings})")
    roofs, wallparts = fr.building_parts(blds, surface, regs, len(wall_keys)) if blds else ({}, {})
    # ---- canopy
    canopy = {}
    trees, tree_reach = np.zeros((0, 5)), 0.0
    n_canopy = 0
    tree_src = None
    if spec.trees_km > 0:
        cell = spec.canopy_cell_m
        nbx = (rect[0] - spec.near_km * 1000, rect[1] - spec.near_km * 1000, rect[2] + spec.near_km * 1000,
               rect[3] + spec.near_km * 1000)
        tk = spec.trees_km * 1000
        tbx = (rect[0] - tk, rect[1] - tk, rect[2] + tk, rect[3] + tk)
        parts = []
        for box, c, excl in ((nbx, cell, (rect[0] - 10, rect[1] - 10, rect[2] + 10, rect[3] + 10)),
                             (tbx, 2 * cell, nbx)):
            if box is tbx and tk <= spec.near_km * 1000:
                continue
            t = fd.tree_mask(frame, box, c, cache)
            if t is None:
                continue
            tree_src = "esa_worldcover"
            mask = t >= 0.5
            # trees are green in the photo: land cover's 10 m "tree cover" also takes rail verges, tracks and grass
            # banks (a canopy with a railway on it read as a hill west of Eindhoven, 2026-11-29)
            pg = (photo_grid(near_photo, nb, spec.near_res_m, box, c, mask.shape) if box is nbx else
                  photo_grid(mid_photo, mid_reg.tex, mid_reg.res, box, c, mask.shape))
            exg = (2 * pg[..., 1] - pg[..., 0] - pg[..., 2]) / np.maximum(pg.sum(axis=-1), 1.0)
            not_green = mask & (exg < fr.CANOPY_EXG_MIN)
            say(f"canopy: {int(not_green.sum())} of {int(mask.sum())} tree-cover cells ({c:g} m) are not green in "
                f"the photo: no canopy there")
            mask &= ~not_green
            if water is not None:                 # no trees standing in the water
                mx = box[0] + (np.arange(mask.shape[1]) + 0.5) * c
                my = box[3] - (np.arange(mask.shape[0]) + 0.5) * c
                mask &= water.distance(*np.meshgrid(mx, my)) < -0.25 * c
            built = fr.built_share([b.poly for b in blds], box[0], box[3], c, mask.shape) if blds else None
            if built is not None:
                say(f"canopy: {int((mask & (built > fr.BUILT_MAX)).sum())} of {int(mask.sum())} tree-cover cells "
                    f"({c:g} m) are built blocks: no canopy there")
            if box is nbx and spec.trees_near_m > 0 and spec.max_trees > 0:
                trees, tree_reach = fr.wood_trees(mask, box[0], box[3], c, surface, rect, min(spec.trees_near_m,
                                                  spec.near_km * 1000), spec.max_trees, spec.canopy_h_m, built)
                mx = box[0] + (np.arange(mask.shape[1]) + 0.5) * c
                my = box[3] - (np.arange(mask.shape[0]) + 0.5) * c
                mask &= fr.rect_gap(*np.meshgrid(mx, my), rect) > tree_reach
                say(f"woods: {len(trees)} single trees to {tree_reach:.0f} m from the twin")
            p, f = fr.canopy_mesh(mask, box[0], box[3], c, surface, mean_h=spec.canopy_h_m, exclude=excl,
                                  seed=int(c), built=built)
            n_canopy += int(mask.sum())
            if len(f):
                parts.append((p, f))
        if parts:
            P = np.concatenate([p for p, _ in parts])
            offs = np.cumsum([0] + [len(p) for p, _ in parts[:-1]])
            F = np.concatenate([f + o for (_, f), o in zip(parts, offs)])
            canopy = fr.split_mesh(P, F, regs)
        say(f"canopy: {n_canopy} forest cells, {sum(p.n_tris for p in canopy.values())} triangles")
    # ---- write meshes
    assets = []
    for i, part in ground.items():
        write_part(out, f"{name}_FR_ground_{regs[i].key[3:]}", part, regs[i].key, "farring_ground", regs[i].key, assets)
    for i, part in shore.items():
        write_part(out, f"{name}_FR_shore_{regs[i].key[3:]}", part, regs[i].key, "farring_shore", regs[i].key, assets)
    for k, part in wet.items():
        write_part(out, f"{name}_FR_water_{k}", part, "water", "farring_water", "fr_" + k, assets)
    for i, part in canopy.items():
        mat = regs[i].key + "_canopy" if regs[i].key + "_canopy" in tex else regs[i].key
        looks = [k for k in CANOPY_LOOKS if f"{regs[i].key}_canopy_{k}" in tex]
        write_part(out, f"{name}_FR_canopy_{regs[i].key[3:]}", part, mat, "farring_canopy", regs[i].key, assets,
                   look="green" if looks else None)
        for k in looks:          # the same mesh in the season's colours, hidden as baked (bake_far_ring)
            write_part(out, f"{name}_FR_canopy_{regs[i].key[3:]}_{k}", part, f"{regs[i].key}_canopy_{k}",
                       "farring_canopy", regs[i].key, assets, look=k)
    for i, part in roofs.items():
        write_part(out, f"{name}_FR_roofs_{regs[i].key[3:]}", part, regs[i].key, "farring_roofs", regs[i].key, assets)
    for (i, v), part in wallparts.items():
        write_part(out, f"{name}_FR_walls_{regs[i].key[3:]}_v{v}", part, wall_keys[v], "farring_walls", regs[i].key,
                   assets)
    providers = dem_providers + photo_providers + ([tree_src] if tree_src else []) + ([bsrc] if bsrc else [])
    if bsrc == "overture":
        providers.append("osm")
    providers += [c for c in water_credits if c in fd.SOURCES and c not in providers]
    att = attribution(name, providers, [
        "", *[f"- water outlines: {c}" for c in water_credits if c not in fd.SOURCES],
        f"Ring: {spec.radius_m / 1000:g} km of photo-textured landscape and ground to {spec.horizon_m / 1000:g} km, "
        f"buildings to {spec.buildings_km:g} km and canopy to {spec.trees_km:g} km beyond the twin; facade "
        "textures are synthetic."])
    (out / "ATTRIBUTION_far_ring.md").write_text(att, encoding="utf-8")
    haze = fr.haze_settings(spec.radius_m)
    if args.haze:
        haze.update(json.loads(args.haze))
    if len(trees):                   # the tree actors' switch (ue/bake_far_ring.py)
        write_part(out, f"{name}_FR_marker", fr.marker_part(trees, rect), assets[0]["material"], "farring_marker",
                   "marker", assets)
    tris = {}
    for a_ in assets:
        tris[a_["kind"]] = tris.get(a_["kind"], 0) + a_["triangles"]
    tex_mb = sum(t["px"] ** 2 for t in tex.values()) * 0.5 * 4 / 3 / 1e6     # BC1 with mips
    rec = {"schema": "twinmodel-farring/1", "name": name, "origin": {"lat": origin[0], "lon": origin[1]},
           "geo_reference": frame.proj4, "z_offset": args.z_offset, "terrain_shift": shift, "country": iso2, "spec": spec.as_dict(),
           "regions": [{"key": rg.key, "kind": rg.kind, "assign": [round(v, 2) for v in rg.assign],
                        "tex": [round(v, 2) for v in rg.tex], "px": rg.px} for rg in regs],
           "assets": assets, "textures": tex, "haze": haze, "providers": providers,
           "attribution": "ATTRIBUTION_far_ring.md",
           "trees": {"columns": ["x", "y", "z", "height_m", "yaw_deg"], "family": "pine" if abs(origin[0]) >= 60
                     else "broadleaf", "cast_shadow": True, "instances": np.round(trees, 2).tolist()},
           "stats": {"water": None if water is None else {
                         "near": water.near.levels, "mid_bodies": 0 if water.mid is None else len(water.mid.levels)},
                     "triangles": tris, "triangles_total": int(sum(tris.values())), "buildings": len(blds),
                     "building_source": bsrc, "canopy_cells": n_canopy, "trees": len(trees), "assets": len(assets),
                     "materials": len({a_['material'] for a_ in assets}), "textures": len(tex),
                     "texture_gpu_mb_bc1": round(tex_mb, 1), "seam_z": [round(float(seam_z.min()), 2),
                                                                        round(float(seam_z.max()), 2)],
                     "dem": dem_providers, "photo": photo_providers, "seconds": round(time.time() - t0, 1),
                     "made": _dt.datetime.now().isoformat(timespec="seconds")}}
    (out / "far_ring.json").write_text(json.dumps(rec, indent=1))
    # preview: the mid photo, the twin's outline and the near box
    try:
        from PIL import Image, ImageDraw
        im = Image.fromarray(mid_photo).resize((1024, 1024))
        dr = ImageDraw.Draw(im)
        tb = mid_reg.tex

        def px(x, y):
            return ((x - tb[0]) / (tb[2] - tb[0]) * 1024, (tb[3] - y) / (tb[3] - tb[1]) * 1024)
        dr.rectangle([px(rect[0], rect[3]), px(rect[2], rect[1])], outline=(255, 0, 0), width=2)
        dr.rectangle([px(nb[0], nb[3]), px(nb[2], nb[1])], outline=(255, 255, 0), width=1)
        im.save(out / "preview.jpg", quality=88)
    except Exception as exc:  # noqa: BLE001
        say(f"preview: {exc}")
    if man is not None and not args.no_record and out.is_relative_to(ue_dir):
        man["far_ring"] = str(out.relative_to(ue_dir) / "far_ring.json")
        man.setdefault("stats", {})["far_ring"] = {"providers": providers, "triangles": int(sum(tris.values())),
                                                    "buildings": len(blds)}
        (ue_dir / "manifest.json").write_text(json.dumps(man, indent=1))
        say(f"manifest names far_ring -> {man['far_ring']}")
    say(f"done in {time.time() - t0:.0f} s: {len(assets)} meshes, {int(sum(tris.values()))} triangles, "
        f"{len(tex)} textures (~{tex_mb:.0f} MB on the GPU), {len(blds)} buildings -> {out / 'far_ring.json'}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ue", nargs="?", help="the twin export's ue/ folder (manifest.json)")
    ap.add_argument("--out", help="output folder (default <ue>/far_ring)")
    ap.add_argument("--cache", help="data cache (default <export>/data/far_ring_cache)")
    ap.add_argument("--no-record", action="store_true", help="do not name the ring in the export's manifest")
    ap.add_argument("--name"); ap.add_argument("--origin", nargs=2, type=float, metavar=("LAT", "LON"))
    ap.add_argument("--inner", nargs=4, type=float, metavar=("XMIN", "YMIN", "XMAX", "YMAX"),
                    help="model-frame extent of the map's own ground (without an export)")
    ap.add_argument("--seam-z", type=float, default=None, help="the map's ground height at its edge (no twin meshes)")
    ap.add_argument("--seam-points", help="JSON file of [[x, y, z], ...] model-frame ground points along the map's "
                                          "edge (no twin meshes; e.g. coupled-carla's scenery ground tiles)")
    ap.add_argument("--georef", help="projection of the model frame (an OpenDRIVE geoReference); default: the "
                                     "transverse mercator at --origin")
    ap.add_argument("--offset", nargs=2, type=float, default=(0.0, 0.0), metavar=("X", "Y"),
                    help="model xy = projected xy - offset (OpenDRIVE header <offset>)")
    ap.add_argument("--z-offset", type=float, default=0.0,
                    help="added to the terrain heights (a map whose heights are relative to a base: minus the base)")
    ap.add_argument("--terrain-shift", type=float, default=None,
                    help="metres added to the DEM layers only (default: the twin's height-file offset, else 0)")
    ap.add_argument("--country", help="ISO alpha-2 (default: the export's)")
    ap.add_argument("--radius-km", type=float, default=20.0)
    ap.add_argument("--apron-km", type=float, default=60.0, help="end of the apron photo")
    ap.add_argument("--horizon-km", type=float, default=150.0, help="end of the ground")
    ap.add_argument("--near-km", type=float, default=2.5)
    ap.add_argument("--near-res", type=float, default=1.0)
    ap.add_argument("--tex-px", type=int, default=4096)
    ap.add_argument("--max-near-tiles", type=int, default=9, help="bound on the near photo textures (coarser beyond)")
    ap.add_argument("--mid-px", type=int, default=8192)
    ap.add_argument("--apron-px", type=int, default=4096)
    ap.add_argument("--buildings-km", type=float, default=3.0)
    ap.add_argument("--trees-km", type=float, default=fr.RingSpec.trees_km,
                    help="canopy this far beyond the twin (default: as far as the buildings)")
    ap.add_argument("--trees-near", type=float, default=fr.RingSpec.trees_near_m,
                    help="woods this close to the twin (m) are single trees; 0: canopy everywhere (a generated map's "
                         "ring, whose assets coupled-carla spawns, wants 0)")
    ap.add_argument("--max-trees", type=int, default=fr.RingSpec.max_trees)
    ap.add_argument("--seam-step", type=float, default=20.0)
    ap.add_argument("--max-columns", type=int, default=600, help="bound on the ground's perimeter columns")
    ap.add_argument("--max-buildings", type=int, default=150000)
    ap.add_argument("--water", choices=("auto", "on", "off"), default="auto",
                    help="water surfaces in the ring (auto: for a twin's export; a generated map lays its own)")
    ap.add_argument("--water-tile", help="a coupled-carla port tile folder (water.geojson, water_5m.npz)")
    ap.add_argument("--water-cell", type=float, default=40.0, help="land-cover water cells beyond the near tiles, m")
    ap.add_argument("--haze", help='JSON overriding the haze settings, e.g. {"aerial_perspective_view_distance_scale": 2}')
    return build(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
