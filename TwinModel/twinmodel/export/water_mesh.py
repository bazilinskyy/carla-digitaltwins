"""The water step's meshes in the UE export (``export_ue(..., water=WaterLayer)``; the layer from ``twinmodel.water``).

* ``burn_region``: where the terrain goes down to the bed: the water bodies less what stands at grade on them
  (roads, pavements, verges and buildings that the data put on the water's edge stay where they are; bridge decks
  and tunnels do not count, so the water runs under a bridge and over a tunnel);
* the ground (the export's ``ground`` fill plates and its ``groundplane`` slab) is cut out of it; the bed under it
  is the ``waterbed`` assets (the slab's material, Terrain semantic), 1 m triangles within ``BED_BANK_BAND_M`` of
  the banks (a bank falls up to 2 m over a few metres: coarser cells spread it into a dry shelf in the water), 4 m
  within ``BED_BAND_M`` and 16 m further out;
* walls close the step from the land slab down to the bed along the region's edge: ``quay`` assets (brick, Wall
  semantic; UVs in metres along the wall and up from the water line, so the courses stay level and the bake's
  ``twin_materials.REAL_SIZE_TILE_M`` gives the bricks their real size) where the edge is a quay wall
  (``water.quay_edges``), else bed material (an earth bank steeper than the bed grid); along the slab's outer rim
  the wall stops at the water surface;
* the water surfaces at each body's level: ``water`` (rivers, canals, streams, harbours, the sea: CARLA's river
  water) and ``water_still`` (lakes, ponds, basins: its lake water), Water semantic.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from .. import water as W
from ..model import TwinModel, road_is_bridge, road_is_tunnel
from .mesh import _grid_split, _polygons, triangulate_polygon

log = logging.getLogger("twinmodel.export.water")

HARD_KINDS = ("drivable", "parking", "crossing", "sidewalk", "island", "median")   # a quay where they meet water
COVER_KINDS = HARD_KINDS + ("verge",)        # at grade on the water's edge: stays land (the ground fill does not)
BED_BANK_BAND_M = 4.0    # 1 m bed triangles this close to the banks (the bank profile)
BED_GRID_BANK = 1.0
BED_BAND_M = 30.0        # finer bed triangles this close to the banks
BED_GRID_NEAR = 4.0
BED_GRID_FAR = 16.0
SURFACE_GRID = 20.0      # m, flat water surfaces
SURFACE_GRID_SLOPED = 10.0
WALL_MIN_M = 0.03        # an edge step lower than this gets no wall
# the wall where the water is cut at the twin's edge (the far ring's water goes on outside) stops this far under the
# surface: reaching it, its top edge lay in the water plane and drew a dark hairline along the edge (EuropoortPort,
# x = 218 m, 2026-12-17/18)
RIM_SINK_M = 0.6
WALL_STEP_M = 2.0        # wall vertices along the edge
MIN_PIECE_M2 = 0.5


def _layer(v) -> int:
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return 0


def at_grade(model: TwinModel, s) -> bool:
    """A surface on the ground: layer 0 and none of its roads a bridge or a tunnel."""
    if _layer(s.tags.get("layer")) != 0:
        return False
    for rid in s.road_ids or []:
        try:
            r = model.road(rid)
        except KeyError:
            continue
        if road_is_bridge(r) or road_is_tunnel(r):
            return False
    return True


def hard_ground(model: TwinModel, kinds=HARD_KINDS, buildings: bool = True) -> BaseGeometry:
    parts = [s.geometry for s in model.surfaces if s.kind in kinds and at_grade(model, s)]
    if buildings:
        parts += [b.footprint for b in model.buildings if getattr(b, "footprint", None) is not None]
    return unary_union(parts) if parts else Polygon()


def building_footprints(model: TwinModel) -> BaseGeometry:
    """The footprints of the model's buildings (what ``burn_region`` keeps out of the water)."""
    parts = [b.footprint for b in model.buildings if getattr(b, "footprint", None) is not None]
    return unary_union(parts) if parts else Polygon()


def burn_region(model: TwinModel, layer: W.WaterLayer, min_area: float = 1.0) -> BaseGeometry:
    """The water less what stands at grade on it (``COVER_KINDS`` surfaces and buildings)."""
    wat = layer.union
    if wat.is_empty:
        return Polygon()
    cover = hard_ground(model, COVER_KINDS)
    g = wat.difference(cover) if not cover.is_empty else wat
    ps = [p for p in _polygons(g) if p.area >= min_area]
    return unary_union(ps) if ps else Polygon()


def tunnels(model: TwinModel) -> list:
    """[(footprint, ceiling z(x, y))] of the tunnel ceilings: the bed stays over them."""
    out = []
    for s in model.surfaces:
        if s.kind != "tunnel_ceiling":
            continue
        lay = _layer(s.tags.get("layer"))
        out.append((s.geometry, lambda x, y, lay=lay, off=s.z_offset:
                    np.asarray(model.sample_z(x, y, layer=lay), dtype=float) + off))
    return out


def vertex_normals(xyz: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(xyz)
    if len(faces):
        a, b, c = xyz[faces[:, 0]], xyz[faces[:, 1]], xyz[faces[:, 2]]
        fn = np.cross(b - a, c - a)
        for k in range(3):
            np.add.at(n, faces[:, k], fn)
    ln = np.linalg.norm(n, axis=1)
    n[ln < 1e-12] = (0.0, 0.0, 1.0)
    ln[ln < 1e-12] = 1.0
    n = n / ln[:, None]
    n[n[:, 2] < 0] *= -1.0
    return n


def _add_heightfield(mb, poly: Polygon, cell: float, zfun: Callable) -> int:
    nf = 0
    for p in _grid_split(poly, cell):
        verts, faces = triangulate_polygon(p)
        if len(faces) == 0:
            continue
        z = np.asarray(zfun(verts[:, 0], verts[:, 1]), dtype=float)
        xyz = np.column_stack([verts, z])
        mb.add(xyz, vertex_normals(xyz, np.asarray(faces)), np.column_stack([verts[:, 0], -verts[:, 1]]), faces)
        nf += len(faces)
    return nf


def _bed_z(layer: W.WaterLayer, land_z: Callable, slab_z: Optional[Callable] = None,
           region: Optional[BaseGeometry] = None, banks: Optional[BaseGeometry] = None,
           quays: Optional[BaseGeometry] = None):
    """The bed's z for mesh vertices. With ``slab_z`` and ``region``: a vertex on the region's edge where that edge
    is a natural bank (on the water's own edge, ``banks``, and not a quay) takes the land slab's z, so the bank
    meets the land without a step."""
    edge = None
    if slab_z is not None and region is not None and not region.is_empty:
        edge = region.boundary
        shapely.prepare(edge)

    def f(x, y):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        z = layer.bed.sample(x, y) if layer.bed is not None else np.full(x.shape, np.nan)
        miss = ~np.isfinite(z)
        if miss.any():
            z[miss] = np.asarray(land_z(x[miss], y[miss]), dtype=float) - 0.5
        if edge is not None:
            on = shapely.dwithin(shapely.points(x, y), edge, 0.02)
            if banks is not None:
                on &= shapely.contains_xy(banks, x, y)
            if quays is not None:
                on &= ~shapely.contains_xy(quays, x, y)
            if on.any():
                z[on] = np.asarray(slab_z(x[on], y[on]), dtype=float)
        return z
    return f


def water_line(surf: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """The water surface along a ring of wall vertices, for the quay bricks' v. ``surf`` is NaN at a vertex the bed
    grid puts in no body (the nearest cell of a vertex on the region's edge is often outside it); those take the
    surface of the nearest vertices along the ring that have one (linear between them), else ``fallback``. Falling
    back to the land height there instead sheared the brick courses (v jumps by the bank height between neighbours)."""
    surf = np.asarray(surf, dtype=float)
    ok = np.isfinite(surf)
    if ok.all():
        return surf
    if not ok.any():
        return np.asarray(fallback, dtype=float)
    i = np.arange(len(surf))
    return np.interp(i, i[ok], surf[ok])


def add_water(mb_of: Callable, model: TwinModel, layer: W.WaterLayer, burn: BaseGeometry, slab: Polygon,
              tile_m: float, slab_z: Callable, land_z: Callable, tiles_of: Callable, add_wall_ring: Callable) -> dict:
    """Adds the bed, the edge walls and the water surfaces (``mb_of(kind, tile)`` gives the builder); returns stats."""
    st = {"bed_m2": 0.0, "bed_triangles": 0, "quay_wall_m": 0.0, "bank_wall_m": 0.0, "rim_wall_m": 0.0,
          "surface_m2": 0.0, "surface_triangles": 0, "bodies": {}}
    region = burn.intersection(slab)
    if region.is_empty:
        return st
    quay_zone = layer.quays.buffer(0.3) if layer.quays is not None and not layer.quays.is_empty else None
    bedz = _bed_z(layer, land_z, slab_z, region, layer.union.boundary.buffer(0.3), quay_zone)
    bank_zone = region.boundary.buffer(BED_BANK_BAND_M)
    edge_zone = region.boundary.buffer(BED_BAND_M)
    for tile, piece in tiles_of(region, tile_m):
        bank = piece.intersection(bank_zone)
        near = piece.intersection(edge_zone).difference(bank_zone)
        far = piece.difference(edge_zone)
        b = mb_of("waterbed", tile)
        for part, cell in ((bank, BED_GRID_BANK), (near, BED_GRID_NEAR), (far, BED_GRID_FAR)):
            for poly in _polygons(part):
                if poly.area < MIN_PIECE_M2:
                    continue
                st["bed_triangles"] += _add_heightfield(b, poly, cell, bedz)
        st["bed_m2"] += float(piece.area)
    # walls along the region's edge, oriented out of the water (exterior CCW, holes CW: the right-hand normal points
    # out of the region; the wall faces the water, so it is drawn facing left)
    rim = slab.exterior
    for poly in _polygons(region):
        poly = shapely.geometry.polygon.orient(poly, 1.0)
        for ring in [poly.exterior] + list(poly.interiors):
            line = LineString(ring.coords).segmentize(WALL_STEP_M)
            xy = np.asarray(line.coords)[:, :2]
            if len(xy) < 2:
                continue
            zb = bedz(xy[:, 0], xy[:, 1])
            mid = (xy[:-1] + xy[1:]) / 2.0
            on_rim = shapely.distance(shapely.points(mid[:, 0], mid[:, 1]), rim) < 0.05
            is_quay = (shapely.contains_xy(quay_zone, mid[:, 0], mid[:, 1]) if quay_zone is not None
                       else np.zeros(len(mid), bool))
            zt_land = np.asarray(slab_z(xy[:, 0], xy[:, 1]), dtype=float)
            surf = np.full(len(xy), np.nan)
            bid = layer.bed.body_at(xy[:, 0], xy[:, 1]) if layer.bed is not None else np.full(len(xy), -1)
            for k in np.unique(bid):
                if k < 0:
                    continue
                m = bid == k
                surf[m] = layer.body(int(k)).surface_z(xy[m, 0], xy[m, 1])
            vref = water_line(surf, zt_land)
            surf = np.where(np.isfinite(surf), surf, zt_land)
            # runs of segments of one class
            cls = np.where(on_rim, 2, np.where(is_quay, 1, 0))
            start = 0
            for i in range(1, len(cls) + 1):
                if i < len(cls) and cls[i] == cls[start]:
                    continue
                c = int(cls[start])
                sel = slice(start, i + 1)
                top = (np.minimum(surf[sel] - RIM_SINK_M, zt_land[sel]) if c == 2 else zt_land[sel])
                bot = zb[sel]
                if float(np.max(top - bot)) >= WALL_MIN_M:
                    bot2 = np.minimum(bot, top)
                    seg = LineString(xy[sel])
                    cen = seg.centroid
                    kind = "quay" if c == 1 else "waterbed"
                    add_wall_ring(mb_of(kind, _tile(cen.x, cen.y, tile_m)), seg, top, bot2, outward_right=False,
                                  v_ref=vref[sel])   # brick courses level with the water line
                    st[("bank_wall_m", "quay_wall_m", "rim_wall_m")[c]] += float(seg.length)
                start = i
    # the water surfaces
    for body in layer.bodies:
        wat = body.geometry.intersection(region)
        if wat.is_empty:
            continue
        kind = "water_still" if body.kind in W.STILL else "water"
        cell = SURFACE_GRID_SLOPED if body.gradient != (0.0, 0.0) else SURFACE_GRID
        nf = 0
        for tile, piece in tiles_of(wat, tile_m):
            b = mb_of(kind, tile)
            for poly in _polygons(piece):
                if poly.area < MIN_PIECE_M2:
                    continue
                for p in _grid_split(poly, cell):
                    verts, faces = triangulate_polygon(p)
                    if len(faces) == 0:
                        continue
                    z = body.surface_z(verts[:, 0], verts[:, 1])
                    xyz = np.column_stack([verts, z])
                    b.add(xyz, np.tile([0.0, 0.0, 1.0], (len(xyz), 1)),
                          np.column_stack([verts[:, 0], -verts[:, 1]]), faces)
                    nf += len(faces)
        st["surface_m2"] += float(wat.area)
        st["surface_triangles"] += nf
        st["bodies"][body.id] = {"surface_m2": round(float(wat.area), 1), "kind": kind}
    for k in ("bed_m2", "quay_wall_m", "bank_wall_m", "rim_wall_m", "surface_m2"):
        st[k] = round(st[k], 1)
    return st


def _tile(x: float, y: float, tile_m: float) -> tuple[int, int]:
    return int(np.floor(x / tile_m)), int(np.floor(y / tile_m))


MAX_EXTENT_KM2 = 150.0      # the largest twin box the water step takes on (a 12 km square)


def water_layer_for(model: TwinModel, cache_dir, port_tile_dir=None, bgt: Optional[bool] = None,
                    survey: Optional[bool] = None, margin: float = 60.0) -> W.WaterLayer:
    """The twin's water from the open data (``ingest.water_data.gather``) with the export's land: levels clamped
    under the banks of the slab the export lays, quays where at-grade pavements, roads and buildings meet the
    water, the bed kept over tunnels. An empty layer when there is no water (or no data)."""
    from ..frame import LocalFrame
    from ..ingest.water_data import gather
    from .ue import GROUND_PLANE_DROP
    frame = LocalFrame(model.origin_lat, model.origin_lon)
    s, w, n, e = model.bbox_wgs84
    xs, ys = frame.to_local(np.array([w, e, w, e]), np.array([s, s, n, n]))
    if model.surfaces:
        b = unary_union([x.geometry for x in model.surfaces]).bounds
        xs, ys = np.r_[xs, b[0], b[2]], np.r_[ys, b[1], b[3]]
    extent = box(min(xs) - margin, min(ys) - margin, max(xs) + margin, max(ys) + margin)
    if extent.area > MAX_EXTENT_KM2 * 1e6:
        # a city-region box (or a placeholder bbox) would fetch a whole region's water and rasterize its bed on a
        # metre grid: the export goes on without water (bake-export --water auto logs it, --water on fails)
        raise ValueError(f"the twin's box ({extent.area / 1e6:.0f} km2) is larger than the water step's "
                         f"{MAX_EXTENT_KM2:.0f} km2")
    data = gather(model, frame, cache_dir, port_tile_dir=port_tile_dir, bgt=bgt, survey=survey)

    def land_z(x, y):
        return np.asarray(model.sample_z(x, y, layer=0), dtype=float) - GROUND_PLANE_DROP

    lay = W.build_layer(data["cands"], model.elevation, land_z, extent, quay_lines=data["quays"],
                        hard=hard_ground(model), measured=data["measured"], flow=data["flow"],
                        tunnels=tunnels(model), credits=data["credits"], covered=data.get("covered"),
                        buildings=building_footprints(model))
    lay.notes.insert(0, "sources: " + ", ".join(f"{k} {v}" for k, v in data["sources"].items()))
    return lay
