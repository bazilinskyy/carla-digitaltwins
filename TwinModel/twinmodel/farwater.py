"""The far ring's water: real water surfaces from the twin's edge to the end of the textured landscape.

Until 2026-12-16 the ring had no water: past the twin's last tile its harbours, rivers and sea were the aerial photo
laid on dry land, so the Nieuwe Waterweg ended at Hoek van Holland's edge in a straight line against a flat green sea.
Now (tools/far_ring.py):

* **where**: near the twin (the near photo tiles) the same sources as the twin's own water step
  (``ingest.water_data.gather``: a port tile, BGT, OSM areas and coastline), so a shore runs on across the twin's
  edge; beyond it ESA WorldCover's water to the end of the mid region. Waters under ``NEAR_MIN_M2`` /
  ``MID_MIN_M2`` stay photo (a ditch from afar).
* **level**: that of the twin's own surface where a body touches it (``edge_levels``), else a source's level (the sea
  and navigable port water at 0), else low ground along the shore less a freeboard. The ring's curvature is taken
  off, counted from the twin's edge, so both surfaces meet without a step.
* **surface**: meshes with the twin's water material and its UVs (metres), from exactly the twin's edge outwards,
  reaching ``SHORE_LAP_M`` under the land.
* **ground**: under water it goes down to a bed in proportion to the distance from the shore, and just on land it
  stands over the level: with heights like a signed distance the coarse ground triangles cross the water where the
  shore is, not a cell away.
* **shore strip**: near the twin a finer ground mesh (``SHORE_CELL_M``) along the waterline with the ground's own photo:
  quays and thin dams, which the ring's growing cells would drown, stay.

Plain numpy / scipy / shapely; nothing here touches the network.
"""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from . import farring as fr

NEAR_MIN_M2 = 10000.0      # smaller waters near the twin stay photo
MID_MIN_M2 = 200000.0      # and beyond the near tiles
OPEN_M = 4.0               # waters narrower than twice this are no surface of their own (ditches)
BED_M = 12.0               # how deep the ring's bed lies: the river material hides a bed this deep
BED_SLOPE = 0.4            # the bed falls (and the shore rises) this much per metre from the waterline
SHORE_UP_M = 0.8           # land next to the water stands at least this far over it (reached within 2 m)
NEAR_CELL_M = 2.5          # raster of the near shoreline
SHORE_CELL_M = 5.0         # shore strip cells
SHORE_BAND_M = 40.0        # the strip reaches this far inland
SHORE_WET_M = 12.0         # and this far into the water
SHORE_LIFT_M = 0.12        # the strip lies this far over the coarse ground (the same photo: no seam to see)
SHORE_LAP_M = 8.0          # the near surface runs this far under the land
# where the ring's water meets the twin's: meeting edge to edge in one plane they left a hairline crack (EuropoortPort,
# x = 218 m, 2026-12-17/18: the dark bed seen through it); the ring's water now runs SEAM_LAP_M under the twin's and
# lies SEAM_DROP_M lower everywhere, so the twin's sheet covers the seam and nothing z-fights in the lap
SEAM_LAP_M = 2.0
SEAM_DROP_M = 0.03
FREEBOARD_M = 0.5


def rect_distance(x, y, rect):
    """Distance from a rectangle's centre to its edge along the ray through each (x, y)."""
    x0, y0, x1, y1 = rect
    dx = np.asarray(x, float) - 0.5 * (x0 + x1); dy = np.asarray(y, float) - 0.5 * (y0 + y1)
    rho = np.maximum(np.hypot(dx, dy), 1e-9)
    k = np.maximum(np.maximum(np.abs(dx) / (0.5 * (x1 - x0)), np.abs(dy) / (0.5 * (y1 - y0))), 1e-12)
    return rho / k


def sea_drop(x, y, spec) -> np.ndarray:
    """The curvature's drop of a level surface at (x, y), 0 on the twin's edge (its own water is flat)."""
    c = spec.centre
    rho = np.hypot(np.asarray(x, float) - c[0], np.asarray(y, float) - c[1])
    d = fr.curvature_drop(rho, spec.curvature) - fr.curvature_drop(rect_distance(x, y, spec.inner), spec.curvature)
    return np.maximum(d, 0.0)


def polygons(g, min_area: float = 0.0) -> list:
    from shapely.geometry import Polygon
    if g is None or g.is_empty:
        return []
    ps = [g] if isinstance(g, Polygon) else [p for q in getattr(g, "geoms", []) for p in polygons(q)]
    return [p for p in ps if p.area > min_area]


def near_water(cands, box, covered=None, min_m2: float = NEAR_MIN_M2):
    """The near waters worth a surface: the candidates' union in ``box``, ditches and specks left out (a thin dam
    between two waters stays land)."""
    import shapely
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union
    b = sbox(*box)
    gs = []
    for c in cands:
        g = c.geometry if c.geometry.is_valid else shapely.make_valid(c.geometry)
        if g.intersects(b):
            gs += polygons(g.intersection(b), 1.0)
    u = unary_union([g.buffer(0.05) for g in gs]) if gs else sbox(0, 0, 0, 0)
    if covered:
        u = u.difference(unary_union(covered))
    u = u.buffer(-OPEN_M).buffer(OPEN_M)
    keep = [p for p in polygons(u) if p.area >= min_m2]
    return unary_union(keep) if keep else sbox(0, 0, 0, 0).buffer(0)


def rasterize(geom, box, cell: float) -> np.ndarray:
    """True where a cell's centre is in ``geom`` (north-up grid over ``box``)."""
    from rasterio.features import rasterize as rz
    from rasterio.transform import from_origin
    W = int(np.ceil((box[2] - box[0]) / cell)); H = int(np.ceil((box[3] - box[1]) / cell))
    ps = polygons(geom)
    if not ps:
        return np.zeros((H, W), bool)
    return rz([(p, 1) for p in ps], out_shape=(H, W), transform=from_origin(box[0], box[3], cell, cell),
              fill=0, dtype="uint8").astype(bool)


def drop_small(mask: np.ndarray, cell: float, min_m2: float) -> np.ndarray:
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if not n:
        return mask
    area = np.bincount(lab.ravel(), minlength=n + 1) * cell * cell
    ok = area >= min_m2
    ok[0] = False
    return ok[lab]


class WaterGrid:
    """One raster of water: signed distance to the shore (m, + in the water) and the level of the nearest water."""

    def __init__(self, mask, box, cell: float, level_of: Callable, smooth: float = 1.0):
        """``level_of(body mask, (xs, ys) of its shore cells on land, body cell xy)`` -> level (m)."""
        from scipy import ndimage
        self.mask = np.asarray(mask, bool)
        self.box, self.cell = tuple(box), float(cell)
        H, W = self.mask.shape
        self.levels = []
        far = 1e4
        if not self.mask.any():
            sd = np.full((H, W), -far, np.float32)
            lev = np.zeros((H, W), np.float32)
        else:
            din = ndimage.distance_transform_edt(self.mask) * cell - 0.5 * cell
            dout, (ir, ic) = ndimage.distance_transform_edt(~self.mask, return_indices=True)
            dout = dout * cell - 0.5 * cell
            sd = np.where(self.mask, din, -dout)
            if smooth > 0:                              # the raster's stairs along a slanted quay
                sd = ndimage.gaussian_filter(sd, smooth)
            lab, n = ndimage.label(self.mask)
            val = np.zeros(n + 1)
            slices = ndimage.find_objects(lab)
            for k in range(1, n + 1):
                r, c = slices[k - 1]
                r0, r1 = max(r.start - 5, 0), min(r.stop + 5, H)
                c0, c1 = max(c.start - 5, 0), min(c.stop + 5, W)
                body = lab[r0:r1, c0:c1] == k
                ring = ndimage.binary_dilation(body, iterations=4) & ~self.mask[r0:r1, c0:c1]
                val[k] = level_of(self._xy(*np.nonzero(body), r0, c0), self._xy(*np.nonzero(ring), r0, c0))
                self.levels.append({"area_m2": round(float(body.sum()) * cell * cell), "level_m": round(val[k], 2)})
            lev = val[lab[ir, ic]]
        self.sd = fr.Layer(sd.astype(np.float32), self.box[0], self.box[3], self.cell, "water")
        self.lev = lev.astype(np.float32)

    def _xy(self, r, c, r0=0, c0=0):
        return (self.box[0] + (c + c0 + 0.5) * self.cell, self.box[3] - (r + r0 + 0.5) * self.cell)

    def distance(self, x, y):
        return self.sd.sample(x, y)

    def level(self, x, y):
        H, W = self.lev.shape
        c = np.clip(((np.asarray(x, float) - self.box[0]) / self.cell).astype(int), 0, W - 1)
        r = np.clip(((self.box[3] - np.asarray(y, float)) / self.cell).astype(int), 0, H - 1)
        return self.lev[r, c].astype(float)


class RingWater:
    """The near and the mid grid together."""

    def __init__(self, spec, near: WaterGrid, mid: Optional[WaterGrid]):
        self.spec, self.near, self.mid = spec, near, mid

    def _pick(self, x, y):
        b = self.near.box
        return (x >= b[0]) & (x <= b[2]) & (y >= b[1]) & (y <= b[3])

    def distance(self, x, y) -> np.ndarray:
        """Signed distance to the shore (+ in the water); far from any water or off both grids: very negative."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        d = np.full(x.shape, -1e4)
        if self.mid is not None:
            d = np.where(np.isfinite(v := self.mid.distance(x, y)), v, d)
        n = self._pick(x, y)
        v = self.near.distance(x, y)
        return np.where(n & np.isfinite(v), v, d)

    def surface(self, x, y) -> np.ndarray:
        """Height of the water at (x, y): the nearest water's level less the curvature."""
        x = np.asarray(x, float); y = np.asarray(y, float)
        lv = self.near.level(x, y)
        if self.mid is not None:
            lv = np.where(self._pick(x, y), lv, self.mid.level(x, y))
        return lv - sea_drop(x, y, self.spec)

    def carve(self, x, y, z, cell, raise_land=None) -> np.ndarray:
        """Ground heights with the water in them: the bed under it, the land at the shore over it (within two
        ``cell`` of it; ``raise_land`` False: there the land keeps its height, e.g. under the twin's edge)."""
        d = self.distance(x, y)
        s = self.surface(x, y)
        z = np.asarray(z, float).copy()
        wet = d > 0
        z[wet] = np.minimum(z[wet], (s - np.minimum(BED_M, BED_SLOPE * d + 0.1))[wet])
        dry = (d <= 0) & (d > -2.0 * np.asarray(cell, float))
        if raise_land is not None:
            dry &= raise_land
        z[dry] = np.maximum(z[dry], (s + np.minimum(SHORE_UP_M, -BED_SLOPE * d + 0.1))[dry])
        return z


def edge_levels(points: Optional[np.ndarray], reach: float = 15.0) -> Callable:
    """``f(xs, ys) -> level or None``: the twin's own water level where these cells touch its edge. ``points``
    (N, 3): vertices of the twin's water surfaces along its edge."""
    if points is None or not len(points):
        return lambda xs, ys: None
    from scipy.spatial import cKDTree
    t = cKDTree(points[:, :2])

    def f(xs, ys):
        if not len(xs):
            return None
        d, i = t.query(np.column_stack([xs, ys]), distance_upper_bound=reach)
        ok = np.isfinite(d)
        return float(np.median(points[i[ok], 2])) if ok.any() else None
    return f


def shore_level(surface: Callable, shore_xy, freeboard: float = FREEBOARD_M) -> float:
    """No level known: low ground along the shore less a freeboard."""
    xs, ys = shore_xy
    if not len(xs):
        return 0.0
    step = max(1, len(xs) // 20000)
    z = surface(xs[::step], ys[::step])
    z = z[np.isfinite(z)]
    return float(np.percentile(z, 10) - freeboard) if len(z) else 0.0


def twin_cut(rect):
    """The part of the twin's rectangle the ring's water leaves out: all but a SEAM_LAP_M band inside its edge."""
    from shapely.geometry import box as sbox
    x0, y0, x1, y1 = rect
    return sbox(x0 + SEAM_LAP_M, y0 + SEAM_LAP_M, x1 - SEAM_LAP_M, y1 - SEAM_LAP_M)


def surface_mesh(geom, cell: float, water: RingWater, drop: float = 0.0):
    """(positions, faces, uvs) of the water over ``geom``: cut by a ``cell`` grid, facing up, the twin's UVs (metres);
    ``drop`` m under the surface (SEAM_DROP_M for the ring's sheets)."""
    from .export.mesh import _grid_split, triangulate_polygon
    P, F, n = [], [], 0
    for poly in polygons(geom, 1.0):
        for p in _grid_split(poly, cell):
            v, f = triangulate_polygon(p)
            if not len(f):
                continue
            P.append(v); F.append(f + n); n += len(v)
    if not P:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2))
    v = np.concatenate(P)
    return (np.column_stack([v, water.surface(v[:, 0], v[:, 1]) - drop]), np.concatenate(F),
            np.column_stack([v[:, 0], -v[:, 1]]))


def mask_polygons(grid: WaterGrid, simplify: float):
    """The grid's water as polygons."""
    from rasterio.features import shapes
    from rasterio.transform import from_origin
    from shapely.geometry import shape
    from shapely.ops import unary_union
    tf = from_origin(grid.box[0], grid.box[3], grid.cell, grid.cell)
    ps = [shape(g) for g, v in shapes(grid.mask.astype("uint8"), mask=grid.mask, transform=tf) if v]
    return unary_union([p.simplify(simplify).buffer(0) for p in ps]) if ps else unary_union([])


def shore_strip(water: RingWater, base: Callable, exclude, cell: float = SHORE_CELL_M):
    """(positions, faces) of the fine ground along the near waterline; nothing inside ``exclude`` (the twin)."""
    g = water.near
    x0, y0, x1, y1 = g.box
    W, H = int((x1 - x0) // cell), int((y1 - y0) // cell)
    xs = x0 + np.arange(W + 1) * cell; ys = y1 - np.arange(H + 1) * cell
    X, Y = np.meshgrid(xs, ys)
    d = water.distance(X, Y)
    cx = 0.25 * (d[:-1, :-1] + d[:-1, 1:] + d[1:, :-1] + d[1:, 1:])
    cells = (cx > -SHORE_BAND_M) & (cx < SHORE_WET_M)
    ex0, ey0, ex1, ey1 = exclude
    mx, my = xs[:-1] + cell / 2, ys[:-1] - cell / 2
    cells &= ~(((mx > ex0 - cell / 2) & (mx < ex1 + cell / 2))[None, :] &
               ((my > ey0 - cell / 2) & (my < ey1 + cell / 2))[:, None])
    rr, cc = np.nonzero(cells)
    if not len(rr):
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    need = np.zeros((H + 1, W + 1), bool)
    for a in (0, 1):
        for b in (0, 1):
            need[rr + a, cc + b] = True
    nr, nc = np.nonzero(need)
    vid = np.full(need.shape, -1, np.int64)
    vid[nr, nc] = np.arange(len(nr))
    x, y = xs[nc], ys[nr]
    z = water.carve(x, y, base(x, y) + SHORE_LIFT_M, SHORE_BAND_M)
    a, b, c, e = vid[rr, cc], vid[rr, cc + 1], vid[rr + 1, cc + 1], vid[rr + 1, cc]
    return np.column_stack([x, y, z]), np.concatenate([np.stack([a, c, b], 1), np.stack([a, e, c], 1)])
