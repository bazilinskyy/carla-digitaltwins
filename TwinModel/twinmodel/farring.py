"""Far landscape ring: the real land around a twin out to the horizon (tools/far_ring.py fetches, this module builds).

A twin is about a kilometre of city; beyond its last tile an aerial or long view used to see a black ground plane.
The ring fills that with the real landscape, cheaply enough for a CARLA server:

* **ground**: one watertight mesh from just inside the twin's edge to ``horizon_m`` (150 km: past the horizon of a
  camera at 1.5 km, so the ground meets the sky; the apron photo ends at ``apron_m``, its edge colours beyond). It is a star grid: columns are the twin's perimeter points (every
  ``seam_step_m``), rows run out along the rays from the twin's centre with a step that grows with the distance (the
  cells stay roughly square), so there are no T-junctions and no cracks. Heights come from the DEM layers
  (``Layers``), with the Earth's curvature (and the usual refraction) taken off, and a seam correction that puts the
  ring ``sink_m`` under the twin's own ground at its edge and fades out over ``blend_m``. The first row lies
  ``overlap_m`` under the twin, so an oblique view through the twin's edge sees ground, never the void.
* **texture regions**: the ground is cut by where each triangle's centre lies: ``near`` tiles (the twin plus
  ``near_km``, aerial photo at about 1 m/px, at most ``tex_px`` square each), ``mid`` (to ``radius_m``, one
  ``mid_px`` texture) and ``apron`` (to ``apron_m``, one ``apron_px`` texture). Every region's texture covers its box
  plus a margin larger than its triangles, so no UV leaves the picture.
* **buildings**: low-LOD prisms (footprint and height) out to ``buildings_km`` beyond the twin, merged per near
  tile: walls with a few window-grid facade materials, roofs textured from the same aerial photo as the ground
  under them (so they share the tile's material: no new texture).
* **trees**: a 2.5-D canopy over land-cover forest out to ``trees_km`` (cells of ``canopy_cell_m``): a heightfield of
  tree crowns that drops to the ground at a wood's edge, textured from the aerial photo (green crowns from above,
  tree lines on the horizon). Woods within ``trees_near_m`` of the twin are single trees instead (``wood_trees``:
  instances of CARLA's own tree meshes, placed by the bake).
* **water**: surfaces with the twin's water material from its edge to the end of the mid region (``farwater``).

Everything is plain numpy/shapely; nothing here touches the network (tools/far_ring.py fetches, ue/bake_far_ring.py
puts the result into a level).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Callable, Optional

import numpy as np

EARTH_R = 6371000.0
# The ground bends with Unreal's own planet (SkyAtmosphere's bottom radius, 6360 km), not the refracted Earth: then
# the ring's horizon is exactly where the sky meets the planet, with no strip of planet or sky between them.
EARTH_R_EFF = 6360000.0


@dataclass
class RingSpec:
    """Where and how fine the ring is. ``inner`` is the twin's ground extent (model metres: xmin, ymin, xmax, ymax)."""
    inner: tuple
    radius_m: float = 20000.0             # end of the mid region (the textured landscape)
    apron_m: float = 60000.0              # end of the apron texture (30 m/px); beyond it its edge colours continue
    horizon_m: float = 150000.0           # end of the ground: past the horizon of a camera at 1.5 km
    seam_step_m: float = 20.0             # perimeter spacing at the seam (columns)
    overlap_m: float = 5.0                # the first row lies this far inside the twin, under its ground
    sink_m: float = 0.5                   # the ring is this far under the twin's ground at the seam
    blend_m: float = 300.0                # the seam correction fades out over this distance
    curvature: bool = True
    near_km: float = 2.5                  # near region (fine photo) beyond the twin
    near_res_m: float = 1.0
    tex_px: int = 4096                    # near tile texture size (at most)
    mid_px: int = 8192
    apron_px: int = 4096
    buildings_km: float = 3.0
    trees_km: float = 3.0                 # canopy only as far as the buildings (beyond them nothing tells a leafy
                                          # street of houses from a wood: from 400 m its roofs rose as hills, 2026-11-29)
    canopy_cell_m: float = 10.0           # canopy cells in the near region (land cover's own; twice this beyond)
    canopy_h_m: float = 15.0              # mean crown height where no measured one is given
    trees_near_m: float = 1200.0          # woods this close to the twin are real trees (``wood_trees``), not canopy
    max_trees: int = 30000                # at most this many (the nearest; canopy beyond)
    max_buildings: int = 150000

    @property
    def centre(self) -> tuple:
        x0, y0, x1, y1 = self.inner
        return (0.5 * (x0 + x1), 0.5 * (y0 + y1))

    def as_dict(self) -> dict:
        d = asdict(self)
        d["inner"] = [round(float(v), 3) for v in self.inner]
        return d


# --------------------------------------------------------------------------- star grid

def perimeter_points(rect, step: float) -> np.ndarray:
    """Points on a rectangle's outline, counter-clockwise from (xmin, ymin), every ~``step`` m, corners included."""
    x0, y0, x1, y1 = (float(v) for v in rect)
    corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    pts = []
    for i in range(4):
        a = np.array(corners[i]); b = np.array(corners[(i + 1) % 4])
        n = max(1, int(math.ceil(np.linalg.norm(b - a) / step)))
        t = np.arange(n) / n
        pts.append(a[None, :] + t[:, None] * (b - a)[None, :])
    return np.concatenate(pts, axis=0)


def row_offsets(d_min: float, r_end: float, seam_step: float, n_cols: int) -> np.ndarray:
    """Distances beyond the twin's edge of the ring's rows (0 first): the step grows so a cell stays about as long as
    it is wide (``2 pi rho / n_cols`` at radius ``rho``), never shorter than ``seam_step``; the last row is at
    ``r_end - d_min``."""
    out = [0.0]
    s = 0.0
    total = r_end - d_min
    k = 2.0 * math.pi / max(n_cols, 3)
    while s < total:
        step = max(seam_step, (d_min + s) * k)
        s += step
        out.append(min(s, total))
    if len(out) >= 3 and out[-1] - out[-2] < 0.3 * (out[-2] - out[-3]):
        out.pop(-2)                       # no sliver row at the end
    return np.asarray(out)


@dataclass
class RingGrid:
    xy: np.ndarray        # (V, 2) model metres
    col: np.ndarray       # (V,) perimeter column of each vertex
    off: np.ndarray       # (V,) distance beyond the twin's edge along the ray (negative: under the twin)
    rho: np.ndarray       # (V,) distance from the twin's centre
    faces: np.ndarray     # (F, 3) CCW seen from above
    perim: np.ndarray     # (M, 2) the perimeter points (column origins)
    n_rows: int


def star_grid(spec: RingSpec) -> RingGrid:
    """The ring's vertices and faces (no heights yet)."""
    P = perimeter_points(spec.inner, spec.seam_step_m)
    c = np.asarray(spec.centre)
    v = P - c
    d = np.linalg.norm(v, axis=1)
    u = v / d[:, None]
    M = len(P)
    end = max(spec.horizon_m, spec.apron_m)
    offs = row_offsets(float(d.min()), end, spec.seam_step_m, M)
    # per column, stretch the offsets so every column ends on the apron circle
    total0 = end - float(d.min())
    scale = (end - d) / total0                               # (M,)
    rows = [-np.full(M, spec.overlap_m)]                      # under the twin
    for o in offs:
        # offsets inside blend_m stay exact (the seam fade works in metres); beyond, they ease into the stretch
        t = float(smoothstep((o - spec.blend_m) / max(spec.blend_m, 1.0)))
        rows.append(o * (1.0 + (scale - 1.0) * t))
    R = np.stack(rows, axis=0)                                # (K, M) offsets
    K = R.shape[0]
    xy = (P[None, :, :] + R[:, :, None] * u[None, :, :]).reshape(-1, 2)
    col = np.tile(np.arange(M), K)
    off = R.reshape(-1)
    rho = np.linalg.norm(xy - c, axis=1)
    # faces: quads between rows k, k+1 and columns j, j+1 (wrapping); P runs counter-clockwise and rows go outward
    j = np.arange(M)
    jn = (j + 1) % M
    faces = []
    for k in range(K - 1):
        a = k * M + j; b = k * M + jn; cc = (k + 1) * M + jn; dd = (k + 1) * M + j
        faces.append(np.stack([a, cc, b], axis=1))
        faces.append(np.stack([a, dd, cc], axis=1))
    F = np.concatenate(faces, axis=0)
    # make every face counter-clockwise seen from above (normal +z)
    t = xy[F]
    area = (t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1])
    flip = area < 0
    F[flip] = F[flip][:, [0, 2, 1]]
    return RingGrid(xy=xy, col=col, off=off, rho=rho, faces=F, perim=P, n_rows=K)


def curvature_drop(rho: np.ndarray, on: bool = True) -> np.ndarray:
    """How far the ground at ``rho`` m from the viewer's area lies under the tangent plane (refraction included)."""
    rho = np.asarray(rho, dtype=np.float64)
    return rho * rho / (2.0 * EARTH_R_EFF) if on else np.zeros_like(rho)


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def ring_heights(grid: RingGrid, spec: RingSpec, dem: Callable, seam_z: np.ndarray) -> np.ndarray:
    """z of every grid vertex: DEM minus the curvature drop, corrected to ``seam_z - sink`` at the seam (per column)
    with the correction fading out over ``blend_m``; the overlap row lies at the seam height too."""
    x, y = grid.xy[:, 0], grid.xy[:, 1]
    base = dem(x, y) - curvature_drop(grid.rho, spec.curvature)
    P = grid.perim
    c = np.asarray(spec.centre)
    edge = dem(P[:, 0], P[:, 1]) - curvature_drop(np.linalg.norm(P - c, axis=1), spec.curvature)
    target = np.asarray(seam_z, dtype=np.float64) - spec.sink_m
    corr = target - edge                                      # (M,)
    w = 1.0 - smoothstep(np.maximum(grid.off, 0.0) / max(spec.blend_m, 1e-6))
    z = base + corr[grid.col] * w
    inner = grid.off <= 0.0
    z[inner] = target[grid.col[inner]]
    return z


# --------------------------------------------------------------------------- seam

def seam_heights(perim: np.ndarray, twin_pts: Optional[np.ndarray], radius: float = 25.0,
                 default: Optional[float] = None) -> np.ndarray:
    """The twin's ground height at each perimeter point: the lowest twin ground vertex within ``radius`` m (the
    ground plane, not a kerb or a roof), gaps filled along the perimeter. ``twin_pts`` (N, 3) model metres; None or
    empty: ``default`` everywhere."""
    M = len(perim)
    if twin_pts is None or len(twin_pts) == 0:
        return np.full(M, float(default or 0.0))
    from scipy.spatial import cKDTree
    tree = cKDTree(twin_pts[:, :2])
    out = np.full(M, np.nan)
    for i, nb in enumerate(tree.query_ball_point(perim, r=radius)):
        if nb:
            out[i] = float(np.min(twin_pts[nb, 2]))
    ok = np.isfinite(out)
    if not ok.any():
        return np.full(M, float(default if default is not None else np.median(twin_pts[:, 2])))
    if not ok.all():                                         # periodic interpolation along the perimeter
        idx = np.arange(M)
        xp = np.concatenate([idx[ok] - M, idx[ok], idx[ok] + M])
        fp = np.concatenate([out[ok]] * 3)
        out[~ok] = np.interp(idx[~ok], xp, fp)
    return out


# --------------------------------------------------------------------------- raster layers

@dataclass
class Layer:
    """A north-up raster in the model frame: ``z[row, col]`` at x = x0 + (col + .5) * res, y = y1 - (row + .5) * res.
    NaN = no data. ``name`` is the provider."""
    z: np.ndarray
    x0: float
    y1: float
    res: float
    name: str = ""

    @property
    def box(self) -> tuple:
        h, w = self.z.shape[:2]
        return (self.x0, self.y1 - h * self.res, self.x0 + w * self.res, self.y1)

    def sample(self, x, y) -> np.ndarray:
        """Bilinear sample (NaN outside or next to no data)."""
        from scipy.ndimage import map_coordinates
        x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        col = (x - self.x0) / self.res - 0.5
        row = (self.y1 - y) / self.res - 0.5
        if getattr(self, "_prep", None) is None or self._prep[0] is not self.z:
            z = self.z.astype(np.float64)
            nan = ~np.isfinite(z)
            self._prep = (self.z, np.where(nan, 0.0, z), nan.astype(np.float64))
        _, zf, nanf = self._prep
        v = map_coordinates(zf, [row.ravel(), col.ravel()], order=1, mode="nearest").reshape(x.shape)
        bad = map_coordinates(nanf, [row.ravel(), col.ravel()], order=1,
                              mode="constant", cval=1.0).reshape(x.shape)
        h, w = zf.shape
        outside = (col < -0.5) | (row < -0.5) | (col > w - 0.5) | (row > h - 0.5)
        v[(bad > 1e-6) | outside] = np.nan
        return v

    def edge_distance(self, x, y) -> np.ndarray:
        """Distance (m) from (x, y) to this layer's outline, negative outside."""
        bx0, by0, bx1, by1 = self.box
        x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        return np.minimum(np.minimum(x - bx0, bx1 - x), np.minimum(y - by0, by1 - y))


def fill_from(fine: Layer, coarse: Optional[Layer], small_px: int = 400) -> Layer:
    """``fine`` with its holes filled: small holes (buildings and canals in a terrain model) from their own
    surroundings, large ones (outside the country, big water) from ``coarse`` shifted to meet ``fine`` at the hole's
    rim. Returns a new layer."""
    from scipy import ndimage
    z = fine.z.astype(np.float64).copy()
    nan = ~np.isfinite(z)
    if not nan.any():
        return Layer(z, fine.x0, fine.y1, fine.res, fine.name)
    if nan.all():
        if coarse is None:
            raise ValueError(f"layer {fine.name} has no data and nothing to fill it from")
        h, w = z.shape
        xs = fine.x0 + (np.arange(w) + 0.5) * fine.res
        ys = fine.y1 - (np.arange(h) + 0.5) * fine.res
        X, Y = np.meshgrid(xs, ys)
        return Layer(coarse.sample(X, Y), fine.x0, fine.y1, fine.res, coarse.name)
    lab, n = ndimage.label(nan)
    sizes = ndimage.sum(nan, lab, index=np.arange(1, n + 1))
    # nearest valid value for every hole pixel (also the base for the small holes)
    idx = ndimage.distance_transform_edt(nan, return_distances=False, return_indices=True)
    near = z[tuple(idx)]
    big = np.isin(lab, 1 + np.nonzero(sizes > small_px)[0])
    z[nan & ~big] = near[nan & ~big]
    if big.any() and coarse is not None:
        h, w = z.shape
        rr, cc = np.nonzero(big)
        xs = fine.x0 + (cc + 0.5) * fine.res
        ys = fine.y1 - (rr + 0.5) * fine.res
        cz = coarse.sample(xs, ys)
        # offset: the fine layer's values minus the coarse one's on the rim of the big holes
        rim = ndimage.binary_dilation(big, iterations=2) & ~nan
        if rim.any():
            r2, c2 = np.nonzero(rim)
            cr = coarse.sample(fine.x0 + (c2 + 0.5) * fine.res, fine.y1 - (r2 + 0.5) * fine.res)
            ok = np.isfinite(cr)
            off = float(np.median(z[r2[ok], c2[ok]] - cr[ok])) if ok.any() else 0.0
        else:
            off = 0.0
        fill = np.where(np.isfinite(cz), cz + off, near[rr, cc])
        z[rr, cc] = fill
    elif big.any():
        z[big] = near[big]
    return Layer(z, fine.x0, fine.y1, fine.res, fine.name)


class Layers:
    """DEM layers, finest first; ``__call__(x, y)`` samples the finest layer that has data there, blending into the
    next one over ``blend_m`` inside each finer layer's outline (no step where the near DEM ends)."""

    def __init__(self, layers: list, blend_m: float = 1000.0, default: float = 0.0):
        self.layers = [l for l in layers if l is not None]
        self.blend_m = blend_m
        self.default = default

    def __call__(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        out = np.full(x.shape, np.nan)
        for layer in reversed(self.layers):                  # coarse first, finer ones blended over it
            v = layer.sample(x, y)
            ok = np.isfinite(v)
            if not ok.any():
                continue
            w = smoothstep(layer.edge_distance(x, y) / max(self.blend_m, 1e-6))
            w = np.where(np.isfinite(out), w, 1.0)
            out = np.where(ok, np.where(np.isfinite(out), out * (1 - w) + v * w, v), out)
        out[~np.isfinite(out)] = self.default
        return out

    def names(self) -> list:
        return [l.name for l in self.layers]


# --------------------------------------------------------------------------- texture regions

@dataclass
class Region:
    key: str              # material key: fr_n<i>_<j>, fr_mid, fr_apron
    assign: tuple         # (xmin, ymin, xmax, ymax): triangles whose centre is inside belong here
    tex: tuple            # the texture's extent (assign box plus margin)
    px: int               # texture size (square)
    kind: str             # near | mid | apron

    @property
    def res(self) -> float:
        return (self.tex[2] - self.tex[0]) / self.px

    def uv(self, xy: np.ndarray) -> np.ndarray:
        """Top-down UVs (image row 0 = north), as the twin's own photo tiles."""
        x0, y0, x1, y1 = self.tex
        uv = np.column_stack([(xy[:, 0] - x0) / (x1 - x0), (y1 - xy[:, 1]) / (y1 - y0)])
        return np.clip(uv, 0.0, 1.0) if self.kind == "apron" else uv     # past the apron photo: its edge


def regions_for(spec: RingSpec) -> list:
    """The near tiles, then mid, then apron (the order triangles are assigned in)."""
    x0, y0, x1, y1 = spec.inner
    m = spec.near_km * 1000.0
    nb = (x0 - m, y0 - m, x1 + m, y1 + m)
    tile_m = spec.tex_px * spec.near_res_m * 0.97          # a margin's worth under the full texture
    nx = max(1, int(math.ceil((nb[2] - nb[0]) / tile_m)))
    ny = max(1, int(math.ceil((nb[3] - nb[1]) / tile_m)))
    out = []
    w = (nb[2] - nb[0]) / nx; h = (nb[3] - nb[1]) / ny
    pad_near = 2.0 * max(spec.seam_step_m, 60.0)            # > the largest near cell
    for j in range(ny):
        for i in range(nx):
            a = (nb[0] + i * w, nb[1] + j * h, nb[0] + (i + 1) * w, nb[1] + (j + 1) * h)
            side = max(a[2] - a[0], a[3] - a[1]) + 2 * pad_near
            cx, cy = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
            tex = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
            px = int(min(spec.tex_px, 2 ** math.ceil(math.log2(max(256.0, side / spec.near_res_m)))))
            out.append(Region(f"fr_n{i}_{j}", a, tex, px, "near"))
    cx, cy = spec.centre
    r = spec.radius_m
    pad_mid = 2.0 * r * 2 * math.pi / 360 + 500.0
    out.append(Region("fr_mid", (cx - r, cy - r, cx + r, cy + r),
                      (cx - r - pad_mid, cy - r - pad_mid, cx + r + pad_mid, cy + r + pad_mid), spec.mid_px, "mid"))
    a = spec.apron_m
    pad_ap = 2.0 * a * 2 * math.pi / 360 + 2000.0
    big = max(spec.horizon_m, a) * 2 + pad_ap
    out.append(Region("fr_apron", (cx - big, cy - big, cx + big, cy + big),
                      (cx - a - pad_ap, cy - a - pad_ap, cx + a + pad_ap, cy + a + pad_ap), spec.apron_px, "apron"))
    return out


def assign_regions(points: np.ndarray, regions: list) -> np.ndarray:
    """Index of the first region whose assign box holds each point (the last region catches the rest)."""
    out = np.full(len(points), len(regions) - 1, dtype=np.int64)
    todo = np.ones(len(points), dtype=bool)
    for i, r in enumerate(regions):
        x0, y0, x1, y1 = r.assign
        hit = todo & (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)
        out[hit] = i
        todo &= ~hit
    return out


# --------------------------------------------------------------------------- meshes

@dataclass
class MeshPart:
    positions: np.ndarray     # (V, 3) model metres
    faces: np.ndarray         # (F, 3)
    uvs: np.ndarray           # (V, 2)
    normals: Optional[np.ndarray] = None

    @property
    def n_tris(self) -> int:
        return int(len(self.faces))


def vertex_normals(pos: np.ndarray, faces: np.ndarray) -> np.ndarray:
    n = np.zeros_like(pos, dtype=np.float64)
    if len(faces) == 0:
        return n + np.array([0.0, 0.0, 1.0])
    t = pos[faces]
    fn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])     # area weighted
    for k in range(3):
        np.add.at(n, faces[:, k], fn)
    ln = np.linalg.norm(n, axis=1)
    bad = ln < 1e-12
    n[bad] = (0.0, 0.0, 1.0)
    ln[bad] = 1.0
    return n / ln[:, None]


def split_mesh(pos: np.ndarray, faces: np.ndarray, regions: list, uv_fn=None) -> dict:
    """Faces grouped by the region of their centre: region index -> MeshPart (vertices re-indexed; UVs from the
    region's texture box unless ``uv_fn(region, xy)`` says otherwise). Normals are computed on the whole mesh first so
    the cut lines do not show."""
    nrm = vertex_normals(pos, faces)
    cent = pos[faces][:, :, :2].mean(axis=1)
    reg = assign_regions(cent, regions)
    out = {}
    for i in np.unique(reg):
        f = faces[reg == i]
        used, inv = np.unique(f.ravel(), return_inverse=True)
        p = pos[used]
        uv = uv_fn(regions[i], p[:, :2]) if uv_fn else regions[i].uv(p[:, :2])
        out[int(i)] = MeshPart(p, inv.reshape(-1, 3), uv, nrm[used])
    return out


def ground_parts(spec: RingSpec, dem: Callable, seam_z: np.ndarray, regions: list):
    """The ring ground, split by texture region: (grid, {region index: MeshPart})."""
    g = star_grid(spec)
    z = ring_heights(g, spec, dem, seam_z)
    pos = np.column_stack([g.xy, z])
    return g, split_mesh(pos, g.faces, regions)


class RingSurface:
    """Height of the finished ring ground at any (x, y): the DEM, the curvature drop and the seam correction of the
    nearest perimeter column (what buildings and canopy stand on)."""

    def __init__(self, spec: RingSpec, dem: Callable, seam_z: np.ndarray):
        self.spec, self.dem = spec, dem
        self.perim = perimeter_points(spec.inner, spec.seam_step_m)
        c = np.asarray(spec.centre)
        self.c = c
        edge = dem(self.perim[:, 0], self.perim[:, 1]) - curvature_drop(np.linalg.norm(self.perim - c, axis=1),
                                                                         spec.curvature)
        self.corr = (np.asarray(seam_z, dtype=np.float64) - spec.sink_m) - edge
        self.ang = np.arctan2(self.perim[:, 1] - c[1], self.perim[:, 0] - c[0])
        order = np.argsort(self.ang)
        self.ang_s, self.corr_s = self.ang[order], self.corr[order]
        self.d_s = np.linalg.norm(self.perim - c, axis=1)[order]

    def __call__(self, x, y) -> np.ndarray:
        x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
        dx, dy = x - self.c[0], y - self.c[1]
        rho = np.hypot(dx, dy)
        a = np.arctan2(dy, dx)
        ang = np.concatenate([self.ang_s - 2 * np.pi, self.ang_s, self.ang_s + 2 * np.pi])
        corr = np.interp(a, ang, np.concatenate([self.corr_s] * 3))
        d = np.interp(a, ang, np.concatenate([self.d_s] * 3))
        w = 1.0 - smoothstep(np.maximum(rho - d, 0.0) / max(self.spec.blend_m, 1e-6))
        return self.dem(x, y) - curvature_drop(rho, self.spec.curvature) + corr * w


# --------------------------------------------------------------------------- buildings

@dataclass
class FarBuilding:
    poly: object              # shapely Polygon, model metres
    height: float             # metres above its base
    source: str = ""


def simplify_footprint(poly, tol: float = 1.0, small_m2: float = 150.0):
    """A cheaper footprint: small ones become their minimum rotated rectangle, the rest simplified by ``tol``."""
    if poly.area < small_m2:
        r = poly.minimum_rotated_rectangle
        return r if r.geom_type == "Polygon" and r.area > 1.0 else None
    s = poly.simplify(tol, preserve_topology=True)
    if s.geom_type != "Polygon" or s.is_empty or s.area < 1.0:
        return None
    return s


def building_parts(buildings: list, surface: Callable, regions: list, n_variants: int, facade_m=(12.0, 12.8),
                   seed: int = 0):
    """LoD1 prisms merged per near region: ({region index: MeshPart} roofs, {(region index, variant): MeshPart}
    walls). Roofs carry the region's photo UVs; walls metric UVs (``facade_m`` = the facade texture's width and
    height in metres) and a variant picked per building."""
    from .export.mesh import triangulate_polygon
    rng = np.random.default_rng(seed)
    roofs: dict = {}
    walls: dict = {}
    cents = np.array([[b.poly.centroid.x, b.poly.centroid.y] for b in buildings]) if buildings else np.zeros((0, 2))
    reg = assign_regions(cents, regions) if len(cents) else np.zeros(0, dtype=int)
    variants = rng.integers(0, max(n_variants, 1), size=len(buildings))
    acc_r: dict = {}
    acc_w: dict = {}
    # the ground under every footprint vertex in one call (the surface samples whole rasters)
    exts = [np.asarray(b.poly.exterior.coords)[:-1, :2] for b in buildings]
    allxy = np.concatenate(exts) if exts else np.zeros((0, 2))
    allz = surface(allxy[:, 0], allxy[:, 1]) if len(allxy) else np.zeros(0)
    ends = np.cumsum([len(e) for e in exts])
    starts = ends - np.array([len(e) for e in exts], dtype=int) if exts else []
    for b, ri, vi, ext, i0, i1 in zip(buildings, reg, variants, exts, starts, ends):
        poly = b.poly
        if len(ext) < 3:
            continue
        zs = allz[i0:i1]
        base = float(np.min(zs)) - 0.5
        top = float(np.max(zs)) + max(float(b.height), 2.5)
        # roof
        v2, f = triangulate_polygon(poly)
        if len(f):
            acc_r.setdefault(int(ri), []).append((np.column_stack([v2, np.full(len(v2), top)]), f))
        # walls: every ring (holes too), outward faces
        rings = [poly.exterior] + list(poly.interiors)
        for ring_i, ring in enumerate(rings):
            c = np.asarray(ring.coords)[:, :2]
            if len(c) < 4:
                continue
            ccw = ring.is_ccw
            if (ring_i == 0) != ccw:                       # exterior counter-clockwise, holes clockwise
                c = c[::-1]
            a, bb = c[:-1], c[1:]
            seg = np.linalg.norm(bb - a, axis=1)
            keep = seg > 0.05
            a, bb, seg = a[keep], bb[keep], seg[keep]
            if not len(a):
                continue
            s0 = np.concatenate([[0.0], np.cumsum(seg)[:-1]])
            n = len(a)
            p = np.zeros((4 * n, 3))
            p[0::4, :2], p[1::4, :2], p[2::4, :2], p[3::4, :2] = a, bb, bb, a
            p[0::4, 2] = p[1::4, 2] = base
            p[2::4, 2] = p[3::4, 2] = top
            uv = np.zeros((4 * n, 2))
            fw, fh = facade_m
            uv[0::4, 0] = uv[3::4, 0] = s0 / fw
            uv[1::4, 0] = uv[2::4, 0] = (s0 + seg) / fw
            uv[0::4, 1] = uv[1::4, 1] = 0.0
            uv[2::4, 1] = uv[3::4, 1] = -(top - base) / fh
            q = np.arange(n) * 4
            # outward wall of a counter-clockwise ring: (a, b, b_top) and (a, b_top, a_top)
            ff = np.concatenate([np.stack([q, q + 1, q + 2], 1), np.stack([q, q + 2, q + 3], 1)])
            acc_w.setdefault((int(ri), int(vi)), []).append((p, uv, ff))
    for ri, items in acc_r.items():
        P = np.concatenate([p for p, _ in items])
        offs = np.cumsum([0] + [len(p) for p, _ in items[:-1]])
        F = np.concatenate([f + o for (_, f), o in zip(items, offs)])
        roofs[ri] = MeshPart(P, F, regions[ri].uv(P[:, :2]), np.tile([0.0, 0.0, 1.0], (len(P), 1)))
    for key, items in acc_w.items():
        P = np.concatenate([p for p, _, _ in items])
        UV = np.concatenate([u for _, u, _ in items])
        offs = np.cumsum([0] + [len(p) for p, _, _ in items[:-1]])
        F = np.concatenate([f + o for (_, _, f), o in zip(items, offs)])
        # flat normals per wall quad
        nrm = np.zeros_like(P)
        e = P[1::4] - P[0::4]
        wn = np.column_stack([e[:, 1], -e[:, 0], np.zeros(len(e))])
        wn /= np.maximum(np.linalg.norm(wn, axis=1), 1e-9)[:, None]
        for k in range(4):
            nrm[k::4] = wn
        walls[key] = MeshPart(P, F, UV, nrm)
    return roofs, walls


# --------------------------------------------------------------------------- canopy

CROWN_JITTER = 0.2       # tree-to-tree height variation (share of the height)
TREE_SPACING_M = 8.0      # crowns stand about this far apart
CROWN_R = (0.6, 0.85)     # crown radius, share of the spacing: neighbours touch, with gaps here and there
CROWN_BASE = 0.55         # a crown's rim, and the wood between crowns, at this share of the height
CANOPY_EXG_MIN = 0.0      # a canopy cell's photo must be at least neutral-green (excess green): trees, not rails or roofs
BUILT_MAX = 0.12         # a canopy cell with more of its area under building footprints is a built block, not forest
CANOPY_NODE_M = 3.4      # canopy nodes at most this far apart: a crown is round (until 2026-12-16 one random height
                         # every 10 m: from the water a wood's outline was a row of spikes)


def built_share(footprints, x0: float, y1: float, cell: float, shape) -> np.ndarray:
    """Share of each grid cell (north-up, as canopy_mesh's) covered by building footprints (shapely polygons)."""
    H, W = shape
    out = np.zeros((H, W))
    for p in footprints or []:
        bx0, by0, bx1, by1 = p.bounds
        c0, c1 = int(np.floor((bx0 - x0) / cell)), int(np.floor((bx1 - x0) / cell))
        r0, r1 = int(np.floor((y1 - by1) / cell)), int(np.floor((y1 - by0) / cell))
        if c1 < 0 or r1 < 0 or c0 >= W or r0 >= H:
            continue
        a = p.area
        if c0 == c1 and r0 == r1:
            out[r0, c0] += a
            continue
        from shapely.geometry import box
        for r in range(max(r0, 0), min(r1, H - 1) + 1):
            for c in range(max(c0, 0), min(c1, W - 1) + 1):
                cx0 = x0 + c * cell
                cy1 = y1 - r * cell
                out[r, c] += p.intersection(box(cx0, cy1 - cell, cx0 + cell, cy1)).area
    return out / (cell * cell)


def crown_tops(x: np.ndarray, y: np.ndarray, rng, x0: float, y0: float, x1: float, y1: float,
               spacing: float = TREE_SPACING_M):
    """(share of the height, the crown's centre x, y) of the highest crown over each point, NaN where none reaches:
    trees on a jittered grid over the box, each a dome of its own radius and height."""
    s = float(spacing)
    nx, ny = int(np.ceil((x1 - x0) / s)) + 2, int(np.ceil((y1 - y0) / s)) + 2
    jx = (rng.random((ny, nx)) - 0.5) * 0.7 * s
    jy = (rng.random((ny, nx)) - 0.5) * 0.7 * s
    rad = s * rng.uniform(CROWN_R[0], CROWN_R[1], (ny, nx))
    top = 1.0 + CROWN_JITTER * np.clip(rng.standard_normal((ny, nx)), -1.5, 1.5) / 1.5
    i = np.floor((x - x0) / s).astype(int) + 1; j = np.floor((y - y0) / s).astype(int) + 1
    best = np.full(x.shape, np.nan); bx = np.full(x.shape, np.nan); by = np.full(x.shape, np.nan)
    for dj in (-1, 0, 1):
        for di in (-1, 0, 1):
            a = np.clip(i + di, 0, nx - 1); b = np.clip(j + dj, 0, ny - 1)
            tx = x0 + (a - 0.5) * s + jx[b, a]; ty = y0 + (b - 0.5) * s + jy[b, a]
            q = np.hypot(x - tx, y - ty) / rad[b, a]
            h = np.where(q < 1.0, top[b, a] * (CROWN_BASE + (1 - CROWN_BASE) * np.sqrt(np.maximum(1 - q * q, 0.0))),
                         np.nan)
            up = np.isfinite(h) & ~(h <= best)
            best[up] = h[up]; bx[up] = tx[up]; by[up] = ty[up]
    return best, bx, by


def wood_trees(mask: np.ndarray, x0: float, y1: float, cell: float, surface: Callable, rect, near_m: float,
               max_trees: int, mean_h: float = 15.0, built: Optional[np.ndarray] = None, seed: int = 0):
    """Single trees for the woods near the twin (no heightfield looks like a wood from across the water: until
    2026-12-16 the far bank read as rocks): (N, 5) x, y, ground z, height (m), yaw (deg), about TREE_SPACING_M apart on
    the cells of ``mask`` within ``near_m`` of ``rect`` and outside it, and how far from ``rect`` they go: less than
    ``near_m`` when ``max_trees`` cut them off there. Grid as ``canopy_mesh``'s."""
    m = np.asarray(mask, dtype=bool)
    if built is not None:
        m = m & ~(np.asarray(built) > BUILT_MAX)
    H, W = m.shape
    rng = np.random.default_rng(seed)
    s = TREE_SPACING_M
    gx, gy = np.meshgrid(np.arange(x0 + s / 2, x0 + W * cell, s), np.arange(y1 - H * cell + s / 2, y1, s))
    x = (gx + (rng.random(gx.shape) - 0.5) * 0.7 * s).ravel(); y = (gy + (rng.random(gy.shape) - 0.5) * 0.7 * s).ravel()
    c = np.clip(((x - x0) / cell).astype(int), 0, W - 1); r = np.clip(((y1 - y) / cell).astype(int), 0, H - 1)
    d = rect_gap(x, y, rect)
    ok = m[r, c] & (d > 3.0) & (d <= near_m)                      # 3 m: no crown through the twin's edge buildings
    x, y, d = x[ok], y[ok], d[ok]
    o = np.argsort(d, kind="stable")
    reach = near_m
    if len(o) > max_trees:
        reach = float(d[o[max_trees]])
        o = o[:max_trees]
    x, y = x[o], y[o]
    h = mean_h * np.clip(1.0 + 0.2 * rng.standard_normal(len(x)), 0.55, 1.45)
    return np.column_stack([x, y, surface(x, y), h, rng.uniform(0.0, 360.0, len(x))]), reach


def marker_part(trees: np.ndarray, rect, depth_m: float = 40.0) -> "MeshPart":
    """A 20 cm tetrahedron ``depth_m`` under the lowest tree, at the twin's centre: the plain mesh on each tree actor
    that lets a client switch the actor (bake_far_ring.place_trees). The depth is in the mesh, the actors stay at the
    origin: instances of an actor placed at a depth came up shifted by it in the game (2026-12-17)."""
    c = np.array([(rect[0] + rect[2]) / 2, (rect[1] + rect[3]) / 2, float(np.min(trees[:, 2])) - depth_m])
    P = c + 0.1 * np.array([[1.0, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    F = np.array([[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]])
    return MeshPart(P, F, np.zeros((4, 2)), None)


def rect_gap(x, y, rect) -> np.ndarray:
    """Distance from each (x, y) to a rectangle (0 inside)."""
    dx = np.maximum(np.maximum(rect[0] - x, x - rect[2]), 0.0)
    dy = np.maximum(np.maximum(rect[1] - y, y - rect[3]), 0.0)
    return np.hypot(dx, dy)


def canopy_mesh(mask: np.ndarray, x0: float, y1: float, cell: float, surface: Callable,
                height: Optional[np.ndarray] = None, mean_h: float = 15.0, exclude=None, seed: int = 0,
                built: Optional[np.ndarray] = None, sub: Optional[int] = None):
    """A raised canopy over the cells of ``mask`` (north-up, cell centres at x0 + (c + .5) cell, y1 - (r + .5) cell):
    a heightfield of tree crowns (``crown_tops``) with nodes every ``cell / sub`` m (``sub`` None: at most
    CANOPY_NODE_M). Trees whose centre lies in the wood carry their whole crown, so the wood's edge is a row of crowns,
    not the mask's squares, and drops to just under the ground within one node step. ``height`` (same grid) gives
    measured crown heights; else ``mean_h`` with a smooth +-30 % variation. ``built`` (same grid, built_share) drops
    cells that are mostly buildings: land cover calls a leafy street of houses "tree cover", and the canopy laid the
    photo's roofs over a hill. ``exclude`` (xmin, ymin, xmax, ymax) is left out (the twin). Returns (pos (V, 3),
    faces (F, 3)), CCW from above."""
    from scipy import ndimage
    m = np.asarray(mask, dtype=bool).copy()
    H, W = m.shape
    if built is not None:
        m &= ~(np.asarray(built) > BUILT_MAX)
    if exclude is not None:
        ex0, ey0, ex1, ey1 = exclude
        cx = x0 + (np.arange(W) + 0.5) * cell
        cy = y1 - (np.arange(H) + 0.5) * cell
        inside = ((cy[:, None] > ey0) & (cy[:, None] < ey1)) & ((cx[None, :] > ex0) & (cx[None, :] < ex1))
        m &= ~inside
    if not m.any():
        return np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64)
    rng = np.random.default_rng(seed)
    if height is None:
        noise = ndimage.gaussian_filter(rng.standard_normal((H, W)), 1.5)
        noise /= max(float(np.std(noise)), 1e-6)
        hgt = mean_h * (1.0 + 0.3 * np.clip(noise, -2, 2) / 2.0)
    else:
        hgt = np.where(np.isfinite(height), height, mean_h)
    sub = max(int(sub if sub else np.ceil(cell / CANOPY_NODE_M)), 1)
    fine = cell / sub
    # cells that can carry crowns: the wood and what a crown at its edge reaches
    reach = int(np.ceil(TREE_SPACING_M * CROWN_R[1] / cell))
    cells = np.kron(ndimage.binary_dilation(m, structure=np.ones((3, 3), bool), iterations=reach),
                    np.ones((sub, sub), bool))
    rr, cc = np.nonzero(cells)
    Hf, Wf = cells.shape
    need = np.zeros((Hf + 1, Wf + 1), dtype=bool)
    for dr in (0, 1):
        for dc in (0, 1):
            need[rr + dr, cc + dc] = True
    nr, nc = np.nonzero(need)
    vid = -np.ones((Hf + 1, Wf + 1), dtype=np.int64)
    vid[nr, nc] = np.arange(len(nr))
    nx = x0 + nc * fine
    ny = y1 - nr * fine

    def at(a, x, y, fill):
        c = np.floor((x - x0) / cell).astype(int); r = np.floor((y1 - y) / cell).astype(int)
        ok = (c >= 0) & (c < W) & (r >= 0) & (r < H)
        return np.where(ok, a[np.clip(r, 0, H - 1), np.clip(c, 0, W - 1)], fill)
    top, tx, ty = crown_tops(nx, ny, rng, x0, y1 - H * cell, x0 + W * cell, y1)
    tree = np.isfinite(top)
    tree[tree] = at(m, tx[tree], ty[tree], False)                # a crown belongs to the cell its tree stands in
    wood = at(m, nx, ny, False).astype(bool)                     # between crowns, inside the wood
    for dx, dy in ((-1e-3, 0), (0, 1e-3), (-1e-3, 1e-3)):        # a node on the wood's outline is not inside
        wood &= at(m, nx + dx, ny + dy, False).astype(bool)
    if exclude is not None:                                      # no crown over the twin's edge
        over = (nx > ex0) & (nx < ex1) & (ny > ey0) & (ny < ey1)
        tree &= ~over; wood &= ~over
    share = np.where(tree, np.where(np.isfinite(top), top, 0.0), np.where(wood, CROWN_BASE, 0.0))
    hn = at(hgt, np.clip(nx, x0, x0 + W * cell - 1e-6), np.clip(ny, y1 - H * cell + 1e-6, y1), mean_h)
    z = surface(nx, ny) + np.where(share > 0.0, share * hn, -0.5)
    pos = np.column_stack([nx, ny, z])
    a = vid[rr, cc]; b = vid[rr, cc + 1]; c2 = vid[rr + 1, cc + 1]; d = vid[rr + 1, cc]
    # rows go south as r grows, so (a, b, c2, d) runs clockwise seen from above: write it reversed
    faces = np.concatenate([np.stack([a, c2, b], 1), np.stack([a, d, c2], 1)])
    faces = faces[~(share[faces] <= 0.0).all(axis=1)]            # no face with all its nodes on the ground
    used, inv = np.unique(faces.ravel(), return_inverse=True)
    return pos[used], inv.reshape(-1, 3)


# --------------------------------------------------------------------------- facade textures

REGION_WALLS = {   # facade region -> wall colours (sRGB) when the twin has no facade textures to read them from
    "nl": [(150, 92, 72), (178, 132, 104), (196, 186, 170)],
    "south": [(214, 196, 160), (196, 170, 132), (226, 218, 200)],
    "central": [(222, 212, 190), (204, 196, 182), (186, 170, 150)],
    "us": [(150, 110, 92), (176, 170, 160), (120, 116, 112)],
    "jp": [(200, 198, 192), (170, 168, 164), (214, 206, 190)],
    "eu": [(190, 170, 150), (205, 200, 190), (160, 120, 100)],
}


def wall_colours(textures: list, region: str = "eu", n: int = 3) -> list:
    """``n`` wall colours: quantiles (by brightness) of the given facade textures' mean colours, else the region's."""
    cols = [tuple(int(v) for v in c) for c in textures if c is not None]
    if len(cols) >= n:
        arr = np.asarray(cols, dtype=np.float64)
        lum = arr @ np.array([0.299, 0.587, 0.114])
        order = arr[np.argsort(lum)]
        qs = np.linspace(0.2, 0.8, n)
        return [tuple(int(v) for v in order[int(round(q * (len(order) - 1)))]) for q in qs]
    pal = REGION_WALLS.get(region, REGION_WALLS["eu"])
    return [pal[i % len(pal)] for i in range(n)]


def facade_texture(wall_rgb, seed: int = 0, px: int = 512, bays: int = 4, storeys: int = 4):
    """A window-grid facade (``bays`` x ``storeys`` cells, tiling) on a wall colour: (rgb uint8 HxWx3, orm uint8
    HxWx3 with AO 1, roughness walls 0.85 / glass 0.15, metallic 0). Read from far away: rows of dark windows."""
    from scipy import ndimage
    rng = np.random.default_rng(seed)
    wall = np.asarray(wall_rgb, dtype=np.float64)
    img = np.empty((px, px, 3))
    noise = ndimage.gaussian_filter(rng.standard_normal((px, px)), 2.0)
    noise /= max(float(np.std(noise)), 1e-6)
    img[:] = wall[None, None, :] * (1.0 + 0.04 * noise[:, :, None])
    rough = np.full((px, px), 0.85)
    cw, ch = px // bays, px // storeys
    for j in range(storeys):
        for i in range(bays):
            w0 = i * cw + int(cw * 0.22); w1 = i * cw + int(cw * 0.78)
            h0 = j * ch + int(ch * 0.28); h1 = j * ch + int(ch * 0.80)
            glass = np.array([38, 46, 56], dtype=np.float64) * (0.8 + 0.5 * rng.random())
            img[h0:h1, w0:w1] = glass
            img[h0:h0 + 2, w0:w1] *= 0.7                  # lintel shadow
            rough[h0:h1, w0:w1] = 0.15
    rgb = np.clip(img, 0, 255).astype(np.uint8)
    orm = np.stack([np.full((px, px), 255.0), rough * 255.0, np.zeros((px, px))], axis=-1).astype(np.uint8)
    return rgb, orm


def flat_normal(px: int = 4) -> np.ndarray:
    return np.tile(np.array([128, 128, 255], dtype=np.uint8), (px, px, 1))


def ground_orm(px: int = 4, rough: float = 0.92) -> np.ndarray:
    return np.tile(np.array([255, int(rough * 255), 0], dtype=np.uint8), (px, px, 1))


# --------------------------------------------------------------------------- haze

def haze_settings(radius_m: float) -> dict:
    """Atmosphere settings that fade the ring into the sky like a real view (applied by ue/bake_far_ring.py on the
    level's sky; the runtime weather does not touch them), tuned on win5090 from 400 m (2026-11-28):

    * the height fog takes the sky's full light (``fog_sky_ambient_scale`` 1). Town10's 0.14, copied into every
      twin's sky, made distant fog near-black: at tens of kilometres the fog is all a camera sees, and the horizon was
      a thick dark band;
    * a thin second fog layer (0.002, falloff 0.05) gives the whitish haze over the land at every distance;
    * the sky atmosphere's aerial perspective at its physical scale (1): scaled up, its look-up table ends at
      96 km / scale and land beyond it (from 32 km at scale 3) lost its haze and showed as a darker band.

    2026-11-29 (refilm45's twin_drones at 60 m, and the 60 m stills of the night before): the band was still there
    low down. It is the height fog itself where it is opaque, at the horizon: lit by the sky's ambient light alone it
    was bluer and darker than the sky just above it (sRGB 129/139/148 under 152/158/163), so it read as a strip of
    sea. The fog now takes FOG_SKY_COLOUR of that light (brighter, less blue: the linear ratio of the two), and the
    second layer is thinner (0.0012: the land still fades out before the horizon from a drone, without an opaque
    strip).
    ``radius_m`` is kept for callers; tools/far_ring.py --haze overrides."""
    return {"aerial_perspective_view_distance_scale": 1.0, "second_fog_density": 0.0012,
            "second_fog_height_falloff": 0.05, "second_fog_height_offset": 0.0,
            "fog_sky_ambient_scale": list(FOG_SKY_COLOUR)}


FOG_SKY_COLOUR = (1.43, 1.32, 1.24)
# Distance haze baked into the far photos (2026-11-29): from a drone at 60 m the land at 15-28 km, darkened and blued by
# the sky atmosphere's aerial perspective alone, was a dark blue strip under the horizon that read as sea; neither the
# fog colour nor the runtime weather's fog (fog_density 0-12, stills) changed it. Real air at that range is a whitish
# haze, so the mid and apron photos fade towards HAZE_RGB with distance from the twin.
HAZE_RGB = (168, 176, 184)    # sRGB albedo the far land fades to
HAZE_NEAR_M = 4000.0          # no fading closer than this
HAZE_FULL_M = 26000.0         # HAZE_MAX of the way at this distance and beyond
HAZE_MAX = 0.8


def bake_haze(img: np.ndarray, tex_box, centre, near_m: float = HAZE_NEAR_M, full_m: float = HAZE_FULL_M,
              amount: float = HAZE_MAX, rgb=HAZE_RGB) -> np.ndarray:
    """A north-up photo over ``tex_box`` faded towards ``rgb`` with distance from ``centre`` (uint8 copy)."""
    a = np.asarray(img, dtype=np.float32)
    h, w = a.shape[:2]
    x0, y0, x1, y1 = tex_box
    xs = x0 + (np.arange(w) + 0.5) / w * (x1 - x0) - centre[0]
    ys = y1 - (np.arange(h) + 0.5) / h * (y1 - y0) - centre[1]
    d = np.hypot(xs[None, :], ys[:, None])
    t = np.clip((d - near_m) / max(full_m - near_m, 1.0), 0.0, 1.0)
    wgt = (amount * t * t * (3 - 2 * t))[..., None]
    out = a * (1.0 - wgt) + np.asarray(rgb, np.float32) * wgt
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)   # the height fog's share of the sky's ambient light (linear r, g, b)


@dataclass
class RingStats:
    triangles: dict = field(default_factory=dict)
    buildings: int = 0
    canopy_cells: int = 0
    textures_px: dict = field(default_factory=dict)
