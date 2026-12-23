"""Close the gaps in a twin's road and pavement surfaces: slots and holes where no surface mesh covers the ground
between two pieces of road or pavement, so the ground plane (about 0.35 m lower) or nothing shows through as a dark
slit across the street (the joint where a landmark's passage fill met the street, mesh seams of the export).

Runs on a ``ue/`` export after tools/landmarks.py and before tools/road_paving.py (which then paves the patches like
the road they extend). Generic: no per-place numbers.

* The export's surfaces (drivable, parking, crossing, sidewalk, island, median, verge, ground, curb) are rasterised
  on a 0.2 m grid.
* A gap is a cell no surface covers with road or pavement on two opposite sides within ``REACH`` m (2.5 m). Wider open
  ground (lawns, squares on the ground plane's aerial photo) is never a gap.
* A crack (at most ``CRACK`` m across) or a gap under a building (a passage) is closed with the surfaces around it:
  each cell takes the kind of the nearest road or pavement, and each patch is that surface extended: its vertices
  lie on the plane of the nearest triangle of that kind (so kerbs stay kerbs and slopes continue), 3 mm under it and
  reaching 15 cm (half a cell and 5 cm) under the edges it meets (no z-fighting, no seam, no crack).
  So is a wider slot with the same surface at the same height on both sides (a seam across a street).
* A wider gap between the carriageway and a pavement (a pavement corner the export left out) is closed with those
  surfaces too (2026-11-29: as photo ground it showed a pale painted wedge on twin_eindhoven's pavement).
* Any other wider gap in the open between different surfaces (an unmodelled verge or path, up to 2 x ``REACH`` m) is
  raised ground: the aerial-photo ground of the tile (what is really there, grass or paving) at the height of the surfaces
  around it.
* Where a patch meets a lower surface (a cycle path beside the raised footpath it crosses) it stops at that
  surface's edge instead of reaching over it, and where a patch and its neighbour differ by more than ``RISE`` m a
  kerb face (a ``riser`` asset, the export's kerb stone) closes the step: a raised patch's 0.2 m cell staircase
  showed black open risers on the De Zaale kerbs (2026-11-24). Two kinds of patch in one gap meet on a straightened
  line, not on the cell staircase.
* The patches are new assets of that kind (``meshes/gaps/``, ``gap_fill``: true) with the material, texture and UV
  mapping of the neighbouring asset of that kind on the tile. Re-running removes them first (idempotent).
* Under a roof (2026-12-23, TUeCampus under Atlas and under MetaForum's overhang): the twin lays no ground in a
  building's footprint (3D BAG's footprint is the roof's outline), so where the ground floor stands back from it (a
  passage, an arcade, an overhang) the ground plane showed 0.35-0.5 m under the pavement beside it, an open step that
  looked like a slot along the street. Every bare cell in a footprint within ``UNDER_M`` of a surface is a gap too,
  closed with the nearest road or pavement (never photo ground, which shows the roof); its inner edge gets the skirt.
  ``--report-only`` counts them apart (``under_roof``): the check that no such slot is left.
* Quay copings (2026-12-23, DelftCentre's Oude Delft): the water step's quay walls stopped at the ground plane and
  the brick street ran to the water's edge with no edge stone. Along the top of every ``quay`` wall a stone coping
  (``COPING_W`` m inland, ``COPING_LIP`` m over the water, ``COPING_H`` m above the surface behind it and never
  under the wall's top; the kerb stone material, ``quay_coping``) now caps it, except where a building stands on the wall. BGT draws the wall's
  top as a ``kademuur`` strip about 0.5 m wide between the parking strip and the water. Nor where a street or path
  goes on over the water side (a bridge, a culvert, a ramp: a paved surface ``COPING_OPEN`` m beyond the wall, no
  lower than its top less ``COPING_DROP``): ZurichHB's round-82 bake had copings standing 0.07-0.7 m across 25 lane
  crossings of bridges over the Limmat and the Schanzengraben (surface_check walls 17 -> 42).
* No patch lies on steps (OSM flights and their landings, tools/osm_detail.py): their footprint is no gap.
* Stray kerb faces: a kerb face (curb or riser) standing between two surfaces at the same height and sticking up
  out of them is removed. Such a face is the old end of a surface that something later joined on (a road's end
  kerb where tools/landmarks.py levelled a passage: a 15 cm bar across De Zaale under Atlas that cars drove over,
  twin_tue_campus 2026-11-29). The export's file is kept in ``gaps_backup/`` and put back on a re-run.
* With ``--xodr`` (the level's OpenDRIVE): a thin raised sliver of ground or pavement that a drivable lane's centre
  line crosses (up and back down within 1.5 m: a wedge left at the joint of two road meshes) is removed first, so
  the passes close it with the road (``lane_ridges``).

Usage: python tools/surface_gaps.py <build>/ue [--xodr level.xodr] [--report-only] [--png gaps.png]
  (--report-only: the gaps left, counting patches already made; changes nothing)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mapbox_earcut as earcut  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from scipy import ndimage  # noqa: E402
from shapely.geometry import MultiPolygon, Polygon, box  # noqa: E402
from shapely.geometry.polygon import orient  # noqa: E402
from shapely.ops import unary_union  # noqa: E402

import shapely  # noqa: E402
import shapely.ops  # noqa: E402
from shapely.affinity import affine_transform  # noqa: E402
from shapely.strtree import STRtree  # noqa: E402

from twinmodel.export.ue import _curb_band_uv, _tile_index, gltf_to_model, read_glb, write_glb  # noqa: E402
from twinmodel import xodrlanes  # noqa: E402

RES = 0.2              # m per grid cell
REACH = 2.5            # m: a gap has road or pavement on two opposite sides within this distance
UNDER_M = 6.0          # m: bare ground in a building's footprint this near a surface is a gap (an overhang, a passage)
CRACK = 1.2            # m: thicker gaps in the open get the photo ground instead of the neighbouring surface
MIN_M2 = 0.1           # smaller specks are rasterisation noise
OVERLAP = RES / 2 + 0.05  # m the patch reaches past its cells, under the surfaces it meets: a surface's edge
                       # can lie half a cell from the cell edge (with 5 cm, cracks up to 5 cm stayed open)
SINK = 0.003           # m under the surface it extends
STEEP_NZ = 0.5         # triangles steeper than 60 degrees (kerb faces, risers) give their top edge, not their plane
PLANE_CLAMP = 0.4      # m a patch vertex may lie above or below the heights of the triangle it extends
GRADE = 0.12           # past a triangle's edge its plane continues at this grade at most: a sloping sliver along a
                       # pavement's edge (40 degrees) otherwise lifts the patch 0.25 m over the pavement (TUeCampus)
RISE = 0.03            # m: a step higher than this between a patch and its neighbour gets a kerb face
RISER_FOOT = 0.02      # m the kerb face reaches under the lower surface
SKIRT = 0.5            # m a patch's free edge reaches down (under the ground plane, like the export's plates)
STRAIGHT = 1.5         # cells: tolerance straightening the line between two kinds of patch in one gap
COVER = ("drivable", "parking", "crossing", "sidewalk", "island", "median", "verge", "ground", "curb")
FILL = ("drivable", "parking", "crossing", "sidewalk", "island", "median")
KERBS = ("curb", "riser")
STEPS_PAD = 0.3        # m around steps no patch reaches
STRAY_SIDE = 0.3       # m either side of a kerb face where its two surfaces are read
STRAY_MIN_LEN = 1.0    # m: shorter kerb faces (round a pavement's tip) are left alone
SLIVER = 0.12         # m: a raised strip this narrow between stray kerb faces goes with them
STRAY_MAX = 0.6        # m: a face sticking up more than this is a wall, not a kerb (left alone)
STRAY_AT = (0.2, 0.5, 0.8)   # where along a kerb face its two sides are read (more points near its ends keep real strays)
GAPS_BACKUP = "gaps_backup"
COPING_W = 0.4         # m the quay coping reaches inland from the wall's face (BGT kademuur strips: about 0.5 m)
COPING_LIP = 0.04      # m it overhangs the water
COPING_H = 0.08        # m its top stands over the surface behind it
COPING_DOWN = 0.15     # m its faces reach below the surface behind it and the wall's top
COPING_OPEN = 0.5      # m beyond the wall's face where a paved surface means the street goes on (a bridge): no coping
COPING_DROP = 0.3      # m: a surface lower than the wall's top by more than this is the water side's (no bridge)
COPING_PIECE = 1.0     # m: wall tops are capped in pieces this long at most, so a bridge's mouth is left open alone
PROVENANCE = "inferred: surface gap closed with the neighbouring surface (tools/surface_gaps.py)"


def _load(ue: Path, man: dict, fills=False):
    """Surface triangles: (n, 3, 3) model coords, their kind index, layer and source asset index."""
    tris, kind, layer, src = [], [], [], []
    for i, a in enumerate(man["assets"]):
        if a["kind"] not in COVER or (a.get("gap_fill") and not fills):
            continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if len(f) == 0:
            continue
        p = gltf_to_model(g["positions"].astype(float))[f]
        e1, e2 = p[:, 1, :2] - p[:, 0, :2], p[:, 2, :2] - p[:, 0, :2]
        area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        p = p[area > 1e-6]
        if not len(p):
            continue
        tris.append(p)
        kind += [COVER.index(a["kind"])] * len(p)
        layer += [a["layer"]] * len(p)
        src += [i] * len(p)
    return np.concatenate(tris), np.array(kind), np.array(layer), np.array(src)


class Grid:
    def __init__(self, tris):
        self.x0 = float(tris[:, :, 0].min()) - REACH - UNDER_M - 1
        self.y0 = float(tris[:, :, 1].min()) - REACH - UNDER_M - 1
        self.w = int((tris[:, :, 0].max() + REACH + UNDER_M + 1 - self.x0) / RES) + 1
        self.h = int((tris[:, :, 1].max() + REACH + UNDER_M + 1 - self.y0) / RES) + 1

    def raster_ids(self, tris, ids):
        """int32 grid: id + 1 of the triangle covering each cell centre (0: none); later triangles win."""
        im = Image.new("I", (self.w, self.h), 0)
        d = ImageDraw.Draw(im)
        q = (tris[:, :, :2] - [self.x0, self.y0]) / RES - 0.5
        for t, i in zip(q, ids):
            d.polygon([(t[0, 0], t[0, 1]), (t[1, 0], t[1, 1]), (t[2, 0], t[2, 1])], fill=int(i) + 1)
        return np.array(im, np.int32)

    def xy(self, r, c):
        return self.x0 + (np.asarray(c) + 0.5) * RES, self.y0 + (np.asarray(r) + 0.5) * RES


def _near(mask, n, dr, dc):
    out = np.zeros_like(mask)
    for s in range(1, n + 1):
        out |= np.roll(mask, (-dr * s, -dc * s), (0, 1))
    return out


def steps_assets(man: dict) -> list:
    """The export's steps meshes (tools/osm_detail.py's flights and landings)."""
    return [a for a in man.get("assets", []) if a.get("kind") == "landmark" and a["asset"].endswith("_steps")]


WATER_KINDS = ("water", "water_still", "waterbed")   # the export's water step (twinmodel.water)


def water_mask(ue: Path, man: dict, grid) -> np.ndarray:
    """Grid cells of the water step's bed and surfaces: water between two roads is a canal, never a gap."""
    return steps_mask(ue, man, grid, [a for a in man.get("assets", []) if a.get("kind") in WATER_KINDS], pad=0.0)


def steps_mask(ue: Path, man: dict, grid, assets=None, pad: float = STEPS_PAD) -> np.ndarray:
    """Grid cells under steps (and ``STEPS_PAD`` around them): no patch goes there."""
    im = Image.new("1", (grid.w, grid.h), 0)
    d = ImageDraw.Draw(im)
    any_ = False
    for a in (steps_assets(man) if assets is None else assets):
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        q = (gltf_to_model(g["positions"].astype(float))[f][:, :, :2] - [grid.x0, grid.y0]) / RES - 0.5
        for t in q:
            d.polygon([(t[0, 0], t[0, 1]), (t[1, 0], t[1, 1]), (t[2, 0], t[2, 1])], fill=1, outline=1)
        any_ = True
    m = np.array(im, bool)
    if any_ and pad > 0:
        m = ndimage.binary_dilation(m, iterations=max(1, int(round(pad / RES))))
    return m


def find(ue: Path, man: dict, fills=False, within=None, grid=None):
    """The gap cells and what they need: returns (grid, gap mask, labels, tris, kind, layer, src, fill ids)."""
    tris, kind, layer, src = _load(ue, man, fills)
    grid = grid or Grid(tris)          # later passes keep the first pass's grid (patches reach a little further)
    order = np.argsort(np.array([FILL.index(COVER[k]) if COVER[k] in FILL else -1 for k in kind]), kind="stable")
    cid = grid.raster_ids(tris[order], order)               # what covers the ground (road/pavement on top)
    cover = cid > 0
    road_ids = np.nonzero(np.isin(kind, [COVER.index(k) for k in FILL]))[0]
    road_ids = road_ids[np.argsort(tris[road_ids, :, 2].mean(axis=1), kind="stable")]   # the top surface wins
    rid = grid.raster_ids(tris[road_ids], road_ids)          # road/pavement triangle id + 1 per cell
    road = rid > 0
    n = int(round(REACH / RES))
    both = (_near(road, n, 0, 1) & _near(road, n, 0, -1)) | (_near(road, n, 1, 0) & _near(road, n, -1, 0))
    inb = footprint_mask(man, grid)
    # under a roof: bare cells in a footprint near a surface that no ground-floor wall closes off from it (the
    # ground plane shows there, 0.35-0.5 m down); measured from the export's own surfaces (with fills, from a patch
    # the next strip in looked like a new gap)
    t0 = _load(ue, man, False)[0] if fills else None
    base = cover if t0 is None else grid.raster_ids(t0, np.arange(len(t0))) > 0
    near = inb & (ndimage.distance_transform_edt(~base) * RES <= UNDER_M) & road_near(road, grid)
    roof = np.zeros_like(near)
    if (near & ~cover).any():
        zc = np.where(cid > 0, tris[:, :, 2].mean(axis=1)[np.maximum(cid - 1, 0)], np.nan)
        _, (ir, ic) = ndimage.distance_transform_edt(~cover, return_indices=True)
        walls = wall_mask(ue, man, grid, zc[ir, ic], within=ndimage.binary_dilation(near, iterations=2))
        # a facade's ground floor comes in pieces (doors, shop windows): gaps up to 2 WALL_GAP_M count as closed
        walls = ndimage.binary_closing(walls, iterations=int(WALL_GAP_M / RES), border_value=0)
        wall = ndimage.binary_dilation(walls)        # a wall on a cell edge: both cells
        allowed = near & ~cover & ~wall
        # reached from the surfaces outside the footprints (and those joined to them through no wall: a passage's
        # road) within UNDER_M walked over bare cells, through no wall: a door or a gap in a facade lets in a
        # little, not the whole building's edge; a pavement reaching a little past a facade line is no way in
        out = ndimage.binary_propagation(cover & ~inb & ~wall, mask=cover & ~wall)
        seed = allowed & ndimage.binary_dilation(out)
        roof = ndimage.binary_dilation(seed, iterations=int(UNDER_M / RES), mask=allowed) if seed.any() else seed
    blocked = steps_mask(ue, man, grid) | water_mask(ue, man, grid)
    gap = ~cover & (both | roof) & ~blocked
    if within is not None:        # later passes: only what is left of the first pass's gaps (patches must not grow)
        gap &= within
    lab, nlab = ndimage.label(gap)
    sizes = ndimage.sum(gap, lab, index=np.arange(1, nlab + 1)) * RES * RES
    small = np.zeros(nlab + 1, bool)
    small[1:] = sizes < MIN_M2
    gap &= ~small[lab]
    lab, nlab = ndimage.label(gap)
    # building footprints (a gap under a building is a passage: never photo ground, which shows the roof)
    idx = np.arange(1, nlab + 1)
    thick = ndimage.maximum(ndimage.distance_transform_edt(gap), lab, index=idx) * 2 * RES if nlab else []
    under = ndimage.mean(inb, lab, index=idx) if nlab else []
    extend = np.zeros(nlab + 1, np.int8)         # 0: photo ground, 1: the surfaces around, 2: that under a roof
    extend[1:] = (np.asarray(thick) <= CRACK) | (np.asarray(under) >= 0.5)
    if nlab:
        extend[1:][np.asarray(under) >= 0.5] = 2
    pad = int(REACH / RES) + 2
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        if not extend[i]:     # the same surface at the same height on both sides: a seam in it, not a verge
            r0, c0 = max(sl[0].start - pad, 0), max(sl[1].start - pad, 0)
            r1, c1 = min(sl[0].stop + pad, gap.shape[0]), min(sl[1].stop + pad, gap.shape[1])
            extend[i] = _continuous(rid[r0:r1, c0:c1], lab[r0:r1, c0:c1] == i, tris, kind, grid, r0, c0) >= 0.5
        if not extend[i]:     # between the carriageway and a pavement: a pavement corner the export left out
            extend[i] = _kerb_corner(rid, lab == i, kind, sl)
    return grid, gap, lab, nlab, tris, kind, layer, src, rid, extend, cid


def footprint_mask(man: dict, grid) -> np.ndarray:
    """The cells inside the buildings' footprints (their first ring)."""
    im = Image.new("1", (grid.w, grid.h), 0)
    d = ImageDraw.Draw(im)
    for b in man.get("buildings", []) + man.get("buildings_osm", []):
        for ring in b.get("rings_ue", [])[:1]:
            pts = [((x / 100.0 - grid.x0) / RES - 0.5, (-y / 100.0 - grid.y0) / RES - 0.5) for x, y in ring]
            if len(pts) > 2:
                d.polygon(pts, fill=1)
    return np.array(im, bool)


WALL_KINDS = ("building", "landmark")     # asset kinds (prefixes) whose vertical faces are walls
WALL_GAP_M = 1.0       # m: half the widest opening between ground-floor wall pieces that still closes a facade
WALL_FOOT_M = 1.5      # m: a building's vertical face reaching below this over the surface beside it closes the floor


def wall_mask(ue: Path, man: dict, grid, z_near, within=None) -> np.ndarray:
    """Cells crossed by a building's ground-floor walls (vertical faces whose foot lies within WALL_FOOT_M of the
    nearest surface's height, ``z_near`` per cell): an under-roof cell behind one is inside, not open."""
    im = Image.new("1", (grid.w, grid.h), 0)
    d = ImageDraw.Draw(im)
    for a in man.get("assets", []):
        if not str(a.get("kind", "")).startswith(WALL_KINDS):
            continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        p = gltf_to_model(g["positions"].astype(float))[f]
        nz = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        nl = np.linalg.norm(nz, axis=1)
        vert = (nl > 1e-9) & (np.abs(nz[:, 2]) < 0.2 * np.maximum(nl, 1e-12))
        p = p[vert]
        if not len(p):
            continue
        c = (p[:, :, :2].mean(axis=1) - [grid.x0, grid.y0]) / RES - 0.5
        r = np.clip(np.round(c[:, 1]).astype(int), 0, grid.h - 1)
        k = np.clip(np.round(c[:, 0]).astype(int), 0, grid.w - 1)
        zr = z_near[r, k]
        keep = np.isfinite(zr) & (p[:, :, 2].min(axis=1) < zr + WALL_FOOT_M)
        if within is not None:
            keep &= within[r, k]
        for t in p[keep]:
            q = (t[:, :2] - [grid.x0, grid.y0]) / RES - 0.5
            i, j = max(((0, 1), (1, 2), (0, 2)), key=lambda e: float(np.hypot(*(q[e[0]] - q[e[1]]))))
            d.line([(q[i, 0], q[i, 1]), (q[j, 0], q[j, 1])], fill=1, width=1)
    return np.array(im, bool)


def road_near(road, grid, reach=None) -> np.ndarray:
    """Cells within UNDER_M + REACH of a road or pavement (an under-roof patch needs one to extend)."""
    reach = UNDER_M + REACH if reach is None else reach
    return ndimage.distance_transform_edt(~road) * RES <= reach


PAVEMENT = ("sidewalk", "island", "median")
CARRIAGEWAY = ("drivable", "parking", "crossing")


def _kerb_corner(rid, cells, kind, sl, ring=3):
    """True when a gap's rim touches both the carriageway and a pavement: an unmodelled bit of pavement (a wedge where
    a kerb line meets a side street), closed with the surfaces around it, not with the aerial photo. As photo ground
    such wedges showed whatever lay there in the photo, a pale painted wedge on twin_eindhoven's pavement (2026-11-29)."""
    from scipy import ndimage
    r0, c0 = max(sl[0].start - ring - 1, 0), max(sl[1].start - ring - 1, 0)
    r1, c1 = min(sl[0].stop + ring + 1, rid.shape[0]), min(sl[1].stop + ring + 1, rid.shape[1])
    m = cells[r0:r1, c0:c1]
    rim = ndimage.binary_dilation(m, iterations=ring) & ~m
    ids = rid[r0:r1, c0:c1][rim]
    ids = ids[ids > 0] - 1
    if not len(ids):
        return False
    kinds = {COVER[int(k)] for k in np.unique(kind[ids])}
    return bool(kinds & set(PAVEMENT)) and bool(kinds & set(CARRIAGEWAY))


def _continuous(win, cells, tris, kind, grid, r0, c0):
    """Share of the gap cells with the same kind of surface at the same height (10 cm) on two opposite sides
    within REACH, along the rows or the columns of the grid."""
    road = win > 0
    n = int(REACH / RES)
    ok = np.zeros(cells.shape, bool)
    for axis in (0, 1):
        r = road if axis == 1 else road.T
        c = cells if axis == 1 else cells.T
        w = win if axis == 1 else win.T
        idx = np.arange(r.shape[1])[None, :].repeat(r.shape[0], 0)
        left = np.maximum.accumulate(np.where(r, idx, -1), axis=1)
        right = np.flip(np.minimum.accumulate(np.flip(np.where(r, idx, r.shape[1] + 1), 1), axis=1), 1)
        rows, cols = np.nonzero(c)
        lf, rt = left[rows, cols], right[rows, cols]
        good = (lf >= 0) & (rt < r.shape[1]) & (cols - lf <= n) & (rt - cols <= n)
        res = np.zeros(len(rows), bool)
        for j in np.nonzero(good)[0]:
            ta, tb = w[rows[j], lf[j]] - 1, w[rows[j], rt[j]] - 1
            if kind[ta] != kind[tb]:
                continue
            if axis == 1:
                ya = yb = grid.y0 + (r0 + rows[j] + 0.5) * RES
                xa, xb = grid.x0 + (c0 + lf[j] + 0.5) * RES, grid.x0 + (c0 + rt[j] + 0.5) * RES
            else:
                xa = xb = grid.x0 + (c0 + rows[j] + 0.5) * RES
                ya, yb = grid.y0 + (r0 + lf[j] + 0.5) * RES, grid.y0 + (r0 + rt[j] + 0.5) * RES
            res[j] = abs(_plane_z(tris[ta], xa, ya) - _plane_z(tris[tb], xb, yb)) < 0.10
        okk = np.zeros(c.shape, bool)
        okk[rows, cols] = res
        ok |= okk if axis == 1 else okk.T
    return float(ok[cells].mean()) if cells.any() else 0.0


def _bridge_kind(win, cells, tris, kind, grid, r0, c0):
    """Per cell of `cells`: the kind of surface that lies on two opposite sides of it within REACH at the same
    height (10 cm), along the rows or the columns (the nearer pair wins), else -1. A footpath crossing a cycle path
    leaves a gap between two pieces of pavement: its cells nearest the cycle path must not take the cycle path's
    kind (a road-height notch with kerb faces in the pavement, De Zaale), the pavement bridges it."""
    road = win > 0
    n = int(REACH / RES)
    out = np.full(cells.shape, -1, int)
    span = np.full(cells.shape, np.inf)
    for axis in (0, 1):
        r = road if axis == 1 else road.T
        c = cells if axis == 1 else cells.T
        w = win if axis == 1 else win.T
        idx = np.arange(r.shape[1])[None, :].repeat(r.shape[0], 0)
        left = np.maximum.accumulate(np.where(r, idx, -1), axis=1)
        right = np.flip(np.minimum.accumulate(np.flip(np.where(r, idx, r.shape[1] + 1), 1), axis=1), 1)
        rows, cols = np.nonzero(c)
        lf, rt = left[rows, cols], right[rows, cols]
        good = (lf >= 0) & (rt < r.shape[1]) & (cols - lf <= n) & (rt - cols <= n)
        for j in np.nonzero(good)[0]:
            ta, tb = w[rows[j], lf[j]] - 1, w[rows[j], rt[j]] - 1
            if kind[ta] != kind[tb]:
                continue
            if axis == 1:
                ya = yb = grid.y0 + (r0 + rows[j] + 0.5) * RES
                xa, xb = grid.x0 + (c0 + lf[j] + 0.5) * RES, grid.x0 + (c0 + rt[j] + 0.5) * RES
                rr, cc = rows[j], cols[j]
            else:
                xa = xb = grid.x0 + (c0 + rows[j] + 0.5) * RES
                ya, yb = grid.y0 + (r0 + lf[j] + 0.5) * RES, grid.y0 + (r0 + rt[j] + 0.5) * RES
                rr, cc = cols[j], rows[j]
            if abs(_plane_z(tris[ta], xa, ya) - _plane_z(tris[tb], xb, yb)) >= 0.10:
                continue
            if rt[j] - lf[j] < span[rr, cc]:
                span[rr, cc], out[rr, cc] = rt[j] - lf[j], int(kind[ta])
    return out


def _plane_z(t, x, y):
    """z of triangle t's plane at (x, y), within PLANE_CLAMP of the triangle's own heights. A steep triangle (a kerb
    face, a step riser) gives its top edge: extending its plane sent patches kilometres into the ground (2026-11-23,
    Helsinki -6.5 km, EhvCentre -282 m)."""
    a, b, c = t
    nrm = np.cross(b - a, c - a)
    lo, hi = float(min(a[2], b[2], c[2])), float(max(a[2], b[2], c[2]))
    n = float(np.linalg.norm(nrm))
    if n < 1e-12 or abs(nrm[2]) < STEEP_NZ * n:
        return hi
    z = float(a[2] - (nrm[0] * (x - a[0]) + nrm[1] * (y - a[1])) / nrm[2])
    (px, py, pz), d = _nearest_on(t, x, y)
    if d > 0:                          # outside the triangle: the slope goes on, but no steeper than GRADE
        z = min(max(z, pz - GRADE * d), pz + GRADE * d)
    return min(max(z, lo - PLANE_CLAMP), hi + PLANE_CLAMP)


def _nearest_on(t, x, y):
    """The point of triangle t (seen from above) nearest to (x, y), with its height, and the distance to it."""
    a, b, c = (np.asarray(q, float) for q in t)
    p = np.array([x, y], float)
    ab, ac = b[:2] - a[:2], c[:2] - a[:2]
    det = ab[0] * ac[1] - ab[1] * ac[0]
    if abs(det) > 1e-12:
        ap = p - a[:2]
        u = (ap[0] * ac[1] - ap[1] * ac[0]) / det
        w = (ab[0] * ap[1] - ab[1] * ap[0]) / det
        if u >= 0 and w >= 0 and u + w <= 1:
            return (x, y, float(a[2] + u * (b[2] - a[2]) + w * (c[2] - a[2]))), 0.0
    best = None
    for q, r in ((a, b), (b, c), (c, a)):
        e = r[:2] - q[:2]
        L = float(e @ e)
        s_ = 0.0 if L < 1e-18 else min(max(float((p - q[:2]) @ e) / L, 0.0), 1.0)
        m = q + s_ * (r - q)
        d = float(np.hypot(*(p - m[:2])))
        if best is None or d < best[1]:
            best = ((float(m[0]), float(m[1]), float(m[2])), d)
    return best


def _polys(g):
    if g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    return [p for p in getattr(g, "geoms", []) if isinstance(p, Polygon)]


def _mask_poly(m, r0, c0, grid):
    """Polygon of the True cells of m (window origin r0, c0) from row runs."""
    boxes = []
    for r in range(m.shape[0]):
        row = m[r]
        if not row.any():
            continue
        d = np.diff(np.concatenate([[0], row.astype(np.int8), [0]]))
        for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
            x0 = grid.x0 + (c0 + a) * RES
            x1 = grid.x0 + (c0 + b) * RES
            y0 = grid.y0 + (r0 + r) * RES
            boxes.append(box(x0, y0, x1, y0 + RES))
    return unary_union(boxes)


def _cell_polys(masks, r0, c0, grid, straighten):
    """{key: polygon in metres} of the True cells of each mask; with straighten, the lines where two masks meet are
    simplified together (a coverage in whole cells, so the pieces still meet exactly) instead of the cell staircase."""
    keys, polys = list(masks), []
    for k in keys:
        boxes = []
        m = masks[k]
        for r in range(m.shape[0]):
            d = np.diff(np.concatenate([[0], m[r].astype(np.int8), [0]]))
            for a, b in zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]):
                boxes.append(box(int(a), r, int(b), r + 1))
        polys.append(shapely.segmentize(unary_union(boxes), 1.0) if boxes else Polygon())
    if straighten and len(keys) > 1:
        try:
            arr = np.array(polys, dtype=object)
            if shapely.coverage_is_valid(arr):
                polys = list(shapely.coverage_simplify(arr, STRAIGHT, simplify_boundary=False))
        except Exception:      # an odd coverage keeps the cell outline
            pass
    tr = [RES, 0, 0, RES, grid.x0 + c0 * RES, grid.y0 + r0 * RES]
    return {k: affine_transform(p, tr) for k, p in zip(keys, polys)}


def _lines(g):
    if g.is_empty:
        return []
    if g.geom_type == "LineString":
        return [g]
    out = []
    for p in getattr(g, "geoms", []):
        out += _lines(p)
    return out


def _wall(line, z_hi, z_lo, upper):
    """Kerb faces along ``line``: [(v, f, st, normals)] for the stretches where z_hi(x, y) - z_lo(x, y) > RISE, from
    RISER_FOOT under z_lo up to z_hi, looking away from the polygon ``upper`` (the higher surface)."""
    out = []
    for ln in _lines(line):
        ln = ln.segmentize(0.5)
        xy = np.asarray(ln.coords)[:, :2]
        if len(xy) < 2 or ln.length < 0.05:
            continue
        top = np.array([z_hi(x, y) for x, y in xy])
        bot = np.array([z_lo(x, y) for x, y in xy])
        tall = (top - bot) > RISE
        for j in range(len(xy) - 1):
            if not (tall[j] or tall[j + 1]):
                continue
            a, b = xy[j], xy[j + 1]
            d = b - a
            n = float(np.hypot(*d))
            if n < 1e-4:
                continue
            nrm = np.array([d[1], -d[0]]) / n
            if upper.contains(shapely.Point(*(0.5 * (a + b) + 0.03 * nrm))):
                nrm = -nrm
            zt = [max(top[j], bot[j] + RISE), max(top[j + 1], bot[j + 1] + RISE)]
            zb = [bot[j] - RISER_FOOT, bot[j + 1] - RISER_FOOT]
            v = np.array([[a[0], a[1], zb[0]], [b[0], b[1], zb[1]], [b[0], b[1], zt[1]], [a[0], a[1], zt[0]]])
            f = np.array([[0, 1, 2], [0, 2, 3]])
            if np.dot(np.cross(v[1] - v[0], v[2] - v[0])[:2], nrm) < 0:
                f = f[:, [0, 2, 1]]
            st = np.array([[0.0, zt[0], zb[0]], [n, zt[1], zb[1]], [n, zt[1], zt[1]], [0.0, zt[0], zt[0]]])
            out.append((v, f, st, np.tile([nrm[0], nrm[1], 0.0], (4, 1))))
    return out


def _mesh_z(pieces):
    """z(x, y) on a patch's own triangles (points on its edge lie on one)."""
    tri = [v[f] for v, f in pieces for f in f]
    if not tri:
        return None
    tree = STRtree([Polygon(t[:, :2]) for t in tri])

    def z(x, y):
        t = tri[int(np.asarray(tree.query_nearest(shapely.Point(x, y))).ravel()[0])]
        a, b, c = t
        nrm = np.cross(b - a, c - a)
        if abs(nrm[2]) < 1e-12:
            return float(t[:, 2].mean())
        return float(a[2] - (nrm[0] * (x - a[0]) + nrm[1] * (y - a[1])) / nrm[2])
    return z


def patches(grid, gap, lab, nlab, tris, kind, layer, src, rid, extend, cid=None):
    """[(kind, layer, src asset or -1: photo ground, vertices (n,3), faces (m,3)[, (st, normals): a kerb face])]
    closing every gap."""
    out = []
    for i, sl in enumerate(ndimage.find_objects(lab), 1):
        # under a roof the nearest road or pavement can lie UNDER_M + REACH away (past a strip of ground)
        pad = int((UNDER_M + REACH if extend[i] == 2 else REACH) / RES) + 3
        r0, r1 = max(sl[0].start - pad, 0), min(sl[0].stop + pad, gap.shape[0])
        c0, c1 = max(sl[1].start - pad, 0), min(sl[1].stop + pad, gap.shape[1])
        win = rid[r0:r1, c0:c1]
        cells = lab[r0:r1, c0:c1] == i
        if not (win > 0).any():
            continue
        # nearest road/pavement triangle for every cell of the window
        _, (ir, ic) = ndimage.distance_transform_edt(win == 0, return_indices=True)
        near_id = win[ir, ic] - 1
        nk = kind[near_id] if extend[i] else np.full(near_id.shape, -1)
        if extend[i]:      # a surface on two opposite sides bridges the gap, whatever lies nearer
            bk = _bridge_kind(win, cells, tris, kind, grid, r0, c0)
            nk = np.where(cells & (bk >= 0), bk, nk)
        ks = [int(k) for k in np.unique(nk[cells]) if (cells & (nk == k)).sum() * RES * RES >= MIN_M2]
        look = {}
        for k in ks:
            # nearest triangle of THIS kind (photo ground: of any road or pavement), for the vertex heights, looked up
            # from the patch's own nearest cell (a cell outside it can pick a far sloping triangle: 0.4 m jumps)
            kwin = np.where((win > 0) & (kind[np.maximum(win - 1, 0)] == k), win, 0) if k >= 0 else win
            if k >= 0:
                _, (kr, kc) = ndimage.distance_transform_edt(kwin == 0, return_indices=True)
            else:
                kr, kc = ir, ic
            _, (mr, mc) = ndimage.distance_transform_edt(~(cells & (nk == k)), return_indices=True)
            look[k] = (kwin, kr, kc, mr, mc)

        def tri_at(k, x, y):
            kwin, kr, kc, mr, mc = look[k]
            rr = np.clip(np.round((np.asarray(y) - grid.y0) / RES - 0.5).astype(int) - r0, 0, win.shape[0] - 1)
            cc = np.clip(np.round((np.asarray(x) - grid.x0) / RES - 0.5).astype(int) - c0, 0, win.shape[1] - 1)
            rr, cc = mr[rr, cc], mc[rr, cc]
            return kwin[kr[rr, cc], kc[rr, cc]] - 1

        def patch_z(k):
            return lambda x, y: _plane_z(tris[tri_at(k, x, y)], x, y) - SINK

        region = _cell_polys({k: cells & (nk == k) for k in ks}, r0, c0, grid, straighten=bool(extend[i]))
        bpoly = {k: region[k].buffer(OVERLAP, join_style=2) for k in ks}
        # what covers the ground around the gap: lower surfaces are not covered, higher ones get a kerb face down to
        # the patch, edges on nothing a skirt
        cwin = cid[r0:r1, c0:c1] if cid is not None else win
        ids = np.unique(cwin[cwin > 0]) - 1
        if len(ids):
            nrm = np.cross(tris[ids, 1] - tris[ids, 0], tris[ids, 2] - tris[ids, 0])
            ids = ids[np.abs(nrm[:, 2]) >= STEEP_NZ * np.linalg.norm(nrm, axis=1)]
        tpoly = [Polygon(tris[t][:, :2]) for t in ids]
        tree = STRtree(tpoly) if tpoly else None

        def tri_z(sub):
            sub_tree = STRtree([tpoly[q] for q in sub])

            def z(x, y):
                j = sub[int(np.asarray(sub_tree.query_nearest(shapely.Point(x, y))).ravel()[0])]
                return _plane_z(tris[ids[j]], x, y)
            return z

        def union_of(qs, pad_m=0.0):
            g = unary_union([tpoly[q] for q in qs]) if qs else Polygon()
            return g.buffer(pad_m, join_style=2) if pad_m and not g.is_empty else g

        # pass 1: each patch's outline (stopping at lower surfaces and lower patches) and its triangles
        plan = {}
        for k in ks:
            zk = patch_z(k)
            lower, higher, level = [], [], []
            for q in ([int(q) for q in tree.query(bpoly[k].buffer(0.01))] if tree is not None else []):
                # the step where the two meet (a large sloping triangle's mean height says little)
                pa, _ = shapely.ops.nearest_points(tpoly[q], region[k])
                d = _plane_z(tris[ids[q]], pa.x, pa.y) - zk(pa.x, pa.y)
                (lower if d < -RISE else higher if d > RISE else level).append(q)
            lowk = []
            for k2 in ks:
                if k2 == k or region[k2].distance(region[k]) > 0.01:
                    continue
                edge = region[k2].boundary.intersection(region[k].buffer(0.002))
                px, py = (edge if not edge.is_empty else region[k2]).representative_point().coords[0]
                if patch_z(k2)(px, py) < zk(px, py) - RISE:
                    lowk.append(k2)
            poly = bpoly[k].difference(unary_union([union_of(lower)] + [bpoly[k2] for k2 in lowk]))
            pieces = []
            for pp in _polys(poly.simplify(0.02)):
                if pp.area < MIN_M2:
                    continue
                pp = orient(pp.segmentize(0.6))
                rings = [np.asarray(pp.exterior.coords)[:-1]] + [np.asarray(h.coords)[:-1] for h in pp.interiors]
                xy = np.concatenate(rings)
                ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
                faces = np.asarray(earcut.triangulate_float64(xy, ends), np.int64).reshape(-1, 3)
                if not len(faces):
                    continue
                tid = tri_at(k, xy[:, 0], xy[:, 1])
                z = np.array([_plane_z(tris[t], x, y) for t, (x, y) in zip(tid, xy)]) - SINK
                v = np.column_stack([xy, z])
                # counter-clockwise from above: normals up
                e1, e2 = v[faces[:, 1]] - v[faces[:, 0]], v[faces[:, 2]] - v[faces[:, 0]]
                flip = np.cross(e1, e2)[:, 2] < 0
                faces[flip] = faces[flip][:, [0, 2, 1]]
                pieces.append((v, faces, int(np.bincount(tid).argmax())))
            plan[k] = (poly, pieces, lower, higher, level, lowk)
        # pass 2: the kerb faces, their tops and feet on the patches' own triangles
        mz = {k: _mesh_z([(v, f) for v, f, _ in plan[k][1]]) for k in ks}
        for k in ks:
            poly, pieces, lower, higher, level, lowk = plan[k]
            for v, faces, t0 in pieces:
                if k >= 0:
                    out.append((COVER[k], int(layer[t0]), int(src[t0]), v, faces))
                else:
                    out.append(("ground", int(layer[t0]), -1, v, faces))
            zk = mz[k]
            if zk is None:
                continue
            walls = []
            own = union_of(higher + level, 0.01)        # edges between two of the export's surfaces have faces
            if lower:
                low = union_of(lower)
                walls += _wall(poly.boundary.intersection(low.buffer(0.002, join_style=2)).difference(own),
                               zk, tri_z(lower), poly)
            for k2 in lowk:
                if mz[k2] is None:
                    continue
                line = poly.boundary.intersection(bpoly[k2].buffer(0.002, join_style=2))
                if lower:
                    line = line.difference(union_of(lower, 0.002))
                walls += _wall(line.difference(own), zk, mz[k2], poly)
            if higher:
                hi = union_of(higher)
                walls += _wall(hi.boundary.intersection(poly).difference(union_of(lower + level, 0.01)),
                               tri_z(higher), zk, hi)
            held = unary_union([union_of(lower + higher + level)] + [bpoly[k2] for k2 in ks if k2 != k])
            free = poly.boundary.difference(held.buffer(0.01, join_style=2)) if not held.is_empty else poly.boundary
            walls += _wall(free, zk, lambda x, y: zk(x, y) - SKIRT + RISER_FOOT, poly)
            if walls:
                t0 = pieces[0][2] if pieces else 0
                for v, f, st, nrm in walls:
                    out.append(("riser", int(layer[t0]), -2, v, f, (st, nrm)))
    return out


def _fit_uv(v, uv):
    a = np.column_stack([v[:, 0], v[:, 1], np.ones(len(v))])
    coef, *_ = np.linalg.lstsq(a, uv, rcond=None)
    return coef


def _quay_tops(ue: Path, man: dict):
    """The quay walls' top edges: [(a, b, n)]: the two top corners (x, y, z) and the unit normal (x, y) towards the
    water (the wall's face), one per wall segment."""
    out = {}
    for a in man.get("assets", []):
        if a["kind"] != "quay" or a.get("gap_fill"):
            continue
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        vn = gltf_to_model(g["normals"].astype(float))     # the wall's face: towards the water
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        key = np.round(v[:, :2], 3)
        top = {}
        for (x, y), z in zip(map(tuple, key), v[:, 2]):
            top[(x, y)] = max(top.get((x, y), -1e9), z)
        is_top = np.array([abs(z - top[(x, y)]) < 1e-4 for (x, y), z in zip(map(tuple, key), v[:, 2])])
        for t in f:
            p = v[t]
            nz = np.cross(p[1] - p[0], p[2] - p[0])
            if np.linalg.norm(nz[:2]) < 1e-9 or abs(nz[2]) > 0.3 * np.linalg.norm(nz):
                continue            # only vertical faces
            n = vn[t].mean(axis=0)[:2]
            if np.linalg.norm(n) < 1e-6:
                continue
            n = n / np.linalg.norm(n)
            for i, j in ((0, 1), (1, 2), (2, 0)):
                if is_top[t[i]] and is_top[t[j]] and np.hypot(*(v[t[i], :2] - v[t[j], :2])) > 1e-3:
                    k = tuple(sorted((tuple(key[t[i]]), tuple(key[t[j]]))))
                    if k not in out:
                        out[k] = (v[t[i]].copy(), v[t[j]].copy(), n)
    return list(out.values())


def quay_coping(ue: Path, man: dict, log=print) -> dict:
    """A stone coping along the top of every quay wall (see the module notes): new ``curb`` assets
    (``quay_coping``, ``gap_fill``: removed with the patches on a re-run). -> {"m": length capped, "assets": n}."""
    segs = _quay_tops(ue, man)
    if not segs:
        return {"m": 0.0, "assets": 0}
    try:
        tris, kind, _, _ = _load(ue, man, fills=True)
    except ValueError:
        tris = np.zeros((0, 3, 3))
    flat = [i for i in range(len(tris)) if COVER[kind[i]] not in KERBS]
    tpoly = [Polygon(tris[i][:, :2]) for i in flat]
    tree = STRtree(tpoly) if tpoly else None
    fp = [Polygon([(x / 100.0, -y / 100.0) for x, y in r[0]]).buffer(0)
          for b in man.get("buildings", []) + man.get("buildings_osm", []) for r in [b.get("rings_ue") or []] if r
          and len(r[0]) > 2]
    fpt = STRtree(fp) if fp else None

    def behind_z(x, y, z_wall):
        pt = shapely.Point(x, y)
        if fpt is not None and any(fp[int(q)].contains(pt) for q in fpt.query(pt)):
            return None             # a building stands on the wall
        zs = [_plane_z(tris[flat[int(q)]], x, y) for q in (tree.query(pt) if tree is not None else [])
              if tpoly[int(q)].intersects(pt)]
        return max(zs) if zs else z_wall

    def goes_on(a, b, n):
        """A paved surface over the water side of this piece of wall, about as high as its top: a bridge."""
        pt = shapely.Point(*((a[:2] + b[:2]) / 2 + n * COPING_OPEN))
        lo = min(a[2], b[2]) - COPING_DROP
        return any(COVER[kind[flat[int(q)]]] in FILL and _plane_z(tris[flat[int(q)]], pt.x, pt.y) >= lo
                   for q in (tree.query(pt) if tree is not None else []) if tpoly[int(q)].intersects(pt))

    pieces = []
    for a, b, n in segs:
        k = max(1, int(np.ceil(float(np.hypot(*(b[:2] - a[:2]))) / COPING_PIECE)))
        pieces += [(a + (b - a) * i / k, a + (b - a) * (i + 1) / k, n) for i in range(k)]
    curb = next((a for a in man["assets"] if a["kind"] == "curb" and not a.get("gap_fill")), None)
    groups, length, open_m = {}, 0.0, 0.0
    for a, b, n in pieces:
        d = b[:2] - a[:2]
        L = float(np.hypot(*d))
        if L < 1e-3:
            continue
        if goes_on(a, b, n):
            open_m += L
            continue
        ins = -n * COPING_W
        za = behind_z(*(a[:2] + ins - n * 0.15), a[2])
        zb = behind_z(*(b[:2] + ins - n * 0.15), b[2])
        if za is None or zb is None:
            continue
        ta, tb = max(za + COPING_H, a[2] + 0.02), max(zb + COPING_H, b[2] + 0.02)     # never under the wall's top
        oa, ob = a[:2] + n * COPING_LIP, b[:2] + n * COPING_LIP
        qa, qb = a[:2] + ins, b[:2] + ins
        lo = min(a[2], b[2], za, zb) - COPING_DOWN
        # top, face over the water, face inland, the two ends: a closed box per wall segment
        quads = [((oa, ta), (ob, tb), (qb, tb), (qa, ta)),
                 ((ob, lo), (oa, lo), (oa, ta), (ob, tb)),
                 ((qa, lo), (qb, lo), (qb, tb), (qa, ta)),
                 ((oa, lo), (qa, lo), (qa, ta), (oa, ta)),
                 ((qb, lo), (ob, lo), (ob, tb), (qb, tb))]
        vs, fs = [], []
        for qd in quads:
            base = len(vs)
            vs += [[p[0], p[1], z] for p, z in qd]
            fs += [[base, base + 1, base + 2], [base, base + 2, base + 3]]
        v, f = np.array(vs, float), np.array(fs, np.int64)
        e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
        cen = v.mean(axis=0)
        fc = v[f].mean(axis=1)
        out_dir = np.cross(e1, e2)
        # outward: away from the box's centre
        flip = np.einsum("ij,ij->i", out_dir, fc - cen) < 0
        f[flip] = f[flip][:, [0, 2, 1]]
        tile = tuple(_tile_index(float(cen[0]), float(cen[1]), man["tile_m"]))
        groups.setdefault(tile, []).append((v, f))
        length += L
    new = []
    for tile, parts in sorted(groups.items()):
        vs, fs, off = [], [], 0
        for v, f in parts:
            vs.append(v)
            fs.append(f + off)
            off += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        # flat shading per triangle is enough for a stone edge: split vertices so each face has its own normal
        v3 = v[f].reshape(-1, 3)
        f3 = np.arange(len(v3)).reshape(-1, 3)
        nrm = np.cross(v3[1::3] - v3[0::3], v3[2::3] - v3[0::3])
        nrm = np.repeat(nrm / np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12), 3, axis=0)
        horiz = np.abs(nrm[:, 2]) > 0.7
        uv = np.where(horiz[:, None], v3[:, :2], np.column_stack([v3[:, 0] + v3[:, 1], v3[:, 2]]))
        asset = f"{man['name']}_gap_coping_{tile[0]}_{tile[1]}_{len(new)}".replace("-", "m")
        rel = f"meshes/gaps/{asset}.glb"
        (ue / rel).parent.mkdir(parents=True, exist_ok=True)
        mat = curb.get("material", "curb") if curb else "curb"
        bbox = write_glb(ue / rel, asset, v3, nrm, np.asarray(uv, float), f3, mat)
        e = {kk: vv for kk, vv in (curb or {}).items() if kk in ("material", "semantic", "texture")}
        e.update(kind="curb", file=rel, asset=asset, layer=0, tile=list(tile), vertices=int(len(v3)),
                 triangles=int(len(f3)), bbox_ue=bbox, gap_fill=True, quay_coping=True,
                 provenance="inferred: stone coping on the quay wall's top (tools/surface_gaps.py)")
        e.setdefault("material", "curb")
        e.setdefault("semantic", "SideWalk")
        new.append(e)
    man["assets"].extend(new)
    log(f"quay coping: {length:.0f} m of quay wall capped in {len(new)} assets ({open_m:.0f} m left open where a street "
        f"goes on over it)")
    return {"m": round(length, 1), "assets": len(new), "open_m": round(open_m, 1)}


def remove(ue: Path, man: dict) -> int:
    """Remove the patches made before and put back the kerb faces a run took out (tools/surface_gaps.py again
    starts from the export)."""
    bk = ue / GAPS_BACKUP
    if bk.exists():
        byfile = {a["file"]: a for a in man.get("assets", [])}
        for p in bk.rglob("*.glb"):
            rel = str(p.relative_to(bk))
            dst = ue / rel
            shutil.copy2(p, dst)
            if rel in byfile:
                g = read_glb(dst)
                byfile[rel].update(vertices=int(len(g["positions"])), triangles=int(len(g["faces"])))
            p.unlink()
    keep, n = [], 0
    for a in man.get("assets", []):
        if a.get("gap_fill"):
            (ue / a["file"]).unlink(missing_ok=True)
            n += 1
        else:
            keep.append(a)
    if "assets" in man:
        man["assets"] = keep
    return n


def _write(ue: Path, man: dict, pts, made: list):
    """New assets for the patches, grouped by (kind, layer, tile, neighbouring asset)."""
    groups = {}
    for k, ly, s, v, f, *extra in pts:
        c = v.mean(axis=0)
        tile = tuple(_tile_index(float(c[0]), float(c[1]), man["tile_m"]))
        groups.setdefault((k, ly, tile, s), []).append((v, f, extra[0] if extra else None))
    name, new = man["name"], []
    for (k, ly, tile, s), parts in sorted(groups.items()):
        if s == -2:     # kerb faces: the export's riser material, (along, height) UVs on the curb texture band
            vs, fs, uvs, ns, off = [], [], [], [], 0
            for v, f, (st, nrm) in parts:
                vs.append(v)
                fs.append(f + off)
                off += len(v)
                uvs.append([_curb_band_uv(a, zt, z) for (a, zt, _), z in zip(st, v[:, 2])])
                ns.append(nrm)
            v, f = np.concatenate(vs), np.concatenate(fs)
            asset = f"{name}_gap_{k}_{tile[0]}_{tile[1]}_{len(made) + len(new)}".replace("-", "m")
            rel = f"meshes/gaps/{asset}.glb"
            (ue / rel).parent.mkdir(parents=True, exist_ok=True)
            bbox = write_glb(ue / rel, asset, v, np.concatenate(ns), np.array(np.concatenate(uvs), float), f, "riser")
            new.append(dict(material="riser", semantic="SideWalk", kind=k, file=rel, asset=asset, layer=ly,
                            tile=list(tile), vertices=int(len(v)), triangles=int(len(f)), bbox_ue=bbox,
                            gap_fill=True, provenance=PROVENANCE))
            continue
        if s < 0:       # photo ground: the tile's ground (or ground plane) asset, for its photo and UVs
            cand = [a for a in man["assets"] if a["kind"] in ("ground", "groundplane") and list(a["tile"]) == list(tile)
                    and not a.get("gap_fill")]
            cand.sort(key=lambda a: (a["kind"] != "ground", -a.get("triangles", 0)))
            if not cand:
                continue
            sib = cand[0]
        else:
            sib = man["assets"][s]
        g = read_glb(ue / sib["file"])
        sv = gltf_to_model(g["positions"].astype(float))
        coef = _fit_uv(sv, g["uvs"].astype(float))
        vs, fs, off = [], [], 0
        for v, f, _ in parts:
            vs.append(v)
            fs.append(f + off)
            off += len(v)
        v, f = np.concatenate(vs), np.concatenate(fs)
        uv = np.column_stack([v[:, 0], v[:, 1], np.ones(len(v))]) @ coef
        nrm = np.tile([0.0, 0.0, 1.0], (len(v), 1))
        asset = f"{name}_gap_{k}_{tile[0]}_{tile[1]}_{len(made) + len(new)}".replace("-", "m")
        rel = f"meshes/gaps/{asset}.glb"
        (ue / rel).parent.mkdir(parents=True, exist_ok=True)
        bbox = write_glb(ue / rel, asset, v, nrm, uv, f, g["material"])
        e = {kk: vv for kk, vv in sib.items() if kk in ("material", "semantic", "texture")}
        e.update(kind=k, file=rel, asset=asset, layer=ly, tile=list(tile), vertices=int(len(v)),
                 triangles=int(len(f)), bbox_ue=bbox, gap_fill=True, provenance=PROVENANCE)
        new.append(e)
    man["assets"].extend(new)
    made.extend(new)


def _area(pts, area):
    for k, ly, s, v, f, *_ in pts:
        e1, e2 = v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]
        area[k] = area.get(k, 0.0) + float(0.5 * np.linalg.norm(np.cross(e1, e2), axis=1).sum())


def _surface_z(tree, tris, pts, zmax):
    """Per point the highest surface triangle (``tris``, indexed by the STRtree ``tree``) containing it no higher
    than zmax (per point), NaN where none."""
    out = np.full(len(pts), np.nan)
    if not len(tris) or not len(pts):
        return out
    pi, ti = tree.query(shapely.points(pts), predicate="intersects")
    if not len(pi):
        return out
    t = tris[ti]
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    x, y = pts[pi, 0], pts[pi, 1]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / den
    l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / den
    z = l1 * a[:, 2] + l2 * b[:, 2] + (1 - l1 - l2) * c[:, 2]
    good = ok & (z <= zmax[pi])
    np.fmax.at(out, pi[good], z[good])
    return out


def stray_kerbs(ue: Path, man: dict, fix=True, log=print) -> dict:
    """Kerb faces (curb, riser) standing between two surfaces at the same height and sticking up out of both:
    removed with ``fix`` (the export's file kept in ``gaps_backup/``). A face is read at three points along it,
    ``STRAY_SIDE`` m to either side (at ``STRAY_AT``); it is stray where both sides have a road or pavement surface
    within ``RISE`` of each other and its top is more than ``RISE`` (and at most ``STRAY_MAX``) above them, at every
    point or else buried in a surface at its top on both sides (twin_tue_campus, 2026-12-12: one face of the old
    end kerb under Atlas ran 2.3 m across the lane and 2.2 m on under the pavement, 15 cm out of the road). Verges and raised
    ground count as surfaces too (a road mesh running on under a verge must not make the verge's kerb look stray)."""
    surf = []
    for a in man.get("assets", []):
        if a["kind"] in COVER and a["kind"] not in KERBS:     # roads, pavements, verges, raised ground
            g = read_glb(ue / a["file"])
            f = g["faces"].astype(np.int64)
            if len(f):
                surf.append(gltf_to_model(g["positions"].astype(float))[f])
    if not surf:
        return {"faces": 0, "assets": 0}
    surf = np.concatenate(surf)
    e1, e2 = surf[:, 1, :2] - surf[:, 0, :2], surf[:, 2, :2] - surf[:, 0, :2]
    surf = surf[0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) > 1e-6]
    tree = STRtree(shapely.polygons(surf[:, :, :2]))
    n_faces, n_assets, where, segs = 0, 0, [], []
    for a in [a for a in man.get("assets", []) if a["kind"] in KERBS]:
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        v = gltf_to_model(g["positions"].astype(float))
        p = v[f]
        nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
        ln = np.linalg.norm(nrm, axis=1)
        h = np.hypot(nrm[:, 0], nrm[:, 1])
        steep = (ln > 1e-12) & (h > 1e-12) & (np.abs(nrm[:, 2]) < STEEP_NZ * np.maximum(ln, 1e-12))
        idx = np.nonzero(steep)[0]
        if not len(idx):
            continue
        q = p[idx]
        # the face's horizontal extent: its two farthest-apart corners in plan
        d01 = np.hypot(*(q[:, 0, :2] - q[:, 1, :2]).T)
        d12 = np.hypot(*(q[:, 1, :2] - q[:, 2, :2]).T)
        d02 = np.hypot(*(q[:, 0, :2] - q[:, 2, :2]).T)
        pair = np.argmax(np.stack([d01, d12, d02], 1), axis=1)
        ia = np.array([0, 1, 0])[pair]
        ib = np.array([1, 2, 2])[pair]
        r = np.arange(len(q))
        A, B = q[r, ia, :2], q[r, ib, :2]
        long_ = np.hypot(*(B - A).T) > STRAY_MIN_LEN
        side = nrm[idx, :2] / h[idx, None]
        top = q[:, :, 2].max(axis=1)
        ok, sticks = long_.copy(), np.zeros(len(q), bool)
        zlim = top + 0.05
        for frac in STRAY_AT:
            m = A + (B - A) * frac
            out_, hid = np.ones(len(q), bool), np.ones(len(q), bool)
            for off in (STRAY_SIDE, 0.05):      # and right beside it: the tip of a narrow pavement is no stray
                za = _surface_z(tree, surf, m + side * off, zlim)
                zb = _surface_z(tree, surf, m - side * off, zlim)
                hi = np.fmax(za, zb)
                level = np.isfinite(za) & np.isfinite(zb) & (np.abs(za - zb) < RISE)
                out_ &= level & (top - hi > RISE) & (top - hi <= STRAY_MAX)
                hid &= level & (top - hi <= RISE)
            # out of a level surface here, or buried in one at its top (the part of an old end kerb running on
            # under a pavement: no kerb edge either): a real kerb has a lower surface on one side somewhere
            ok &= out_ | hid
            sticks |= out_
        stray = ok & sticks
        if not stray.any():
            continue
        drop = idx[stray]
        n_faces += int(len(drop))
        n_assets += 1
        c = q[stray].mean(axis=1)
        where += [[round(float(x), 1), round(float(y), 1)] for x, y in c[:, :2]]
        segs += [(A[i], B[i], top[i]) for i in np.nonzero(stray)[0]]
        if fix:
            if not a.get("gap_fill"):
                bk = ue / GAPS_BACKUP / a["file"]
                if not bk.exists():
                    bk.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ue / a["file"], bk)
            rest = np.delete(f, drop, axis=0)
            if not len(rest):
                rest = np.zeros((1, 3), np.int64)     # one degenerate triangle keeps the asset valid
            bbox = write_glb(ue / a["file"], a["asset"], v, gltf_to_model(g["normals"].astype(float)),
                             g["uvs"].astype(float), rest, g["material"])
            a.update(triangles=int(len(rest)), bbox_ue=bbox)
    slivers = _stray_slivers(ue, man, segs, fix) if segs else 0
    if n_faces:
        log(f"surface gaps: {n_faces} stray kerb faces in {n_assets} assets {'removed' if fix else 'found'}, "
            f"{slivers} sliver triangles on them (e.g. {where[:4]})")
    return {"faces": n_faces, "assets": n_assets, "slivers": slivers, "where": where[:50]}


def _stray_slivers(ue: Path, man: dict, segs, fix) -> int:
    """Surface triangles lying wholly within ``SLIVER`` m of stray kerb faces at their top: the thin raised strip
    such faces enclose (a 2-5 cm pavement or ground strip between two road meshes: a ridge across the road)."""
    from shapely.geometry import LineString
    zones = [LineString([a, b]).buffer(SLIVER) for a, b, _ in segs]
    tops = np.array([t for _, _, t in segs])
    ztree = STRtree(zones)
    x0, y0, x1, y1 = unary_union(zones).bounds
    n = 0
    for a in man.get("assets", []):
        if a["kind"] not in COVER or a["kind"] in KERBS:
            continue
        bb = a.get("bbox_ue") or {}
        if bb and (bb["max"][0] / 100 < x0 or bb["min"][0] / 100 > x1 or -bb["min"][1] / 100 < y0
                   or -bb["max"][1] / 100 > y1):
            continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        v = gltf_to_model(g["positions"].astype(float))
        p = v[f]
        ti, zi = ztree.query(shapely.points(p.mean(axis=1)[:, :2]), predicate="within")
        ok = np.zeros(len(p), bool)
        for t, z in zip(ti, zi):        # wholly in the strip along that face, at its top
            if ok[t] or p[t, :, 2].min() < tops[z] - RISE:
                continue
            ok[t] = bool(shapely.contains_xy(zones[z], p[t, :, 0], p[t, :, 1]).all())
        drop = np.nonzero(ok)[0]
        if not len(drop):
            continue
        n += int(len(drop))
        if fix:
            if not a.get("gap_fill"):
                bk = ue / GAPS_BACKUP / a["file"]
                if not bk.exists():
                    bk.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ue / a["file"], bk)
            rest = np.delete(f, drop, axis=0)
            if not len(rest):
                rest = np.zeros((1, 3), np.int64)
            bbox = write_glb(ue / a["file"], a["asset"], v, gltf_to_model(g["normals"].astype(float)),
                             g["uvs"].astype(float), rest, g["material"])
            a.update(triangles=int(len(rest)), bbox_ue=bbox)
    return n


RIDGE_KINDS = ("ground", "sidewalk", "verge")    # never islands or medians: those are meant to be crossed by nothing


def lane_ridges(ue: Path, man: dict, xodr, fix=True, log=print) -> dict:
    """Raised slivers across the drivable lanes: where a lane's centre line (the OpenDRIVE's) goes up more than
    ``RISE`` onto raised ground or pavement and back down within surface_check.BAR m, the raised triangles it
    crosses there are thin leftovers of the export at a joint between two roads (a wedge of kerb-high ground
    between two road meshes: TUeCampus had 14). They are removed with ``fix`` (only thin ones: their narrowest
    height at most surface_check.BAR m; the export's file kept in ``gaps_backup/``); the gap passes then close the
    hole with the road and the kerb faces round it become stray kerbs."""
    import surface_check as sc
    surf_assets = [i for i, a in enumerate(man.get("assets", [])) if a["kind"] in COVER and a["kind"] not in KERBS]
    tris, owner = [], []
    for i in surf_assets:
        t = sc._tris(ue, man["assets"][i])
        if len(t):
            n, ln = sc._normals(t)
            ok = (ln > 1e-9) & (n[:, 2] > 0.5 * np.maximum(ln, 1e-9))
            tris.append(t[ok])
            owner.append(np.column_stack([np.full(int(ok.sum()), i), np.nonzero(ok)[0]]))
    if not tris:
        return {"triangles": 0}
    tris, owner = np.concatenate(tris), np.concatenate(owner)
    surf = sc.Surface(tris)
    drop = {}
    for _road, _lane, xy, zr in sc.lane_lines(xodr):
        z = surf.nearest(xy, zr)
        seg = np.hypot(*np.diff(xy, axis=0).T)
        dz = np.diff(z)
        ev = np.nonzero(np.isfinite(dz) & (seg < 3 * sc.STEP) & (np.abs(dz) > RISE + sc.GRADE * seg))[0]
        s_ = np.concatenate([[0.0], np.cumsum(seg)])
        for i in ev:
            if dz[i] <= 0:
                continue
            j = next((j for j in ev if j > i and dz[j] < 0 and s_[j] - s_[i] <= sc.BAR), None)
            if j is None:
                continue
            base = min(z[i], z[j + 1])
            pi, ti, zz = surf.pairs(xy[i + 1:j + 1])
            for t, zt in zip(ti, zz):
                a = man["assets"][owner[t, 0]]
                if a["kind"] not in RIDGE_KINDS or not (base + RISE < zt <= base + STRAY_MAX):
                    continue
                q = tris[t][:, :2]
                e = np.roll(q, -1, axis=0) - q
                area2 = abs(e[0, 0] * e[1, 1] - e[0, 1] * e[1, 0])
                if area2 / max(np.hypot(*e.T).max(), 1e-9) <= sc.BAR:      # thin: a sliver, not a whole verge
                    drop.setdefault(int(owner[t, 0]), set()).add(int(owner[t, 1]))
    for i in list(drop):         # the whole sliver: thin raised triangles joined to the crossed ones (3 m at most)
        drop[i] = _grow_sliver(ue, man["assets"][i], drop[i])
    # strips thinner than the centre line's samples, crossed by a wheel track (surface_check.ridges); grown only
    # inside the lanes, so the pavement beside the road keeps its own thin triangles
    kinds = np.array([man["assets"][i]["kind"] for i in owner[:, 0]])
    strips = sc.ridges(surf, kinds, sc.lane_lines(xodr))
    if strips:
        lanes = xodrlanes.lane_union(xodr, sc.LANE_TYPES)
        inside = lanes.buffer(0.2) if lanes is not None else None
        seeds = {}
        for d in strips:
            for t in d["tris"]:
                seeds.setdefault(int(owner[t, 0]), set()).add(int(owner[t, 1]))
        for i, fs in seeds.items():
            drop[i] = drop.get(i, set()) | _grow_sliver(ue, man["assets"][i], fs, within=inside,
                                                        thin_max=sc.SLIVER_RUN)
    n = sum(len(v) for v in drop.values())
    walls = _sliver_walls(ue, man, drop) if drop else {}
    if fix:
        for i, faces in list(drop.items()) + list(walls.items()):
            a = man["assets"][i]
            g = read_glb(ue / a["file"])
            f = g["faces"].astype(np.int64)
            if not a.get("gap_fill"):
                bk = ue / GAPS_BACKUP / a["file"]
                if not bk.exists():
                    bk.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(ue / a["file"], bk)
            rest = np.delete(f, sorted(faces), axis=0)
            if not len(rest):
                rest = np.zeros((1, 3), np.int64)
            bbox = write_glb(ue / a["file"], a["asset"], gltf_to_model(g["positions"].astype(float)),
                             gltf_to_model(g["normals"].astype(float)), g["uvs"].astype(float), rest, g["material"])
            a.update(triangles=int(len(rest)), bbox_ue=bbox)
    nw = sum(len(v) for v in walls.values())
    if n:
        log(f"surface gaps: {n} raised sliver triangles across the lanes {'removed' if fix else 'found'} "
            f"in {len(drop)} assets, with {nw} kerb faces round them")
    return {"triangles": n, "assets": len(drop), "kerb_faces": nw}


def _sliver_walls(ue: Path, man: dict, drop: dict, tol=0.05) -> dict:
    """The kerb faces (curb, riser) standing along the edges of the sliver triangles taken out: {asset index:
    face indices}."""
    from shapely.geometry import LineString
    edges = []
    for i, faces in drop.items():
        a = man["assets"][i]
        g = read_glb(ue / a["file"])
        p = gltf_to_model(g["positions"].astype(float))[g["faces"].astype(np.int64)[sorted(faces)]]
        for t in p:
            for k in range(3):
                edges.append(LineString([t[k, :2], t[(k + 1) % 3, :2]]))
    zone = unary_union([e.buffer(tol) for e in edges])
    shapely.prepare(zone)
    x0, y0, x1, y1 = zone.bounds
    out = {}
    for i, a in enumerate(man.get("assets", [])):
        if a["kind"] not in KERBS:
            continue
        bb = a.get("bbox_ue") or {}
        if bb and (bb["max"][0] / 100 < x0 or bb["min"][0] / 100 > x1 or -bb["min"][1] / 100 < y0
                   or -bb["max"][1] / 100 > y1):
            continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        p = gltf_to_model(g["positions"].astype(float))[f]
        inside = shapely.contains_xy(zone, p[:, :, 0].ravel(), p[:, :, 1].ravel()).reshape(-1, 3).all(axis=1)
        if inside.any():
            out[i] = set(np.nonzero(inside)[0].tolist())
    return out


def _grow_sliver(ue: Path, a: dict, seeds: set, reach=3.0, tol=0.01, within=None, thin_max=None) -> set:
    """``seeds`` (face indices of asset ``a``) and the thin triangles joined to them (a shared corner within ``tol``
    m) at their height (``RISE``), within ``reach`` m of a seed: the rest of a sliver a lane crossed only in part.
    ``within``: a plan area the grown triangles' centres lie in; ``thin_max``: their narrowest height at most
    this (m; default surface_check.BAR)."""
    import surface_check as sc
    g = read_glb(ue / a["file"])
    f = g["faces"].astype(np.int64)
    v = gltf_to_model(g["positions"].astype(float))
    p = v[f]
    e = np.roll(p[:, :, :2], -1, axis=1) - p[:, :, :2]
    area2 = np.abs(e[:, 0, 0] * e[:, 1, 1] - e[:, 0, 1] * e[:, 1, 0])
    thin = area2 / np.maximum(np.hypot(e[..., 0], e[..., 1]).max(axis=1), 1e-9) <= (thin_max or sc.BAR)
    if within is not None:
        c = p[:, :, :2].mean(axis=1)
        thin &= shapely.contains_xy(within, c[:, 0], c[:, 1])
    key = np.round(v / tol).astype(np.int64)
    corner = {}
    for fi, tri in enumerate(f):
        for vi in tri:
            corner.setdefault(tuple(key[vi]), []).append(fi)
    seed_c = p[sorted(seeds)].mean(axis=1)
    zs = float(np.mean(p[sorted(seeds)][:, :, 2]))
    out, todo = set(seeds), list(seeds)
    while todo:
        fi = todo.pop()
        for vi in f[fi]:
            for nb in corner.get(tuple(key[vi]), ()):
                if nb in out or not thin[nb] or abs(p[nb, :, 2].mean() - zs) > RISE:
                    continue
                if np.min(np.hypot(*(seed_c[:, :2] - p[nb, :, :2].mean(axis=0)).T)) > reach:
                    continue
                out.add(nb)
                todo.append(nb)
    return out


def apply(ue: Path, report_only=False, png: Path | None = None, passes=4, log=print, xodr=None) -> dict:
    """Close the gaps (up to ``passes`` rounds: a patch's edge can leave a sliver); with report_only, only report
    the gaps left (counting existing patches). With the level's OpenDRIVE (``xodr``), raised slivers across its
    drivable lanes are taken out first (lane_ridges)."""
    ue = Path(ue)
    man = json.loads((ue / "manifest.json").read_text())
    removed = 0 if report_only else remove(ue, man)
    ridges = None
    if xodr and Path(xodr).exists() and any(a.get("kind") in COVER for a in man.get("assets", [])):
        ridges = lane_ridges(ue, man, xodr, fix=not report_only, log=log)
    if not any(a.get("kind") in COVER for a in man.get("assets", [])):
        return {"gaps": 0, "gap_m2": 0.0, "patched_m2": {}, "removed_old": removed, "note": "no surfaces"}
    made, area, rep, first, grid = [], {}, {"removed_old": removed}, None, None
    for k in range(1 if report_only else passes):
        grid, gap, lab, nlab, tris, kind, layer, src, rid, extend, cid = find(ue, man, fills=report_only or k > 0,
                                                                         within=first, grid=grid if k else None)
        if k == 0:
            first = gap.copy()
            rep.update(gaps=int(nlab), gap_m2=round(float(gap.sum()) * RES * RES, 1))
            roofed = [i for i in range(1, nlab + 1) if extend[i] == 2]
            rep["under_roof"] = {"gaps": len(roofed),
                                 "m2": round(float(np.isin(lab, roofed).sum()) * RES * RES, 1) if roofed else 0.0}
            if png:
                img = np.zeros(gap.shape + (3,), np.uint8)
                img[rid > 0] = (90, 90, 90)
                img[gap] = (255, 40, 40)
                Image.fromarray(img[::-1]).save(png)
            if report_only:
                rep["where"] = [[round(float(c), 1) for c in grid.xy((s[0].start + s[0].stop) / 2,
                                                                     (s[1].start + s[1].stop) / 2)]
                                for s in ndimage.find_objects(lab)]
                rep["stray_kerbs"] = stray_kerbs(ue, man, fix=False, log=log)
                return rep
        if k > 0:
            sizes = ndimage.sum(gap, lab, index=np.arange(1, nlab + 1)) * RES * RES if nlab else [0.0]
            rep["left"], rep["left_max_m2"] = int(nlab), round(float(np.max(sizes)), 2)
        if not nlab or k == passes - 1 and k > 0:
            break
        pts = patches(grid, gap, lab, nlab, tris, kind, layer, src, rid, extend, cid)
        _area(pts, area)
        _write(ue, man, pts, made)
        rep[f"pass{k + 1}"] = int(nlab)
    rep["patched_m2"] = {k: round(v, 1) for k, v in sorted(area.items())}
    rep["assets"] = len(made)
    if ridges is not None:
        rep["lane_ridges"] = ridges
    rep["stray_kerbs"] = stray_kerbs(ue, man, fix=True, log=log)
    rep["quay_coping"] = quay_coping(ue, man, log=log)
    man["surface_gaps"] = rep
    (ue / "manifest.json").write_text(json.dumps(man, indent=1))
    log(f"surface gaps: {rep['gaps']} gaps ({rep['gap_m2']} m2) closed in {len(made)} assets {rep['patched_m2']}")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ue", type=Path)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--png", type=Path)
    ap.add_argument("--xodr", type=Path, help="the level's OpenDRIVE: raised slivers across its lanes are removed")
    a = ap.parse_args(argv)
    rep = apply(a.ue, a.report_only, a.png, xodr=a.xodr)
    print(json.dumps(rep, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
