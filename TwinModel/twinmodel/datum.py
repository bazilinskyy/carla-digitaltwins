"""Road datum: the z reference every surface vertex is placed on.

The OpenDRIVE carries a smoothed elevation profile on each road's reference line
(``cli.apply_elevation``) and every lane point takes the reference-line z at its ``s`` (flat
cross-sections). The mesh must sit on *that* profile, not on the raw DEM, or the two exports
disagree wherever the DTM dips under a courtyard or a wide sidewalk.

``RoadDatum`` indexes all reference lines (with z, densified to 1 m) and answers ``z(x, y)``
with the z of the reference-line point that *covers* the query: candidates within
``2 * max_dist`` are ranked by their distance normalised by the road's cross-section
half-width on that side (all lanes incl. sidewalks, + ``reach_pad``), so a lane centre 8 m
right of a one-way street's left-edge reference line still takes its own road, not the
neighbouring lateral's. z is interpolated linearly along the winning road's segment.

Points far from every road (``> max_dist``) blend linearly into the DEM between ``max_dist``
and ``2 * max_dist`` so far-field ground still follows the terrain; without a DEM the road
z is used everywhere.

``cross_slope`` is a hook for a crown (2 % = 0.02): z drops by ``cross_slope * distance``
away from the reference line (capped at ``cross_slope_cap`` metres). Default 0.

``harmonize_junction_z`` makes the road z consistent *inside* junctions: connecting roads
that cross each other cannot both be matched by one surface unless all of a junction's
contacts share one plane. It fits a plane through the contact points of each junction, pulls
the incoming/outgoing road ends onto it (blended over ``blend_m``) and sets every connecting
road's z from that plane. ``cli.apply_elevation`` calls it.
"""
from __future__ import annotations

import logging
import math
from typing import Any, Iterable, Optional

import numpy as np
import shapely
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.strtree import STRtree

from . import profiles
from .model import Elevation, Road, TwinModel, road_is_bridge, road_osm_layer

log = logging.getLogger("twinmodel.datum")

SEGMENT_M = 1.0
REACH_PAD_M = 1.0
K_NEIGHBOURS = 64  # far-field fallback only
# how far a layer-restricted query may reach for a road of its own layer before it gives up and
# takes the nearest road of any layer (see RoadDatum.nearest)
LAYER_FALLBACK_M = 20.0
# seams (RoadDatum.seams): two roads of one layer whose cross-sections meet at heights further apart than this
SEAM_MIN_DZ_M = 0.1
SEAM_STEP_M = 2.0      # along the road
SEAM_RES_M = 0.25      # across it (then bisected)
SEAM_LANE_CLEAR_M = 1.0   # a seam stays this far from every lane centre line of its layer (a step in a lane: no)
SEAM_LANE_TYPES = ("driving", "bidirectional", "bus", "taxi", "entry", "exit", "onRamp", "offRamp",
                   "connectingRamp")
# ranking classes (RoadDatum.nearest): what lies at a point in a candidate road's own cross-section, before the
# normalised distance decides
RANK_DRIVING, RANK_LANE, RANK_PAD = 0, 1, 2
RANK_END_M = 0.01  # a query whose foot lies this close to a candidate road's start or end is past that end
SEAM_PARALLEL_COS = 0.966  # only between roads running side by side (within 15 deg): where roads meet at an angle
                       # or end to end, their lanes cross the switch, and a step there would stand in the lane
# regional (twinmodel.profiles, read at call time): P.elevation.datum_max_dist_m,
# P.elevation.junction_blend_m, P.elevation.connecting_blend_m


def _densify(xyz: np.ndarray, step: float) -> np.ndarray:
    """Insert vertices so that no segment is longer than ``step`` (z interpolated linearly)."""
    out = [xyz[0]]
    for p, q in zip(xyz[:-1], xyz[1:]):
        d = float(np.hypot(q[0] - p[0], q[1] - p[1]))
        n = max(1, int(np.ceil(d / step)))
        for k in range(1, n + 1):
            out.append(p + (q - p) * (k / n))
    return np.asarray(out, dtype=np.float64)


def _side_widths(road: Road) -> tuple[float, float]:
    """Total cross-section half-widths (left, right): every lane of every type."""
    wl = sum(l.width for l in road.lanes if l.id > 0)
    wr = sum(l.width for l in road.lanes if l.id < 0)
    return float(wl), float(wr)


class RoadDatum:
    """Reference-line z over model space (see module docstring)."""

    def __init__(self, roads: Iterable[Road], elevation: Optional[Elevation] = None,
                 max_dist: Optional[float] = None, segment: float = SEGMENT_M,
                 reach_pad: float = REACH_PAD_M, k: int = K_NEIGHBOURS,
                 cross_slope: float = 0.0, cross_slope_cap: float = 10.0,
                 layer_fallback: float = LAYER_FALLBACK_M):
        """``max_dist`` defaults to the active profile's ``elevation.datum_max_dist_m``."""
        if max_dist is None:
            max_dist = profiles.get().elevation.datum_max_dist_m
        self.elevation = elevation
        self.max_dist = float(max_dist)
        self.reach_pad = float(reach_pad)
        self.k = int(k)
        self.cross_slope = float(cross_slope)
        self.cross_slope_cap = float(cross_slope_cap)
        self.layer_fallback = float(layer_fallback)
        self._layer_trees: dict[int, tuple[Optional[cKDTree], np.ndarray]] = {}
        self._surface_tree: Optional[tuple[Optional[cKDTree], np.ndarray]] = None
        lines, covers, s_arrays, z_arrays, wl, wr = [], [], [], [], [], []
        self.covers = covers
        self._lane_offsets: list[list[float]] = []    # signed (left +) centre offsets of the driving lanes
        # per road and side (left, right): (outer edges of its lanes going outwards, their RANK_* classes)
        self._lane_bands: list[tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]] = []
        self._drive_span: list[tuple[float, float]] = []   # signed (left +) offsets bounding its driving lanes
        self._lane_lines: dict[int, Any] = {}
        pts, zs, rid = [], [], []
        road_layers: list[int] = []
        bridges: list[bool] = []
        in_junction: list[bool] = []
        for r in roads:
            c = np.asarray(r.reference_line.coords, dtype=np.float64)
            if len(c) < 2:
                continue
            if c.shape[1] < 3:
                c = np.column_stack([c, np.zeros(len(c))])
            seg = np.hypot(*np.diff(c[:, :2], axis=0).T)
            if seg.sum() <= 0:
                continue
            i = len(lines)
            l, rr = _side_widths(r)
            line = LineString(c[:, :2])
            lines.append(line)
            # coverage: symmetric buffer with flat caps (no reach past the road's ends); the
            # side-specific reach is applied when ranking
            covers.append(line.buffer(max(l, rr) + self.reach_pad, cap_style="flat"))
            s_arrays.append(np.concatenate([[0.0], np.cumsum(seg)]))
            z_arrays.append(c[:, 2])
            wl.append(l + self.reach_pad)
            wr.append(rr + self.reach_pad)
            road_layers.append(road_osm_layer(r))
            bridges.append(road_is_bridge(r))
            in_junction.append(r.junction_id is not None)
            offs, bands, span = [], [], [0.0, 0.0]
            for k, (sign, side) in enumerate(((1.0, r.lanes_left()), (-1.0, r.lanes_right()))):
                cum = 0.0
                edges, kinds = [], []
                for lane in side:
                    if lane.type in SEAM_LANE_TYPES and lane.width > 0.5:
                        offs.append(sign * (cum + lane.width / 2.0))
                        span[k] = cum + lane.width
                    cum += lane.width
                    edges.append(cum)
                    kinds.append(RANK_DRIVING if lane.type in SEAM_LANE_TYPES else RANK_LANE)
                bands.append((np.asarray(edges, dtype=np.float64), np.asarray(kinds + [RANK_PAD], dtype=np.int64)))
            self._lane_offsets.append(offs)
            self._lane_bands.append((bands[0], bands[1]))
            self._drive_span.append((-span[1], span[0]))
            dense = _densify(c[:, :3], segment)
            pts.append(dense[:, :2])
            zs.append(dense[:, 2])
            rid.append(np.full(len(dense), i, dtype=np.int64))
        self.n_roads = len(lines)
        self.layers = np.asarray(road_layers, dtype=np.int64)
        # the roads on the ground: layer 0 and no bridge (``nearest(ground=True)``: the ground slab under a deck)
        self.on_ground = (self.layers == 0) & ~np.asarray(bridges, dtype=bool) if bridges else np.zeros(0, bool)
        self._ground_tree: Optional[tuple[Optional[cKDTree], np.ndarray]] = None
        self.in_junction = np.asarray(in_junction, dtype=bool)
        # a tunnel is under the ground: no query for the surface (layer >= 0, or no layer)
        # may ever land on it, see ``nearest``
        self.has_tunnels = bool(len(self.layers)) and bool((self.layers < 0).any())
        if not lines:
            self.tree = None
            self.cover_tree = None
            return
        self.lines = np.asarray(lines, dtype=object)
        self.cover_tree = STRtree(covers)
        self.s_arrays, self.z_arrays = s_arrays, z_arrays
        self.wl, self.wr = np.asarray(wl), np.asarray(wr)
        self.xy = np.concatenate(pts)
        self.zs = np.concatenate(zs)
        self.rid = np.concatenate(rid)
        self.tree = cKDTree(self.xy)
        log.debug("road datum: %d roads, %d samples, max_dist %.0f m", self.n_roads, len(self.xy),
                  self.max_dist)

    @property
    def empty(self) -> bool:
        return self.tree is None

    def _layer_tree(self, layer: int) -> tuple[Optional[cKDTree], np.ndarray]:
        """(KD-tree over the 1 m samples of the roads on ``layer``, their global indices)."""
        hit = self._layer_trees.get(layer)
        if hit is None:
            idx = np.flatnonzero(self.layers[self.rid] == layer)
            hit = ((cKDTree(self.xy[idx]) if len(idx) else None), idx)
            self._layer_trees[layer] = hit
        return hit

    # -- core ----------------------------------------------------------------------------
    def _project(self, q: np.ndarray, i: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Project query points ``q`` onto the two 1 m sample segments adjacent to sample ``i``
        (same road only); returns (z, distance) of the closer one. Far-field fallback."""
        n = len(self.xy)
        best_z = self.zs[i].copy()
        best_d = np.hypot(q[:, 0] - self.xy[i, 0], q[:, 1] - self.xy[i, 1])
        for j in (i - 1, i + 1):
            ok = (j >= 0) & (j < n)
            jj = np.clip(j, 0, n - 1)
            ok &= self.rid[jj] == self.rid[i]
            a, b = self.xy[i], self.xy[jj]
            ab = b - a
            ab2 = np.einsum("ij,ij->i", ab, ab)
            t = np.einsum("ij,ij->i", q - a, ab) / np.where(ab2 > 0, ab2, 1.0)
            t = np.clip(np.where(ab2 > 0, t, 0.0), 0.0, 1.0)
            foot = a + ab * t[:, None]
            d = np.hypot(q[:, 0] - foot[:, 0], q[:, 1] - foot[:, 1])
            z = self.zs[i] + (self.zs[jj] - self.zs[i]) * t
            better = ok & (d < best_d)
            best_d = np.where(better, d, best_d)
            best_z = np.where(better, z, best_z)
        return best_z, best_d

    def _surface_samples(self) -> tuple[Optional[cKDTree], np.ndarray]:
        """(KD-tree over the 1 m samples of the roads on layer >= 0, their global indices)."""
        if self._surface_tree is None:
            idx = np.flatnonzero(self.layers[self.rid] >= 0)
            self._surface_tree = (cKDTree(self.xy[idx]) if len(idx) else None, idx)
        return self._surface_tree

    def _ground_samples(self) -> tuple[Optional[cKDTree], np.ndarray]:
        """(KD-tree over the 1 m samples of the roads on the ground (``on_ground``), their global indices)."""
        if self._ground_tree is None:
            idx = np.flatnonzero(self.on_ground[self.rid])
            self._ground_tree = (cKDTree(self.xy[idx]) if len(idx) else None, idx)
        return self._ground_tree

    def nearest(self, x, y, layer: Optional[int] = None, roads: bool = False, ground: bool = False):
        """(road z at the covering reference-line point, distance to it) for each xy.

        Candidates are the roads whose coverage polygon contains the point; they are ranked
        first by what the point lies on in each road's cross-section (a driving lane, another
        lane, the reach pad beyond its lanes: RANK_*); among driving lanes the road the point lies
        deepest inside wins (overlapping carriageways switch half way across the overlap), among
        the rest the lateral distance over the road's reach on that side (own road wins inside its
        own cross-section). Where a junction's connecting road is among the candidates, a candidate
        runs at an angle to the nearest one, or the point lies past a candidate's end, only the
        lateral distance ranks them, as before. z is interpolated along the winning road's
        reference line. Points outside every coverage polygon take the nearest 1 m sample of any
        road.

        ``layer``: restrict the candidates to roads on that OSM layer (grade separation — the
        deck of an overpass and the road under it cover the same xy). Points that no road of
        that layer covers fall back to the nearest sample of *any* road, as before — except a
        tunnel road (layer < 0), which never answers for the surface: a query for layer >= 0
        (or for no layer at all) over a tunnel is the ground above it, and the tunnel's own
        surfaces stay inside its coverage.

        ``roads``: also return the index of the road each z comes from (-1 where it comes from the
        nearest-sample fallback), as a third array.

        ``ground``: only the roads on the ground (layer 0, no bridge) answer, and a point none of them covers takes
        the nearest sample of one of them however far (never a deck's): the twin's ground slab. With any road it
        rose to the deck of an elevated road over the street and buried the street under a smooth hill (Shibuya's
        Route 3: the slab 1-4 m over the road under the viaduct, realism cameras under it, renders half black,
        realism round 75). Without ground roads it is the query for ``layer`` 0."""
        x = np.atleast_1d(np.asarray(x, dtype=np.float64))
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        n = len(x)
        if self.tree is None:
            return (np.zeros(n), np.full(n, np.inf)) + ((np.full(n, -1),) if roads else ())
        q = np.column_stack([x, y])
        pts = shapely.points(x, y)
        z_out = np.full(n, np.nan)
        d_out = np.full(n, np.inf)
        w_out = np.full(n, -1, dtype=np.int64)
        pi, ri = self.cover_tree.query(pts, predicate="within")
        if ground and not self.on_ground.any():
            ground, layer = False, 0
        if ground and len(pi):
            keep = self.on_ground[ri]
            pi, ri = pi[keep], ri[keep]
        elif layer is not None and len(pi):
            keep = self.layers[ri] == int(layer)
            pi, ri = pi[keep], ri[keep]
        elif self.has_tunnels and len(pi):
            keep = self.layers[ri] >= 0
            pi, ri = pi[keep], ri[keep]
        if len(pi):
            lines = self.lines[ri]
            p_sel = pts[pi]
            s = shapely.line_locate_point(lines, p_sel)
            foot = shapely.line_interpolate_point(lines, s)
            # tangent from two points straddling the foot. Clamp at the start: shapely measures
            # a *negative* distance from the END of the line, so for a point projecting within
            # 0.1 m of a road's start ``s - 0.1`` landed near its far end, the tangent came out
            # reversed and the side test below flipped — the road's reach on the *other* side was
            # applied (SoMa: 4th Street's 17.7 m right-hand reach used for a point 6.6 m off its
            # 4.3 m left side, beating the service road whose lane the point is on; 1.2 m z jump)
            ahead = shapely.line_interpolate_point(lines, s + 0.1)
            behind = shapely.line_interpolate_point(lines, np.maximum(s - 0.1, 0.0))
            tx = shapely.get_x(ahead) - shapely.get_x(behind)
            ty = shapely.get_y(ahead) - shapely.get_y(behind)
            dx = x[pi] - shapely.get_x(foot)
            dy = y[pi] - shapely.get_y(foot)
            dist = np.hypot(dx, dy)
            left = (tx * dy - ty * dx) >= 0
            reach = np.where(left, self.wl[ri], self.wr[ri])
            nd = dist / reach
            z = np.empty(len(pi))
            kind = np.empty(len(pi), dtype=np.int64)
            inset = np.empty(len(pi))
            off = np.where(left, dist, -dist)
            for road in np.unique(ri):
                sel = ri == road
                z[sel] = np.interp(s[sel], self.s_arrays[road], self.z_arrays[road])
                for side, on in ((0, sel & left), (1, sel & ~left)):
                    if on.any():
                        edges, kinds = self._lane_bands[road][side]
                        kind[on] = kinds[np.searchsorted(edges, dist[on], side="left")]
                lo, hi = self._drive_span[road]
                inset[sel] = np.minimum(off[sel] - lo, hi - off[sel])
            # on driving lanes of two roads at once, the road the point lies deeper inside wins (the switch falls
            # half way across their overlap); elsewhere the normalised distance
            key = np.where(kind == RANK_DRIVING, -inset, nd)
            # the new ranking is for roads side by side (overlapping carriageways); elsewhere the normalised distance
            # alone ranks, as before: (1) where a junction's connecting road is a candidate (they all cross one
            # another, and by depth the winner changed patchily among them: Helsinki Senate Square +142 lane holes
            # moved between neighbouring lanes, Salamanca +119); (2) where a candidate runs at an angle to the
            # nearest one (more than SEAM_PARALLEL_COS: a road linked on at a bend, Salamanca r133 -> r93 overlap 3 m
            # with 0.3 m between their ends, and by depth the switch put a 5 cm step in a lane); (3) where the point
            # lies past a candidate's end (its foot at the line's start or end): the offset to an end point is no
            # lateral position, and of two roads end to end the one the point is past would win
            ln_t = np.hypot(tx, ty)
            ux, uy = tx / np.where(ln_t > 0, ln_t, 1.0), ty / np.where(ln_t > 0, ln_t, 1.0)
            by_nd = np.lexsort((nd, pi))
            near = by_nd[np.concatenate([[True], pi[by_nd][1:] != pi[by_nd][:-1]])]
            ref = np.zeros(n, dtype=np.int64)
            ref[pi[near]] = near                       # each point's candidate with the smallest nd
            angled = np.abs(ux * ux[ref[pi]] + uy * uy[ref[pi]]) < SEAM_PARALLEL_COS
            length = shapely.length(lines)
            at_end = (s <= RANK_END_M) | (s >= length - RANK_END_M)
            jp = np.zeros(n, dtype=bool)
            jp[pi[self.in_junction[ri] | angled | at_end]] = True
            old = jp[pi]
            key = np.where(old, nd, key)
            kind = np.where(old, 0, kind)
            # a road's driving lane beats another road's shoulder or sidewalk over it, and any lane beats the reach
            # pad beyond the last one; only then the depth inside the driving lanes (key) or the normalised
            # distance. Two carriageways of Shibuya's Route 3 overlap by 0.8 m, each road's 1 m shoulder over the
            # other's inner lane, 3.4 m apart in height: by the distance alone (a 2 m reach on the shoulder side,
            # 10.5 m on the lanes' side) each road won a strip around its own reference line inside the other's
            # lane, three switches within 1.3 m, and the seams 0.9 m from a lane centre could not be cut
            # (SEAM_LANE_CLEAR_M): the inner lanes lay 1-2 m off the deck
            order = np.lexsort((key, kind, pi))
            first = np.concatenate([[True], pi[order][1:] != pi[order][:-1]])
            win = order[first]
            z_out[pi[win]] = z[win]
            d_out[pi[win]] = dist[win]
            w_out[pi[win]] = ri[win]
        miss = np.isnan(z_out)
        if miss.any() and ground:
            tree_g, idx_g = self._ground_samples()
            _, i1 = tree_g.query(q[miss], k=1)
            z1, d1p = self._project(q[miss], idx_g[np.atleast_1d(i1)])
            z_out[miss], d_out[miss] = z1, d1p
            miss = np.isnan(z_out)
        if miss.any() and layer is not None:
            # just past the end of a deck (its surface polygon reaches a little further than the
            # coverage buffer) the any-road fallback below drops the vertex onto the street 6 m
            # underneath — a cliff at the end of the viaduct. Stay on the layer while one of its
            # roads is within ``layer_fallback``; only beyond that is the layer genuinely absent.
            tree_l, idx_l = self._layer_tree(int(layer))
            if tree_l is not None:
                mi = np.flatnonzero(miss)
                d1, i1 = tree_l.query(q[mi], k=1)
                take = np.atleast_1d(d1) <= self.layer_fallback
                if take.any():
                    gi = idx_l[np.atleast_1d(i1)[take]]
                    z1, d1p = self._project(q[mi[take]], gi)
                    z_out[mi[take]] = z1
                    d_out[mi[take]] = d1p
                    miss = np.isnan(z_out)
        if miss.any():
            # nothing on ``layer`` covers these points: fall back to the nearest sample of any
            # road, as without a layer. Restricting the fallback too would drag a point beside
            # a ground road onto a deck 30 m away just because the deck is the only layer-1 road.
            # Any road *above ground*, that is: a ground vertex over a tunnel must not drop
            # into it (the fallback to the tunnel is kept only for a query on a tunnel layer).
            tree, idx = self.tree, None
            if self.has_tunnels and (layer is None or int(layer) >= 0):
                tree, idx = self._surface_samples()
            if tree is None:
                tree, idx = self.tree, None
            _, i0 = tree.query(q[miss], k=1)
            i0 = np.atleast_1d(i0)
            z0, d0 = self._project(q[miss], i0 if idx is None else idx[i0])
            z_out[miss] = z0
            d_out[miss] = d0
        return (z_out, d_out, w_out) if roads else (z_out, d_out)

    def _lane_centres(self, layer: int):
        """The driving lanes' centre lines of the roads on ``layer`` (one geometry, cached)."""
        hit = self._lane_lines.get(layer)
        if hit is None:
            parts = []
            for i in np.flatnonzero(self.layers == int(layer)):
                for off in self._lane_offsets[i]:
                    try:
                        g = self.lines[i].offset_curve(off)
                    except Exception:  # noqa: BLE001 - a degenerate offset: that lane is not checked
                        continue
                    if g is not None and not g.is_empty:
                        parts.append(g)
            hit = shapely.union_all(parts) if parts else None
            self._lane_lines[layer] = hit
        return hit

    def seams(self, layer: int, min_dz: float = SEAM_MIN_DZ_M, step: float = SEAM_STEP_M,
              res: float = SEAM_RES_M) -> list[tuple[LineString, np.ndarray, np.ndarray]]:
        """[(line, z below, z above)]: where on ``layer`` the road a point takes its z from switches
        between two roads whose heights there differ by more than ``min_dz``. Two carriageways of
        one deck drawn side by side with their own profiles (Shibuya's Route 3: reference lines
        0-0.8 m apart, each 1 m shoulder over the other's inner lane, 3.8 m apart in height at one
        end) are both right along their lanes, but a surface triangle spanning the seam between
        them takes neither height: the inner lanes lay 1-2.6 m off the deck. The exporter cuts
        the layer's surfaces along these lines and closes the step with a wall."""
        if self.tree is None:
            return []
        on = np.flatnonzero(self.layers == int(layer))
        if len(on) < 2:
            return []
        out = []
        on_set = set(on.tolist())
        for a in on:
            near = [int(b) for b in self.cover_tree.query(self.covers[a], predicate="intersects")
                    if int(b) in on_set and int(b) != a]
            if not near:
                continue
            line = self.lines[a]
            ss = np.arange(step / 2.0, line.length, step)
            if not len(ss):
                continue
            p = shapely.line_interpolate_point(line, ss)
            ahead = shapely.line_interpolate_point(line, np.minimum(ss + 0.1, line.length))
            behind = shapely.line_interpolate_point(line, np.maximum(ss - 0.1, 0.0))
            tx, ty = shapely.get_x(ahead) - shapely.get_x(behind), shapely.get_y(ahead) - shapely.get_y(behind)
            tl = np.hypot(tx, ty)
            tl = np.where(tl > 0, tl, 1.0)
            nx, ny = -ty / tl, tx / tl                    # left normal
            px, py = shapely.get_x(p), shapely.get_y(p)
            ts = np.arange(-self.wr[a], self.wl[a] + 1e-9, res)
            gx = px[:, None] + nx[:, None] * ts[None, :]
            gy = py[:, None] + ny[:, None] * ts[None, :]
            _, _, w = self.nearest(gx.ravel(), gy.ravel(), layer=layer, roads=True)
            w = w.reshape(gx.shape)
            cand = []                                     # (station, lo t, hi t, lo is a, other road)
            for i in range(len(ss)):
                row = w[i]
                for j in np.flatnonzero((row[:-1] != row[1:]) & ((row[:-1] == a) | (row[1:] == a))):
                    b = int(row[j + 1] if row[j] == a else row[j])
                    if b < 0 or b not in near or b < a:   # each pair once (from its lower index)
                        continue
                    cand.append((i, ts[j], ts[j + 1], bool(row[j] == a), b))
            if not cand:
                continue
            ci = np.array([c[0] for c in cand])
            lo = np.array([c[1] for c in cand], dtype=np.float64)
            hi = np.array([c[2] for c in cand], dtype=np.float64)
            lo_a = np.array([c[3] for c in cand])
            for _ in range(10):                           # bisect the switches to 0.25 mm: the exporter
                mid = 0.5 * (lo + hi)                     # cuts a 1 cm slit along them
                _, _, wm = self.nearest(px[ci] + nx[ci] * mid, py[ci] + ny[ci] * mid, layer=layer, roads=True)
                same = (wm == a) == lo_a
                lo = np.where(same, mid, lo)
                hi = np.where(same, hi, mid)
            found = []                                    # (s, t, other road, x, y, z a, z b)
            for k, (i, _, _, _, b) in enumerate(cand):
                t = 0.5 * (lo[k] + hi[k])
                x0, y0 = px[i] + nx[i] * t, py[i] + ny[i] * t
                pt = shapely.points(x0, y0)
                za = float(np.interp(shapely.line_locate_point(self.lines[a], pt), self.s_arrays[a],
                                     self.z_arrays[a]))
                zb = float(np.interp(shapely.line_locate_point(self.lines[b], pt), self.s_arrays[b],
                                     self.z_arrays[b]))
                if abs(za - zb) <= min_dz:
                    continue
                sb = float(shapely.line_locate_point(self.lines[b], pt))
                q1 = shapely.line_interpolate_point(self.lines[b], min(sb + 0.1, self.lines[b].length))
                q0 = shapely.line_interpolate_point(self.lines[b], max(sb - 0.1, 0.0))
                bx, by = q1.x - q0.x, q1.y - q0.y
                bl = math.hypot(bx, by)
                if bl <= 0 or abs(tx[i] * bx + ty[i] * by) / (tl[i] * bl) < SEAM_PARALLEL_COS:
                    continue
                found.append((ss[i], t, b, x0, y0, za, zb))
            # chain the switches along the road: where two reference lines nearly coincide the
            # ranking switches several times across (a 0.5 m band at the median), one line each
            chains: list[list[tuple]] = []
            for f in sorted(found, key=lambda f: (f[0], f[1])):
                best, bd = None, 1.0
                for c in chains:
                    last = c[-1]
                    if last[2] == f[2] and 0.0 < f[0] - last[0] <= 1.5 * step and abs(f[1] - last[1]) < bd:
                        best, bd = c, abs(f[1] - last[1])
                if best is None:
                    chains.append([f])
                else:
                    best.append(f)
            for cur in chains:
                if len(cur) < 2:
                    continue
                c = np.asarray([f[3:] for f in cur], dtype=np.float64)
                xy = c[:, 0:2].copy()             # on half a step past the first and last sample
                for k, k2 in ((0, 1), (-1, -2)):
                    d = xy[k] - xy[k2]
                    dl = float(np.hypot(*d))
                    if dl > 0:
                        xy[k] = xy[k] + d / dl * step / 2.0
                out.append((LineString(xy), np.minimum(c[:, 2], c[:, 3]), np.maximum(c[:, 2], c[:, 3])))
        lanes = self._lane_centres(layer) if out else None
        if lanes is None:
            return out
        keep_out = lanes.buffer(SEAM_LANE_CLEAR_M)
        clipped = []
        for line, lo, hi in out:             # off the lanes: where a lane crosses, the step stays a ramp
            if not line.intersects(keep_out):
                clipped.append((line, lo, hi))
                continue
            s_v = np.array([line.project(shapely.Point(c)) for c in line.coords])
            rest = line.difference(keep_out)
            for piece in getattr(rest, "geoms", [rest]):
                if piece.is_empty or piece.length < 1.0:
                    continue
                s_p = np.array([line.project(shapely.Point(c)) for c in piece.coords])
                clipped.append((piece, np.interp(s_p, s_v, lo), np.interp(s_p, s_v, hi)))
        return clipped

    def z(self, x, y, layer: Optional[int] = None, ground: bool = False):
        """Datum z at xy (scalar in -> float, array in -> array). ``layer``: see
        :meth:`nearest` — only roads on that OSM layer are considered; ``ground``: only the roads on the ground
        (the twin's ground slab under elevated roads)."""
        scalar = np.ndim(x) == 0
        xa = np.atleast_1d(np.asarray(x, dtype=np.float64))
        ya = np.atleast_1d(np.asarray(y, dtype=np.float64))
        if self.tree is None:
            z = (np.asarray(self.elevation.sample(xa, ya), dtype=np.float64)
                 if self.elevation is not None else np.zeros(xa.shape))
            return float(z[0]) if scalar else z
        z, dist = self.nearest(xa, ya, layer=layer, ground=ground)
        if self.cross_slope:
            z = z - self.cross_slope * np.minimum(dist, self.cross_slope_cap)
        if self.elevation is not None:
            far = dist > self.max_dist
            if far.any():
                w = np.clip((dist[far] - self.max_dist) / self.max_dist, 0.0, 1.0)
                zd = np.asarray(self.elevation.sample(xa[far], ya[far]), dtype=np.float64)
                z = z.copy()
                z[far] = (1.0 - w) * z[far] + w * zd
        return float(z[0]) if scalar else z

def roads_have_z(roads: Iterable[Road]) -> bool:
    """True when at least one reference line carries a non-zero z."""
    for r in roads:
        c = np.asarray(r.reference_line.coords, dtype=np.float64)
        if c.shape[1] >= 3 and np.any(c[:, 2] != 0.0):
            return True
    return False


# --------------------------------------------------------------------------- junction planes

def _with_z(line: LineString, z: np.ndarray) -> LineString:
    xy = np.asarray(line.coords, dtype=np.float64)[:, :2]
    return LineString(np.column_stack([xy, np.asarray(z, dtype=np.float64)]))


def _fit_plane(P: np.ndarray) -> np.ndarray:
    """Least-squares z = a x + b y + c through points (n, 3); minimum-norm gradient when the
    points are collinear / a single point (lstsq handles the rank deficiency)."""
    A = np.column_stack([P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean(), np.ones(len(P))])
    coef, *_ = np.linalg.lstsq(A, P[:, 2], rcond=None)
    a, b = coef[0], coef[1]
    c = coef[2] - a * P[:, 0].mean() - b * P[:, 1].mean()
    return np.array([a, b, c])


def harmonize_junction_z(model: TwinModel, blend_m: Optional[float] = None,
                         conn_blend_m: Optional[float] = None) -> dict[str, Any]:
    """Pull every junction's contact points onto one plane per junction (fitted through the
    contacts of its incoming/outgoing roads), blending each arm's profile over ``blend_m``
    (default ``profile.elevation.junction_blend_m``) from the contact, and set
    connecting-road z from that plane (ends pinned to the linked lanes' z, blended over
    ``conn_blend_m``, default ``profile.elevation.connecting_blend_m``). Mutates the
    reference lines; returns stats (max/rms contact adjustment, junctions touched)."""
    E = profiles.get().elevation
    if blend_m is None:
        blend_m = E.junction_blend_m
    if conn_blend_m is None:
        conn_blend_m = E.connecting_blend_m
    roads = {r.id: r for r in model.roads}
    contacts: dict[str, list[tuple[str, bool, np.ndarray]]] = {}  # jid -> (road, at_end, xyz)
    for r in model.roads:
        if r.junction_id is not None:
            continue
        c = np.asarray(r.reference_line.coords, dtype=np.float64)
        if len(c) < 2 or c.shape[1] < 3:
            continue
        if r.successor is not None and r.successor.element == "junction":
            contacts.setdefault(r.successor.id, []).append((r.id, True, c[-1]))
        if r.predecessor is not None and r.predecessor.element == "junction":
            contacts.setdefault(r.predecessor.id, []).append((r.id, False, c[0]))
    planes: dict[str, np.ndarray] = {}
    adjustments: list[float] = []
    deltas: dict[str, list[float]] = {}  # road id -> [start delta, end delta]
    for jid, items in contacts.items():
        P = np.array([xyz for _, _, xyz in items])
        plane = _fit_plane(P)
        planes[jid] = plane
        target = plane[0] * P[:, 0] + plane[1] * P[:, 1] + plane[2]
        for (rid, at_end, xyz), zt in zip(items, target):
            dz = float(zt - xyz[2])
            adjustments.append(dz)
            d = deltas.setdefault(rid, [0.0, 0.0])
            d[1 if at_end else 0] = dz
    # blend the arms
    for rid, (d0, d1) in deltas.items():
        r = roads[rid]
        c = np.asarray(r.reference_line.coords, dtype=np.float64)
        seg = np.hypot(*np.diff(c[:, :2], axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(s[-1]) if len(s) else 0.0
        if L <= 0:
            continue
        if L >= 2.0 * blend_m:
            w0 = np.clip(1.0 - s / blend_m, 0.0, 1.0)
            w1 = np.clip(1.0 - (L - s) / blend_m, 0.0, 1.0)
        else:
            w0 = 1.0 - s / L
            w1 = s / L
        r.reference_line = _with_z(r.reference_line, c[:, 2] + d0 * w0 + d1 * w1)
    # connecting roads: on the plane in the interior (so crossing roads agree), but starting
    # and ending at the linked road's contact z -- lanes have flat cross-sections, so a lane
    # 13 m from the arm's reference line sits at the reference z, not at the plane z of its
    # own xy; blend that lateral-offset delta out over the first/last conn_blend_m
    n_conn = 0
    conn_blend_m = min(blend_m, conn_blend_m)
    for r in model.roads:
        if r.junction_id is None or r.junction_id not in planes:
            continue
        a, b, cc = planes[r.junction_id]
        c = np.asarray(r.reference_line.coords, dtype=np.float64)
        z = a * c[:, 0] + b * c[:, 1] + cc
        seg = np.hypot(*np.diff(c[:, :2], axis=0).T)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        L = float(s[-1]) if len(s) else 0.0
        d0 = d1 = 0.0
        for link, k in ((r.predecessor, 0), (r.successor, -1)):
            if link is None or link.element != "road" or link.id not in roads:
                continue
            lc = np.asarray(roads[link.id].reference_line.coords, dtype=np.float64)
            if lc.shape[1] < 3:
                continue
            z_link = float(lc[0, 2] if link.contact == "start" else lc[-1, 2])
            delta = z_link - float(z[k])
            if k == 0:
                d0 = delta
            else:
                d1 = delta
        if L > 0 and (d0 or d1):
            bl = min(conn_blend_m, 0.5 * L)
            w0 = np.clip(1.0 - s / bl, 0.0, 1.0)
            w1 = np.clip(1.0 - (L - s) / bl, 0.0, 1.0)
            z = z + d0 * w0 + d1 * w1
        r.reference_line = _with_z(r.reference_line, z)
        n_conn += 1
    adj = np.abs(np.asarray(adjustments)) if adjustments else np.zeros(1)
    stats = {
        "junctions": len(planes), "contacts": len(adjustments), "connecting_roads": n_conn,
        "blend_m": blend_m,
        "contact_adjust_max_m": float(adj.max()),
        "contact_adjust_rms_m": float(np.sqrt((adj ** 2).mean())),
    }
    log.info("junction planes: %d junctions, %d contacts moved (rms %.3f m, max %.3f m), "
             "%d connecting roads on planes", stats["junctions"], stats["contacts"],
             stats["contact_adjust_rms_m"], stats["contact_adjust_max_m"], n_conn)
    return stats
