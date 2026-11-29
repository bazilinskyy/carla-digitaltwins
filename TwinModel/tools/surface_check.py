"""Check a twin's surfaces for steps and bars across its drivable lanes and for plates lying on its steps.

    python tools/surface_check.py <export>/ue --xodr <level>.xodr [--json out.json]

Generic, read-only (no per-place numbers); exit code 1 when it finds a defect. What it looks for:

* **Steps and bars across the lanes.** Every drivable lane of the OpenDRIVE (driving, bidirectional, bus, taxi, ramps)
  is walked along its centre line every ``STEP`` m on the export's own surface meshes (the meshes the bake turns into
  the level's road and its collision): the top surface under each point (roads, pavements, gap patches, steps; the
  surface nearest the OpenDRIVE's own height) must not jump by more than ``JUMP`` m (3 cm, plus the ``GRADE`` a ramp
  may climb between two points). A jump up and back down within ``BAR`` m is a **bar**, else a **step**. Every
  steep face (kerb faces, risers, steps, landmark solids; not building walls) the centre line crosses is a **wall**
  when it stands more than ``JUMP`` m out of the lane's surface there (a 15 cm kerb face across De Zaale under Atlas,
  twin_tue_campus 2026-11-29). Points where the lane has no surface at all within ``OFF`` m of its height are
  counted as holes (tools/surface_gaps.py's business), not as steps.
* **Plates over steps.** Every tread and landing of the export's steps (tools/osm_detail.py) is sampled every
  ``STEP`` m; a surface lying more than ``JUMP`` and at most ``PLATE_MAX`` m above it (another flight's landing, a gap
  patch, raised ground) covers it: a plate on the steps (Atlas's north entrance: a landing turned over the top
  steps, twin_tue_campus 2026-11-29) when it is a landing or a gap patch; the export's own ground or road over a
  flight's lower treads (a flight set into a slope the terrain model does not show) is reported as **buried**
  (counted, not an exit-code defect). Each defect is reported where it is (model x/y, metres; UE: x*100, -y*100)
  with its height, and defects closer than ``MERGE`` m are one.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import shapely
from shapely.strtree import STRtree

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twinmodel import xodrlanes  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb  # noqa: E402

STEP = 0.1          # m between samples along a lane / on a tread
JUMP = 0.03         # m: a height change bigger than this (beyond the grade allowance) is a defect
GRADE = 0.15        # a ramp may climb this much per metre between two samples
BAR = 1.5           # m: up and back down within this is a bar
OFF = 0.6           # m: the lane's surface is the one nearest its OpenDRIVE height, within this
WALL_MAX = 2.5      # m: a steep face standing up to this far out of the lane is in the way
PLATE_MAX = 1.5     # m: a surface this far above a tread lies on the steps
PLATE_MIN_M2 = 0.05  # m2: smaller covered bits are rounding at box edges
EXTEND = 0.5        # m each lane is walked past its ends (the joint with the next road)
MERGE = 2.0         # m: defects closer than this are one
LANE_TYPES = ("driving", "bidirectional", "bus", "taxi", "entry", "exit", "onRamp", "offRamp", "connectingRamp")
SURFACE = ("drivable", "parking", "crossing", "sidewalk", "island", "median", "verge", "ground")
NOT_SOLID = ("building_3dbag", "building", "roof", "boundary", "groundplane", "marking_white", "marking_yellow")
STEEP_NZ = 0.5


def _tris(ue: Path, a: dict) -> np.ndarray:
    g = read_glb(ue / a["file"])
    f = g["faces"].astype(np.int64)
    if not len(f):
        return np.zeros((0, 3, 3))
    return gltf_to_model(g["positions"].astype(float))[f]


def _normals(t: np.ndarray):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1)
    return n, ln


def is_steps(a: dict) -> bool:
    return a.get("kind") == "landmark" and a["asset"].endswith("_steps")


def load(ue: Path, man: dict):
    """(surface triangles facing up, their asset names; steep triangles, their asset names; steps triangles)."""
    up, up_src, steep, steep_src, steps = [], [], [], [], []
    for a in man["assets"]:
        k = a["kind"]
        if k in NOT_SOLID:
            continue
        t = _tris(ue, a)
        if not len(t):
            continue
        n, ln = _normals(t)
        ok = ln > 1e-9
        nz = np.where(ok, n[:, 2] / np.where(ok, ln, 1.0), 0.0)
        if k in SURFACE or is_steps(a):
            m = ok & (nz > 0.5)
            up.append(t[m])
            up_src += [a["asset"]] * int(m.sum())
        if is_steps(a):
            steps.append(t[ok & (nz > 0.9)])
        m = ok & (np.abs(nz) < STEEP_NZ)
        if k in ("curb", "riser", "landmark") or a.get("gap_fill"):
            steep.append(t[m])
            steep_src += [a["asset"]] * int(m.sum())
    cat = (lambda xs: np.concatenate(xs) if xs else np.zeros((0, 3, 3)))
    return cat(up), np.array(up_src), cat(steep), np.array(steep_src), cat(steps)


def _bary_z(t, x, y):
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(den) > 1e-12
    den = np.where(ok, den, 1.0)
    l1 = ((b[:, 1] - c[:, 1]) * (x - c[:, 0]) + (c[:, 0] - b[:, 0]) * (y - c[:, 1])) / den
    l2 = ((c[:, 1] - a[:, 1]) * (x - c[:, 0]) + (a[:, 0] - c[:, 0]) * (y - c[:, 1])) / den
    return np.where(ok, l1 * a[:, 2] + l2 * b[:, 2] + (1 - l1 - l2) * c[:, 2], np.nan)


class Surface:
    def __init__(self, tris):
        self.tris = tris
        self.tree = STRtree(shapely.polygons(tris[:, :, :2])) if len(tris) else None

    def pairs(self, pts):
        if self.tree is None or not len(pts):
            return np.zeros(0, int), np.zeros(0, int), np.zeros(0)
        pi, ti = self.tree.query(shapely.points(pts), predicate="intersects")
        z = _bary_z(self.tris[ti], pts[pi, 0], pts[pi, 1])
        return pi, ti, z

    def nearest(self, pts, zref, off=OFF):
        """Per point the surface height nearest zref (within off), NaN where none."""
        out = np.full(len(pts), np.nan)
        best = np.full(len(pts), np.inf)
        pi, _ti, z = self.pairs(pts)
        d = np.abs(z - zref[pi])
        ok = np.isfinite(z) & (d <= off)
        for p, zz, dd in zip(pi[ok], z[ok], d[ok]):
            if dd < best[p]:
                best[p], out[p] = dd, zz
        return out


# --------------------------------------------------------------------------- lanes

def _elevations(xodr):
    out = {}
    for r in ET.parse(str(xodr)).getroot().iter("road"):
        out[int(r.get("id"))] = xodrlanes._records(r.findall("./elevationProfile/elevation"), "s")
    return out


def lane_lines(xodr, types=LANE_TYPES, step=STEP):
    """[(road, lane, xy (n, 2), z from the OpenDRIVE (n,))] along each drivable lane's centre line."""
    elev = _elevations(xodr)
    out = []
    for rd in xodrlanes.roads(xodr):
        for sec in rd.sections:
            s0, s1, lns = sec
            if s1 - s0 < 2 * step:
                continue
            sel = [ln for ln in lns if ln[1] in types]
            if not sel:
                continue
            ss = np.arange(s0 + step / 2, s1, step)
            refs = [rd.ref(s) for s in ss]
            bnds = [rd.lane_bounds(sec, s) for s in ss]
            zs = np.array([xodrlanes._value(elev.get(rd.id, []), s) for s in ss])
            for lid, _typ, _w in sel:
                xy = np.array([(x - math.sin(h) * (b[lid][0] + b[lid][1]) / 2,
                                y + math.cos(h) * (b[lid][0] + b[lid][1]) / 2) for (x, y, h), b in zip(refs, bnds)])
                wid = np.array([abs(b[lid][1] - b[lid][0]) for b in bnds])
                keep = wid > 1.0
                if keep.sum() >= 2:
                    out.append((rd.id, lid, xy[keep], zs[keep]))
    return _join_ends(out, step)


def _join_ends(lines, step, near=0.6):
    """Each lane carried on ``EXTEND`` m past an end where another lane goes on (its end within ``near`` m), so the
    joint between two roads, where a road's old end kerb can stay behind, is walked too; dead ends are not."""
    if not lines:
        return lines
    ends = np.array([e for _r, _l, xy, _z in lines for e in (xy[0], xy[-1])])
    tree = STRtree(shapely.points(ends))
    a, b = tree.query(shapely.points(ends), predicate="dwithin", distance=near)
    joined = np.zeros(len(ends), bool)
    joined[a[(a // 2) != (b // 2)]] = True
    out = []
    for i, (r, l, xy, z) in enumerate(lines):
        out.append((r, l) + _extend(xy, z, step, joined[2 * i], joined[2 * i + 1]))
    return out


def _extend(xy, z, step, head_on=True, tail_on=True, reach=EXTEND):
    """A lane's samples carried on ``reach`` m past both ends (straight on), so the joint between two roads, where
    a road's old end kerb stays behind, is walked too."""
    n = int(round(reach / step))
    d0 = xy[0] - xy[1]
    d1 = xy[-1] - xy[-2]
    d0 /= max(np.hypot(*d0), 1e-9)
    d1 /= max(np.hypot(*d1), 1e-9)
    k = np.arange(1, n + 1)[:, None] * step
    head = (xy[0] + d0 * k)[::-1] if head_on else np.zeros((0, 2))
    tail = xy[-1] + d1 * k if tail_on else np.zeros((0, 2))
    return np.concatenate([head, xy, tail]), np.concatenate([np.full(len(head), z[0]), z, np.full(len(tail), z[-1])])


def lane_jumps(surf: Surface, lines):
    """Bars and steps along the lanes: [{kind, x, y, dz, road, lane}], and the hole count."""
    found, holes, total = [], 0, 0
    for road, lane, xy, zr in lines:
        z = surf.nearest(xy, zr)
        total += len(z)
        holes += int(np.isnan(z).sum())
        seg = np.hypot(*np.diff(xy, axis=0).T)
        dz = np.diff(z)
        ev = np.nonzero(np.isfinite(dz) & (seg < 3 * STEP) & (np.abs(dz) > JUMP + GRADE * seg))[0]
        s = np.concatenate([[0.0], np.cumsum(seg)])
        used = set()
        for i in ev:
            if i in used:
                continue
            j = next((j for j in ev if j > i and j not in used and s[j] - s[i] <= BAR and np.sign(dz[j]) != np.sign(dz[i])),
                     None)
            if j is not None:
                used |= {i, j}
                m = (i + j) // 2 + 1
                h = float(np.nanmax(z[i + 1:j + 1]) - max(z[i], z[j + 1])) if dz[i] > 0 else \
                    float(min(z[i], z[j + 1]) - np.nanmin(z[i + 1:j + 1]))
                found.append({"kind": "bar" if dz[i] > 0 else "slot", "x": float(xy[m, 0]), "y": float(xy[m, 1]),
                              "dz": round(h, 3), "road": road, "lane": lane})
            else:
                used.add(i)
                found.append({"kind": "step", "x": float(xy[i, 0]), "y": float(xy[i, 1]), "dz": round(float(dz[i]), 3),
                              "road": road, "lane": lane})
    return found, holes, total


def lane_walls(surf: Surface, steep, steep_src, lines):
    """Steep faces the lanes' centre lines cross, standing out of the lane's surface: [{kind wall, ...}]."""
    if not len(steep):
        return []
    # each steep triangle as its plan segment (its two farthest-apart corners)
    d = np.stack([np.hypot(*(steep[:, i, :2] - steep[:, j, :2]).T) for i, j in ((0, 1), (1, 2), (0, 2))], 1)
    pick = np.argmax(d, axis=1)
    ia, ib = np.array([0, 1, 0])[pick], np.array([1, 2, 2])[pick]
    r = np.arange(len(steep))
    A, B = steep[r, ia, :2], steep[r, ib, :2]
    good = np.hypot(*(B - A).T) > 0.02
    idx = np.nonzero(good)[0]
    tree = STRtree(shapely.linestrings(np.stack([A[idx], B[idx]], 1)))
    out = []
    for road, lane, xy, zr in lines:
        if len(xy) < 2:
            continue
        line = shapely.linestrings(xy)
        hits = tree.query(line, predicate="intersects")
        if not len(hits):
            continue
        z_lane = surf.nearest(xy, zr)
        cross = {}
        for h in hits:
            k = idx[h]
            p = shapely.intersection(line, shapely.linestrings([A[k], B[k]]))
            if p.is_empty:
                continue
            pt = np.array(p.coords[0]) if p.geom_type == "Point" else np.array(p.centroid.coords[0])
            # the face's height range above that point: where the vertical through it cuts the triangle
            t = steep[k]
            u = (t[:, :2] - A[k]) @ (B[k] - A[k]) / max(float((B[k] - A[k]) @ (B[k] - A[k])), 1e-12)
            u0 = float((pt - A[k]) @ (B[k] - A[k]) / max(float((B[k] - A[k]) @ (B[k] - A[k])), 1e-12))
            zz = []
            for a_, b_ in ((0, 1), (1, 2), (2, 0)):
                ua, ub = u[a_], u[b_]
                if (ua - u0) * (ub - u0) <= 0 and abs(ub - ua) > 1e-9:
                    w = (u0 - ua) / (ub - ua)
                    zz.append(t[a_, 2] + w * (t[b_, 2] - t[a_, 2]))
                elif abs(ub - ua) <= 1e-9 and abs(ua - u0) < 1e-6:
                    zz += [t[a_, 2], t[b_, 2]]
            if not zz:
                continue
            key = (round(float(pt[0]) / 0.05), round(float(pt[1]) / 0.05))   # one face may be several triangles
            c = cross.setdefault(key, [pt, min(zz), max(zz), str(steep_src[k])])
            c[1], c[2] = min(c[1], min(zz)), max(c[2], max(zz))
        for pt, bot, top, src in cross.values():
            near = int(np.argmin(np.hypot(*(xy - pt).T)))
            zs = z_lane[max(near - 3, 0):near + 4]
            zs = zs[np.isfinite(zs)]
            if not len(zs):
                continue
            zl = float(np.median(zs))
            if top > zl + JUMP and bot < zl + JUMP and top < zl + WALL_MAX:
                out.append({"kind": "wall", "x": float(pt[0]), "y": float(pt[1]), "dz": round(top - zl, 3),
                            "road": road, "lane": lane, "asset": src})
    return out


# --------------------------------------------------------------------------- steps

def plates_on_steps(surf: Surface, up_src, steps):
    """Treads and landings with a surface lying on them: [{kind plate, x, y, dz, m2, asset}]."""
    if not len(steps):
        return []
    pts, zt = [], []
    for t in steps:
        poly = shapely.Polygon(t[:, :2]).buffer(-0.03)
        if poly.is_empty:
            continue
        x0, y0, x1, y1 = poly.bounds
        xs, ys = np.meshgrid(np.arange(x0 + STEP / 2, x1, STEP), np.arange(y0 + STEP / 2, y1, STEP))
        xs, ys = xs.ravel(), ys.ravel()
        m = shapely.contains_xy(poly, xs, ys)
        if m.any():
            pts.append(np.column_stack([xs[m], ys[m]]))
            zt.append(np.full(int(m.sum()), float(t[:, 2].mean())))
    if not pts:
        return []
    pts, zt = np.concatenate(pts), np.concatenate(zt)
    pi, ti, z = surf.pairs(pts)
    cover = np.isfinite(z) & (z > zt[pi] + JUMP) & (z <= zt[pi] + PLATE_MAX)
    hit = np.zeros(len(pts), bool)
    hz = np.zeros(len(pts))
    hsrc = np.empty(len(pts), object)
    for p, t, zz in zip(pi[cover], ti[cover], z[cover]):
        if zz - zt[p] > hz[p]:
            hit[p], hz[p], hsrc[p] = True, zz - zt[p], up_src[t]
    out = []
    for c in _clusters(pts[hit], 0.3):
        sel = np.nonzero(hit)[0][c]
        m2 = len(sel) * STEP * STEP
        if m2 < PLATE_MIN_M2:
            continue
        srcs = sorted(set(hsrc[sel]))
        # a landing or a gap patch on the steps is a plate; the export's own ground or road over the lower treads
        # (a flight set into a slope the terrain model does not have) is "buried"
        plate = any("_gap_" in str(x) or str(x).endswith("_steps") for x in srcs)
        out.append({"kind": "plate" if plate else "buried", "x": float(pts[sel, 0].mean()), "y": float(pts[sel, 1].mean()),
                    "dz": round(float(hz[sel].max()), 3), "m2": round(m2, 2), "asset": ",".join(map(str, srcs))})
    return out


def _clusters(xy, dist):
    """Index groups of points closer than dist (single linkage)."""
    if not len(xy):
        return []
    tree = STRtree(shapely.points(xy))
    a, b = tree.query(shapely.points(xy), predicate="dwithin", distance=dist)
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    n, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(len(xy), len(xy))), directed=False)
    return [np.nonzero(lab == i)[0] for i in range(n)]


def merge(defects):
    """Defects of one kind closer than MERGE m are one (several lanes cross the same bar)."""
    out = []
    for kind in sorted({d["kind"] for d in defects}):
        ds = [d for d in defects if d["kind"] == kind]
        xy = np.array([[d["x"], d["y"]] for d in ds])
        for c in _clusters(xy, MERGE):
            g = [ds[i] for i in c]
            best = max(g, key=lambda d: abs(d["dz"]))
            e = dict(best)
            e.update(x=round(float(xy[c, 0].mean()), 2), y=round(float(xy[c, 1].mean()), 2), count=len(g),
                     lanes=sorted({f"{d.get('road')}/{d.get('lane')}" for d in g if "road" in d})[:8])
            out.append(e)
    return sorted(out, key=lambda d: -abs(d["dz"]))


def check(ue: Path, xodr: Path | None, log=print) -> dict:
    ue = Path(ue)
    man = json.loads((ue / "manifest.json").read_text())
    t0 = time.time()
    up, up_src, steep, steep_src, steps = load(ue, man)
    surf = Surface(up)
    rep = {"name": man.get("name"), "export": str(ue), "xodr": str(xodr) if xodr else None}
    defects = []
    if xodr and Path(xodr).exists():
        lines = lane_lines(xodr)
        jumps, holes, total = lane_jumps(surf, lines)
        walls = lane_walls(surf, steep, steep_src, lines)
        defects += jumps + walls
        rep["lane_samples"] = total
        rep["lane_km"] = round(total * STEP / 1000.0, 1)
        rep["lane_holes"] = holes
    else:
        rep["lanes"] = "no OpenDRIVE: lanes not checked"
    defects += plates_on_steps(surf, up_src, steps)
    defects = merge(defects)
    counts = {}
    for d in defects:
        counts[d["kind"]] = counts.get(d["kind"], 0) + 1
    rep.update(counts=counts, defects=defects, seconds=round(time.time() - t0, 1))
    log(f"surface check {rep['name']}: {counts or 'no defects'} ({rep.get('lane_km', 0)} km of lanes, "
        f"{rep['seconds']} s)")
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ue", type=Path, help="the twin's ue/ export folder (manifest.json)")
    ap.add_argument("--xodr", type=Path, help="the level's OpenDRIVE (default: the manifest's, if it exists)")
    ap.add_argument("--json", type=Path, help="write the full report here")
    ap.add_argument("--top", type=int, default=15, help="defects printed (default 15)")
    a = ap.parse_args(argv)
    man = json.loads((a.ue / "manifest.json").read_text())
    xodr = a.xodr or (Path(man["xodr"]) if man.get("xodr") else None)
    rep = check(a.ue, xodr)
    if a.json:
        a.json.write_text(json.dumps(rep, indent=1))
    for d in rep["defects"][:a.top]:
        print(f"  {d['kind']:5s} {d['dz']:+.3f} m at ({d['x']:.1f}, {d['y']:.1f})  x{d.get('count', 1)}  "
              f"{d.get('asset', '') or ' '.join(d.get('lanes', []))}")
    return 1 if any(d["kind"] != "buried" for d in rep["defects"]) else 0


if __name__ == "__main__":
    raise SystemExit(main())
