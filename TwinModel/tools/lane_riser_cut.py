"""Walls standing in a carriageway that passes below a plate: measure them and cut them back (realism round 82, net80).

    python tools/lane_riser_cut.py EXPORT/ue --xodr EXPORT/<Name>.xodr [--report out.json] [--dry-run]
    python tools/lane_riser_cut.py EXPORT/ue --restore

A plate (a ground plate, a pavement) that a road passes under has walls on its edges (kind ``riser``) and steep edge
faces in its own mesh. Where the ground slab used to lie over the road those walls were hidden; once the slab is
lowered under the road (tools/slab_lower.py) a wall whose foot stands on the carriageway shows as a block in the lane
(ZurichHB 2026-12-24, by the ramp road at CARLA (144.6, 146.3)). surface_check's lane walls do not see it: it only
counts faces up to WALL_MAX = 2.5 m tall.

Measured: every steep triangle (normal's z under STEEP_NZ) of the riser and plate kinds (WALL_KINDS) whose plan
segment crosses a driving lane of the OpenDRIVE, sampled every SAMPLE m along that segment, counts as "in the lane"
where it reaches higher than TALL above the lane and comes down into its head room (lower than HEAD - REACH; the lane
height from the OpenDRIVE elevation of its road). Cut: inside the lane (widened by MARGIN along the wall) such a triangle keeps only its part above the lane's
highest point there plus HEAD, so the wall ends as a fascia over the road; outside the lane it stays as it was.

Only the changed assets are rewritten (backup in ``lanecut_backup/``, undone by --restore); their names go to the
report's "assets" for ue/reimport_meshes.py --assets.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import shapely

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twinmodel import xodrlanes  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb, write_glb  # noqa: E402

LANE_TYPES = ("driving", "bidirectional", "bus", "taxi", "entry", "exit", "onRamp", "offRamp", "connectingRamp")
WALL_KINDS = ("riser", "ground", "sidewalk", "verge", "island", "median", "parking", "crossing", "quay")
STEEP_NZ = 0.5      # a triangle whose normal's z is under this is a wall
TALL = 2.5          # m over the lane: a face must reach this high to count (lower ones are surface_check's lane
                    # walls, kerbs and pavement skirts on a lane polygon that is wider than its carriageway)
REACH = 0.25        # m: and come down at least this far into the head room
HEAD = 4.0          # m over the lane: the head room a road under a plate keeps
MARGIN = 0.3        # m: the cut reaches this far past the lane's edge along the wall
SAMPLE = 0.25       # m between samples along a wall's plan segment
STEP = 0.5          # m between lane cross sections
BACKUP = "lanecut_backup"
PROVENANCE = "tools/lane_riser_cut.py (realism round 82, net80)"


def lane_cells(xodr: Path, types=LANE_TYPES, step: float = STEP):
    """(shapely polygons, z) of the driving lanes in pieces of ``step`` m, z from the road's elevation profile."""
    elev = {}
    for r in ET.parse(str(xodr)).getroot().iter("road"):
        elev[int(r.get("id"))] = xodrlanes._records(r.findall("./elevationProfile/elevation"), "s")
    polys, zs = [], []
    for rd in xodrlanes.roads(xodr):
        for sec in rd.sections:
            s0, s1, lns = sec
            sel = [ln for ln in lns if ln[1] in types]
            if not sel or s1 - s0 < 1e-3:
                continue
            ss = np.linspace(s0, s1, max(2, int(math.ceil((s1 - s0) / step)) + 1))
            refs = [rd.ref(s) for s in ss]
            bnds = [rd.lane_bounds(sec, s) for s in ss]
            z = np.array([xodrlanes._value(elev.get(rd.id, []), s) for s in ss])
            for lid, _t, _w in sel:
                pts = []
                for (x, y, h), b in zip(refs, bnds):
                    ti, to = b[lid]
                    nx, ny = -math.sin(h), math.cos(h)
                    pts.append(((x + nx * ti, y + ny * ti), (x + nx * to, y + ny * to)))
                for k in range(len(ss) - 1):
                    (a0, b0), (a1, b1) = pts[k], pts[k + 1]
                    p = shapely.Polygon([a0, a1, b1, b0])
                    if not p.is_valid:
                        p = p.buffer(0)
                    if p.is_empty or p.area < 1e-4:
                        continue
                    polys.append(p)
                    zs.append(max(z[k], z[k + 1]))
    return np.array(polys, dtype=object), np.array(zs, dtype=float)


class Lanes:
    def __init__(self, xodr: Path):
        self.polys, self.z = lane_cells(xodr)
        self.tree = shapely.STRtree(self.polys)

    def z_at(self, xy: np.ndarray) -> np.ndarray:
        """Highest lane height at each point (nan off the lanes)."""
        out = np.full(len(xy), np.nan)
        if not len(xy):
            return out
        qi, ti = self.tree.query(shapely.points(xy[:, 0], xy[:, 1]), predicate="intersects")
        for q, t in zip(qi, ti):
            if not (out[q] >= self.z[t]):
                out[q] = self.z[t]
        return out


def _segment(t: np.ndarray):
    """A steep triangle's plan segment: its two farthest-apart corners (A, B)."""
    d = [np.hypot(*(t[i, :2] - t[j, :2])) for i, j in ((0, 1), (1, 2), (0, 2))]
    i, j = ((0, 1), (1, 2), (0, 2))[int(np.argmax(d))]
    return t[i, :2], t[j, :2]


def _z_range(t: np.ndarray, A, B, u0: float):
    """Height range where the vertical plane through the point at parameter u0 of A->B cuts the triangle."""
    ab = B - A
    L2 = float(ab @ ab)
    u = (t[:, :2] - A) @ ab / max(L2, 1e-12)
    zz = []
    for a, b in ((0, 1), (1, 2), (2, 0)):
        if (u[a] - u0) * (u[b] - u0) <= 0:
            if abs(u[b] - u[a]) > 1e-9:
                w = (u0 - u[a]) / (u[b] - u[a])
                zz.append(t[a, 2] + w * (t[b, 2] - t[a, 2]))
            else:
                zz += [t[a, 2], t[b, 2]]
    return (min(zz), max(zz)) if zz else None


def _key(p) -> tuple:
    return (int(round(float(p[0]) / SAMPLE)), int(round(float(p[1]) / SAMPLE)))


def _samples(t: np.ndarray, lanes: Lanes):
    """A, B, the sample parameters along A->B, their points, lane heights there and the triangle's height ranges."""
    A, B = _segment(t)
    L = float(np.hypot(*(B - A)))
    if L < 0.05:
        return None
    n = max(2, int(math.ceil(L / SAMPLE)) + 1)
    us = np.linspace(0, 1, n)
    pts = A[None] + us[:, None] * (B - A)[None]
    zl = lanes.z_at(pts)
    rng = [_z_range(t, A, B, u) if np.isfinite(z) else None for u, z in zip(us, zl)]
    return A, B, L, us, pts, zl, rng


def wall_heights(samples_list) -> dict:
    """{plan key: [lowest, highest]} over all of one asset's steep triangles: a wall is often two or more triangles,
    each covering only part of its height at a point."""
    agg = {}
    for sm in samples_list:
        if sm is None:
            continue
        for p, z, r in zip(sm[4], sm[5], sm[6]):
            if r is None:
                continue
            e = agg.setdefault(_key(p), [r[0], r[1]])
            e[0], e[1] = min(e[0], r[0]), max(e[1], r[1])
    return agg


def wall_runs(sm, agg: dict):
    """[(u0, u1, z_cut, keys)] of a steep triangle's stretches standing in a lane, z_cut = highest lane z + HEAD:
    where the asset's walls there reach above TALL and down into the head room, and this triangle has a part below
    z_cut."""
    if sm is None:
        return []
    A, B, L, us, pts, zl, rng = sm
    n = len(us)
    hit = np.zeros(n, bool)
    for k in range(n):
        r = rng[k]
        if r is None:
            continue
        lo, hi = agg.get(_key(pts[k]), r)
        if hi > zl[k] + TALL and lo < zl[k] + HEAD - REACH and r[0] < zl[k] + HEAD:
            hit[k] = True
    runs, k = [], 0
    while k < n:
        if not hit[k]:
            k += 1
            continue
        j = k
        while j + 1 < n and hit[j + 1]:
            j += 1
        m = MARGIN / L
        u0, u1 = max(0.0, us[k] - 0.5 / (n - 1) - m), min(1.0, us[j] + 0.5 / (n - 1) + m)
        runs.append((u0, u1, float(np.nanmax(zl[k:j + 1])) + HEAD, {_key(p) for p in pts[k:j + 1]}))
        k = j + 1
    return runs


def _clip(poly, keep):
    """Sutherland-Hodgman on a list of (pos, uv, nrm) corners against keep(pos) >= 0 (a linear function)."""
    out = []
    for i in range(len(poly)):
        P, Q = poly[i], poly[(i + 1) % len(poly)]
        fp, fq = keep(P[0]), keep(Q[0])
        if fp >= 0:
            out.append(P)
        if (fp >= 0) != (fq >= 0):
            w = fp / (fp - fq)
            out.append(tuple(P[c] + w * (Q[c] - P[c]) for c in range(3)))
    return out


def cut_triangle(corners, A, B, runs):
    """Pieces (lists of corners) of one triangle with each run's lane stretch below z_cut taken away."""
    ab = B - A
    L2 = float(ab @ ab)

    def u_of(p):
        return float((p[:2] - A) @ ab) / L2

    pieces = [list(corners)]
    for u0, u1, zc, _m in runs:
        nxt = []
        for pc in pieces:
            left = _clip(pc, lambda p: u0 - u_of(p))
            right = _clip(pc, lambda p: u_of(p) - u1)
            mid = _clip(_clip(pc, lambda p: u_of(p) - u0), lambda p: u1 - u_of(p))
            top = _clip(mid, lambda p: p[2] - zc)
            nxt += [q for q in (left, right, top) if len(q) >= 3]
        pieces = nxt
    return pieces


def _steep(t: np.ndarray) -> np.ndarray:
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    ln = np.linalg.norm(n, axis=1)
    return (ln > 1e-9) & (np.abs(n[:, 2]) < STEEP_NZ * np.maximum(ln, 1e-12))


def plan(ue: Path, man: dict, lanes: Lanes, log=print) -> dict:
    """{file: (asset, v, f, uv, nrm, material)} of the assets that change, plus stats and the worst places."""
    lu = shapely.unary_union(lanes.polys) if len(lanes.polys) else None
    out, metres, tris, places = {}, 0.0, 0, []
    for a in man["assets"]:
        if a["kind"] not in WALL_KINDS:
            continue
        g = read_glb(ue / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        v = gltf_to_model(g["positions"].astype(float))
        if lu is None or not shapely.intersects(lu, shapely.box(v[:, 0].min(), v[:, 1].min(), v[:, 0].max(), v[:, 1].max())):
            continue
        t = v[f]
        cand = np.nonzero(_steep(t))[0]
        if not len(cand):
            continue
        segs = shapely.linestrings(np.stack([t[cand, :, :2].min(1), t[cand, :, :2].max(1)], 1))
        near = cand[shapely.intersects(segs, lu)] if len(cand) else cand
        uv, nrm = g["uvs"].astype(float), g["normals"].astype(float)
        sms = {int(k): _samples(t[k], lanes) for k in near}
        agg = wall_heights(sms.values())
        changed, keys = {}, set()
        for k, sm in sms.items():
            runs = wall_runs(sm, agg)
            if runs:
                changed[k] = runs
                tk = set().union(*(r[3] for r in runs))
                keys |= tk
                tris += 1
                c = t[k].mean(0)
                places.append((len(tk) * SAMPLE, float(c[0]), float(-c[1]), a["asset"], k))
        metres += len(keys) * SAMPLE
        if not changed:
            continue
        keep = np.ones(len(f), bool)
        nv, nuv, nn, nf = [v], [uv], [nrm], []
        base = len(v)
        for k, runs in changed.items():
            keep[k] = False
            A, B = _segment(t[k])
            corners = [(v[i].copy(), uv[i].copy(), nrm[i].copy()) for i in f[k]]
            for pc in cut_triangle(corners, A, B, runs):
                idx = []
                for p, q, n_ in pc:
                    nv.append(p[None]); nuv.append(q[None]); nn.append(n_[None]); idx.append(base); base += 1
                for j in range(1, len(idx) - 1):
                    nf.append((idx[0], idx[j], idx[j + 1]))
        v2, uv2, n2 = np.concatenate(nv), np.concatenate(nuv), np.concatenate(nn)
        f2 = np.concatenate([f[keep], np.array(nf, dtype=np.int64).reshape(-1, 3)])
        out[a["file"]] = (a, v2, f2, uv2, n2, g["material"])
    places.sort(reverse=True)
    stats = {"wall_m_in_lanes": round(metres, 1), "wall_triangles_in_lanes": tris, "assets": len(out),
             "worst": [{"m": round(m, 2), "carla": [round(x, 1), round(y, 1)], "asset": s, "tri": k}
                       for m, x, y, s, k in places[:10]]}
    log(f"lane_riser_cut: {stats}")
    return {"out": out, "stats": stats}


def measure(ue: Path, xodr: Path, log=print) -> dict:
    ue = Path(ue)
    return plan(ue, json.loads((ue / "manifest.json").read_text()), Lanes(Path(xodr)), log)["stats"]


def _backup(ue: Path, rel: str):
    src, dst = ue / rel, ue / BACKUP / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def apply(ue: Path, xodr: Path, report: Path | None = None, dry_run: bool = False, log=print) -> dict:
    ue = Path(ue)
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    if man.get("lane_riser_cut"):
        log("lane_riser_cut: already done (%s); --restore first" % man["lane_riser_cut"].get("time"))
        return {"assets": [], "stats": man["lane_riser_cut"].get("stats", {})}
    lanes = Lanes(Path(xodr))
    p = plan(ue, man, lanes, log)
    names = sorted(a["asset"] for a, *_ in p["out"].values())
    res = {"assets": names, "stats": p["stats"]}
    if not dry_run and p["out"]:
        _backup(ue, "manifest.json")
        idx = {a["file"]: a for a in man["assets"]}
        for rel, (a, v, f, uv, nrm, mat) in p["out"].items():
            _backup(ue, rel)
            bbox = write_glb(ue / rel, a["asset"], v, nrm.astype(np.float32), uv, f, mat)
            e = idx[rel]
            e["vertices"], e["triangles"], e["bbox_ue"] = int(len(v)), int(len(f)), bbox
        after = plan(ue, man, lanes, log=lambda *_: None)["stats"]
        res["stats_after"] = after
        man["lane_riser_cut"] = {"time": time.strftime("%Y-%m-%d %H:%M"), "stats": p["stats"], "after": after,
                                 "assets": names, "provenance": PROVENANCE}
        mp.write_text(json.dumps(man, indent=1))
        log(f"lane_riser_cut after: {after}")
    if report:
        Path(report).write_text(json.dumps(res, indent=1))
    return res


def restore(ue: Path) -> bool:
    ue = Path(ue)
    bk = ue / BACKUP
    if not bk.exists():
        return False
    for p in bk.rglob("*"):
        if p.is_file():
            shutil.copy2(p, ue / p.relative_to(bk))
    shutil.rmtree(bk)
    return True


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue", type=Path)
    ap.add_argument("--xodr", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args(argv)
    if a.restore:
        print("lane_riser_cut: restored" if restore(a.ue) else "lane_riser_cut: nothing to restore")
        return 0
    if a.xodr is None:
        ap.error("--xodr is needed")
    res = apply(a.ue, a.xodr, a.report, a.dry_run)
    print(f"lane_riser_cut: {len(res['assets'])} assets to reimport")
    return 0


if __name__ == "__main__":
    sys.exit(main())
