"""Lower an existing export's ground slab under its ground-level surfaces, in place (realism round 82, net80).

    python tools/slab_lower.py EXPORT/ue [--report out.json] [--dry-run]
    python tools/slab_lower.py EXPORT/ue --restore

Exports before 2026-12-24 followed the road datum with the ground slab (kind ``groundplane``) only at its 20 m grid
points: where the road height changes inside a cell the slab stood over the carriageway and the pavements (18 % of
HelsinkiSenate's lane length, 2-3 % in ZurichHB, ShibuyaCrossing and SalamancaPlaza). New exports get the slab right
(twinmodel.export.ue.slab_heights); this tool does the same to an export that later steps have already changed
(cycle paths, OSM detail, landmarks and BGT junctions cut the slab; ground photos rewrote its UVs), so a baked level
can take the new meshes with ue/reimport_meshes.py and no rebake:

- each groundplane triangle longer than SLAB_FINE_GRID is cut by that grid; the new vertices take z and UV from the
  triangle they lie in (the surface and its texture stay exactly as they were);
- slab_heights lowers the vertices of every triangle that comes up through a layer-0 surface (SLAB_UNDER_KINDS, the
  export's own meshes, cuts and fills included) less GROUND_PLANE_DROP;
- the lower ends of the layer-0 walls (``riser``: the skirts of pavements and ground plates; the lowest vertex at an
  xy with a higher one there) reach SKIRT_INTO_SLAB_M into the slab where it was lowered, and where the slab dips
  under a wall's lower edge between its ends a strip under the wall (pieces of 1 m, each to its own lowest slab
  point) closes the slit; the report counts those openings before, without the strips and after (wall_gaps_*).

Only the changed assets are rewritten (backup in ``slab_backup/``, undone by --restore); their names go to the
report's "assets" for reimport_meshes.py --assets. The level's lawn blades and scenery stood on the old slab: run
the grass points / blades and coupled-carla's tools/snap_scenery.py --export again after the swap.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from twinmodel.export.mesh import _grid_split, triangulate_polygon  # noqa: E402
from twinmodel.export.ue import (slab_open_caps, GROUND_PLANE_DROP, SKIRT_INTO_SLAB_M, SLAB_FINE_GRID, SLAB_UNDER_KINDS,  # noqa: E402
                                 RoadMeshZ, _tri_z_min, gltf_to_model, read_glb, slab_heights, write_glb)

BACKUP = "slab_backup"
LOWER_MIN_M = 0.01      # a vertex moved less than this leaves its asset as it is
PROVENANCE = "tools/slab_lower.py (net80, realism round 82)"


def _layer0(a) -> bool:
    return int(a.get("layer", 0) or 0) == 0


def _vertex_normals(v: np.ndarray, f: np.ndarray) -> np.ndarray:
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for k in range(3):
        np.add.at(n, f[:, k], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(ln > 1e-12, n / np.maximum(ln, 1e-12), [0.0, 0.0, 1.0])
    return n


def refine(v: np.ndarray, f: np.ndarray, uv: np.ndarray, cell: float = SLAB_FINE_GRID):
    """(v, f, uv) with every triangle longer than ``cell`` cut by the ``cell`` grid; z and UV of the new vertices
    by barycentric interpolation in the triangle they come from (the same surface and texture)."""
    out_v, out_f, out_uv, n = [], [], [], 0
    keep = []
    edge = np.max(np.linalg.norm(v[f[:, [1, 2, 0]], :2] - v[f, :2], axis=2), axis=1)
    for t in range(len(f)):
        if edge[t] <= cell * 1.01:
            keep.append(t)
            continue
        tri = v[f[t]]
        poly = Polygon(tri[:, :2])
        if not poly.is_valid or poly.area < 1e-6:
            keep.append(t)
            continue
        a, b, c = tri[:, :2]
        den = (b[0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (b[1] - a[1])
        for piece in _grid_split(poly, cell):
            pv, pf = triangulate_polygon(piece)
            if len(pf) == 0:
                continue
            pv = np.asarray(pv, dtype=np.float64)
            l1 = ((pv[:, 0] - a[0]) * (c[1] - a[1]) - (c[0] - a[0]) * (pv[:, 1] - a[1])) / den
            l2 = ((b[0] - a[0]) * (pv[:, 1] - a[1]) - (pv[:, 0] - a[0]) * (b[1] - a[1])) / den
            w = np.column_stack([1.0 - l1 - l2, l1, l2])
            out_v.append(np.column_stack([pv, w @ tri[:, 2]]))
            out_uv.append(w @ uv[f[t]])
            out_f.append(np.asarray(pf, dtype=np.int64) + n)
            n += len(pv)
    if keep:
        k = np.asarray(keep)
        out_v.append(v[f[k]].reshape(-1, 3))
        out_uv.append(uv[f[k]].reshape(-1, 2))
        out_f.append(np.arange(3 * len(k), dtype=np.int64).reshape(-1, 3) + n)
    if not out_f:
        return v, f, uv
    return np.concatenate(out_v), np.concatenate(out_f), np.concatenate(out_uv)


class _NoDatum:
    """slab_heights' model stand-in: the export's surfaces are the truth here, so the 'datum' is never lower."""
    def sample_z(self, x, y, layer=None, ground=False):
        return np.full(np.shape(np.atleast_1d(x)), np.inf)


UNDER_SKIRT_STEP_M = 0.25   # m between the points where a wall's lower edge is checked against the lowered slab
UNDER_SKIRT_PIECE_M = 1.0   # m: the strip under a wall goes down in pieces this long, each to its own lowest point
WALL_ON_SLAB_M = 0.05      # m: a wall's lower end at most this far above the old slab stood on it
GAP_REPORT_M = 0.1          # m: an opening under a wall deeper than this counts in the report


def _bottom_edges(v: np.ndarray, f: np.ndarray, bottom: np.ndarray) -> list:
    """(i, j, face) of each wall triangle's lower edge: two of its vertices are lower ends at different xy."""
    out, seen = [], set()
    for t, tri in enumerate(f):
        b = [k for k in tri if bottom[k]]
        if len(b) != 2:
            continue
        i, j = int(b[0]), int(b[1])
        if np.hypot(*(v[i, :2] - v[j, :2])) < 0.05:
            continue
        key = tuple(sorted((tuple(np.round(v[i], 3)), tuple(np.round(v[j], 3)))))
        if key in seen:
            continue
        seen.add(key)
        out.append((i, j, t))
    return out


def _edge_gaps(v, edges, slab_t, slab_tree, f=None, cover=None, top=False):
    """Per lower edge: (s along it, points (n, 2), the edge's z there, the slab's z there). With ``cover`` (an
    STRtree of the ground-level surfaces) the slab's z is NaN where a surface covers the ground on both sides of the
    wall (0.3 m off it): an opening there is out of sight under the surfaces."""
    res = []
    for i, j, t in edges:
        n = max(1, int(np.ceil(np.hypot(*(v[j, :2] - v[i, :2])) / UNDER_SKIRT_STEP_M)))
        s = np.linspace(0.0, 1.0, n + 1)
        pts = v[i, :2] + s[:, None] * (v[j, :2] - v[i, :2])
        ze = v[i, 2] + s * (v[j, 2] - v[i, 2])
        if top:   # the ground one sees beside the wall: caps stop at the surfaces' edge, so look 5 cm off it each side
            d0 = v[j, :2] - v[i, :2]
            n0 = np.array([-d0[1], d0[0]]) / max(np.hypot(*d0), 1e-12) * 0.05
            za, zb = _tri_z_top(slab_t, slab_tree, pts + n0), _tri_z_top(slab_t, slab_tree, pts - n0)
            zs = np.fmax(za, zb)
        else:
            zs = _tri_z_min(slab_t, slab_tree, pts)
        if cover is not None:
            d = v[j, :2] - v[i, :2]
            nx = np.array([-d[1], d[0]]) / max(np.hypot(*d), 1e-12) * 0.3
            hid = np.ones(len(pts), bool)
            for off in (nx, -nx):
                q = pts + off
                qi, _ = cover.query(shapely.points(q[:, 0], q[:, 1]), predicate="intersects")
                c = np.zeros(len(q), bool)
                c[qi] = True
                hid &= c
            zs = np.where(hid, np.nan, zs)
        res.append((s, pts, ze, zs))
    return res


def _tri_z_top(T, tree, P):
    """The highest of the triangles T over each xy of P (the ground one sees), NaN where none."""
    out = np.full(len(P), -np.inf)
    qi, ti = tree.query(shapely.points(P[:, 0], P[:, 1]), predicate="intersects")
    if len(qi):
        A, B, C = T[ti, 0], T[ti, 1], T[ti, 2]
        v0, v1, v2 = B[:, :2] - A[:, :2], C[:, :2] - A[:, :2], P[qi] - A[:, :2]
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        den = np.where(np.abs(den) > 1e-12, den, 1.0)
        l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
        l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
        np.maximum.at(out, qi, (1 - l1 - l2) * A[:, 2] + l1 * B[:, 2] + l2 * C[:, 2])
    out[~np.isfinite(out)] = np.nan
    return out


def _open_caps(rv, rf, ruv, zn, polys, tree):
    """Caps (v, f, uv) at the old slab's height and UVs over the open ground of the slab triangles that went down
    (twinmodel.export.ue.slab_open_caps), or None."""
    cap = slab_open_caps(rv[:, :2], rf, rv[:, 2], zn, polys, tree)
    if cap is None:
        return None
    cv, cf, src, w = cap
    return cv, cf, np.einsum("nk,nkc->nc", w, ruv[rf[src]])


def gap_stats(gaps) -> dict:
    """Openings under the walls in sight (open ground on at least one side): metres of wall with the slab more than
    GAP_REPORT_M under its lower edge, and their area (m2, the opening seen from the side)."""
    length = area = 0.0
    for s, pts, ze, zs in gaps:
        if len(s) < 2:
            continue
        ds = np.hypot(*(pts[-1] - pts[0])) / (len(s) - 1)
        g = np.where(np.isfinite(zs), ze - zs, 0.0)
        mid = 0.5 * (g[1:] + g[:-1])
        open_ = mid > GAP_REPORT_M
        length += float(open_.sum() * ds)
        area += float((mid[open_]).sum() * ds)
    return {"wall_gap_m": round(length, 1), "wall_gap_m2": round(area, 1)}


def _under_skirt(v, f, uv, nrm, edges, gaps):
    """Strips under the walls' lower edges where the lowered slab dips under them between their ends (a 10 m wall
    over 5 m slab cells: the slab sank in the middle and the dark slab showed through the slit, a long seam through
    ZurichHB's lawns after the first cut, net80 2026-12-24): each piece of at most UNDER_SKIRT_PIECE_M goes from the
    edge down to the lowest slab point under it less SKIRT_INTO_SLAB_M, in the wall's own material, its UVs the edge's
    stretched down (the stone band's bottom row)."""
    nv, nf, nuv, nn = [], [], [], []
    for (i, j, t), (s, pts, ze, zs) in zip(edges, gaps):
        if not np.isfinite(zs).any() or not (ze - np.where(np.isfinite(zs), zs, np.inf) > 0.01).any():
            continue
        L = float(np.hypot(*(v[j, :2] - v[i, :2])))
        k = max(1, int(np.ceil(L / UNDER_SKIRT_PIECE_M)))
        cuts = np.linspace(0.0, 1.0, k + 1)
        n_src = nrm[f[t]].mean(0)
        for a, b in zip(cuts[:-1], cuts[1:]):
            m = (s >= a - 1e-9) & (s <= b + 1e-9)
            zz = zs[m][np.isfinite(zs[m])]
            if not len(zz):
                continue
            pa, pb = v[i] + a * (v[j] - v[i]), v[i] + b * (v[j] - v[i])
            zb = float(zz.min()) - SKIRT_INTO_SLAB_M
            if zb > min(pa[2], pb[2]) - 1e-3:
                continue
            ua, ub = uv[i] + a * (uv[j] - uv[i]), uv[i] + b * (uv[j] - uv[i])
            q = np.array([pa, pb, [pb[0], pb[1], zb], [pa[0], pa[1], zb]])
            base = sum(len(x) for x in nv)
            fc = np.array([[0, 1, 2], [0, 2, 3]])
            fn = np.cross(q[1] - q[0], q[2] - q[0])
            if np.dot(fn, n_src) < 0:
                fc = fc[:, ::-1]
            nv.append(q)
            nf.append(fc + base)
            nuv.append(np.array([ua, ub, ub, ua]))
            nn.append(np.tile(n_src / max(np.linalg.norm(n_src), 1e-12), (4, 1)))
    if not nv:
        return None
    return np.concatenate(nv), np.concatenate(nf), np.concatenate(nuv), np.concatenate(nn)


def plan(ue: Path, man: dict, log=print) -> dict:
    """{asset file: (asset, v, f, uv, normals, material)} of the groundplane and riser assets that change, plus stats."""
    under = []
    for a in man["assets"]:
        if a["kind"] in SLAB_UNDER_KINDS and _layer0(a):
            g = read_glb(ue / a["file"])
            fc = g["faces"].astype(np.int64)
            if len(fc):
                under.append(gltf_to_model(g["positions"].astype(float))[fc])
    roadz = RoadMeshZ(np.concatenate(under)) if under else None
    if under:
        cover_polys = shapely.polygons(np.concatenate(under)[:, :, :2])
        cover_polys = cover_polys[shapely.area(cover_polys) > 1e-9]
        cover_tree = shapely.STRtree(cover_polys)
    slabs = [a for a in man["assets"] if a["kind"] == "groundplane" and _layer0(a)]
    pieces, olds = [], []
    for a in slabs:
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        f, uv = g["faces"].astype(np.int64), g["uvs"].astype(float)
        olds.append((a, v, f, uv, g["material"]))
        rv, rf, ruv = refine(v, f, uv)
        pieces.append((tuple(a.get("tile") or (0, 0)), rv, rf, ruv))
    # all assets in one go: a vertex on a tile border takes one height in both tiles (slab_heights keys by xy)
    z_of = {}
    for _, rv, _, _ in pieces:
        for x, y, z in rv:
            z_of[(round(float(x), 3), round(float(y), 3))] = float(z)

    def base(xy):
        return np.array([z_of[(round(float(x), 3), round(float(y), 3))] for x, y in xy])
    zns = slab_heights(_NoDatum(), [(t, rv[:, :2], rf) for t, rv, rf, _ in pieces], roadz, base=base)
    out, n_low, lowest = {}, 0, 0.0
    slab_only, caps_t, n_cap_t, cap_m2 = {}, [], 0, 0.0
    for (a, v0, f0, uv0, mat), (tile, rv, rf, ruv), zn in zip(olds, pieces, zns):
        d = rv[:, 2] - zn
        if (d > LOWER_MIN_M).any():
            nv = np.column_stack([rv[:, :2], zn])
            n_low += int((d > LOWER_MIN_M).sum())
            lowest = max(lowest, float(d.max()))
            cap = _open_caps(rv, rf, ruv, zn, cover_polys, cover_tree) if under else None
            nf, nuv, nvv = rf, ruv, nv
            if cap is not None:
                cv, cf, cuv = cap
                n_cap_t += len(cf)
                d1, d2 = cv[cf[:, 1], :2] - cv[cf[:, 0], :2], cv[cf[:, 2], :2] - cv[cf[:, 0], :2]
                cap_m2 += float(0.5 * np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]).sum())
                caps_t.append(cv[cf])
                nvv, nf, nuv = np.concatenate([nv, cv]), np.concatenate([rf, cf + len(nv)]), np.concatenate([ruv, cuv])
            out[a["file"]] = (a, nvv, nf, nuv, _vertex_normals(nvv, nf), mat)
            slab_only[a["file"]] = (nv, rf)
    # skirts: the layer-0 riser vertices at or under the old slab go SKIRT_INTO_SLAB_M into the new one
    old_t = np.concatenate([v[f] for _, v, f, _, _ in olds]) if olds else np.zeros((0, 3, 3))
    new_t = np.concatenate([nv[rf] for nv, rf in slab_only.values()] +
                           [v[f] for a, v, f, _, _ in olds if a["file"] not in out]) if olds else old_t
    # the ground one sees: the lowered slab, the caps over its open parts and the layer-0 surfaces themselves
    vis_t = np.concatenate([new_t] + caps_t + ([np.concatenate(under)] if under else []))
    tvis = shapely.STRtree(shapely.polygons(vis_t[:, :, :2])) if len(vis_t) else None
    gaps_seen = []
    to = shapely.STRtree(shapely.polygons(old_t[:, :, :2])) if len(old_t) else None
    tn = shapely.STRtree(shapely.polygons(new_t[:, :, :2])) if len(new_t) else None
    n_skirt = n_strip = 0
    cover = roadz.tree if roadz is not None else None
    gaps_old, gaps_new, gaps_fixed = [], [], []
    for a in man["assets"]:
        if a["kind"] != "riser" or not _layer0(a) or to is None:
            continue
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        v_orig = v.copy()
        zo, zn = _tri_z_min(old_t, to, v[:, :2]), _tri_z_min(new_t, tn, v[:, :2])
        # a wall's lower end: the lowest vertex at its xy with a higher one at the same xy (its top)
        key = np.round(v[:, :2], 3)
        _, inv = np.unique(key, axis=0, return_inverse=True)
        inv = inv.ravel()
        lo = np.full(inv.max() + 1, np.inf)
        hi = np.full(inv.max() + 1, -np.inf)
        np.minimum.at(lo, inv, v[:, 2])
        np.maximum.at(hi, inv, v[:, 2])
        bottom = (v[:, 2] <= lo[inv] + 1e-4) & (hi[inv] > lo[inv] + 0.02)
        ok = bottom & np.isfinite(zo) & np.isfinite(zn) & (zn < zo - LOWER_MIN_M)
        # only lower ends that reached the old slab follow it down: a wall that stood above it (a plate edge over open
        # ground) keeps its opening as it was; taken down to the slab it became a 6-8 m block (ZurichHB spot 5)
        ok &= v[:, 2] <= zo + WALL_ON_SLAB_M
        tgt = zn - SKIRT_INTO_SLAB_M
        ok &= v[:, 2] > tgt + LOWER_MIN_M
        f = g["faces"].astype(np.int64)
        edges = _bottom_edges(v, f, bottom)
        gaps_old += _edge_gaps(v_orig, edges, old_t, to, cover=cover)
        if ok.any():
            v = v.copy()
            v[ok, 2] = tgt[ok]
            n_skirt += int(ok.sum())
        # strips only where one would see under the wall: against the ground as seen (caps over the lowered slab);
        # against the bare lowered slab they hung 4-5 m walls over ZurichHB's roads (spot 5, net80 12-24)
        ge = _edge_gaps(v, edges, vis_t, tvis, top=True)
        # ... and strips only where the lowering opened the gap: where the edge stood above the old slab already the
        # opening was there before the swap and stays (a strip there is the same block)
        ge = [(s_, p_, z_, np.where(z_ <= _tri_z_min(old_t, to, p_) + WALL_ON_SLAB_M, zs_, np.nan))
              for (s_, p_, z_, zs_) in ge]
        gaps_new += _edge_gaps(v, edges, new_t, tn, cover=cover)
        uv, nrm = g["uvs"].astype(float), gltf_to_model(g["normals"].astype(float))
        strip = _under_skirt(v, f, uv, nrm, edges, ge)
        if strip is not None:
            sv, sf, suv, sn = strip
            f = np.concatenate([f, sf + len(v)])
            v, uv, nrm = np.concatenate([v, sv]), np.concatenate([uv, suv]), np.concatenate([nrm, sn])
            n_strip += len(sf) // 2
            # check: the same edges against the slab now have the strips under them
            gaps_fixed += [(s_, p_, np.minimum(z_, np.where(np.isfinite(zs_), zs_ + 0.0, z_)), zs_)
                           for (s_, p_, z_, zs_) in ge]
        else:
            gaps_fixed += ge
        if tvis is not None:
            gaps_seen += _edge_gaps(v, edges, vis_t, tvis, cover=cover, top=True)
        if not ok.any() and strip is None:
            continue
        out[a["file"]] = (a, v, f, uv, nrm, g["material"])
    stats = {"slab_assets": sum(1 for a, *_ in out.values() if a["kind"] == "groundplane"),
             "riser_assets": sum(1 for a, *_ in out.values() if a["kind"] == "riser"),
             "slab_vertices_lowered": n_low, "slab_lowered_max_m": round(lowest, 2), "skirt_vertices_lowered": n_skirt,
             "under_wall_strips": n_strip, "wall_gaps_before": gap_stats(gaps_old),
             "wall_gaps_lowered_without_strips": gap_stats(gaps_new), "wall_gaps_after": gap_stats(gaps_fixed),
             "open_ground_caps_m2": round(cap_m2, 1), "open_ground_cap_triangles": n_cap_t,
             "wall_gaps_seen_after": gap_stats(gaps_seen)}
    log(f"slab_lower: {stats}")
    return {"out": out, "stats": stats}


def _backup(ue: Path, rel: str):
    src, dst = ue / rel, ue / BACKUP / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def apply(ue: Path, report: Path | None = None, dry_run: bool = False, log=print) -> dict:
    ue = Path(ue)
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    if man.get("slab_lower"):
        log("slab_lower: already done (%s); --restore first to run it again" % man["slab_lower"].get("time"))
        return {"assets": [], "stats": man["slab_lower"].get("stats", {})}
    p = plan(ue, man, log)
    names = sorted(a["asset"] for a, *_ in p["out"].values())
    if not dry_run and p["out"]:
        _backup(ue, "manifest.json")
        idx = {a["file"]: a for a in man["assets"]}
        for rel, (a, v, f, uv, nrm, mat) in p["out"].items():
            _backup(ue, rel)
            bbox = write_glb(ue / rel, a["asset"], v, nrm, uv, f, mat)
            e = idx[rel]
            e["vertices"], e["triangles"], e["bbox_ue"] = int(len(v)), int(len(f)), bbox
        man["slab_lower"] = {"time": time.strftime("%Y-%m-%d %H:%M"), "stats": p["stats"], "assets": names,
                             "provenance": PROVENANCE}
        mp.write_text(json.dumps(man, indent=1))
    res = {"assets": names, "stats": p["stats"]}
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
    ap.add_argument("--report", type=Path)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    a = ap.parse_args(argv)
    if a.restore:
        print("slab_lower: restored" if restore(a.ue) else "slab_lower: nothing to restore")
        return 0
    res = apply(a.ue, a.report, a.dry_run)
    print(f"slab_lower: {len(res['assets'])} assets to reimport")
    return 0


if __name__ == "__main__":
    sys.exit(main())
