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
  xy with a higher one there) reach SKIRT_INTO_SLAB_M into the slab where it was lowered, so no slit opens under a
  pavement's edge.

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
from twinmodel.export.ue import (GROUND_PLANE_DROP, SKIRT_INTO_SLAB_M, SLAB_FINE_GRID, SLAB_UNDER_KINDS,  # noqa: E402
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
    for (a, v0, f0, uv0, mat), (tile, rv, rf, ruv), zn in zip(olds, pieces, zns):
        d = rv[:, 2] - zn
        if (d > LOWER_MIN_M).any():
            nv = np.column_stack([rv[:, :2], zn])
            n_low += int((d > LOWER_MIN_M).sum())
            lowest = max(lowest, float(d.max()))
            out[a["file"]] = (a, nv, rf, ruv, _vertex_normals(nv, rf), mat)
    # skirts: the layer-0 riser vertices at or under the old slab go SKIRT_INTO_SLAB_M into the new one
    old_t = np.concatenate([v[f] for _, v, f, _, _ in olds]) if olds else np.zeros((0, 3, 3))
    new_t = np.concatenate([nv[rf] for _, nv, rf, *_ in out.values()] +
                           [v[f] for a, v, f, _, _ in olds if a["file"] not in out]) if olds else old_t
    to = shapely.STRtree(shapely.polygons(old_t[:, :, :2])) if len(old_t) else None
    tn = shapely.STRtree(shapely.polygons(new_t[:, :, :2])) if len(new_t) else None
    n_skirt = 0
    for a in man["assets"]:
        if a["kind"] != "riser" or not _layer0(a) or to is None:
            continue
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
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
        tgt = zn - SKIRT_INTO_SLAB_M
        ok &= v[:, 2] > tgt + LOWER_MIN_M
        if not ok.any():
            continue
        v = v.copy()
        v[ok, 2] = tgt[ok]
        n_skirt += int(ok.sum())
        f = g["faces"].astype(np.int64)
        out[a["file"]] = (a, v, f, g["uvs"].astype(float), gltf_to_model(g["normals"].astype(float)), g["material"])
    stats = {"slab_assets": sum(1 for a, *_ in out.values() if a["kind"] == "groundplane"),
             "riser_assets": sum(1 for a, *_ in out.values() if a["kind"] == "riser"),
             "slab_vertices_lowered": n_low, "slab_lowered_max_m": round(lowest, 2), "skirt_vertices_lowered": n_skirt}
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
