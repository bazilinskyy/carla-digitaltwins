"""Building meshes per BUILDING_CELL_M cell, also for assets merged per 250 m tile (shade79, 2026-12-21).

Since shade78 (realbuildings.BUILDING_CELL_M) the real-building meshes are merged per 62.5 m cell, not per 250 m tile:
Lumen gives a mesh at most a dozen surface-cache cards on a voxel grid over its bounds, so the walls of a street
canyon inside a 250-400 m merged mesh had no cards and rendered black. Other steps still write building assets per
tile (the clearance step's ``..._cut_<key>`` closing faces), and every export and baked level made before shade78
has only tile meshes. ``split_export`` splits each building, roof or cut asset that is not per cell yet into the
cells of its tile: each wall or roof polygon (a connected piece of the mesh) goes to the cell of the building whose
footprint is nearest to it (the manifest's ``buildings``), i.e. by the building's centre as realbuildings does, so a
building stays in one mesh. The new assets are named as realbuildings names them (``..._<tx>_<ty>_c<i><j>...``) and
keep every other field of their tile asset (material, texture, kind, tile), plus ``split_from``.

``unsplit`` undoes it (the tile meshes are kept in ``meshes/precell/``); clearance.apply calls it first, so a cut can
be re-run on a split export. tools/split_buildings.py runs it on an export; ue/split_buildings.py swaps the result
into a baked level in place (the level's other content stays).
"""
from __future__ import annotations

import json
import math
import re
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional

import numpy as np

BUILDING_KINDS = ("building", "building_3dbag", "roof")
# <name>_L0_<building|roof>_<tx>_<ty><tail>; a tail starting with _c<i><j> is a cell already
NAME_RE = re.compile(r"^(?P<head>.+_L0_(?:building|roof)_m?\d+_m?\d+)(?P<tail>(?:_.*)?)$")
CELL_TAIL_RE = re.compile(r"^_c\d\d(?:_|$)")
NEAREST_MAX_M = 8.0     # a piece farther than this from every footprint goes to the cell of its own centre
ZERO_AREA_CM2 = 1e-6    # Unreal's mesh build drops triangles of no area (the level's triangle counts lack them)


def cell_m_default() -> float:
    from twinmodel.export import realbuildings
    return float(realbuildings.BUILDING_CELL_M)


def n_cells_for(tile_m: float, cell_m: float) -> int:
    return max(1, int(round(tile_m / cell_m))) if tile_m > 0 and cell_m > 0 else 1


def is_cell_asset(asset: str) -> bool:
    m = NAME_RE.match(asset)
    return bool(m and CELL_TAIL_RE.match(m.group("tail")))


def cell_name(asset: str, cell) -> Optional[str]:
    """The asset name of ``cell`` (i, j) of a tile asset: ``_c<i><j>`` after the tile, as realbuildings writes it."""
    m = NAME_RE.match(asset)
    if not m or CELL_TAIL_RE.match(m.group("tail")):
        return None
    return "%s_c%d%d%s" % (m.group("head"), cell[0], cell[1], m.group("tail"))


def splittable(a: dict) -> bool:
    return a.get("kind") in BUILDING_KINDS and not is_cell_asset(a["asset"]) and NAME_RE.match(a["asset"]) is not None


def _components(faces: np.ndarray, n_vert: int) -> np.ndarray:
    """Connected piece (shared vertex indices) of every face."""
    if not len(faces):
        return np.zeros(0, dtype=np.int64)
    try:
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        f = faces.astype(np.int64)
        rows = np.concatenate([f[:, 0], f[:, 1]])
        cols = np.concatenate([f[:, 1], f[:, 2]])
        g = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_vert, n_vert))
        _, lab = connected_components(g, directed=False)
        return lab[f[:, 0]]
    except ImportError:     # pure numpy union-find
        parent = np.arange(n_vert)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        for a, b, c in faces.tolist():
            ra, rb, rc = find(a), find(b), find(c)
            parent[rb] = ra
            parent[rc] = ra
        return np.array([find(int(v)) for v in faces[:, 0]])


class Centres:
    """Footprint lookup: the centre (model metres) of the building nearest to a point."""

    def __init__(self, man: dict):
        from shapely.geometry import Polygon
        from shapely.strtree import STRtree
        polys, cents = [], []
        for b in man.get("buildings") or ():
            rings = b.get("rings_ue") or ([b["raw_ring_ue"]] if b.get("raw_ring_ue") else None)
            if not rings or len(rings[0]) < 3:
                continue
            try:
                p = Polygon([(x / 100.0, -y / 100.0) for x, y in rings[0]])   # UE cm -> model m (y north)
                if not p.is_valid:
                    p = p.buffer(0)
                if p.is_empty:
                    continue
            except Exception:
                continue
            polys.append(p)
            c = p.centroid
            cents.append((c.x, c.y))
        self.polys = polys
        self.cents = np.array(cents, dtype=np.float64).reshape(-1, 2)
        self.tree = STRtree(polys) if polys else None

    def __call__(self, xy: np.ndarray) -> np.ndarray:
        """Centres for points xy (n, 2); a point with no footprint within NEAREST_MAX_M keeps itself."""
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        out = xy.copy()
        if self.tree is None or not len(xy):
            return out
        import shapely
        pts = shapely.points(xy[:, 0], xy[:, 1])
        idx = self.tree.query_nearest(pts, max_distance=NEAREST_MAX_M, all_matches=False)
        if idx.size:
            out[idx[0]] = self.cents[idx[1]]
        return out


def cells_of(xy: np.ndarray, tile, tile_m: float, n_cells: int) -> np.ndarray:
    """Cell (i, j) per point (realbuildings.cell_of, vectorised): clamped into the tile."""
    size = tile_m / n_cells
    i = np.clip(np.floor((xy[:, 0] - tile[0] * tile_m) / size), 0, n_cells - 1).astype(int)
    j = np.clip(np.floor((xy[:, 1] - tile[1] * tile_m) / size), 0, n_cells - 1).astype(int)
    return np.column_stack([i, j])


def solid_triangles(pos: np.ndarray, faces: np.ndarray) -> int:
    """Triangles with an area (what Unreal keeps of a mesh; pos in model metres)."""
    if not len(faces):
        return 0
    t = np.asarray(pos, dtype=np.float64)[faces] * 100.0
    a = 0.5 * np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1)
    return int((a > ZERO_AREA_CM2).sum())


def split_mesh(pos: np.ndarray, faces: np.ndarray, tile, tile_m: float, n_cells: int,
               centres: Optional[Centres] = None) -> dict:
    """{(i, j): face indices} of a tile mesh (model metres): each connected piece by its building's centre."""
    if not len(faces):
        return {}
    comp = _components(faces, len(pos))
    tc = pos[faces].mean(axis=1)[:, :2]                       # face centroids
    uc, inv = np.unique(comp, return_inverse=True)
    sums = np.zeros((len(uc), 2))
    np.add.at(sums, inv, tc)
    cnt = np.bincount(inv, minlength=len(uc)).astype(np.float64)
    pc = sums / cnt[:, None]                                   # piece centroids
    centre = centres(pc) if centres is not None else pc
    pcell = cells_of(centre, tile, tile_m, n_cells)
    fcell = pcell[inv]
    out = defaultdict(list)
    keys = fcell[:, 0] * 1000 + fcell[:, 1]
    for k in np.unique(keys):
        out[(int(k // 1000), int(k % 1000))] = np.nonzero(keys == k)[0]
    return dict(out)


def split_export(ue_dir, cell_m: Optional[float] = None, *, keep_precell: bool = True,
                 log: Callable = print) -> dict:
    """Split every tile-merged building/roof asset of the export ``ue_dir`` into cells, in place (manifest and
    meshes). Returns stats; the record goes into manifest ``building_cells``."""
    from twinmodel.export.ue import gltf_to_model, read_glb, write_glb
    ue_dir = Path(ue_dir)
    man_path = ue_dir / "manifest.json"
    man = json.loads(man_path.read_text())
    cell_m = float(cell_m or cell_m_default())
    tile_m = float(man.get("tile_m") or 0)
    n_cells = n_cells_for(tile_m, cell_m)
    rec = man.get("building_cells") or {"cell_m": cell_m, "split": {}, "originals": []}
    stats = {"cell_m": cell_m, "n_cells": n_cells, "assets_split": 0, "assets_new": 0, "triangles": 0}
    if n_cells <= 1:
        log("building cells: tile %.0f m <= cell %.1f m, nothing to split" % (tile_m, cell_m))
        return stats
    todo = [a for a in man["assets"] if splittable(a)]
    if not todo:
        log("building cells: every building asset is per cell already")
        return stats
    centres = Centres(man)
    precell = ue_dir / "meshes" / "precell"
    new_assets = []
    for a in man["assets"]:
        if not splittable(a):
            new_assets.append(a)
            continue
        src = ue_dir / a["file"]
        if not src.exists():
            log("building cells: %s has no file %s; kept" % (a["asset"], a["file"]))
            new_assets.append(a)
            continue
        g = read_glb(src)
        pos = gltf_to_model(g["positions"])
        nrm = gltf_to_model(g["normals"])
        uv = np.asarray(g["uvs"], dtype=np.float32)
        faces = np.asarray(g["faces"], dtype=np.int64)
        mat = g["gltf"]["materials"][0]
        color = tuple(mat.get("pbrMetallicRoughness", {}).get("baseColorFactor", [0.5, 0.5, 0.5, 1])[:3])
        tile = tuple(a.get("tile") or (int(math.floor(pos[:, 0].mean() / tile_m)),
                                       int(math.floor(pos[:, 1].mean() / tile_m))))
        parts = split_mesh(pos, faces, tile, tile_m, n_cells, centres)
        children = []
        for cell in sorted(parts):
            fi = parts[cell]
            sub = faces[fi]
            used, remap = np.unique(sub, return_inverse=True)
            asset = cell_name(a["asset"], cell)
            f = "meshes/%s.glb" % asset
            bbox = write_glb(ue_dir / f, asset, pos[used], nrm[used], uv[used], remap.reshape(-1, 3),
                             g["material"], color)
            b = dict(a, file=f, asset=asset, vertices=int(len(used)), triangles=int(len(sub)), bbox_ue=bbox,
                     cell=[int(cell[0]), int(cell[1])], split_from=a["asset"])
            children.append(b)
        if sum(c["triangles"] for c in children) != len(faces):
            raise RuntimeError("split of %s lost triangles" % a["asset"])
        new_assets.extend(children)
        rec["split"][a["asset"]] = [c["asset"] for c in children]
        rec["originals"].append(dict(a, triangles_solid=solid_triangles(pos, faces)))
        if keep_precell:
            precell.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(precell / src.name))
        else:
            src.unlink()
        stats["assets_split"] += 1
        stats["assets_new"] += len(children)
        stats["triangles"] += int(len(faces))
    man["assets"] = new_assets
    man["building_cells"] = rec
    man.setdefault("stats", {})["building_cells"] = {"cell_m": cell_m, "split": len(rec["split"]),
                                                     "assets": sum(len(v) for v in rec["split"].values())}
    man_path.write_text(json.dumps(man, indent=1))
    log("building cells (%.1f m): %d tile assets -> %d cell assets, %d triangles" % (
        cell_m, stats["assets_split"], stats["assets_new"], stats["triangles"]))
    return stats


def unsplit(ue_dir, man: dict) -> bool:
    """Undo split_export on the manifest dict ``man`` (not written) and the meshes: the tile assets back from
    meshes/precell/, the cell assets removed. Returns True when there was a split."""
    rec = man.get("building_cells")
    if not rec or not rec.get("split"):
        return False
    ue_dir = Path(ue_dir)
    gone = {c for v in rec["split"].values() for c in v}
    keep = []
    for a in man["assets"]:
        if a["asset"] in gone:
            (ue_dir / a["file"]).unlink(missing_ok=True)
        else:
            keep.append(a)
    for a in rec.get("originals", ()):
        src = ue_dir / "meshes" / "precell" / Path(a["file"]).name
        if src.exists():
            shutil.move(str(src), str(ue_dir / a["file"]))
        keep.append(a)
    man["assets"] = keep
    man.pop("building_cells", None)
    man.get("stats", {}).pop("building_cells", None)
    return True
