"""Where a twin's lawns get grass blades (realism round 77, look77): points on the lawn masks for ue/twin_grass.py.

    python tools/grass_scatter.py EXPORT/ue --out grass_<Name>.json [--spacing 0.5] [--band 14]

Seen from the street a lawn is blades, not a flat texture: the texture alone (twin_lawn.py's look) has no
silhouette, no parallax and no grass against a kerb. ue/twin_grass.py plants CARLA's own grass clusters as foliage
(instanced, culled beyond ~35 m) at the points this writes. Only where the lawn is sure (mask >= MASK_MIN), off its
edge by EDGE_M (kerbs, paving and paths stay clear; the material's worn edge shows there), and within BAND_M of a
lawn edge: cameras stand on roads, pavements and paths, so the inner part of a big park, never seen from closer
than BAND_M, gets none (TU/e's lawns would otherwise need millions). A jittered grid at SPACING_M, seeded per tile
(the same points every run).

Coordinates: UE centimetres (x east, y south: ue = (x, -y) * 100 of the export's metric model), tile [tx, ty] covering
model x in [tx, tx+1) x tile_m and y in [ty, ty+1) x tile_m, mask row 0 north (twinmodel.export.lawn.pack).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

MASK_MIN = 0.8
EDGE_M = 0.4
BAND_M = 14.0
SPACING_M = 0.5
MAX_POINTS = 400000     # per level: a campus of lawns (TU/e: 2.5 M at BAND_M) gets a narrower band instead
BAND_MIN_M = 4.0


def tile_points(mask: np.ndarray, tile_xy, tile_m: float, spacing=SPACING_M, band=BAND_M, edge=EDGE_M,
                seed=0) -> np.ndarray:
    """(N, 2) float32 UE cm of the grass points of one tile's lawn mask (HxW 0..1, row 0 north)."""
    h, w = mask.shape
    px = tile_m / w
    sure = mask >= MASK_MIN
    if not sure.any():
        return np.zeros((0, 2), np.float32)
    dist = ndimage.distance_transform_edt(sure) * px          # metres to the nearest non-lawn pixel
    keep = (dist >= edge) & (dist <= band)
    n = int(round(tile_m / spacing))
    rng = np.random.default_rng(seed)
    g = (np.arange(n) + 0.5) * spacing
    gx, gy = np.meshgrid(g, g)                                # metres from the tile's west / north edge
    gx = gx + rng.uniform(-0.45, 0.45, gx.shape) * spacing
    gy = gy + rng.uniform(-0.45, 0.45, gy.shape) * spacing
    c = np.clip((gx / px).astype(int), 0, w - 1)
    r = np.clip((gy / px).astype(int), 0, h - 1)
    ok = keep[r, c]
    tx, ty = tile_xy
    mx = tx * tile_m + gx[ok]
    my = (ty + 1) * tile_m - gy[ok]
    return np.stack([mx * 100.0, -my * 100.0], -1).astype(np.float32)


def scatter(ue_dir: Path, spacing=SPACING_M, band=BAND_M, edge=EDGE_M, max_points=MAX_POINTS) -> dict:
    """Points of every lawn tile; over max_points the band narrows (to BAND_MIN_M), then the spacing widens, so the
    level's foliage stays bounded (the blades matter up close: farther in, the lawn texture is enough)."""
    from PIL import Image
    man = json.loads((ue_dir / "manifest.json").read_text())
    tile_m = float(man["tile_m"])
    masks = []
    for key, entry in sorted(man.get("textures", {}).items()):
        if not (key.startswith("ground_") and entry.get("lawn")):
            continue
        p = ue_dir / entry["lawn"]
        if not p.exists():
            continue
        tx, ty = (int(v) for v in key[len("ground_"):].split("_"))
        masks.append((key, tx, ty, np.asarray(Image.open(p).convert("RGBA"))[..., 3].astype(np.float32) / 255.0))
    while True:
        tiles, total = {}, 0
        for key, tx, ty, a in masks:
            pts = tile_points(a, (tx, ty), tile_m, spacing, band, edge, seed=(tx * 7919 + ty * 104729) & 0xFFFFFFFF)
            if len(pts):
                tiles[key] = np.round(pts).astype(int).tolist()
                total += len(pts)
        if not max_points or total <= max_points:
            break
        if band > BAND_MIN_M:
            band = max(BAND_MIN_M, band * 0.75)
        else:
            spacing *= 1.2
    return {"name": man["name"], "tile_m": tile_m, "spacing_m": round(spacing, 3), "band_m": round(band, 2),
            "edge_m": edge, "points": total, "tiles": tiles}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, default=SPACING_M)
    ap.add_argument("--band", type=float, default=BAND_M)
    ap.add_argument("--edge", type=float, default=EDGE_M)
    ap.add_argument("--max-points", type=int, default=MAX_POINTS, help="0: no limit")
    a = ap.parse_args(argv)
    res = scatter(Path(a.ue_dir), a.spacing, a.band, a.edge, a.max_points)
    Path(a.out).write_text(json.dumps(res, separators=(",", ":")))
    print("%s: %d grass points on %d tiles (band %.1f m, spacing %.2f m)" % (
        res["name"], res["points"], len(res["tiles"]), res["band_m"], res["spacing_m"]))


if __name__ == "__main__":
    main()
