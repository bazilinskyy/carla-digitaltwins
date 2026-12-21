"""Where a twin's lawns get grass blades (realism round 77, look77): points on the lawn masks for ue/twin_grass.py.

    python tools/grass_scatter.py EXPORT/ue --out grass_<Name>.json [--spacing 0.5] [--band 14] [--masks DIR]

Seen from the street a lawn is blades, not a flat texture: the texture alone (twin_lawn.py's look) has no
silhouette, no parallax and no grass against a kerb. ue/twin_grass.py plants CARLA's own grass clusters as foliage
(instanced, culled beyond ~35 m) at the points this writes. Only where the lawn is sure (mask >= MASK_MIN), off its
edge by EDGE_M (kerbs, paving and paths stay clear; the material's worn edge shows there), and within BAND_M of a
lawn edge: cameras stand on roads, pavements and paths, so the inner part of a big park, never seen from closer
than BAND_M, gets none (TU/e's lawns would otherwise need millions). A jittered grid at SPACING_M, seeded per tile
(the same points every run).

Only where the level has lawn ground to stand on (round 79, plantable()): over the export's lawn surfaces (kinds
ground, groundplane and verge, the ones ue/twin_grass.py takes its heights from) and under no other surface at or
below street level (a road, pavement, kerb, island, quay, water or building). The lawn masks cover whole tiles: on the
Dutch twins 26-28 % of round 78's points lay past the slab's 50 m apron, where the level has no ground, and up to
5 % under a pavement or road mesh (SalamancaPlaza). Elevated decks (layer >= 1) do not hide the lawn under them.
--masks DIR: lawn masks that replaced the export's in the level (tools/ground_green.py, ue/twin_ground_retile.py:
SalamancaPlaza, NycMidtown, ZurichHB in round 78), by file name; tiles without a file there keep the export's.

Coordinates: UE centimetres (x east, y south: ue = (x, -y) * 100 of the export's metric model), tile [tx, ty] covering
model x in [tx, tx+1) x tile_m and y in [ty, ty+1) x tile_m, mask row 0 north (twinmodel.export.lawn.pack).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

MASK_MIN = 0.8
EDGE_M = 0.4
BAND_M = 14.0
SPACING_M = 0.5
MAX_POINTS = 1000000    # per level: a campus of lawns (TU/e: 2.5 M at BAND_M) gets a narrower band instead. Round 78
                        # had 400,000: TU/e and EhvCentre got a 4 m band at 0.86-1.04 m spacing, sparse tufts that read
                        # as clumps; the blades cost at most ~2 fps there (fix79, 500 k tufts), so density stays honest
BAND_MIN_M = 3.0


GROUND_KINDS = ("ground", "groundplane", "verge")     # the lawn surfaces (ue/grass_look.GROUND_KINDS)
OPEN_KINDS = ("marking",)        # painted on a road: never over a lawn by themselves, and no cover of their own


def _covers(kind: str, layer) -> bool:
    """A surface that hides the ground under it (at or below street level)."""
    try:
        if int(layer) >= 1:
            return False
    except (TypeError, ValueError):
        pass
    return kind not in GROUND_KINDS and not any(kind.startswith(k) for k in OPEN_KINDS)


def plantable(ue_dir: Path, man: dict, shapes: dict) -> dict:
    """{tile key: bool HxW (row 0 north)} where a lawn can get blades: a ground or groundplane triangle over the pixel
    centre and no covering surface (_covers) over it. shapes: {key: (tx, ty, h, w)} of the lawn masks."""
    from PIL import Image, ImageDraw

    from twinmodel.export.ue import gltf_to_model, read_glb
    tile_m = float(man["tile_m"])
    boxes = {k: (tx * tile_m, ty * tile_m, (tx + 1) * tile_m, (ty + 1) * tile_m) for k, (tx, ty, _, _) in shapes.items()}
    ims = {k: Image.new("L", (w, h), 0) for k, (_, _, h, w) in shapes.items()}
    draws = {k: ImageDraw.Draw(im) for k, im in ims.items()}
    # ground first, covers on top
    assets = [a for a in man["assets"] if a["kind"] in GROUND_KINDS and "_FR_" not in a["asset"]]
    assets += [a for a in man["assets"] if _covers(a["kind"], a.get("layer", 0)) and "_FR_" not in a["asset"]]
    for a in assets:
        bb = a.get("bbox_ue") or {}
        if bb:      # UE cm (x east, y south) -> model m
            ax0, ax1 = bb["min"][0] / 100.0, bb["max"][0] / 100.0
            ay0, ay1 = -bb["max"][1] / 100.0, -bb["min"][1] / 100.0
            hit = [k for k, (x0, y0, x1, y1) in boxes.items() if ax1 >= x0 and ax0 <= x1 and ay1 >= y0 and ay0 <= y1]
        else:
            hit = list(boxes)
        if not hit or not (ue_dir / a["file"]).exists():
            continue
        g = read_glb(ue_dir / a["file"])
        f = g["faces"].astype(np.int64)
        if not len(f):
            continue
        t = gltf_to_model(g["positions"].astype(float))[f][:, :, :2]
        fill = 255 if a["kind"] in GROUND_KINDS else 0
        for k in hit:
            tx, ty, h, w = shapes[k]
            x0, y0, x1, y1 = boxes[k]
            px = tile_m / w
            m = ((t[:, :, 0].max(1) >= x0) & (t[:, :, 0].min(1) <= x1)
                 & (t[:, :, 1].max(1) >= y0) & (t[:, :, 1].min(1) <= y1))
            if not m.any():
                continue
            q = np.stack([(t[m, :, 0] - x0) / px, (y1 - t[m, :, 1]) / (tile_m / h)], -1) - 0.5
            d = draws[k]
            for tri in q:
                d.polygon([tuple(p) for p in tri], fill=fill)
    return {k: np.asarray(im) > 127 for k, im in ims.items()}


def tile_points(mask: np.ndarray, tile_xy, tile_m: float, spacing=SPACING_M, band=BAND_M, edge=EDGE_M,
                seed=0, ground=None) -> np.ndarray:
    """(N, 2) float32 UE cm of the grass points of one tile's lawn mask (HxW 0..1, row 0 north); ground: bool HxW
    where the level has lawn ground (plantable()), None for everywhere."""
    h, w = mask.shape
    px = tile_m / w
    sure = mask >= MASK_MIN
    if ground is not None:
        sure &= ground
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


def scatter(ue_dir: Path, spacing=SPACING_M, band=BAND_M, edge=EDGE_M, max_points=MAX_POINTS, masks_dir=None,
            surfaces=True) -> dict:
    """Points of every lawn tile; over max_points the band narrows (to BAND_MIN_M), then the spacing widens, so the
    level's foliage stays bounded (the blades matter up close: farther in, the lawn texture is enough)."""
    from PIL import Image
    man = json.loads((ue_dir / "manifest.json").read_text())
    tile_m = float(man["tile_m"])
    masks, replaced = [], 0
    for key, entry in sorted(man.get("textures", {}).items()):
        if not (key.startswith("ground_") and entry.get("lawn")):
            continue
        p = ue_dir / entry["lawn"]
        if masks_dir is not None and (Path(masks_dir) / p.name).exists():
            p = Path(masks_dir) / p.name
            replaced += 1
        if not p.exists():
            continue
        tx, ty = (int(v) for v in key[len("ground_"):].split("_"))
        masks.append((key, tx, ty, np.asarray(Image.open(p).convert("RGBA"))[..., 3].astype(np.float32) / 255.0))
    ground = {}
    if surfaces and masks:
        ground = plantable(ue_dir, man, {k: (tx, ty) + a.shape for k, tx, ty, a in masks})
    lawn_px = sum(int((a >= MASK_MIN).sum()) for _, _, _, a in masks)
    ground_px = sum(int(((a >= MASK_MIN) & ground[k]).sum()) for k, _, _, a in masks) if ground else lawn_px
    while True:
        tiles, total = {}, 0
        for key, tx, ty, a in masks:
            pts = tile_points(a, (tx, ty), tile_m, spacing, band, edge, seed=(tx * 7919 + ty * 104729) & 0xFFFFFFFF,
                              ground=ground.get(key))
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
            "edge_m": edge, "points": total, "masks_replaced": replaced,
            "lawn_on_ground": round(ground_px / lawn_px, 4) if lawn_px else 0.0, "tiles": tiles}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue_dir")
    ap.add_argument("--out", required=True)
    ap.add_argument("--spacing", type=float, default=SPACING_M)
    ap.add_argument("--band", type=float, default=BAND_M)
    ap.add_argument("--edge", type=float, default=EDGE_M)
    ap.add_argument("--max-points", type=int, default=MAX_POINTS, help="0: no limit")
    ap.add_argument("--masks", default=None, help="lawn masks that replaced the export's in the level (by file name)")
    ap.add_argument("--all-surfaces", action="store_true", help="points on the whole mask, ground or not (round 78)")
    a = ap.parse_args(argv)
    res = scatter(Path(a.ue_dir), a.spacing, a.band, a.edge, a.max_points, a.masks, not a.all_surfaces)
    Path(a.out).write_text(json.dumps(res, separators=(",", ":")))
    print("%s: %d grass points on %d tiles (band %.1f m, spacing %.2f m; %.1f %% of the lawn mask over the level's "
          "ground; %d masks from --masks)" % (res["name"], res["points"], len(res["tiles"]), res["band_m"],
                                              res["spacing_m"], 100 * res["lawn_on_ground"], res["masks_replaced"]))


if __name__ == "__main__":
    main()
