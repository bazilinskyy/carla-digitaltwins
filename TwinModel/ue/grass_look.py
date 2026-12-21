"""The grass blades' look per place (no Unreal): which of CARLA's grass meshes, how tall, how dense, what colour.

ue/twin_grass.py plants them on a twin's lawns; these rules are plain Python so that they are tested outside the
editor. A city lawn is mown: blades 6-14 cm, not CARLA's 30-60 cm meadow clusters, so the meshes are scaled down in
height (SCALE_Z) and less across (a squat tuft keeps its footprint), and several tufts stand at a point when one
scaled tuft covers less than the scatter's cell. The colour follows the lawn's dryness (twin_materials.lawn_dryness:
0.12 for a temperate lawn, 0.45 for a Mediterranean one): a dry summer lawn has straw-coloured and olive blades among
the green, a Dutch one stays green with a few yellow blades. The colours are given relative to the mesh material's
own (CARLA's M_VegetationMaster: AlbedoTint and the per-instance "Color Var Color 01-03"), so the material's
meaning of them does not matter.
"""
from __future__ import annotations

import math

# CARLA 1.0's grass meshes under /Game/Carla/Static/Vegetation/Grass (Nanite, masked two-sided blades). The
# SM_GrassCluster01_* are 16-130 MB meadow patches: never instanced by the ten thousand.
CANDIDATES = tuple(["SM_Grass0%d_%s" % (i, c) for i in range(1, 6) for c in "ABCD"]
                   + ["SM_GrassCluster0%d_%s" % (i, c) for i in (2, 3, 4) for c in "ABCDEF"]
                   + ["SM_SmallGrassv2", "SM_SmallGrassv3"])
H_MIN_CM, H_MAX_CM = 4.0, 150.0      # a usable mesh's height
FOOT_MAX_CM = 300.0                  # ... and its widest extent across
TRIS_MAX = 60000                     # per instance (Nanite, but the masked blades still cost per pixel)
N_MESHES = 6                         # meshes kept: the squattest (widest for their height)
H_CM = (6.0, 14.0)                   # blade height of a mown lawn (each instance its own in this range)
H_DRY_CM = (5.0, 12.0)               # ... of a dry one (thinner, lower)
SQUAT_MAX = 2.5                      # a tuft's height is scaled down at most this much more than its width
PER_POINT_MAX = 4                    # tufts at one scatter point, at most


def pick(info):
    """info: {name: (height cm, widest extent cm, triangles)} of the meshes there are -> the names to plant,
    squattest first (a lawn is low and dense)."""
    ok = [(foot / max(h, 1e-3), name) for name, (h, foot, tris) in info.items()
          if H_MIN_CM <= h <= H_MAX_CM and foot <= FOOT_MAX_CM and tris <= TRIS_MAX]
    return [name for _, name in sorted(ok, reverse=True)[:N_MESHES]]


def heights(dryness):
    """(lo, hi) cm of the blades for a lawn of this dryness."""
    t = min(1.0, max(0.0, (dryness - 0.12) / 0.33))
    return tuple(a + (b - a) * t for a, b in zip(H_CM, H_DRY_CM))


def scales(h_cm, foot_cm, target_h_cm, spacing_m):
    """(scale across, scale up, tufts at the point) for one instance of a mesh h_cm tall and foot_cm wide that should
    stand target_h_cm tall at a scatter point every spacing_m."""
    sz = target_h_cm / h_cm
    want = spacing_m * 100.0 / foot_cm               # across, a tuft as wide as the cell
    sxy = min(max(sz, want), sz * SQUAT_MAX)
    cover = (foot_cm * sxy) / (spacing_m * 100.0)
    n = max(1, min(PER_POINT_MAX, int(math.ceil(1.0 / max(cover, 1e-3) ** 2))))
    return sxy, sz, n


def _lum(c):
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


# hue targets as multipliers on the material's own colour's luminance (linear): straw, olive
STRAW = (1.45, 1.18, 0.55)
OLIVE = (1.12, 1.10, 0.62)


def dry_colour(c, amount, target=STRAW):
    """The material's colour c (r, g, b[, a]) moved by amount (0..1) towards the target hue at its own brightness,
    a little brighter (dry blades are paler)."""
    lum = _lum(c)
    tgt = [lum * k * 1.1 for k in target]
    out = [a + (b - a) * amount for a, b in zip(c[:3], tgt)]
    return tuple(out) + tuple(c[3:])


def colours(dryness, albedo, var):
    """New AlbedoTint and Color Var Color 01-03 for a lawn of this dryness from the material's own (albedo: (r, g, b,
    a); var: three such), and the Random Color Variation Amount: a temperate lawn (0.12) keeps the green with a hint
    of olive in one variation colour; a dry one (0.45) has one straw, one olive and one green variation and a warm
    tint."""
    d = min(1.0, max(0.0, dryness))
    t = min(1.0, d / 0.45)
    tint = dry_colour(albedo, 0.25 * t, OLIVE)
    v1 = dry_colour(var[0], 0.9 * t, STRAW)
    v2 = dry_colour(var[1], 0.35 + 0.45 * t, OLIVE)
    v3 = tuple(var[2])
    amount = 0.35 + 0.45 * t
    return tint, (v1, v2, v3), amount


def bucket(dryness):
    """The name part of the foliage types and materials shared by levels of about this dryness."""
    return "D%02d" % int(round(min(1.0, max(0.0, dryness)) * 20) * 5)


def need_index(keys):
    """{kx: sorted [ky]} of the height buckets that hold grass points (for box_keys)."""
    out = {}
    for kx, ky in keys:
        out.setdefault(kx, []).append(ky)
    return {kx: sorted(set(v)) for kx, v in out.items()}


def box_keys(kx0, kx1, ky0, ky1, index):
    """The needed buckets (index from need_index) within a triangle's bucket box, inclusive. A far-ring ground
    triangle spans kilometres: walking every bucket of its box (round 78: millions per triangle) ran the planting
    commandlets into their 90 min timeout and AmsterdamDam into a MemoryError; this costs one look-up per box column
    plus the needed buckets inside."""
    from bisect import bisect_left, bisect_right
    out = []
    if kx1 - kx0 + 1 <= len(index):
        cols = (kx for kx in range(kx0, kx1 + 1) if kx in index)
    else:
        cols = (kx for kx in index if kx0 <= kx <= kx1)
    for kx in cols:
        kys = index[kx]
        for ky in kys[bisect_left(kys, ky0):bisect_right(kys, ky1)]:
            out.append((kx, ky))
    return out
