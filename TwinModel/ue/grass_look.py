"""The grass blades' look per place (no Unreal): which of CARLA's grass meshes, how tall, how dense, what colour.

ue/twin_grass.py plants them on a twin's lawns; these rules are plain Python so that they are tested outside the
editor. A city lawn is mown: a carpet of fine blades 5-9 cm tall (CARLA's SM_SmallGrass patches, scaled down) with a
few longer tufts, never CARLA's meadow clusters with seed heads (round 78 squashed those to 6-14 cm: orange-brown
clumps on TU/e's green lawn, fix79 2026-12-21). The blades take the colour of the lawn they stand on: the level's
lawn master (ue/twin_lawn.py) is drawn from two measured grass maps, so its mean albedo is computed here
(lawn_albedo) and the blade material (twin_grass.blade_master) gets per-channel gains that bring its texture's mean
to it, with a second, slightly more olive colour (straw on a dry lawn) and a small brightness spread per instance.
"""
from __future__ import annotations

import math

# CARLA 1.0's grass meshes under /Game/Carla/Static/Vegetation/Grass (Nanite, masked two-sided blades). The
# SM_GrassCluster01_* are 16-130 MB meadow patches: never instanced by the ten thousand.
CANDIDATES = tuple(["SM_Grass0%d_%s" % (i, c) for i in range(1, 6) for c in "ABCD"]
                   + ["SM_GrassCluster0%d_%s" % (i, c) for i in (2, 3, 4) for c in "ABCDEF"]
                   + ["SM_SmallGrassv2", "SM_SmallGrassv3"])
H_MIN_CM, H_MAX_CM = 4.0, 150.0      # a usable mesh's height (fallback rule)
FOOT_MAX_CM = 300.0                  # ... and its widest extent across
TRIS_MAX = 60000                     # per instance (Nanite, but the masked blades still cost per pixel)
N_MESHES = 6                         # meshes kept by the fallback rule: the squattest (widest for their height)
# Round 79: a mown lawn is a carpet of fine low blades with a few longer tufts, not meadow clusters. Round 78 planted
# the squattest meshes, which were SM_GrassCluster03_* (92 cm meadow clusters with straw seed heads, material
# MI_GrassSeeds05 / MI_Grass05 whose colour variations are olive and orange) squashed to 6-14 cm: orange-brown clumps
# on TU/e's green lawn. Now: the carpet from SM_SmallGrassv2/v3 (11 cm patches of fine blades, 1 m across, a plain
# green gradient texture), a share of single clumps (SM_Grass02_B/C, SM_Grass03_A: 14-18 cm, 64-73 triangles), and
# never a mesh with a seed-head material.
LAWN_MESHES = ("SM_SmallGrassv2", "SM_SmallGrassv3")
TUFT_MESHES = ("SM_Grass02_B", "SM_Grass02_C", "SM_Grass03_A")
NO_MATERIALS = ("Seed",)             # material names that mark a meadow mesh (seed heads)
H_CM = (5.0, 9.0)                    # carpet height of a mown lawn (each instance its own in this range)
H_DRY_CM = (4.0, 8.0)                # ... of a dry one (thinner, lower)
TUFT_H_CM = (9.0, 15.0)              # the longer tufts a lawn has between mowings
TUFT_SHARE = 0.08                    # of the scatter points that get one tuft besides the carpet
SQUAT_MAX = 1.6                      # a patch's height is scaled down at most this much more than its width
PER_POINT_MAX = 4                    # carpet patches at one scatter point, at most
# What the blades take part in, and where they are culled (grassfps80, 2026-12-22). grass79's carpet is ~1 M instances
# on TU/e (1,077,424) and EhvCentre (967,761). With the foliage types' defaults every instance was also in the hardware
# ray tracing scene (Lumen HWRT, reflections), Lumen's surface cache and HLODs, and evaluated world position offset,
# whatever its distance. A 5-9 cm blade adds nothing there that the lawn texture under it does not give, so the blades
# take part only in the main view, up to cull_end_cm (Nanite instance draw distance; Nanite does not fade, so
# cull_start_cm only matters for a non-Nanite fallback), with no shadow and no world position offset (the blade
# material has no wind). density_scaling / cull_scaling let a lower scalability (foliage.DensityScale,
# foliage.CullDistanceScale) thin or shorten the blades; at Epic both scales are 1 and nothing changes.
LOD = {"cull_start_cm": 2200, "cull_end_cm": 3500, "shadow": False, "ray_tracing": False, "distance_field": False,
       "lumen": False, "wpo": False, "wpo_off_cm": 0, "hlod": False, "density_scaling": True, "cull_scaling": True}


def lod_props(lod=None, kind="component"):
    """[(Unreal property, value)] that set LOD on a planted grass component (kind "component": UPrimitiveComponent /
    UInstancedStaticMeshComponent) or on a FoliageType (kind "foliage_type": the cull distances are one Int32Interval
    there, given as the tuple (start, end) cm; HLOD and reflections have their own names)."""
    lod = LOD if lod is None else lod
    start, end = int(lod["cull_start_cm"]), int(lod["cull_end_cm"])
    if not 0 <= start <= end:
        raise ValueError("cull distances %s-%s cm" % (start, end))
    out = [("cast_shadow", bool(lod["shadow"])),
           ("affect_distance_field_lighting", bool(lod["distance_field"])),
           ("affect_dynamic_indirect_lighting", bool(lod["lumen"])),
           ("visible_in_ray_tracing", bool(lod["ray_tracing"])),
           ("evaluate_world_position_offset", bool(lod["wpo"])),
           ("world_position_offset_disable_distance", int(lod["wpo_off_cm"]))]
    if kind == "foliage_type":
        return out + [("visible_in_reflections", bool(lod["ray_tracing"])), ("include_in_hlod", bool(lod["hlod"])),
                      ("enable_density_scaling", bool(lod.get("density_scaling", True))),
                      ("enable_cull_distance_scaling", bool(lod.get("cull_scaling", True))),
                      ("cull_distance", (start, end))]
    if kind == "component":
        return out + [("visible_in_reflection_captures", bool(lod["ray_tracing"])),
                      ("instance_start_cull_distance", start), ("instance_end_cull_distance", end)]
    raise ValueError(kind)


def lod_text(lod=None):
    """One line for the logs."""
    lod = LOD if lod is None else lod
    off = [k for k in ("shadow", "ray_tracing", "distance_field", "lumen", "wpo", "hlod") if not lod.get(k)]
    on = [k for k in ("shadow", "ray_tracing", "distance_field", "lumen", "wpo", "hlod") if lod.get(k)]
    return "culled %.0f-%.0f m; off: %s%s" % (lod["cull_start_cm"] / 100.0, lod["cull_end_cm"] / 100.0,
                                             ", ".join(off) or "-", ("; on: " + ", ".join(on)) if on else "")


def _usable(name, entry):
    mats = entry[3] if len(entry) > 3 else ()
    return not any(k.lower() in (m or "").lower() for m in mats for k in NO_MATERIALS)


def pick(info):
    """info: {name: (height cm, widest extent cm, triangles[, material names])} of the meshes there are -> (carpet,
    tufts): the names to plant at every point and the longer tufts. The carpet is LAWN_MESHES where they exist, else
    the squattest usable meshes (a lawn is low and dense); meshes with a seed-head material never."""
    ok = {n: e for n, e in info.items() if _usable(n, e)}
    carpet = [n for n in LAWN_MESHES if n in ok]
    if not carpet:
        sq = [(e[1] / max(e[0], 1e-3), n) for n, e in ok.items()
              if H_MIN_CM <= e[0] <= H_MAX_CM and e[1] <= FOOT_MAX_CM and e[2] <= TRIS_MAX]
        carpet = [n for _, n in sorted(sq, reverse=True)[:N_MESHES]]
    tufts = [n for n in TUFT_MESHES if n in ok and n not in carpet]
    return carpet, tufts


def heights(dryness):
    """(lo, hi) cm of the carpet for a lawn of this dryness."""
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
# The lawn the blades stand on (ue/twin_lawn.py's M_TwinLawn, round 77-78 look): the blades take its mean grass
# colour, so that they read as more of the same lawn up close, not as clumps of another plant on it. Means of the
# ambientCG CC0 maps' linear albedo (tools/fetch_lawn_textures.py; measured 2026-12-21 on the 2K jpgs):
GRASS_A_MEAN = (0.1294, 0.1635, 0.0353)     # Grass004 (the first grass)
GRASS_B_MEAN = (0.0613, 0.1104, 0.0229)     # Grass001 (the darker, denser second grass)
BASE_TINT = (0.82, 0.92, 1.05)              # twinmodel.export.lawn.BASE_TINT (display), raised to GAMMA in the mask
GAMMA = 2.2                                 # twinmodel.export.lawn.GAMMA
LAWN_STRAW = (1.3, 1.05, 0.5)               # ue/twin_lawn.py's dry-patch multiplier
DESAT_W = (0.3, 0.59, 0.11)                 # Unreal's Desaturation luminance factors
LAWN_DEFAULTS = {"Lawn Value": 0.72, "Lawn Saturation": 1.1, "Grass B Share": 0.45, "Lawn Dryness": 0.12}


def _ramp_mean(threshold, width):
    """Mean of saturate((u - threshold) / width) for u uniform on [0, 1] (the master's macro-noise blends)."""
    if threshold >= 1.0:
        return 0.0
    if threshold + width <= 1.0:
        return width / 2.0 + (1.0 - threshold - width)
    return (1.0 - threshold) ** 2 / (2.0 * width)


def lawn_albedo(lawn=None):
    """Mean linear albedo (r, g, b) of a level's lawn grass from its master's scalars (LAWN_DEFAULTS keys): the two
    grasses mixed by Grass B Share, the mask's base tint, the dry patches' straw, then Lawn Saturation and Lawn Value,
    as ue/twin_lawn.py draws them (the per-tile brightness tint and the macro brightness average 1)."""
    lw = dict(LAWN_DEFAULTS)
    lw.update(lawn or {})
    w = _ramp_mean(1.0 - lw["Grass B Share"], 0.25)
    tint = [t ** GAMMA for t in BASE_TINT]
    c = [(a * (1 - w) + b * w) * t for a, b, t in zip(GRASS_A_MEAN, GRASS_B_MEAN, tint)]
    dry = _ramp_mean(1.0 - lw["Lawn Dryness"], 1.0 / 3.0)
    c = [x * (1 + dry * (k - 1)) for x, k in zip(c, LAWN_STRAW)]
    lum = sum(x * k for x, k in zip(c, DESAT_W))
    f = 1.0 - lw["Lawn Saturation"]
    return tuple((x + (lum - x) * f) * lw["Lawn Value"] for x in c)


# The blades' own material (twin_grass.blade_master: a plain two-sided foliage material, not CARLA's
# M_VegetationMaster, whose graph runs through material attributes and whose colour variations brought the orange):
# BaseColor = the mesh's albedo texture x a per-channel gain, lerped between two gains by each instance's random
# number, times 1 +- BLADE_VAR. The gains bring the texture's mean (over its opaque texels) to the lawn's colour.
# Linear means measured on the textures CARLA ships (2026-12-21, opaque texels only):
TEX_MEANS = {"T_SmallGrass_d": (0.1013, 0.2752, 0.0505), "T_grass_d": (0.1548, 0.1512, 0.0364),
             "T_Grass_01_d": (0.3128, 0.326, 0.1246)}
TEX_MEAN_DEFAULT = (0.2, 0.25, 0.08)
BLADE_GAIN = 1.3                     # the blades' mean albedo / the lawn's: upright blades catch less sun than the flat lawn;
                                     # 1.3 renders them within 10 % of the lawn's brightness at its hue (TU/e trial, 2026-12-21)
BLADE_VAR = 0.15                     # instance brightness spread (+-)
OLIVE_SHIFT = (1.12, 1.0, 0.8)       # the second colour: a little more olive (a lawn is never one green)
OLIVE_DRY = (1.3, 1.05, 0.55)        # ... towards straw on a dry lawn (twin_lawn's dry-patch multiplier)
TUFT_TINT = (1.08, 1.04, 0.92)       # the longer tufts: a touch paler and yellower than the mown carpet


def blade_colours(lawn=None, tex_mean=None, tuft=False):
    """(gain A, gain B, variation) for a blade material: linear per-channel multipliers of the albedo texture whose
    mean is tex_mean, so that the blades' mean colour is the lawn's (lawn_albedo) times BLADE_GAIN; B is the more
    olive colour (straw on a dry lawn)."""
    lw = dict(LAWN_DEFAULTS)
    lw.update(lawn or {})
    tm = tex_mean or TEX_MEAN_DEFAULT
    c0 = [x * BLADE_GAIN for x in lawn_albedo(lw)]
    if tuft:
        c0 = [x * k for x, k in zip(c0, TUFT_TINT)]
    t = min(1.0, max(0.0, (lw["Lawn Dryness"] - 0.12) / 0.33))
    shift = [a + (b - a) * t for a, b in zip(OLIVE_SHIFT, OLIVE_DRY)]
    c1 = [x * k for x, k in zip(c0, shift)]
    ga = tuple(x / max(m, 1e-3) for x, m in zip(c0, tm))
    gb = tuple(x / max(m, 1e-3) for x, m in zip(c1, tm))
    return ga, gb, BLADE_VAR


def bucket(dryness):
    """The name part of the foliage types and materials shared by levels of about this dryness."""
    return "D%02d" % int(round(min(1.0, max(0.0, dryness)) * 20) * 5)


GROUND_KINDS = ("ground", "groundplane", "verge")   # the export's kinds a lawn lies on (twinmodel.export.ue)


def is_ground_mesh(name):
    """True for a level's lawn surface meshes: kind ``ground`` (open lots, courtyard mouths), ``groundplane`` (the
    slab under everything: gardens, parks, block interiors) and ``verge`` (grass strips along a street, at kerb
    height, drawn with the lawn material too), also their red cycle-path pieces (``_cy``). Until round 79 only
    ``_ground_`` counted, so lawns on the slab (EhvCentre: 42 % of the points, its park) got no blades or a ground
    plate's height 10 m away (the slab lies 0.35 m lower: blades in the air), and NycMidtown's verges (92 % of its
    points) none.
    Far-ring tiles (``_FR_``) are left out: kilometre triangles beyond the playable area, never near a camera."""
    if "_FR_" in name:
        return False
    return any("_%s_" % k in name for k in GROUND_KINDS)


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
