"""Aerial-photo ground textures for a twin's ground tiles (tools/ground_photo.py).

The ground of a twin (kind ``ground``: open lots and courtyard mouths; kind ``groundplane``: the slab
under everything, seen in block interiors, gardens and the apron) gets one texture per World
Partition tile, cut from the aerial photo like the 3DBAG roofs are (facades.ortho_tile/roof_uv).
Roads, sidewalks and markings keep CARLA's materials.

An aerial photo has things baked in that a 3D scene draws itself. Two are handled here:
  * trees, cars on lots, bus shelters and the like (anything standing on the ground): the scenery
    places real trees at the same spots, so their crowns would be painted on the ground under the
    3D trees. Pixels where the surface model stands TREE_MIN_H above the terrain (AHN DSM minus
    DTM in the Netherlands) and outside the building footprints are replaced by the ground around
    them (pull-push fill, plus grain with the photo's own fine-detail strength);
  * cast shadows: the photo's shadows fall in another direction than the simulator's sun. Dark
    pixels (well under the tile's median brightness) are brightened towards the sunlit ground with a
    soft edge: by one gain for all channels (the medians' brightness ratio, at most SHADOW_MAX_GAIN)
    and only SHADOW_CHROMA of the medians' colour difference. Until 2026-11-29 each channel had its
    own gain (up to 2.6x): a shadow's skylit blue came out warm beige and its greens teal, and dark
    surfaces that were never shadows (rail ballast, dark asphalt) were lifted with them, so on
    EhvCentre the station's tracks rendered as bleached sand with turquoise patches (twin_drones).
  * roofs, canopies and bridges over the ground (realism round 74; tools/ground_covers.py finds them: OSM, and in
    the Netherlands AHN's terrain gaps, gap_cover_mask): the photo shows their top, so a station's solar-panel
    platform roof lay flat on the car and bike parks under it. Those areas are filled with plain ground
    (fill_plain: the median colour of the visible ground around each area, the photo's own grain, blended into the
    photo around over PLAIN_EDGE_M), on which the lawn material draws the area's paving.
Pure numpy/scipy; no network (the tool fetches).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import facades

TREE_MIN_H = 2.0       # m above the terrain: trees, shelters, vans; not kerbs, hedges or cars' roofs
TREE_GROW_M = 0.8      # m the object mask grows (crown edges, the photo's lean against the lidar)
TREE_MIN_AREA_M2 = 1.0   # smaller blobs (poles, lamp heads) are left in the photo
TREE_OPEN_M = 1.0      # thinner than this: lidar edges along walls, catenary, fences (not trees)
GRAIN = 0.6            # grain in filled areas, relative to the photo's own fine detail
FEATHER_M = 0.5        # m soft edge of the fill and the shadow lift
SHADOW_FRAC = 0.55     # a pixel darker than this fraction of the tile's median ground is in shadow
SHADOW_MAX_GAIN = 1.9  # brightening of shadows is capped at this (2.6 per channel until 2026-11-29)
SHADOW_CHROMA = 0.35   # share of the sunlit/shadow colour difference that is corrected (1: per channel, as before)
SHADOW_STRENGTH = 0.8  # share of the way from shadow to sunlit (a little shade stays: ambient)
SHADOW_SMOOTH_M = 0.4  # brightness smoothing before the shadow test (texture of the paving)
COVER_MIN_H = 2.0      # m: a surface over a gap in AHN's terrain this high above it is a roof, canopy or bridge
COVER_OPEN_M = 1.0     # thinner than this: lidar edges along walls and catenary, not a roof
COVER_MIN_AREA_M2 = 4.0
COVER_GROW_M = 0.75    # roof edges, the photo's lean
PLAIN_EDGE_M = 2.0     # a covered area's fill goes from the ground around it to its plain colour over this distance
PLAIN_RING_M = 4.0     # the plain colour: median of the visible ground within this distance of the area
PLAIN_MIN_RING = 30    # fewer visible ground samples in the ring: the tile's median ground instead
COVER_HOLE_M2 = 60.0   # openings in a cover smaller than this (skylights, gaps between outlines) are covered too


@dataclass
class TileStats:
    masked_frac: float = 0.0       # share of the tile replaced (standing objects)
    shadow_frac: float = 0.0       # share of the tile in shadow (brightened)
    shadow_gain: tuple = (1.0, 1.0, 1.0)
    cover_frac: float = 0.0        # share of the tile under roofs, canopies and bridges (filled with plain ground)
    notes: list = field(default_factory=list)


def tile_uv(xy: np.ndarray, tile: tuple[int, int], tile_m: float) -> np.ndarray:
    """Top-down UVs of model xy (metres) into the tile's texture (row 0 = north), as the roofs."""
    return facades.roof_uv(np.asarray(xy, dtype=np.float64), tile, tile_m)


def resample(arr: np.ndarray, shape: tuple[int, int], order: int = 1) -> np.ndarray:
    """A 2-D raster (NaN allowed) resampled to ``shape``; cells next to NaN stay NaN."""
    arr = np.asarray(arr, dtype=np.float32)
    zy, zx = shape[0] / arr.shape[0], shape[1] / arr.shape[1]
    nan = ~np.isfinite(arr)
    filled = np.where(nan, 0.0, arr)
    out = ndimage.zoom(filled, (zy, zx), order=order, mode="nearest", grid_mode=True)
    if nan.any():
        nn = ndimage.zoom(nan.astype(np.float32), (zy, zx), order=1, mode="nearest", grid_mode=True)
        out[nn > 0.01] = np.nan
    return out[:shape[0], :shape[1]]


def object_mask(ndsm: np.ndarray, building: np.ndarray, px_m: float, min_h: float = TREE_MIN_H,
                grow_m: float = TREE_GROW_M, min_area_m2: float = TREE_MIN_AREA_M2) -> np.ndarray:
    """Pixels of standing objects (trees, shelters, parked vans) in a tile: the normalised surface
    model (surface minus terrain, metres, NaN where unknown) above ``min_h``, outside the building
    footprints, small blobs dropped, grown by ``grow_m``."""
    tall = np.isfinite(ndsm) & (np.nan_to_num(ndsm, nan=0.0) > min_h) & ~building
    k = int(round(TREE_OPEN_M / px_m / 2))
    if k > 0 and tall.any():
        tall = ndimage.binary_opening(tall, iterations=k)
    lab, n = ndimage.label(tall)
    if n:
        sizes = ndimage.sum(tall, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = sizes * px_m * px_m >= min_area_m2
        tall = keep[lab]
    grow = int(round(grow_m / px_m))
    if grow > 0 and tall.any():
        tall = ndimage.binary_dilation(tall, structure=ndimage.generate_binary_structure(2, 1),
                                       iterations=grow)
    return tall & ~building


def pull_push_fill(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill the pixels where ``valid`` is False from the valid ones around them (pull-push: a
    weighted pyramid down to where every cell has data, then back up). Valid pixels are kept."""
    img = np.asarray(img, dtype=np.float32)
    w = valid.astype(np.float32)
    if w.all() or not w.any():
        return img.copy()
    levels = []
    c, ww = img * w[..., None], w
    while True:
        levels.append((c, ww))
        h, wd = ww.shape
        if (ww > 0).all() or min(h, wd) <= 1:
            break
        ph, pw = h % 2, wd % 2
        c2 = np.pad(c, ((0, ph), (0, pw), (0, 0)), mode="edge")
        w2 = np.pad(ww, ((0, ph), (0, pw)), mode="edge")
        c = c2.reshape(c2.shape[0] // 2, 2, c2.shape[1] // 2, 2, 3).sum(axis=(1, 3))
        ww = w2.reshape(w2.shape[0] // 2, 2, w2.shape[1] // 2, 2).sum(axis=(1, 3))
    c, ww = levels[-1]
    cur = c / np.maximum(ww, 1e-6)[..., None]
    for c, ww in reversed(levels[:-1]):
        up = np.repeat(np.repeat(cur, 2, axis=0), 2, axis=1)[:ww.shape[0], :ww.shape[1]]
        up = ndimage.uniform_filter(up, size=(3, 3, 1), mode="nearest")
        a = np.clip(ww, 0.0, 1.0)[..., None]
        cur = a * (c / np.maximum(ww, 1e-6)[..., None]) + (1.0 - a) * up
    out = img.copy()
    out[~valid] = cur[~valid]
    return out


def detail_strength(img: np.ndarray, valid: np.ndarray, px: float = 1.5) -> float:
    """Standard deviation of the photo's fine detail (image minus its blur) over valid pixels."""
    lum = img.mean(axis=-1)
    hp = lum - ndimage.gaussian_filter(lum, px)
    v = hp[valid]
    return float(v.std()) if v.size else 0.0


def soft(mask: np.ndarray, px_m: float, feather_m: float = FEATHER_M) -> np.ndarray:
    """A 0..1 version of a mask with a soft edge of ``feather_m``."""
    s = feather_m / px_m / 2.0
    m = mask.astype(np.float32)
    return np.clip(ndimage.gaussian_filter(m, s), 0.0, 1.0) if s > 0.3 else m


def lift_shadows(img: np.ndarray, valid: np.ndarray, px_m: float, frac: float = SHADOW_FRAC,
                 max_gain: float = SHADOW_MAX_GAIN):
    """Brighten cast shadows towards the sunlit ground. Returns (image, shadow mask, gains)."""
    img = np.asarray(img, dtype=np.float32)
    lum = ndimage.gaussian_filter(img.mean(axis=-1), max(0.5, SHADOW_SMOOTH_M / px_m))
    if valid.sum() < 100:
        return img, np.zeros(valid.shape, bool), (1.0, 1.0, 1.0)
    ref = float(np.median(lum[valid]))
    shadow = valid & (lum < frac * ref)
    sunlit = valid & (lum > 0.8 * ref) & (lum < 1.6 * ref)
    if shadow.sum() < 0.005 * valid.sum() or sunlit.sum() < 0.05 * valid.sum():
        return img, np.zeros(valid.shape, bool), (1.0, 1.0, 1.0)
    # close the speckle of paving joints in a shadow, drop isolated dark pixels (dark cars, drains)
    shadow = ndimage.binary_closing(shadow, iterations=2) & valid
    shadow = ndimage.binary_opening(shadow, iterations=2)
    if not shadow.any():
        return img, shadow, (1.0, 1.0, 1.0)
    sun_med = np.median(img[sunlit], axis=0)
    sh_med = np.median(img[shadow], axis=0)
    ratio = sun_med / np.maximum(sh_med, 1.0)
    lum_ratio = float(np.clip(sun_med.mean() / max(float(sh_med.mean()), 1.0), 1.0, max_gain))
    colour = 1.0 + SHADOW_CHROMA * (ratio / max(float(ratio.mean()), 1e-6) - 1.0)     # mild, around 1
    gain = 1.0 + SHADOW_STRENGTH * (lum_ratio * colour - 1.0)
    gain = np.clip(gain, 1.0, max_gain)
    a = soft(shadow, px_m)[..., None]
    out = img * (1.0 + (gain[None, None, :] - 1.0) * a)
    return out, shadow, tuple(round(float(g), 3) for g in gain)


def grain(shape: tuple[int, int], strength: float, seed: int) -> np.ndarray:
    """Luminance grain (H, W, 1) with standard deviation ``strength``, slightly smoothed."""
    rng = np.random.default_rng(seed)
    n = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), 0.7)
    sd = float(n.std()) or 1.0
    return (n / sd * strength)[..., None]


def _fill_nan(a: np.ndarray) -> np.ndarray:
    """A 2-D raster with its NaN cells filled from the valid ones around them (pull-push)."""
    a = np.asarray(a, dtype=np.float32)
    ok = np.isfinite(a)
    if ok.all() or not ok.any():
        return np.where(ok, a, 0.0).astype(np.float32)
    return pull_push_fill(np.where(ok, a, 0.0)[..., None].repeat(3, axis=-1), ok)[..., 0]


def gap_cover_mask(dsm: np.ndarray, dtm: np.ndarray, px_m: float, min_h: float = COVER_MIN_H,
                   min_area_m2: float = COVER_MIN_AREA_M2, grow_m: float = COVER_GROW_M,
                   base: np.ndarray | None = None) -> np.ndarray:
    """Roofs, canopies and bridges AHN sees but object_mask cannot: where the surface model (``dsm``, metres) has a
    surface and the terrain model (``dtm``) a gap (no ground points under a roof), and that surface stands ``min_h``
    above ``base``: the twin's own ground in AHN's heights when given (a deck the twin's ground lies on, as the
    tracks over an underpass, is no cover), else the terrain interpolated across the gap. Water (no surface either)
    is never a cover. Thin rims dropped, small blobs dropped, grown by ``grow_m``."""
    dsm = np.asarray(dsm, dtype=np.float32)
    dtm = np.asarray(dtm, dtype=np.float32)
    gap = np.isfinite(dsm) & ~np.isfinite(dtm)
    if not gap.any():
        return np.zeros(dsm.shape, bool)
    terrain = _fill_nan(dtm) if base is None else np.asarray(base, dtype=np.float32)
    high = gap & (np.nan_to_num(dsm, nan=-1e9) - terrain > min_h)
    k = int(round(COVER_OPEN_M / px_m / 2))
    if k > 0 and high.any():
        high = ndimage.binary_opening(high, iterations=k)
    lab, n = ndimage.label(high)
    if n:
        sizes = ndimage.sum(high, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = sizes * px_m * px_m >= min_area_m2
        high = keep[lab]
    grow = int(round(grow_m / px_m))
    if grow > 0 and high.any():
        high = ndimage.binary_dilation(high, iterations=grow)
    return high


COVER_GREEN_SHARE = 0.4    # a terrain-gap area this green in the photo is a wood's crowns (AHN has no ground
                           # points under dense trees), not a roof: left to the trees' own handling


def drop_vegetation(mask: np.ndarray, photo: np.ndarray, share: float = COVER_GREEN_SHARE) -> np.ndarray:
    """``mask`` without its connected areas of which more than ``share`` is vegetation in ``photo`` (excess green
    above lawn.EXG_MIN; photo on any grid, resampled). A plain fill over a wood's crowns came out as a flat olive
    blot (EhvCentre's Dommel woods, 2026-12-09)."""
    from . import lawn
    mask = np.asarray(mask, bool)
    if not mask.any():
        return mask
    green = lawn.exg(np.asarray(photo, np.float32)) > lawn.EXG_MIN
    if green.shape != mask.shape:
        green = resample(green.astype(np.float32), mask.shape) > 0.5
    lab, n = ndimage.label(mask)
    frac = ndimage.mean(green, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = np.asarray(frac) <= share
    return keep[lab]


def close_covers(mask: np.ndarray, px_m: float, hole_m2: float = COVER_HOLE_M2) -> np.ndarray:
    """A cover mask with its enclosed openings smaller than ``hole_m2`` filled (an OSM roof's inner rings, the
    seams between a station roof's parts): the photo there shows the same roof."""
    mask = np.asarray(mask, bool)
    if not mask.any():
        return mask
    holes = ndimage.binary_fill_holes(mask) & ~mask
    lab, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(holes, lab, index=np.arange(1, n + 1))
        keep = np.zeros(n + 1, dtype=bool)
        keep[1:] = sizes * px_m * px_m < hole_m2
        mask = mask | keep[lab]
    return mask


PLAIN_RED = 0.06       # (r - b) / (r + g + b) above this: red paving (clinker, a red cycle path), else grey


def plain_colour(px: np.ndarray) -> np.ndarray:
    """One ground colour for the pixels around a covered area (N x 3): without the darkest (the cover's own shadow,
    cars) and brightest (markings) of them, the median of the larger of their red and grey groups, so a canopy
    between a red cycle path and grey pavers gets one of the two, not a pink between them."""
    px = np.asarray(px, dtype=np.float32).reshape(-1, 3)
    lum = px.mean(axis=1)
    lo, hi = np.percentile(lum, [30, 90])
    mid = px[(lum >= lo) & (lum <= hi)]
    if len(mid) < 10:
        mid = px
    red = (mid[:, 0] - mid[:, 2]) / np.maximum(mid.sum(axis=1), 1.0) > PLAIN_RED
    grp = mid[red] if red.mean() > 0.5 else mid[~red]
    return np.median(grp if len(grp) else mid, axis=0)


def fill_plain(img: np.ndarray, hole: np.ndarray, source: np.ndarray, px_m: float, seed: int = 0,
               edge_m: float = PLAIN_EDGE_M, ring_m: float = PLAIN_RING_M) -> np.ndarray:
    """``img`` (HxWx3 float) with each connected area of ``hole`` filled with plain ground: at the edge the ground
    around it (pull-push from ``source``), over ``edge_m`` into the area one colour (the median of the ``source``
    pixels within ``ring_m`` of it; the tile's median source when the ring has too few), plus grain as strong as the
    photo's own fine detail. Pixels outside ``hole`` are kept. A large roof filled by pull-push alone came out as a
    blurred smear of the cars, trees and markings around it; plain ground takes the paving detail cleanly."""
    img = np.asarray(img, dtype=np.float32)
    hole = np.asarray(hole, bool)
    source = np.asarray(source, bool) & ~hole
    if not hole.any():
        return img.copy()
    if source.sum() < 0.02 * source.size:
        source = ~hole
    h, w = hole.shape
    f = max(1, int(round(max(h, w) / 1024)))      # the area statistics at about 1024 px
    lab, n = ndimage.label(hole)
    hs, ss, imgs, labs = hole[::f, ::f], source[::f, ::f], img[::f, ::f], lab[::f, ::f]
    pm = px_m * f
    dist, (iy, ix) = ndimage.distance_transform_edt(~hs, return_indices=True)
    near = labs[iy, ix]                                  # the nearest covered area of each pixel outside them
    ring = ss & ~hs & (dist * pm <= ring_m) & (near > 0)
    glob = plain_colour(imgs[ss]) if ss.any() else np.median(img.reshape(-1, 3), axis=0)
    colour = np.tile(glob.astype(np.float32), (n + 1, 1))
    if ring.any():
        lv, cv = near[ring], imgs[ring]
        order = np.argsort(lv, kind="stable")
        lv, cv = lv[order], cv[order]
        cuts = np.flatnonzero(np.diff(lv)) + 1
        for grp_l, grp_c in zip(np.split(lv, cuts), np.split(cv, cuts)):
            if len(grp_c) >= PLAIN_MIN_RING:
                colour[grp_l[0]] = plain_colour(grp_c)
    plain = colour[lab]
    inside = ndimage.distance_transform_edt(hs) * pm
    t = np.clip(inside / max(edge_m, 1e-3), 0.0, 1.0)
    t = t * t * (3.0 - 2.0 * t)
    t = ndimage.zoom(t.astype(np.float32), (h / t.shape[0], w / t.shape[1]), order=1)[:h, :w]
    if t.shape != (h, w):
        t = np.pad(t, ((0, h - t.shape[0]), (0, w - t.shape[1])), mode="edge")
    pp = pull_push_fill(img, source)
    fill = pp * (1.0 - t[..., None]) + plain * t[..., None]
    fill = fill + grain((h, w), GRAIN * detail_strength(img, source), seed)
    out = img.copy()
    out[hole] = fill[hole]
    return out


def process_tile(photo: np.ndarray, px_m: float, ndsm: np.ndarray | None = None,
                 building: np.ndarray | None = None, covered: np.ndarray | None = None,
                 seed: int = 0, shadows: bool = True, overhead: np.ndarray | None = None):
    """The ground texture of one tile from its photo (HxWx3 uint8, row 0 north): standing objects
    filled from the ground around them, shadows lifted, building footprints filled with ground, and
    ``overhead`` (roofs, canopies, bridges that are not the twin's buildings: tools/ground_covers.py)
    filled with plain ground (fill_plain).
    ``ndsm`` (metres above the terrain, NaN unknown: water, and buildings in AHN), ``building``
    (footprints) and ``covered`` (where the twin's roads, sidewalks, kerbs and verges lie over the
    ground) are on the photo's grid. Only the visible ground (none of those) is used as the source
    of fills and of the shadow statistics; water (NaN outside buildings) is never brightened.
    Without ``ndsm`` nothing is filled. Returns (uint8 image, TileStats)."""
    img = photo[..., :3].astype(np.float32)
    h, w = img.shape[:2]
    st = TileStats()
    building = np.zeros((h, w), bool) if building is None else building.astype(bool)
    covered = np.zeros((h, w), bool) if covered is None else covered.astype(bool) & ~building
    # only the ground that is seen: under the roads, sidewalks and kerbs the photo is never drawn
    overhead = np.zeros((h, w), bool) if overhead is None else overhead.astype(bool) & ~building & ~covered
    st.cover_frac = round(float(overhead.mean()), 4)
    mask = np.zeros((h, w), bool)
    unknown = np.zeros((h, w), bool)
    if ndsm is not None:
        mask = object_mask(ndsm, building, px_m)
        unknown = ~np.isfinite(ndsm) & ~building
        st.masked_frac = round(float((mask & ~covered).mean()), 4)
    else:
        st.notes.append("no surface model: standing objects left in the photo")
    visible = ~mask & ~building & ~covered & ~overhead
    if shadows:
        img, sh, gain = lift_shadows(img, visible & ~unknown, px_m)
        st.shadow_frac = round(float(sh.mean()), 4)
        st.shadow_gain = gain
    if mask.any() or building.any():
        # fill from outside a band around the objects, blend over the band. Footprints are filled
        # too (hidden under the buildings, but their roof colours would bleed into the mipmaps),
        # and the fill draws on the visible ground only (not the asphalt under the road meshes)
        band = max(1, int(round(FEATHER_M / px_m)))
        big = ndimage.binary_dilation(mask, iterations=band) & ~building if mask.any() else mask
        hole = big | building
        source = ~hole & ~covered & ~overhead
        if source.sum() < 0.02 * source.size:   # hardly any visible ground: use everything
            source = ~hole
        strength = GRAIN * detail_strength(img, source)
        filled = pull_push_fill(img, source)
        filled = filled + grain((h, w), strength, seed) * hole[..., None]
        a = np.maximum(soft(big, px_m), (mask | building).astype(np.float32))[..., None]
        img = img * (1.0 - a) + filled * a
    if overhead.any():
        img = fill_plain(img, overhead, ~overhead & ~building & ~covered & ~mask, px_m, seed=seed + 1)
    return np.clip(img + 0.5, 0, 255).astype(np.uint8), st


# --------------------------------------------------------------------------- photo colour (haze, white balance)
#
# An aerial photo is taken through a kilometre of air: the haze adds a bluish veil (a black level of 50-85 per
# channel in GSI's Shibuya tiles, blue the highest; 40-60 in PDOK's Dutch ones) and the camera's white balance is
# not the street's. Used as albedo, a hazy photo renders pale blue (twin_shibuya_scramble.mp4, 2026-11-29: the
# plaza around the crossing read as pale blue). The balance is measured over the whole twin (all its tiles, so
# neighbouring tiles stay seamless) in linear light, where haze is additive:
#   * black: each channel's 0.5th percentile above a real ground's darkest (BALANCE_BLACK: deep shade, dark
#     asphalt) is haze; BALANCE_STRENGTH of it is taken out, (L - b) / (1 - b), at most BALANCE_MAX_BLACK;
#   * white balance: the near-neutral pixels (paving, asphalt, concrete: saturation under BALANCE_NEUTRAL_SAT)
#     are made neutral, a little warm (BALANCE_WARM: daylight on stone), gains clipped to BALANCE_GAIN.
# The overall brightness stays (bright Spanish sandstone is bright). Lawns are drawn by the lawn material, whose
# mask and tint were measured on the photo before the balance.
BALANCE_BLACK = 22.0          # sRGB: a real ground's 0.5th percentile (deep shade, wet dark asphalt)
BALANCE_STRENGTH = 0.85       # share of the measured haze taken out
BALANCE_MAX_BLACK = 60.0      # sRGB: never take out more than this black level
BALANCE_NEUTRAL_SAT = 0.12    # neutral surfaces: (max - min) / max under this
BALANCE_WARM = (1.02, 1.0, 0.96)   # neutral target (r, g, b) relative to their mean
BALANCE_GAIN = (0.85, 1.15)


def srgb_to_linear(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32) / 255.0
    return np.where(v <= 0.04045, v / 12.92, ((v + 0.055) / 1.055) ** 2.4).astype(np.float32)


def linear_to_srgb(lin: np.ndarray) -> np.ndarray:
    lin = np.clip(np.asarray(lin, dtype=np.float32), 0.0, 1.0)
    return (255.0 * np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1.0 / 2.4) - 0.055)).astype(np.float32)


def photo_balance(samples: np.ndarray) -> dict:
    """The twin's photo balance from sample pixels of all its ground tiles (N x 3, sRGB 0-255): {"black": linear
    haze per channel, "gain": white-balance gain per channel, plus their sRGB/ratio forms for the report}."""
    s = np.asarray(samples, dtype=np.float32).reshape(-1, 3)
    if len(s) < 100:
        return {"black": [0.0, 0.0, 0.0], "gain": [1.0, 1.0, 1.0], "note": "too few pixels"}
    lin = srgb_to_linear(s)
    tb = float(srgb_to_linear(np.float32(BALANCE_BLACK)))
    q = np.percentile(lin, 0.5, axis=0)
    b = np.minimum(np.clip(q - tb, 0.0, None) * BALANCE_STRENGTH,
                   float(srgb_to_linear(np.float32(BALANCE_MAX_BLACK))) - tb)
    c = (lin - b) / (1.0 - b)
    sr = linear_to_srgb(c)
    lum = sr.mean(axis=1)
    sat = (sr.max(axis=1) - sr.min(axis=1)) / np.maximum(sr.max(axis=1), 1.0)
    neu = c[(sat < BALANCE_NEUTRAL_SAT) & (lum > 40) & (lum < 220)]
    g = np.ones(3, np.float32)
    if len(neu) >= 100:
        med = np.median(neu, axis=0)
        g = np.clip(np.asarray(BALANCE_WARM, np.float32) * float(med.mean()) / np.maximum(med, 1e-4), *BALANCE_GAIN)
    return {"black": [round(float(v), 5) for v in b], "gain": [round(float(v), 4) for v in g],
            "black_srgb": [round(float(v), 1) for v in linear_to_srgb(b)], "neutral_pixels": int(len(neu))}


def apply_balance(img: np.ndarray, bal: dict) -> np.ndarray:
    """``img`` (HxWx3 uint8 sRGB) with photo_balance's haze taken out and white balance applied (uint8)."""
    b = np.asarray(bal.get("black", (0, 0, 0)), np.float32)
    g = np.asarray(bal.get("gain", (1, 1, 1)), np.float32)
    if not b.any() and np.allclose(g, 1.0):
        return np.asarray(img, dtype=np.uint8)
    lin = srgb_to_linear(np.asarray(img)[..., :3])
    out = (lin - b) / (1.0 - b) * g
    return np.clip(linear_to_srgb(out) + 0.5, 0, 255).astype(np.uint8)
