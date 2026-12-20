"""Lawns on a twin's ground: where the aerial photo shows grass, and what the grass looks like there.

Until 2026-11-28 a twin's lawns were the aerial photo itself (tools/ground_photo.py): 12 cm per texel from
above, so at street level a lawn was a flat smear of a few texels per metre, with the photo's haze in it. An
ortho photo's lawns are pale and bluish (blue/green 0.8 in Salamanca's PNOA tiles; a lawn seen from the street
is about 0.5): rendered as albedo they read as a cyan-green plastic sheet (the user, twin_salamanca.mp4,
2026-11-28: "grass looks unrealistic").

Now the photo only says *where* the lawn is and how it varies; the grass itself is a tiling CC0 grass material
(ambientCG, tools/fetch_lawn_textures.py) sampled in world space, in the bake's lawn material
(ue/twin_lawn.py). Per ground tile the export writes one small RGBA texture next to the photo:

  * A: the lawn mask (0..1). Grass where the photo is green (excess-green index), outside the roads, sidewalks,
    kerbs and buildings; tree crowns (green, dark and rough at 12 cm, no surface model outside the Netherlands)
    count as lawn only when the ground around them is lawn (a park), not on a plaza; verges are lawn
    throughout.
  * RGB: the tint the grass texture is multiplied with, stored halved (0.5 = 1.0x): the photo's brightness
    relative to the tile's median lawn (sun, shade, worn patches; clipped to 0.6-1.4) and its dryness (yellow-
    brown lawns in a dry summer, Salamanca in August) as a shift toward straw. Never the photo's own hue:
    that is where the haze is.

Pure numpy/scipy, no network.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

EXG_MIN = 0.04           # excess green (2g - r - b) / (r + g + b) above which a pixel is vegetation
BG_MAX = 0.92            # blue/green above this is water, haze or shade, not a lawn (lawns 0.75-0.88)
DARK_MIN = 0.25          # darker than this share of the tile's lawn median: deep shade, not measurable
HOLE_M2 = 150.0          # free ground enclosed by lawn and smaller than this is lawn (tree shadows, trunks)
CANOPY_ROUGH = 0.075     # relative local luminance spread (over CANOPY_WIN_M) of tree crowns at 10-25 cm
CANOPY_WIN_M = 1.2
CANOPY_DARK = 0.85       # crowns are darker than the tile's lawn median by at least this factor
CANOPY_RING_M = 2.5      # a crown is lawn when the ring this wide around it is mostly lawn
CANOPY_RING_LAWN = 0.45
MIN_AREA_M2 = 2.0        # smaller green specks (a planter, a green car) are not lawn
CLOSE_M = 0.9            # closes the joints of a lawn's mown stripes and its shadows
FEATHER_M = 0.35         # soft lawn edge
TINT_SMOOTH_M = 0.8      # the tint varies over about a metre, not per photo texel
TINT_LUM = (0.75, 1.25)  # brightness range of the tint (relative to the tile's median lawn, display values)
BASE_TINT = (0.82, 0.92, 1.05)   # Grass004 is olive-yellow (96, 109, 48); a street-level lawn is greener
GAMMA = 2.2              # the tint multiplies linear albedo in the material: display ratios are raised to this
LINE_LUM = 1.35          # brighter than this share of the lawn median and grey: painted lines, paths, kerbs
DRY_RG = (0.88, 1.05)    # red/green of a lawn: green at the first, fully dry (straw) at the second
DRY_TINT = (1.30, 1.06, 0.72)   # straw relative to the grass texture
OUT_PX = 1024            # mask/tint texture per tile (24 cm per texel on a 250 m tile)


def exg(img: np.ndarray) -> np.ndarray:
    """Excess-green index of an RGB image (float, 0..255): (2g - r - b) / (r + g + b)."""
    f = np.asarray(img, dtype=np.float32)
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    return (2.0 * g - r - b) / np.maximum(r + g + b, 1.0)


def _drop_small(mask: np.ndarray, px_m: float, min_area_m2: float) -> np.ndarray:
    lab, n = ndimage.label(mask)
    if not n:
        return mask
    sizes = ndimage.sum(mask, lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes * px_m * px_m >= min_area_m2
    return keep[lab]


def lawn_mask(img: np.ndarray, px_m: float, building: np.ndarray | None = None,
              covered: np.ndarray | None = None, verge: np.ndarray | None = None,
              objects: np.ndarray | None = None, measured: np.ndarray | None = None) -> np.ndarray:
    """0..1 lawn weight per photo pixel (HxW float32).

    ``building`` (footprints) and ``covered`` (roads, sidewalks, kerbs, crossings, islands: their own
    materials) are never lawn; ``verge`` is lawn throughout; ``objects`` marks pixels the surface model
    found standing objects on (already filled with the ground around them by groundphoto.process_tile:
    their colour is the ground's, so they need no crown test); ``measured`` is planted ground a register or OSM
    maps (tools/ground_green.py): lawn wherever it is free, whatever the photo shows there (shade, crowns,
    a leaf-off spring photo's grey-brown grass)."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    no = np.zeros((h, w), bool)
    building = no if building is None else building.astype(bool)
    covered = no if covered is None else covered.astype(bool)
    verge = no if verge is None else verge.astype(bool)
    e = exg(img)
    bg = img[..., 2] / np.maximum(img[..., 1], 1.0)
    veg = (e > EXG_MIN) & (bg < BG_MAX)
    # majority over half a metre: single green texels (noise, a car, ripples on water) are not grass
    veg = ndimage.uniform_filter(veg.astype(np.float32), max(3, int(round(0.5 / px_m)) | 1)) > 0.5
    free = ~building & ~covered
    lum = img.mean(axis=-1)
    # tree crowns: green, darker than the open lawn and rough (leaves and their shadows) at 10-25 cm
    win = max(3, int(round(CANOPY_WIN_M / px_m)) | 1)
    mu = ndimage.uniform_filter(lum, win)
    sd = np.sqrt(np.maximum(ndimage.uniform_filter(lum * lum, win) - mu * mu, 0.0))
    rough = sd / np.maximum(mu, 1.0)
    open_lawn = veg & free & (rough < CANOPY_ROUGH)
    if open_lawn.sum() * px_m * px_m >= 4.0:      # a measurable open lawn: its brightness is the reference
        ref = float(np.median(lum[open_lawn]))
        veg &= lum > DARK_MIN * ref
        crown = veg & free & (rough >= CANOPY_ROUGH) & (lum < CANOPY_DARK * ref)
    else:                                         # none: every rough green blob is a crown (a plaza's trees)
        crown = veg & free & (rough >= CANOPY_ROUGH)
    if objects is not None:
        crown &= ~objects.astype(bool)
    lawn = veg & free & ~crown
    if crown.any():
        lab, n = ndimage.label(crown)
        ring_px = max(1, int(round(CANOPY_RING_M / px_m)))
        grown = ndimage.grey_dilation(lab, size=(2 * ring_px + 1, 2 * ring_px + 1))
        ring = (grown > 0) & (lab == 0) & free
        idx = np.arange(1, n + 1)
        ring_n = ndimage.sum(ring, grown, index=idx)
        ring_lawn = ndimage.sum(ring & lawn, grown, index=idx)
        share = np.where(ring_n > 0, ring_lawn / np.maximum(ring_n, 1), 0.0)
        ok = np.zeros(n + 1, dtype=bool)
        ok[1:] = share >= CANOPY_RING_LAWN
        lawn |= ok[lab]
    k = max(1, int(round(CLOSE_M / px_m / 2)))
    lines = np.zeros_like(free)
    if open_lawn.sum() * px_m * px_m >= 4.0:      # neither the closing nor the hole fill grasses over painted lines
        sat = (img.max(axis=-1) - img.min(axis=-1)) / np.maximum(img.max(axis=-1), 1.0)
        lines = (lum > LINE_LUM * ref) & (sat < 0.18)
    lawn = ndimage.binary_closing(lawn, iterations=k) & free & ~lines
    lawn = ndimage.binary_opening(lawn, iterations=1)
    lawn = _drop_small(lawn, px_m, MIN_AREA_M2)
    holes = ndimage.binary_fill_holes(lawn) & ~lawn & free & ~lines
    if holes.any():
        lawn |= _drop_small(holes, px_m, 0.0) & ~_drop_small(holes, px_m, HOLE_M2)
    lawn |= verge
    if measured is not None:
        lawn |= measured.astype(bool) & free
    s = FEATHER_M / px_m / 2.0
    out = lawn.astype(np.float32)
    if s > 0.3:
        out = np.clip(ndimage.gaussian_filter(out, s), 0.0, 1.0)
    out[building | (covered & ~verge)] = 0.0
    out[verge] = 1.0
    return out


def lawn_tint(img: np.ndarray, mask: np.ndarray, px_m: float) -> np.ndarray:
    """HxWx3 float32 multiplier of the grass texture's linear albedo: BASE_TINT, the photo's lawn brightness
    (relative to the tile's median lawn) and dryness, measured on the green pixels only (not the painted lines or
    shadows a lawn mask closes over), as display ratios raised to GAMMA. Away from measurable lawn: BASE_TINT."""
    img = np.asarray(img, dtype=np.float32)
    h, w = img.shape[:2]
    base = np.asarray(BASE_TINT, np.float32) ** GAMMA
    out = np.broadcast_to(base, (h, w, 3)).astype(np.float32)
    bg = img[..., 2] / np.maximum(img[..., 1], 1.0)
    m = (mask > 0.5) & (exg(img) > EXG_MIN) & (bg < BG_MAX)
    if m.sum() < 50:
        return out
    s = max(0.5, TINT_SMOOTH_M / px_m / 2.0)
    wgt = ndimage.gaussian_filter(m.astype(np.float32), s)
    sm = np.stack([ndimage.gaussian_filter(img[..., c] * m, s) for c in range(3)], -1) / np.maximum(wgt, 1e-3)[..., None]
    lum = sm.mean(axis=-1)
    ref = float(np.median(img[m].mean(axis=-1)))
    k = np.clip(lum / max(ref, 1.0), *TINT_LUM)
    rg = sm[..., 0] / np.maximum(sm[..., 1], 1.0)
    dry = np.clip((rg - DRY_RG[0]) / (DRY_RG[1] - DRY_RG[0]), 0.0, 1.0)
    straw = np.asarray(DRY_TINT, np.float32)
    tint = (np.asarray(BASE_TINT, np.float32) * k[..., None] * (1.0 + dry[..., None] * (straw - 1.0))) ** GAMMA
    a = np.clip(wgt * 2.0, 0.0, 1.0)[..., None]          # fade to the base tint away from lawn (nothing measured)
    return np.clip(a * tint + (1.0 - a) * out, 0.0, 2.0)


def measured_dryness(img: np.ndarray, mask: np.ndarray) -> tuple[float, int]:
    """(sum, count) of the photo's dryness (DRY_RG: 0 green .. 1 straw) over the measurable lawn pixels of one tile:
    the lawn mask's green, unshaded pixels, as lawn_tint measures them. Summed over a twin's tiles it says how dry its
    lawns really are (realism round 78: Salamanca's PNOA lawns measure 0.14, green as its tree crowns, while its
    dry-summer climate box says 0.45)."""
    img = np.asarray(img, dtype=np.float32)
    bg = img[..., 2] / np.maximum(img[..., 1], 1.0)
    m = (np.asarray(mask) > 0.5) & (exg(img) > EXG_MIN) & (bg < BG_MAX)
    if not m.any():
        return 0.0, 0
    rg = img[..., 0][m] / np.maximum(img[..., 1][m], 1.0)
    dry = np.clip((rg - DRY_RG[0]) / (DRY_RG[1] - DRY_RG[0]), 0.0, 1.0)
    return float(dry.sum()), int(m.sum())


MEASURED_MIN_PX = 20000      # measurable lawn pixels a twin needs before its photo overrides the climate guess


def place_dryness(climate: float | None, dry_sum: float, n: int, default: float = 0.12) -> float | None:
    """The lawn master's Lawn Dryness for a twin: the climate's guess (twin_materials.lawn_dryness), lowered to what
    its aerial photo measures when that is greener (watered city lawns in a dry-summer place), never raised (the
    photo's own dry tint already shows a brown lawn, and orthos differ in white balance); at least ``default``."""
    if climate is None:
        return None
    if n < MEASURED_MIN_PX:
        return climate
    return round(max(default, min(climate, dry_sum / n)), 3)


def pack(mask: np.ndarray, tint: np.ndarray, out_px: int = OUT_PX) -> np.ndarray:
    """The tile's lawn texture (out_px x out_px x 4 uint8, row 0 north): RGB tint / 2, A mask. Area-averaged
    down to out_px (the material samples it with the mesh's tile UVs)."""
    h = mask.shape[0]
    f = h / float(out_px)

    def down(a):
        if f <= 1.0:
            z = out_px / float(h)
            return ndimage.zoom(a, (z, z) + (1,) * (a.ndim - 2), order=1)
        n = int(round(f))
        if abs(f - n) < 1e-6 and h % n == 0:
            return a.reshape(out_px, n, out_px, n, *a.shape[2:]).mean(axis=(1, 3))
        z = out_px / float(h)
        return ndimage.zoom(ndimage.uniform_filter(a, size=(int(f),) * 2 + (1,) * (a.ndim - 2)),
                            (z, z) + (1,) * (a.ndim - 2), order=1)

    m = down(mask.astype(np.float32))[:out_px, :out_px]
    t = down(tint.astype(np.float32))[:out_px, :out_px]
    out = np.empty((out_px, out_px, 4), np.uint8)
    out[..., :3] = np.clip(np.round(t * 0.5 * 255.0), 0, 255).astype(np.uint8)
    out[..., 3] = np.clip(np.round(m * 255.0), 0, 255).astype(np.uint8)
    return out


def plain(out_px: int = 4) -> np.ndarray:
    """A lawn texture that is all lawn with the base tint (verges on tiles without a photo)."""
    out = np.empty((out_px, out_px, 4), np.uint8)
    out[..., :3] = np.round(np.asarray(BASE_TINT) ** GAMMA * 0.5 * 255).astype(np.uint8)
    out[..., 3] = 255
    return out


def macro_noise(px: int = 512, seed: int = 7, octaves=(8, 16, 32)) -> np.ndarray:
    """A tiling grey value-noise texture (px x px uint8): the lawn material samples it at tens of metres to
    vary the grass texture's two samples and its brightness, which breaks the tiling."""
    rng = np.random.default_rng(seed)
    acc = np.zeros((px, px), np.float32)
    amp, tot = 1.0, 0.0
    for o in octaves:
        g = rng.random((o, o)).astype(np.float32)
        z = ndimage.zoom(np.tile(g, (3, 3)), px / float(o), order=3, mode="grid-wrap", grid_mode=True)
        acc += amp * z[px:2 * px, px:2 * px]
        tot += amp
        amp *= 0.5
    acc /= tot
    lo, hi = np.percentile(acc, (1, 99))
    return np.clip((acc - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
