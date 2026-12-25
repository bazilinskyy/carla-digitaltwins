"""Procedural road paving textures (base colour, normal, ORM) for tools/road_paving.py: seamless 2 x 2 m tiles.

* ``clinker``: Dutch fired clay road bricks (gebakken klinkers, waalformaat about 20 x 10 cm on the road) laid in
  herringbone (keperverband, the usual bond for roads with traffic), red-brown with the usual spread of darker
  purple-brown and lighter orange bricks, sand-filled 3 mm joints, slightly worn arrises.
* ``pavers``: grey concrete paving blocks (betonstraatstenen elsewhere: paving_stones outside NL), same bond.
* ``sett``: granite setts about 15 x 10 cm in courses across the road (random lengths, staggered joints), grey with
  blue-grey and brown-grey stones, wider 8 mm joints, rounded tops.
* ``asphalt``: grey asphalt concrete (the car parks, service yards and paths of a twin's photo ground, round 73): a
  fine aggregate of 2-8 mm chippings in a dark binder, faint wear mottling and a few hairline and sealed cracks; no
  joints. Drawn on a 4 m tile (ASPHALT_TILE_M) so its mottling does not repeat at a paver's period.
* ``red_asphalt``: Dutch red cycle-path asphalt (rood asfalt: an iron-oxide red binder with mostly red and some grey
  chippings, 0-8 mm), worn a little browner in the wheel tracks; no stones, a fine aggregate (tools/cycle_paths.py).

Nothing is derived from imagery: the stones are drawn from these numbers. Deterministic (seeded by the name).

    python tools/paving_textures.py OUT_DIR [--px 2048]
"""
from __future__ import annotations

import argparse
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

TILE_M = 2.0      # one texture tile covers 2 x 2 m (road_paving.py writes UVs as metres / TILE_M)
ASPHALT_TILE_M = 4.0    # the ground detail's asphalt tile (paving_detail): larger, its mottling must not grid
UV_STEP = 4.0     # tile_uv takes whole multiples of this off a piece's UVs


def tile_uv(xy, off=None):
    """Texture-tile UVs of a paving piece: metres / TILE_M in world axes, less a whole multiple of UV_STEP chosen per
    piece (or the given ``off``), so the values stay small. The pattern repeats every UV unit, so every piece still
    lines up with its neighbours, while the bake stores UVs as 16-bit floats (non-Nanite fallback) or with a float
    mantissa per cluster (Nanite): at x 470 m (uv 235) a half float steps 0.125 uv = 25 cm, at EhvCity's 3 km 1 m, and
    the tile joints wobble (TUeCampusWin pose4, tiles80 2026-12-23). Returns (uv, off)."""
    u = np.asarray(xy, float)[:, :2] / TILE_M
    if off is None:
        off = UV_STEP * np.floor(u.min(axis=0) / UV_STEP) if len(u) else np.zeros(2)
    return u - off, off

STYLES = {
    # base RGB (0-255), per-stone spread (value, hue), joint RGB, joint width (m), roughness, bevel (m)
    "clinker": {"rgb": (138, 62, 46), "spread": (0.09, 0.03), "joint": (122, 112, 96), "joint_m": 0.003,
                "rough": 0.82, "bevel_m": 0.006, "unit_m": 0.1, "bond": "herringbone",
                "mix": [((116, 52, 44), 0.14), ((154, 74, 50), 0.12)]},
    "pavers": {"rgb": (128, 126, 120), "spread": (0.10, 0.01), "joint": (104, 100, 92), "joint_m": 0.003,
               "rough": 0.86, "bevel_m": 0.005, "unit_m": 0.1, "bond": "herringbone",
               "mix": [((116, 114, 110), 0.2), ((138, 134, 126), 0.15)]},
    "asphalt": {"rgb": (78, 78, 76), "spread": (0.035, 0.0), "joint": (0, 0, 0), "joint_m": 0.0,
                "rough": 0.9, "bevel_m": 0.002, "unit_m": 0.1, "bond": "asphalt", "cracks": 5,
                "mix": [((110, 108, 104), 0.30), ((60, 60, 60), 0.22), ((132, 128, 122), 0.08)]},
    "red_asphalt": {"rgb": (136, 62, 52), "spread": (0.05, 0.02), "joint": (0, 0, 0), "joint_m": 0.0,
                    "rough": 0.86, "bevel_m": 0.002, "unit_m": 0.1, "bond": "asphalt",
                    "mix": [((96, 88, 84), 0.10), ((160, 84, 70), 0.18), ((112, 48, 42), 0.22)]},
    # Dutch footway tiles (stoeptegels, ~30 x 30 cm: 2/7 m so that the tile repeats seamlessly) and the light
    # concrete edge band (opsluitband) between a cycle path and the footway (tools/cycle_paths.py, cycle77)
    "tiles": {"rgb": (150, 148, 142), "spread": (0.06, 0.005), "joint": (108, 104, 96), "joint_m": 0.004,
              "rough": 0.85, "bevel_m": 0.004, "unit_m": 2.0 / 7.0, "bond": "grid",
              "mix": [((140, 138, 133), 0.25), ((158, 155, 148), 0.15)]},
    "concrete_band": {"rgb": (176, 174, 168), "spread": (0.03, 0.0), "joint": (0, 0, 0), "joint_m": 0.0,
                      "rough": 0.8, "bevel_m": 0.002, "unit_m": 0.1, "bond": "asphalt",
                      "mix": [((160, 158, 152), 0.25), ((188, 186, 180), 0.15)]},
    "sett": {"rgb": (118, 116, 112), "spread": (0.14, 0.02), "joint": (78, 74, 66), "joint_m": 0.008,
             "rough": 0.7, "bevel_m": 0.018, "unit_m": 0.1, "bond": "courses",
             "mix": [((108, 110, 115), 0.25), ((124, 117, 108), 0.2)]},
}


def _hash01(*keys, seed=0):
    """Per-stone uniform numbers in [0, 1) from integer keys (vectorised)."""
    h = np.uint64(seed * 0x9E3779B1 + 0x85EBCA77)
    for k in keys:
        h = (h ^ (np.asarray(k).astype(np.int64).astype(np.uint64) + np.uint64(0x9E3779B97F4A7C15))) * \
            np.uint64(0xBF58476D1CE4E5B9)
        h ^= h >> np.uint64(31)
    return (h % np.uint64(1 << 24)).astype(np.float64) / float(1 << 24)


def herringbone(x, y):
    """90-degree herringbone of 2 x 1 bricks (x, y in brick widths). Lattice (1, 1), (2, -2); horizontal brick
    [0, 2) x [0, 1), vertical [0, 1) x [1, 3). Returns (stone id a, stone id b, vertical?, u, v, w, h): local
    coordinates in the stone and its size."""
    fx, fy = np.floor(x), np.floor(y)
    out_a, out_b = np.zeros_like(x), np.zeros_like(x)
    vert = np.zeros(x.shape, bool)
    u = np.zeros_like(x)
    v = np.zeros_like(x)
    w = np.full_like(x, 2.0)
    h = np.ones_like(x)
    done = np.zeros(x.shape, bool)
    for s in (fx, fx - 1):          # horizontal: s in (x-2, x], d = floor(y), s = d (mod 4)
        m = ~done & (np.mod(s - fy, 4) == 0)
        out_a[m], out_b[m], u[m], v[m] = s[m], fy[m], (x - s)[m], (y - fy)[m]
        done |= m
    for d in (fy - 1, fy - 2):      # vertical: s = floor(x), d in (y-3, y-1]
        m = ~done & (np.mod(fx - d, 4) == 0)
        out_a[m], out_b[m], u[m], v[m] = fx[m], d[m], (x - fx)[m], (y - d - 1)[m]
        vert[m] = True
        w[m], h[m] = 1.0, 2.0
        done |= m
    assert done.all(), "herringbone left a gap"
    return out_a, out_b, vert, u, v, w, h


def courses(x, y, n_units, seed):
    """Setts in courses across the road: rows 1 unit high, stones 1.2-1.8 units long, staggered, periodic over
    n_units. Returns like herringbone."""
    row = np.floor(y)
    v = y - row
    rows = int(n_units)
    edges = {}
    rng = np.random.default_rng(seed)
    for r in range(rows):           # stone boundaries of each row, summing to n_units exactly
        cuts, pos = [], rng.uniform(0, 1.5)
        while pos < n_units - 1.0:
            cuts.append(pos)
            pos += rng.uniform(1.2, 1.8)
        edges[r] = np.array(cuts)
    a = np.zeros_like(x)
    u = np.zeros_like(x)
    w = np.ones_like(x)
    for r in range(rows):
        m = np.mod(row, rows) == r
        if not m.any():
            continue
        c = edges[r]
        xx = np.mod(x[m], n_units)
        k = np.searchsorted(c, xx, side="right") - 1          # -1: the stone that wraps around the tile edge
        left = np.where(k >= 0, c[np.clip(k, 0, None)], c[-1] - n_units)
        right = np.where(k + 1 < len(c), c[np.clip(k + 1, 0, len(c) - 1)], c[0] + n_units)
        a[m] = np.mod(k, len(c))
        u[m] = xx - left
        w[m] = right - left
    return a, row, np.zeros(x.shape, bool), u, v, w, np.ones_like(x)


def render(style: str, px: int = 2048, seed: int | None = None, tile_m: float = TILE_M):
    """(base colour uint8 HxWx3, normal uint8, orm uint8) of one tile_m x tile_m tile (asphalt styles only: the
    stone bonds are drawn on TILE_M)."""
    st = STYLES[style]
    seed = zlib.crc32(style.encode()) if seed is None else seed
    if st["bond"] == "asphalt":
        return _asphalt(st, px, seed, tile_m)
    n_units = TILE_M / st["unit_m"]
    t = (np.arange(px) + 0.5) / px * n_units
    x, y = np.meshgrid(t, t)
    if st["bond"] == "herringbone":
        a, b, vert, u, v, w, h = herringbone(x, y)
    elif st["bond"] == "grid":
        a, b = np.floor(x), np.floor(y)
        vert, u, v = np.zeros(x.shape, bool), x - a, y - b
        w, h = np.ones_like(x), np.ones_like(x)
    else:
        a, b, vert, u, v, w, h = courses(x, y, n_units, seed)
    a_w, b_w = np.mod(a, n_units), np.mod(b, n_units)       # the same stone on both sides of a tile edge
    edge = np.minimum.reduce([u, w - u, v, h - v]) * st["unit_m"]      # metres to the stone's edge
    j, bev = st["joint_m"] / 2, st["bevel_m"]
    top = np.clip((edge - j) / bev, 0, 1)
    top = top * top * (3 - 2 * top)                         # smoothstep: the worn arris
    joint = edge < j
    # colour per stone: the base or one of the mix colours, then value and hue jitter
    r1, r2, r3 = (_hash01(a_w, b_w, vert, k, seed=seed) for k in (1, 2, 3))
    base = np.array(st["rgb"], float)
    col = np.broadcast_to(base, x.shape + (3,)).copy()
    acc = 0.0
    for rgb, share in st["mix"]:
        m = (r1 >= acc) & (r1 < acc + share)
        col[m] = rgb
        acc += share
    val = 1.0 + (r2 - 0.5) * 2 * st["spread"][0]
    hue = (r3 - 0.5) * 2 * st["spread"][1]
    col *= val[..., None]
    col[..., 0] *= 1 + hue
    col[..., 2] *= 1 - hue
    rng = np.random.default_rng(seed)
    grain = rng.normal(0, 1, x.shape)
    grain = (grain + np.roll(grain, 1, 0) + np.roll(grain, 1, 1) + np.roll(grain, -1, 0)) / 4    # fine, seamless
    col *= (1 + 0.05 * grain)[..., None]
    # weathering: soft, seamless patches of dirt and wear (whole periods over the tile)
    ph = rng.uniform(0, 2 * np.pi, 6)
    k = 2 * np.pi / n_units
    soft = sum(np.sin(k * f * x + ph[i]) * np.sin(k * g * y + ph[i + 3]) / (i + 1)
               for i, (f, g) in enumerate(((1, 2), (3, 1), (2, 3))))
    col *= (1 + 0.04 * soft)[..., None]
    col *= (0.88 + 0.12 * top)[..., None]                   # darker, dusty arrises
    jc = np.array(st["joint"], float) * (1 + 0.06 * grain)[..., None]
    col = np.where(joint[..., None], jc, col)
    base_color = np.clip(col, 0, 255).astype(np.uint8)
    # height: stone tops (with a slight per-stone tilt and dome for setts), joints low
    dome = 0.0 if st["bond"] == "herringbone" else 0.4
    height = top * (1.0 + dome * np.sin(np.pi * np.clip(u / w, 0, 1)) * np.sin(np.pi * np.clip(v / h, 0, 1)))
    height += 0.15 * (r2 - 0.5) + 0.02 * grain
    height = np.where(joint, -0.3, height)
    m_per_px = TILE_M / px
    hscale = st["bevel_m"] * 0.6
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * hscale / (2 * m_per_px)
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * hscale / (2 * m_per_px)
    nrm = np.dstack([-gx, gy, np.ones_like(gx)])            # image rows run down: +v is -y (OpenGL-style green up)
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    normal = ((nrm * 0.5 + 0.5) * 255).round().astype(np.uint8)
    ao = np.where(joint, 0.55, 0.8 + 0.2 * top)
    rough = np.clip(st["rough"] + 0.08 * (r3 - 0.5) + np.where(joint, 0.1, 0.0), 0, 1)
    orm = np.dstack([ao, rough, np.zeros_like(ao)])
    orm = (np.clip(orm, 0, 1) * 255).round().astype(np.uint8)
    return base_color, normal, orm


def _cracks(px: int, n: int, rng, m_per_px: float):
    """Darkening factor (px x px, 1 = none) of n seamless cracks: random walks a few metres long (hairline, 1-2 mm,
    or sealed with bitumen, 8-15 mm), drawn modulo the tile so they wrap."""
    out = np.ones((px, px))
    for k in range(n):
        sealed = k % 2 == 1
        width = (0.012 if sealed else 0.002) / m_per_px
        depth = 0.55 if sealed else 0.7
        length = rng.uniform(0.8, 2.5) / m_per_px
        x, y = rng.uniform(0, px, 2)
        ang = rng.uniform(0, 2 * np.pi)
        steps = max(int(length / max(width, 1.0)), 8)
        step = length / steps
        for _ in range(steps):
            ang += rng.normal(0, 0.25)
            x, y = x + step * np.cos(ang), y + step * np.sin(ang)
            r = max(width / 2, 0.5)
            i0, i1 = int(np.floor(y - r)), int(np.ceil(y + r))
            j0, j1 = int(np.floor(x - r)), int(np.ceil(x + r))
            for i in range(i0, i1 + 1):
                for j in range(j0, j1 + 1):
                    d = np.hypot(i - y, j - x)
                    a = np.clip(r + 0.5 - d, 0, 1)
                    if a > 0:
                        out[i % px, j % px] = min(out[i % px, j % px], 1 - (1 - depth) * a)
    return out


def _asphalt(st: dict, px: int, seed: int, tile_m: float = TILE_M):
    """An asphalt tile: chippings (a few mm, coloured from the style's mix) in a binder of the base colour, seamless
    (every pattern wraps at the tile edge), slight wear patches, the style's cracks; the normal from the chippings'
    relief."""
    rng = np.random.default_rng(seed)
    m_per_px = tile_m / px

    def blur(a, r):         # seamless box blur (wraps)
        out = a.copy()
        for _ in range(2):
            acc = np.zeros_like(out)
            for d in range(-r, r + 1):
                acc += np.roll(out, d, 0)
            out = acc / (2 * r + 1)
            acc = np.zeros_like(out)
            for d in range(-r, r + 1):
                acc += np.roll(out, d, 1)
            out = acc / (2 * r + 1)
        return out
    noise = rng.random((px, px))
    chip_r = max(1, int(round(0.003 / m_per_px)))           # ~3 mm chippings
    chips = blur(noise, chip_r)
    chips = (chips - chips.mean()) / max(chips.std(), 1e-6)
    pick = rng.random((px, px))
    pick = blur(pick, chip_r)
    pick = (pick - pick.min()) / max(np.ptp(pick), 1e-6)
    col = np.broadcast_to(np.array(st["rgb"], float), (px, px, 3)).copy()
    acc = 0.0
    top = chips > 0.6                                         # the chippings standing out of the binder
    for rgb, share in st["mix"]:
        m = top & (pick >= acc) & (pick < acc + share)
        col[m] = rgb
        acc += share
    grain = blur(rng.normal(0, 1, (px, px)), 1)
    col *= (1 + 0.06 * grain / max(grain.std(), 1e-6) * 0.5)[..., None]
    t = (np.arange(px) + 0.5) / px * 2 * np.pi
    x, y = np.meshgrid(t, t)
    ph = rng.uniform(0, 2 * np.pi, 4)
    wear = 0.5 * np.sin(x + ph[0]) * np.sin(2 * y + ph[1]) + 0.5 * np.sin(2 * x + ph[2]) * np.sin(y + ph[3])
    col *= (1 + st["spread"][0] * wear)[..., None]
    col[..., 2] *= 1 + st["spread"][1] * wear                 # worn spots a little browner
    crack = _cracks(px, st.get("cracks", 0), rng, m_per_px) if st.get("cracks") else None
    if crack is not None:
        col *= crack[..., None]
    base_color = np.clip(col, 0, 255).astype(np.uint8)
    height = np.clip(chips, -1.5, 2.5) * 0.4
    if crack is not None:
        height -= (1 - crack) * 2.0                           # the cracks are grooves
    hscale = st["bevel_m"]
    gx = (np.roll(height, -1, 1) - np.roll(height, 1, 1)) * hscale / (2 * m_per_px)
    gy = (np.roll(height, -1, 0) - np.roll(height, 1, 0)) * hscale / (2 * m_per_px)
    nrm = np.dstack([-gx, gy, np.ones_like(gx)])
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    normal = ((nrm * 0.5 + 0.5) * 255).round().astype(np.uint8)
    ao = np.clip(0.85 + 0.08 * np.clip(chips, -2, 2), 0, 1)
    rough = np.clip(st["rough"] - 0.05 * top + 0.03 * grain / max(grain.std(), 1e-6), 0, 1)
    orm = (np.clip(np.dstack([ao, rough, np.zeros_like(ao)]), 0, 1) * 255).round().astype(np.uint8)
    return base_color, normal, orm


def write(style: str, out_dir: Path, prefix: str, px: int = 2048) -> dict:
    """Write T_<prefix>_paving_<style>_{d,n,orm}.png; returns the manifest texture entry (paths relative to ue/)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    d, n, o = render(style, px)
    names = {}
    for slot, img, suf in (("base_color", d, "d"), ("normal", n, "n"), ("orm", o, "orm")):
        p = out_dir / f"T_{prefix}_paving_{style}_{suf}.png"
        Image.fromarray(img).save(p, optimize=True)
        names[slot] = f"textures/{p.name}"
    names["source"] = "procedural (tools/paving_textures.py)"
    return names


def paving_detail(d: Path, px: int = 1024) -> dict:
    """The generated paving maps of the ground's street-scale detail (ue/twin_lawn.py, twin_materials.PAVING_SHARED):
    clinker, concrete pavers and (round 73) grey asphalt from tools/paving_textures.py (nothing from imagery),
    written into ``d`` once, and their mean linear luma (the master divides by it: a brightness pattern of mean 1). Returns the lawn_material keys."""
    out, lum = {}, {}
    for style in ("clinker", "pavers", "asphalt"):
        dp, np_ = d / f"T_Paving_{style}_d.png", d / f"T_Paving_{style}_n.png"
        if not dp.exists() or not np_.exists():
            col, nrm, _ = render(style, px, tile_m=ASPHALT_TILE_M if style == "asphalt" else TILE_M)
            Image.fromarray(col).save(dp, optimize=True)
            Image.fromarray(nrm).save(np_, optimize=True)
        lum[style] = linear_luma(np.asarray(Image.open(dp).convert("RGB")))
        out[f"{style}_d"], out[f"{style}_n"] = "textures/lawn/" + dp.name, "textures/lawn/" + np_.name
    out["paving_tile_m"] = TILE_M
    out["paving_scalars"] = {"Clinker Luma": round(lum["clinker"], 5), "Pavers Luma": round(lum["pavers"], 5),
                             "Paving Tile M": TILE_M, "Asphalt Luma": round(lum["asphalt"], 5),
                             "Asphalt Tile M": ASPHALT_TILE_M}
    return out


def linear_luma(rgb) -> float:
    """Mean linear-light luma (Rec. 709) of an sRGB uint8 image: what a shader reads from an sRGB texture."""
    c = np.asarray(rgb, np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float((lin @ np.array([0.2126, 0.7152, 0.0722])).mean())


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--px", type=int, default=2048)
    ap.add_argument("--prefix", default="Preview")
    args = ap.parse_args(argv)
    for s in STYLES:
        print(s, write(s, Path(args.out), args.prefix, args.px))


if __name__ == "__main__":
    main()
