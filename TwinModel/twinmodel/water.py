"""The water of a twin: where the water bodies are, how high their surface stands and the bed under them.

The terrain models leave water empty and the elevation ingest fills those cells from their neighbours
(``ingest.elevation._fill_nan``; AHN has no data on water at all), so before this step a twin's harbours, rivers and
canals came out as interpolated land at the height of their banks. The road profiles keep that land fill (a bridge
deck is profiled from the banks, not from the river bed); the export (``export.ue.export_ue``) takes the terrain
under the water from here instead:

* **bodies**: the water polygons of the place (``ingest.water_data``: OSM ``natural=water``, ``waterway=riverbank``,
  ``water=*``, ``landuse=reservoir|basin``, the sea from ``natural=coastline``, wide waterway lines; in the
  Netherlands the BGT's ``waterdeel``; a port tile's ``water_5m.npz`` / ``water.geojson`` where given), merged into
  connected bodies so one river has one surface;
* **level**: a port tile's navigable water and the sea at 0 m (NAP / mean sea level); else the terrain model inside
  the body where it measured the water surface (Copernicus, GSI, ICGC ...), else the body's banks (a low percentile
  of the terrain 2 m outside it) less a freeboard by kind (``FREEBOARD_M``: an estimate); a long river is sloped
  along its axis when its banks fall consistently the way it flows (``river_slope``), else flat;
* **bed**: measured where a national survey has it (Rijkswaterstaat bodemhoogte in the Netherlands, a port tile's
  beds), else estimated (``estimated_depth``: a depth by kind and local width, documented as such in the manifest)
  with a bank-to-centre profile: from the land at a natural bank down to the water at 1:``BANK_TOP_RUN``, under
  it to the depth over a 1:``BANK_RUN`` slope (parabolic), and straight down at quay walls (BGT ``kademuur`` / ``walbescherming``, OSM ``man_made=quay``, and any
  edge an at-grade pavement, road or building stands on);
* **userdata**: the bodies as an OpenDRIVE ``<userData code="twinWater">`` element ("<body> <level> x,y x,y ..." per
  ring in CARLA metres: x east, y south), so a simulator can read the level's water without the export (coupled-carla
  floats its ships on it and lays no water of its own over it).

Everything here is offline and unit-tested (tests/test_water.py); the downloads live in ``ingest.water_data``.
"""
from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

import numpy as np
import shapely
from shapely.geometry import LineString, MultiLineString, MultiPolygon, Point, Polygon, box, mapping, shape
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

log = logging.getLogger("twinmodel.water")

SCHEMA = "twinmodel-water/1"
USERDATA_CODE = "twinWater"
# kinds: what the water is (OSM water=*, BGT plus_type / type), which decides its freeboard and estimated depth
MOVING = ("river", "canal", "stream", "ditch", "harbour", "sea")      # drawn with the river material
STILL = ("lake", "pond", "basin", "reservoir", "water")               # drawn with the lake material
KINDS = MOVING + STILL
# freeboard: how far the water stands under its banks where no survey gives its level (an estimate; typical urban
# values: city canals 1.0-1.5 m under the quay, managed rivers ~0.8 m under their banks, ponds ~0.4 m)
FREEBOARD_M = {"river": 0.8, "canal": 1.0, "stream": 0.4, "ditch": 0.3, "harbour": 1.5, "sea": 0.0,
               "lake": 0.5, "pond": 0.4, "basin": 0.5, "reservoir": 1.0, "water": 0.5}
BANK_RUN = 2.5           # under the water a natural bank falls 1 m over this many metres (a 1:2.5 slope) to the bed
BANK_TOP_RUN = 1.5       # above the water it falls 1:1.5 from the land to the waterline (the export's land slab can
                         # stand well over the level at the outline: a flat top slope left a dry strip in the water)
BANK_TOP_MAX_M = 1.0     # and reaches the waterline within this distance of the outline (higher banks are steeper)
BED_SMOOTH_FRAC = 0.5     # the estimated depth is smoothed over half the body's width (a Gaussian's sigma) ...
BED_SMOOTH_MIN_M = 2.0
BED_SMOOTH_MAX_M = 15.0   # ... at most this
MIN_DEPTH_M = 0.2        # the bed is at least this far under the surface (a survey value is kept as it is)
RIM_OFFSET_M = 2.0       # the banks are read this far outside the body
RIM_PCT = 10.0           # the banks' low percentile: the water stands under the lowest bank, not the average
INSIDE_PCT = 20.0        # a terrain model that measured the water: this percentile of it inside the body
QUAY_REACH_M = 1.5       # a body edge this close to a mapped quay line or polygon is a quay
STEEP_BANK_M = 2.0       # an edge whose land stands this far over the water is a wall (a river in a walled channel)
HARD_REACH_M = 0.6       # ... and this close to an at-grade pavement, road or building (a path a metre or two from
                         # the water usually runs along a grassy bank, one on its edge along a wall)
BUILDING_FREEBOARD_M = 0.3  # an estimated level stands at least this far under the ground where a building meets the
                         # water (its ground floor stays dry; a measured level only has to stay under that ground)
BUILDING_EDGE_PCT = 5.0  # ... the ground there read as this low percentile of the land along the building edges
SLOPE_MIN_LEN_M = 300.0  # a river shorter than this stays flat
SLOPE_MAX = 0.003        # at most 3 m per km
SLOPE_MIN_DROP_M = 0.15  # a fitted drop smaller than this over the river's length stays flat
SEA_LEVEL_M = 0.0
CULVERT_SLIVER_M2 = 200.0  # a piece of water this small left against a culvert is dropped
NARROW_CANAL_M = 6.0     # a canal narrower than this (BGT waterloop without a class is mostly ditches) is a stream
GRID_MAX_CELLS = 12_000_000


def estimated_depth(kind: str, width: float) -> float:
    """Estimated depth (m) of a water body of ``kind`` where it is ``width`` m wide: a documented estimate for when no
    survey measured the bed (rivers ~6 % of their width, city canals 2.5-3 m, streams under a metre ...), clamped to
    what such water usually is."""
    w = max(float(width), 0.5)
    lo_hi = {"river": (0.5 + 0.06 * w, 1.0, 10.0), "canal": (0.5 + 0.08 * w, 1.5, 6.0),
             "stream": (0.15 * w, 0.3, 1.5), "ditch": (0.2 * w, 0.3, 1.0),
             "harbour": (4.0 + 0.02 * w, 5.0, 16.0), "sea": (3.0 + 0.01 * w, 4.0, 20.0),
             "lake": (0.5 + 0.02 * w, 1.0, 12.0), "reservoir": (1.0 + 0.03 * w, 2.0, 12.0),
             "pond": (0.3 + 0.05 * w, 0.6, 3.0), "basin": (0.3 + 0.05 * w, 0.6, 3.0),
             "water": (0.4 + 0.05 * w, 0.6, 4.0)}
    d, lo, hi = lo_hi.get(kind, lo_hi["water"])
    return float(min(max(d, lo), hi))


def kind_of(tags: dict) -> Optional[str]:
    """The water kind of OSM tags (an area), or None when they are not open water (culverts, covered or underground
    water, dry ditches)."""
    t = tags or {}
    if t.get("tunnel") not in (None, "", "no") or t.get("covered") not in (None, "", "no"):
        return None
    # a fountain's basin stands on its plaza with a rim (Salamanca, Midtown, Zurich HB, 2026-12-06): burnt down a
    # freeboard under the paving with walls around it, it would be a pit in the square that walkers fall into
    if t.get("amenity") == "fountain" or (t.get("water") or "").lower() == "fountain":
        return None
    try:
        if int(round(float(t.get("layer", 0)))) < 0:
            return None
    except (TypeError, ValueError):
        pass
    w = (t.get("water") or "").lower()
    by_water = {"river": "river", "oxbow": "lake", "canal": "canal", "lock": "canal", "moat": "canal",
                "stream": "stream", "ditch": "ditch", "drain": "ditch", "lake": "lake", "lagoon": "lake",
                "pond": "pond", "fishpond": "pond", "reflecting_pool": "pond", "basin": "basin",
                "wastewater": "basin", "reservoir": "reservoir", "harbour": "harbour", "bay": "sea"}
    if w in by_water:
        return by_water[w]
    if t.get("waterway") == "riverbank":
        return "river"
    if t.get("waterway") == "dock":
        return "harbour"
    if t.get("landuse") in ("reservoir", "basin"):
        return t["landuse"]
    if t.get("natural") == "water" or w:
        return "water"
    return None


def kind_of_bgt(props: dict) -> Optional[str]:
    """The water kind of a BGT waterdeel (``type`` / ``plus_type``), None for dry ditches."""
    t, plus = (props.get("type") or "").lower(), (props.get("plus_type") or "").lower()
    if "greppel" in t or "droge" in t:
        return None
    if t == "zee":
        return "sea"
    by_plus = {"rivier": "river", "kanaal": "canal", "gracht": "canal", "beek": "stream", "sloot": "ditch",
               "haven": "harbour", "meer, plas, ven, vijver": "pond", "meer": "lake", "plas": "lake",
               "ven": "pond", "vijver": "pond", "bron": "pond"}
    if plus in by_plus:
        return by_plus[plus]
    if t == "watervlakte":
        return "water"
    if t == "waterloop":
        return "canal"
    return "water"


# --------------------------------------------------------------------------- bodies

@dataclass
class WaterBody:
    """One connected water body in model space (metres, x east, y north; z = the terrain model's heights)."""
    id: int
    geometry: BaseGeometry
    kind: str = "water"
    name: str = ""
    sources: list[str] = field(default_factory=list)
    level: Optional[float] = None         # surface z at the centroid
    gradient: tuple[float, float] = (0.0, 0.0)   # dz/dx, dz/dy of a sloped river (0, 0: flat)
    level_source: str = ""                 # "port tile", "sea", "terrain model", "banks (estimate)"
    width: float = 0.0                     # widest inscribed width, m
    navigable: bool = False

    @property
    def centroid(self) -> tuple[float, float]:
        c = self.geometry.centroid
        return float(c.x), float(c.y)

    def surface_z(self, x, y):
        cx, cy = self.centroid
        gx, gy = self.gradient
        lv = float(self.level or 0.0)
        return lv + gx * (np.asarray(x, dtype=float) - cx) + gy * (np.asarray(y, dtype=float) - cy)

    def as_dict(self) -> dict:
        return {"id": self.id, "kind": self.kind, "name": self.name, "sources": self.sources,
                "level_m": None if self.level is None else round(float(self.level), 3),
                "gradient": [round(float(g), 6) for g in self.gradient], "level_source": self.level_source,
                "width_m": round(float(self.width), 1), "area_m2": round(float(self.geometry.area), 1),
                "navigable": bool(self.navigable)}


@dataclass
class Candidate:
    """A water polygon from one source before the bodies are merged."""
    geometry: BaseGeometry
    kind: str
    source: str            # "port tile", "bgt", "osm", "osm line", "osm coastline"
    name: str = ""
    navigable: bool = False
    level: Optional[float] = None      # a level the source gives (port tile: NAP 0)


SOURCE_RANK = {"port tile": 0, "bgt": 1, "osm": 2, "osm coastline": 3, "osm line": 4}


def _polys(g: Optional[BaseGeometry]) -> list[Polygon]:
    if g is None or g.is_empty:
        return []
    if isinstance(g, Polygon):
        return [g]
    if isinstance(g, MultiPolygon):
        return list(g.geoms)
    if hasattr(g, "geoms"):
        out = []
        for p in g.geoms:
            out += _polys(p)
        return out
    return []


def _clean(g: BaseGeometry, min_area: float = 1.0) -> BaseGeometry:
    if g is None or g.is_empty:
        return Polygon()
    if not g.is_valid:
        g = shapely.make_valid(g)
    ps = [p for p in _polys(g) if p.area >= min_area]
    return unary_union(ps) if ps else Polygon()


def merge_bodies(cands: Iterable[Candidate], extent: Optional[BaseGeometry] = None,
                 min_area: float = 4.0, covered: Optional[BaseGeometry] = None) -> list[WaterBody]:
    """Connected water bodies from the candidates: each source covers only what a better source (``SOURCE_RANK``:
    port tile, BGT, OSM areas, the coastline's sea, OSM lines) left, then touching pieces join, so a river split into
    127 BGT polygons is one body with one surface. A body's kind is that of its largest piece (by area); its name the
    first name given; ``navigable`` if any piece is. ``covered``: where the water runs underground (culverts, from
    OSM's tunnel/covered waterways): no water there whatever the areas say."""
    cands = sorted(cands, key=lambda c: SOURCE_RANK.get(c.source, 9))
    has_cover = covered is not None and not covered.is_empty
    taken = covered if has_cover else Polygon()
    pieces: list[tuple[Polygon, Candidate]] = []
    for c in cands:
        g = _clean(c.geometry)
        if extent is not None:
            g = _clean(g.intersection(extent))
        if g.is_empty:
            continue
        if not taken.is_empty:
            g = _clean(g.difference(taken))
        if g.is_empty or g.area < min_area:
            continue
        for p in _polys(g):
            pieces.append((p, c))
        taken = unary_union([taken, g])
    if not pieces:
        return []
    whole = unary_union([p.buffer(0.05) for p, _ in pieces]).buffer(-0.05)
    bodies = []
    for comp in sorted(_polys(_clean(whole, min_area)), key=lambda p: -p.area):
        if has_cover and comp.area < CULVERT_SLIVER_M2 and comp.distance(covered) < 0.5:
            continue            # what a culvert's cut leaves of an area at its mouth: still under the street
        inside = [(p, c) for p, c in pieces if comp.buffer(0.1).contains(p.representative_point())]
        if not inside:
            continue
        by_kind: dict[str, float] = {}
        for p, c in inside:
            by_kind[c.kind] = by_kind.get(c.kind, 0.0) + p.area
        kind = max(by_kind, key=by_kind.get)
        if "sea" in by_kind and by_kind["sea"] > 0.2 * comp.area:
            kind = "sea"
        name = next((c.name for _, c in inside if c.name), "")
        lv = [c.level for _, c in inside if c.level is not None]
        b = WaterBody(id=len(bodies), geometry=comp, kind=kind, name=name,
                      sources=sorted({c.source for _, c in inside}, key=lambda s: SOURCE_RANK.get(s, 9)),
                      navigable=any(c.navigable for _, c in inside))
        if lv:
            b.level, b.level_source = float(np.median(lv)), inside[0][1].source
        bodies.append(b)
    return bodies


def coastline_sea(lines: list[LineString], extent: Polygon) -> BaseGeometry:
    """The sea inside ``extent`` from OSM coastline ways (land on their left, water on their right): the extent cut
    by the coastline, every piece on the coastline's right-hand side."""
    from shapely.ops import linemerge, split
    if not lines:
        return Polygon()
    merged = linemerge(MultiLineString([ln for ln in lines if ln.length > 0]))
    segs = list(merged.geoms) if hasattr(merged, "geoms") else [merged]
    cut = extent
    try:
        cut = split(extent, MultiLineString([s for s in segs if s.intersects(extent)]))
    except Exception:  # noqa: BLE001 - a coastline that does not cross the extent cleanly
        return Polygon()
    sea = []
    for piece in getattr(cut, "geoms", [cut]):
        if piece.area <= 1.0:
            continue
        p = piece.representative_point()
        best, side = None, 0.0
        for s in segs:
            d = s.distance(p)
            if best is None or d < best:
                t = s.project(p)
                a = s.interpolate(max(t - 0.5, 0.0))
                b = s.interpolate(min(t + 0.5, s.length))
                side = (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x)
                best = d
        if side < 0:          # right of the coastline's direction: the sea
            sea.append(piece)
    return unary_union(sea) if sea else Polygon()


# --------------------------------------------------------------------------- levels

def _ring_points(g: BaseGeometry, offset: float, step: float = 2.0) -> np.ndarray:
    pts = []
    for p in _polys(g.buffer(offset, join_style="mitre", mitre_limit=2.0)):
        for ring in [p.exterior]:
            line = LineString(ring.coords)
            n = max(4, int(line.length / step))
            for k in range(n):
                q = line.interpolate(k / n, normalized=True)
                pts.append((q.x, q.y))
    return np.asarray(pts, dtype=float).reshape(-1, 2)


def _inside_points(g: BaseGeometry, step: float, inset: float = 2.0, cap: int = 20000) -> np.ndarray:
    g2 = g.buffer(-inset)
    if g2.is_empty:
        g2 = g
    x0, y0, x1, y1 = g2.bounds
    step = max(step, math.sqrt(max(g2.area, 1.0) / cap))
    xs, ys = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    xs, ys = xs.ravel(), ys.ravel()
    ok = shapely.contains_xy(g2, xs, ys)
    return np.column_stack([xs[ok], ys[ok]])


def _dem_measures_water(elevation) -> bool:
    """True when the terrain model has values on water (Copernicus, GSI, ICGC, 3DEP ...); AHN has none there and its
    water cells are its neighbours' heights (``_fill_nan``)."""
    src = (getattr(elevation, "source", "") or "").lower() + " " + (getattr(elevation, "detail", "") or "").lower()
    return "ahn" not in src


def river_slope(body: WaterBody, dem_z: Callable, flow: Optional[list[LineString]] = None) -> tuple[float, float]:
    """(dz/dx, dz/dy) of a long river from its banks, (0, 0) when the data do not give a consistent fall: the banks'
    low percentile in 100 m bins along the body's long axis, a straight line fitted through them, kept when the
    fall over the river's length is at least ``SLOPE_MIN_DROP_M``, at most ``SLOPE_MAX``, fits the bins (R^2 >= 0.5)
    and, where OSM gives the waterway's direction, runs downstream."""
    rect = body.geometry.minimum_rotated_rectangle
    xy = np.asarray(rect.exterior.coords)[:4]
    e1, e2 = xy[1] - xy[0], xy[2] - xy[1]
    axis = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    length = float(np.hypot(*axis))
    if length < SLOPE_MIN_LEN_M:
        return 0.0, 0.0
    u = axis / length
    rim = _ring_points(body.geometry, RIM_OFFSET_M)
    if len(rim) < 20:
        return 0.0, 0.0
    z = np.asarray(dem_z(rim[:, 0], rim[:, 1]), dtype=float)
    cx, cy = body.centroid
    t = (rim[:, 0] - cx) * u[0] + (rim[:, 1] - cy) * u[1]
    bins = np.floor((t - t.min()) / 100.0).astype(int)
    tb, zb = [], []
    for k in np.unique(bins):
        m = bins == k
        if m.sum() >= 5:
            tb.append(float(t[m].mean()))
            zb.append(float(np.percentile(z[m], RIM_PCT)))
    if len(tb) < 3:
        return 0.0, 0.0
    tb, zb = np.asarray(tb), np.asarray(zb)
    a, b = np.polyfit(tb, zb, 1)
    pred = a * tb + b
    ss = float(((zb - zb.mean()) ** 2).sum())
    r2 = 1.0 - float(((zb - pred) ** 2).sum()) / ss if ss > 1e-9 else 0.0
    if abs(a) * length < SLOPE_MIN_DROP_M or abs(a) > SLOPE_MAX or r2 < 0.5:
        return 0.0, 0.0
    if flow:
        down = 0.0
        for ln in flow:
            c = np.asarray(ln.coords)[:, :2]
            if len(c) >= 2 and body.geometry.buffer(5.0).intersects(ln):
                d = c[-1] - c[0]
                down += float(d[0] * u[0] + d[1] * u[1])
        if down != 0.0 and np.sign(down) == np.sign(a):     # rising downstream: not a fall the banks can show
            return 0.0, 0.0
    return float(a * u[0]), float(a * u[1])


def estimate_levels(bodies: list[WaterBody], elevation, flow: Optional[list[LineString]] = None,
                    sea_level: float = SEA_LEVEL_M) -> None:
    """Sets every body's ``level``, ``gradient``, ``level_source`` and ``width`` (see the module docstring)."""
    def dem_z(x, y):
        if elevation is None:
            return np.zeros(np.shape(x))
        return np.asarray(elevation.sample(x, y), dtype=float)

    measured = elevation is not None and _dem_measures_water(elevation)
    for b in bodies:
        b.width = 2.0 * _max_inscribed(b.geometry)
        if b.kind == "canal" and b.width < NARROW_CANAL_M:      # a "canal" a few metres wide is a brook or a ditch
            b.kind = "stream" if b.width >= 2.5 else "ditch"
        if b.level is not None:
            b.level_source = b.level_source or "given"
            continue
        if b.kind == "sea":
            b.level, b.level_source = float(sea_level), "sea (mean sea level)"
            continue
        if measured:
            pts = _inside_points(b.geometry, 2.0)
            if len(pts) >= 4:
                b.level = float(np.percentile(dem_z(pts[:, 0], pts[:, 1]), INSIDE_PCT))
                b.level_source = "terrain model on the water"
        if b.level is None:
            rim = _ring_points(b.geometry, RIM_OFFSET_M)
            if len(rim):
                b.level = float(np.percentile(dem_z(rim[:, 0], rim[:, 1]), RIM_PCT)) - FREEBOARD_M.get(b.kind, 0.5)
                b.level_source = "banks less a freeboard (estimate)"
            else:
                b.level, b.level_source = 0.0, "none (0)"
        if b.kind in ("river", "stream"):
            g = river_slope(b, dem_z, flow)
            if g != (0.0, 0.0):
                b.gradient = g
                b.level_source += ", sloped along the river"


def clamp_levels(bodies: list[WaterBody], land_z: Callable, margin: float = 0.05,
                 buildings: Optional[BaseGeometry] = None) -> int:
    """No estimated surface above its own banks: an estimated level is lowered to the 5th percentile of the land
    along the body's edge less ``margin`` (given levels, the sea's and a port tile's, stay). With ``buildings``
    (footprints) also under the ground wherever a building stands on the edge: the ``BUILDING_EDGE_PCT`` percentile
    of the land along those stretches less ``BUILDING_FREEBOARD_M`` (an estimated level; ``margin`` for one a terrain
    model measured). The 5 % the first rule lets through were the low ground at a building on a canal's end
    (EhvCentre's Eindhovensch Kanaal, water62): its ground floor stood in the water. Returns how many moved."""
    n = 0
    has_b = buildings is not None and not buildings.is_empty
    if has_b:
        shapely.prepare(buildings)
    for b in bodies:
        if b.level is None or b.level_source.startswith(("given", "sea", "port tile")):
            continue
        pts = _ring_points(b.geometry, 0.5)
        if len(pts) < 4:
            continue
        land = np.asarray(land_z(pts[:, 0], pts[:, 1]), dtype=float)
        surf = b.surface_z(pts[:, 0], pts[:, 1])
        over = float(np.percentile(surf - land, 95)) + margin
        why = "its banks"
        if has_b:
            at = shapely.dwithin(shapely.points(pts[:, 0], pts[:, 1]), buildings, HARD_REACH_M)
            at &= np.isfinite(land)
            if at.sum() >= 2:
                fb = BUILDING_FREEBOARD_M if "estimate" in b.level_source else margin
                over_b = float(np.percentile(surf[at] - land[at], 100.0 - BUILDING_EDGE_PCT)) + fb
                if over_b > over:
                    over, why = over_b, "the buildings on its edge"
        if over > 0:
            b.level = float(b.level) - over
            b.level_source += f", lowered {over:.2f} m under {why}"
            n += 1
    return n


def cut_buildings(bodies: list[WaterBody], buildings: Optional[BaseGeometry], min_area: float = 4.0) -> list[WaterBody]:
    """The bodies less the building footprints: no water inside a building (a water polygon drawn under a building
    on the edge, or a building standing in the water on piles, is the building's), so the levels read the ground at
    its walls, the walls along them are quays and the OpenDRIVE's twinWater has no water inside a building. A body
    a building covers whole goes; the ids are numbered again in order."""
    if buildings is None or buildings.is_empty or not bodies:
        return bodies
    shapely.prepare(buildings)
    out = []
    for b in bodies:
        if shapely.intersects(buildings, b.geometry):
            g = _clean(b.geometry.difference(buildings), 1.0)
            if g.is_empty or g.area < min_area:
                continue
            b.geometry = g
        b.id = len(out)
        out.append(b)
    return out


def _max_inscribed(g: BaseGeometry) -> float:
    """Radius of the largest circle inside g (shapely's pole of inaccessibility; 0 for an empty one)."""
    best = 0.0
    for p in _polys(g):
        try:
            c = shapely.maximum_inscribed_circle(p, tolerance=max(0.25, math.sqrt(p.area) / 200.0))
            best = max(best, float(c.length))
        except Exception:  # noqa: BLE001 - older shapely: fall back on the area/perimeter ratio
            best = max(best, 2.0 * p.area / max(p.length, 1e-6))
    return best


# --------------------------------------------------------------------------- bed

SRC_NONE, SRC_ESTIMATE, SRC_MEASURED, SRC_TILE_MEASURED, SRC_TILE_ESTIMATE, SRC_TUNNEL = 0, 1, 2, 3, 4, 5
SRC_NAMES = {SRC_ESTIMATE: "estimated (depth by kind and width, bank profile)", SRC_MEASURED: "measured (survey)",
             SRC_TILE_MEASURED: "port tile: measured", SRC_TILE_ESTIMATE: "port tile: estimated",
             SRC_TUNNEL: "raised over a tunnel"}


@dataclass
class BedGrid:
    """The bed on a regular grid in model space: ``z[j, i]`` at ``x = x0 + i * res``, ``y = y0 + j * res`` (cell
    centres, rows increasing with y), NaN off the water except the natural banks' land cells (the land's z, source
    0, body -1); ``source`` per cell (``SRC_*``), ``body`` id (-1 off the water)."""
    x0: float
    y0: float
    res: float
    z: np.ndarray
    source: np.ndarray
    body: np.ndarray

    def _ij(self, x, y):
        fi = (np.asarray(x, dtype=float) - self.x0) / self.res
        fj = (np.asarray(y, dtype=float) - self.y0) / self.res
        return fi, fj

    def sample(self, x, y):
        """Bilinear bed z over the valid cells around (x, y); the nearest valid cell where a neighbour is off the water;
        NaN off the grid or more than two cells from the water."""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        y = np.atleast_1d(np.asarray(y, dtype=float))
        fi, fj = self._ij(x, y)
        h, w = self.z.shape
        i0 = np.floor(fi).astype(int)
        j0 = np.floor(fj).astype(int)
        out = np.full(x.shape, np.nan)
        num = np.zeros(x.shape)
        den = np.zeros(x.shape)
        for di in (0, 1):
            for dj in (0, 1):
                ii, jj = i0 + di, j0 + dj
                ok = (ii >= 0) & (ii < w) & (jj >= 0) & (jj < h)
                zz = np.full(x.shape, np.nan)
                zz[ok] = self.z[jj[ok], ii[ok]]
                wt = (1.0 - np.abs(fi - ii)) * (1.0 - np.abs(fj - jj))
                good = np.isfinite(zz)
                num[good] += wt[good] * zz[good]
                den[good] += wt[good]
        has = den > 1e-9
        out[has] = num[has] / den[has]
        miss = ~has
        if miss.any():
            ii = np.clip(np.round(fi[miss]).astype(int), 0, w - 1)
            jj = np.clip(np.round(fj[miss]).astype(int), 0, h - 1)
            near = np.full(ii.shape, np.nan)
            for r in (1, 2):
                for di in range(-r, r + 1):
                    for dj in range(-r, r + 1):
                        a, b = np.clip(ii + di, 0, w - 1), np.clip(jj + dj, 0, h - 1)
                        v = self.z[b, a]
                        take = np.isnan(near) & np.isfinite(v)
                        near[take] = v[take]
            out[miss] = near
        return out

    def body_at(self, x, y):
        fi, fj = self._ij(x, y)
        h, w = self.z.shape
        i = np.clip(np.round(fi).astype(int), 0, w - 1)
        j = np.clip(np.round(fj).astype(int), 0, h - 1)
        return self.body[j, i]

    def to_npz(self, path: Path) -> None:
        np.savez_compressed(path, z=self.z.astype(np.float32), source=self.source, body=self.body,
                            x0=self.x0, y0=self.y0, res=self.res)

    @classmethod
    def from_npz(cls, path: Path) -> "BedGrid":
        d = np.load(path)
        return cls(float(d["x0"]), float(d["y0"]), float(d["res"]), d["z"].astype(float), d["source"], d["body"])


@dataclass
class Measured:
    """A measured bed (or a port tile's bed) on a model-space grid: ``z[j, i]`` at ``x0 + i * res``, ``y0 + j * res``,
    NaN where unmeasured; ``source`` per cell (``SRC_MEASURED``, ``SRC_TILE_MEASURED``, ``SRC_TILE_ESTIMATE``)."""
    x0: float
    y0: float
    res: float
    z: np.ndarray
    source: np.ndarray
    credit: str = ""

    def sample(self, x, y):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        i = np.round((x - self.x0) / self.res).astype(int)
        j = np.round((y - self.y0) / self.res).astype(int)
        h, w = self.z.shape
        ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
        z = np.full(x.shape, np.nan)
        s = np.zeros(x.shape, np.uint8)
        z[ok], s[ok] = self.z[j[ok], i[ok]], self.source[j[ok], i[ok]]
        return z, s


def _rasterize(shapes: list[tuple[BaseGeometry, int]], x0: float, y0: float, res: float, w: int, h: int,
               dtype="int32", fill=0) -> np.ndarray:
    """Rows increasing with y (like the Elevation grids): rasterio's north-up raster flipped."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    if not shapes:
        return np.full((h, w), fill, dtype=dtype)
    tr = from_origin(x0 - res / 2, y0 - res / 2 + h * res, res, res)
    a = rasterize([(mapping(g), int(v)) for g, v in shapes if g is not None and not g.is_empty],
                  out_shape=(h, w), transform=tr, fill=fill, dtype=dtype, all_touched=False)
    return a[::-1].copy()


def quay_edges(bodies: list[WaterBody], quay_lines: list[BaseGeometry], hard: Optional[BaseGeometry],
               reach: float = QUAY_REACH_M, hard_reach: float = HARD_REACH_M) -> BaseGeometry:
    """The parts of the bodies' edges that are walls: within ``reach`` of a mapped quay line or polygon (BGT
    kademuur / walbescherming, OSM man_made=quay) or within ``hard_reach`` of ``hard`` ground (at-grade pavements, roads, buildings: a
    street on the water's edge stands on a quay wall)."""
    near = [g.buffer(reach) for g in quay_lines if g is not None and not g.is_empty]
    if hard is not None and not hard.is_empty:
        near.append(hard.buffer(hard_reach))
    if not near:
        return LineString()
    zone = unary_union(near)
    edges = unary_union([b.geometry.boundary for b in bodies])
    return edges.intersection(zone)


def steep_edges(bodies: list[WaterBody], land_z: Callable, height: float = STEEP_BANK_M,
                step: float = 1.0) -> BaseGeometry:
    """The parts of the bodies' edges where the land (sampled 0.5 m outside) stands ``height`` m or more over the
    water's surface: a walled channel, which an earth bank cannot be at that height and width."""
    out = []
    for b in bodies:
        if b.level is None:
            continue
        for p in _polys(b.geometry):
            for ring in [p.exterior] + list(p.interiors):
                line = LineString(ring.coords)
                n = max(4, int(line.length / step))
                t = np.linspace(0.0, line.length, n + 1)
                pts = np.array([(q.x, q.y) for q in (line.interpolate(v) for v in t)])
                out_pts = _outward(p, pts, 0.5)
                hi = (np.asarray(land_z(out_pts[:, 0], out_pts[:, 1]), dtype=float)
                      - b.surface_z(pts[:, 0], pts[:, 1])) >= height
                k = 0
                while k < len(hi) - 1:
                    if hi[k] and hi[k + 1]:
                        e = k + 1
                        while e < len(hi) - 1 and hi[e + 1]:
                            e += 1
                        out.append(LineString(pts[k:e + 1]))
                        k = e
                    k += 1
    return unary_union(out) if out else LineString()


def _outward(poly: Polygon, pts: np.ndarray, d: float) -> np.ndarray:
    """Each boundary point moved ``d`` out of the polygon (along the boundary's normal, the side outside it)."""
    nxt = np.roll(pts, -1, axis=0)
    prv = np.roll(pts, 1, axis=0)
    tan = nxt - prv
    ln = np.hypot(tan[:, 0], tan[:, 1])
    ln[ln < 1e-9] = 1.0
    nrm = np.column_stack([tan[:, 1], -tan[:, 0]]) / ln[:, None]
    a = pts + d * nrm
    inside = shapely.contains_xy(poly, a[:, 0], a[:, 1])
    a[inside] = pts[inside] - d * nrm[inside]
    return a


def smooth_depth(body: np.ndarray, wj: np.ndarray, wi: np.ndarray, depth: np.ndarray, bodies: list[WaterBody],
                 res: float, out: np.ndarray, level: np.ndarray) -> np.ndarray:
    """``out[k] = level[k] - smoothed depth[k]`` for the water cells (wj, wi): each body's depth field blurred by a
    Gaussian of ``BED_SMOOTH_FRAC`` x its width (``BED_SMOOTH_MIN_M`` .. ``BED_SMOOTH_MAX_M``), normalised over the
    body's own cells (its edges do not pull the depth towards zero, other bodies do not mix in)."""
    from scipy import ndimage
    grid = np.zeros(body.shape)
    grid[wj, wi] = depth
    bid = body[wj, wi]
    for b in bodies:
        m = body == b.id
        if not m.any():
            continue
        sigma = min(max(BED_SMOOTH_FRAC * b.width, BED_SMOOTH_MIN_M), BED_SMOOTH_MAX_M) / res
        if sigma < 0.75:
            continue
        pad = int(math.ceil(3 * sigma))
        sl = ndimage.find_objects(m.astype(np.int8))[0]
        sl = tuple(slice(max(s.start - pad, 0), s.stop + pad) for s in sl)
        mm = m[sl].astype(float)
        num = ndimage.gaussian_filter(grid[sl] * mm, sigma, mode="constant")
        den = ndimage.gaussian_filter(mm, sigma, mode="constant")
        sm = np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0)
        k = bid == b.id
        out[k] = level[k] - sm[wj[k] - sl[0].start, wi[k] - sl[1].start]
    return out


def bed_grid(bodies: list[WaterBody], land_z: Callable, quays: BaseGeometry = None,
             measured: Optional[list[Measured]] = None, extent: Optional[BaseGeometry] = None,
             res: Optional[float] = None, tunnels: Optional[list[tuple[BaseGeometry, Callable]]] = None) -> BedGrid:
    """The bed under every body (see the module docstring). ``land_z(x, y)``: the land surface the export lays next
    to the water (its ground slab); ``quays``: the wall edges (``quay_edges``); ``measured``: survey grids, best
    first; ``tunnels``: [(footprint, ceiling_z(x, y))]: the bed stays 0.5 m over a tunnel under the water."""
    geoms = [b.geometry for b in bodies]
    allw = unary_union(geoms)
    if allw.is_empty:
        return BedGrid(0.0, 0.0, 1.0, np.full((1, 1), np.nan), np.zeros((1, 1), np.uint8), np.full((1, 1), -1, np.int16))
    x0, y0, x1, y1 = allw.bounds
    pad = 4.0
    x0, y0, x1, y1 = x0 - pad, y0 - pad, x1 + pad, y1 + pad
    if res is None:
        res = max(1.0, math.sqrt((x1 - x0) * (y1 - y0) / GRID_MAX_CELLS))
    w, h = int(math.ceil((x1 - x0) / res)) + 1, int(math.ceil((y1 - y0) / res)) + 1
    gx0, gy0 = x0 + res / 2, y0 + res / 2
    body = _rasterize([(b.geometry, b.id + 1) for b in sorted(bodies, key=lambda b: -b.geometry.area)],
                      gx0, gy0, res, w, h) - 1
    water = body >= 0
    # where a clipped body meets the extent's edge, that edge is no bank: the water carries on past it
    open_edge = np.zeros_like(water)
    if extent is not None:
        outside = _rasterize([(extent, 1)], gx0, gy0, res, w, h) == 0
        open_edge = outside
    qmask = np.zeros_like(water)
    if quays is not None and not quays.is_empty:
        qmask = _rasterize([(quays.buffer(max(res, 1.0)), 1)], gx0, gy0, res, w, h) == 1
    from scipy import ndimage
    # the natural banks: the land cells along the water that are neither a quay nor the extent's edge (the land
    # behind a quay wall is no bank: the bed stays deep up to the wall)
    natural = ~water & ndimage.binary_dilation(water, iterations=1) & ~qmask & ~open_edge
    if natural.any():
        dist, (jj, ii) = ndimage.distance_transform_edt(~natural, return_indices=True)
        dist = dist * res
    else:
        dist = np.full(water.shape, 1e6)
        jj = np.zeros(water.shape, int)
        ii = np.zeros(water.shape, int)
    xs = gx0 + np.arange(w) * res
    ys = gy0 + np.arange(h) * res
    z = np.full(water.shape, np.nan)
    src = np.zeros(water.shape, np.uint8)
    wj, wi = np.nonzero(water)
    # the land at each water cell's nearest natural bank
    nj, ni = jj[wj, wi], ii[wj, wi]
    key = nj.astype(np.int64) * w + ni
    uk, inv = np.unique(key, return_inverse=True)
    edge = np.asarray(land_z(xs[uk % w], ys[uk // w]), dtype=float)[inv] if len(uk) else np.zeros(0)
    # each body's local half width: the largest distance to its own edge (any edge) around the cell
    dist_any = ndimage.distance_transform_edt(water) * res
    hw = np.zeros(water.shape)
    for b in bodies:
        m = body == b.id
        if not m.any():
            continue
        r = int(min(max(1, round(b.width / 2.0 / res)), 150))
        sl = ndimage.find_objects(m.astype(np.int8))[0]
        sl = tuple(slice(max(s.start - r, 0), s.stop + r) for s in sl)
        loc = np.where(m[sl], dist_any[sl], 0.0)
        hw[sl] = np.where(m[sl], ndimage.maximum_filter(loc, size=2 * r + 1), hw[sl])
    by_id = {b.id: b for b in bodies}
    bid = body[wj, wi]
    lv = np.empty(len(wj))
    bottom = np.empty(len(wj))
    for k in np.unique(bid):
        m = bid == k
        b = by_id[int(k)]
        lv[m] = b.surface_z(xs[wi[m]], ys[wj[m]])
        widths = 2.0 * np.maximum(hw[wj[m], wi[m]], res)
        bottom[m] = lv[m] - np.array([estimated_depth(b.kind, wv) for wv in widths])
    # the estimated depth follows the local width, which the square window above turns into plateaus with steps
    # where a body widens (a basin off a canal, the step in a quay line): up to a metre over one cell, which the
    # translucent water shows as a lighter strip with straight, axis-aligned edges (the Eindhovensch Kanaal,
    # 2026-12-05). The depth is smoothed over each body (a normalised Gaussian of BED_SMOOTH_FRAC of its width), so
    # it changes over tens of metres; a body of one width keeps its depth
    smooth_depth(body, wj, wi, lv - bottom, bodies, res, out=bottom, level=lv)
    edge = np.maximum(edge, bottom + 0.05)                        # land under its own bed (a bad level): no bank
    # a natural bank falls 1:BANK_TOP_RUN from the land to the waterline, then 1:BANK_RUN and rounds into the
    # bottom over its last 30 % (f linear up to s = K, then a parabola meeting the bottom level with zero slope)
    K = 0.7
    a = 2.0 / (1.0 + K)
    d = dist[wj, wi]
    top = np.maximum(edge - lv, 0.0)                              # the bank above the water
    d_top = np.minimum(np.minimum(BANK_TOP_RUN * top, BANK_TOP_MAX_M), 0.4 * hw[wj, wi])
    wet = edge - top                                              # the bank at the waterline
    # (a narrow water's banks are steeper: the profile reaches the bottom by the middle)
    run = np.maximum(np.minimum(a * BANK_RUN * (wet - bottom), 0.9 * hw[wj, wi] - d_top), res)
    s = np.clip((d - d_top) / run, 0.0, 1.0)
    f = np.where(s < K, a * s, 1.0 - a / (2.0 * (1.0 - K)) * (1.0 - s) ** 2)
    zz = np.where(d < d_top, edge - top * d / np.maximum(d_top, 1e-9), wet - (wet - bottom) * np.minimum(f, 1.0))
    z[wj, wi] = zz
    src[wj, wi] = SRC_ESTIMATE
    # the natural bank cells keep the land's height (source 0, no body): the bed sampled on the water's edge then
    # meets the land the export lays there instead of stepping down half a cell's slope
    nj_, ni_ = np.nonzero(natural)
    if len(nj_):
        z[nj_, ni_] = np.asarray(land_z(xs[ni_], ys[nj_]), dtype=float)
    for mg in measured or []:
        mz, ms = mg.sample(xs[wi], ys[wj])
        take = np.isfinite(mz) & (src[wj, wi] == SRC_ESTIMATE)
        z[wj[take], wi[take]] = np.minimum(mz[take], lv[take] - 0.1)
        src[wj[take], wi[take]] = ms[take]
    for foot, ceil in tunnels or []:
        tm = _rasterize([(foot.buffer(2.0), 1)], gx0, gy0, res, w, h) == 1
        tj, ti = np.nonzero(tm & water)
        if len(tj):
            c = np.asarray(ceil(xs[ti], ys[tj]), dtype=float) + 0.5
            low = z[tj, ti] < c
            z[tj[low], ti[low]] = c[low]
            src[tj[low], ti[low]] = SRC_TUNNEL
    return BedGrid(gx0, gy0, res, z, src, body.astype(np.int16))


# --------------------------------------------------------------------------- the layer

@dataclass
class WaterLayer:
    """A twin's water: the bodies, their bed, the quay edges and what it was made from."""
    bodies: list[WaterBody] = field(default_factory=list)
    bed: Optional[BedGrid] = None
    quays: BaseGeometry = field(default_factory=LineString)
    credits: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    flow: list[LineString] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.bodies)

    @property
    def union(self) -> BaseGeometry:
        return unary_union([b.geometry for b in self.bodies]) if self.bodies else Polygon()

    def body(self, k: int) -> WaterBody:
        return next(b for b in self.bodies if b.id == k)

    def stats(self) -> dict:
        out = {"bodies": len(self.bodies), "area_m2": round(float(sum(b.geometry.area for b in self.bodies)), 1),
               "kinds": {}, "quay_m": round(float(self.quays.length), 1) if self.quays is not None else 0.0}
        for b in self.bodies:
            out["kinds"][b.kind] = out["kinds"].get(b.kind, 0) + 1
        if self.bed is not None:
            cell = self.bed.res ** 2
            out["bed_m2"] = {SRC_NAMES[k]: round(float((self.bed.source == k).sum()) * cell, 1)
                             for k in SRC_NAMES if (self.bed.source == k).any()}
        return out

    def to_json(self, frame=None) -> dict:
        feats = []
        for b in self.bodies:
            g = b.geometry
            if frame is not None:
                g = shapely.transform(g, lambda c: np.column_stack(frame.to_wgs84(c[:, 0], c[:, 1])))
            feats.append({"type": "Feature", "properties": b.as_dict(), "geometry": mapping(g)})
        return {"schema": SCHEMA, "crs": "WGS84" if frame is not None else "model", "stats": self.stats(),
                "credits": self.credits, "notes": self.notes,
                "bodies": {"type": "FeatureCollection", "features": feats}}

    def save(self, folder: Path, frame=None) -> Path:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "water.json").write_text(json.dumps(self.to_json(frame), indent=1))
        model = {"bodies": [dict(b.as_dict(), geometry=mapping(b.geometry)) for b in self.bodies],
                 "quays": mapping(self.quays) if self.quays is not None and not self.quays.is_empty else None,
                 "credits": self.credits, "notes": self.notes}
        (folder / "water_model.json").write_text(json.dumps(model))
        if self.bed is not None:
            self.bed.to_npz(folder / "bed.npz")
        return folder / "water.json"

    @classmethod
    def load(cls, folder: Path) -> "WaterLayer":
        folder = Path(folder)
        d = json.loads((folder / "water_model.json").read_text())
        bodies = []
        for e in d["bodies"]:
            bodies.append(WaterBody(id=e["id"], geometry=shape(e["geometry"]), kind=e["kind"], name=e["name"],
                                    sources=e["sources"], level=e["level_m"], gradient=tuple(e["gradient"]),
                                    level_source=e["level_source"], width=e["width_m"], navigable=e["navigable"]))
        bed = BedGrid.from_npz(folder / "bed.npz") if (folder / "bed.npz").exists() else None
        return cls(bodies=bodies, bed=bed, quays=shape(d["quays"]) if d.get("quays") else LineString(),
                   credits=d.get("credits", []), notes=d.get("notes", []))


def build_layer(cands: list[Candidate], elevation, land_z: Callable, extent: BaseGeometry,
                quay_lines: Optional[list[BaseGeometry]] = None, hard: Optional[BaseGeometry] = None,
                measured: Optional[list[Measured]] = None, flow: Optional[list[LineString]] = None,
                tunnels=None, credits: Optional[list[str]] = None, res: Optional[float] = None,
                covered: Optional[list[BaseGeometry]] = None, buildings: Optional[BaseGeometry] = None) -> WaterLayer:
    """Bodies, levels, quays and bed in one go (the export's entry point). ``buildings``: the footprints the export
    lays (``cut_buildings``, and ``clamp_levels`` keeps the water under their ground)."""
    bodies = merge_bodies(cands, extent, covered=unary_union(covered) if covered else None)
    bodies = cut_buildings(bodies, buildings)
    lay = WaterLayer(bodies=bodies, credits=list(credits or []), flow=list(flow or []))
    if not bodies:
        return lay
    estimate_levels(bodies, elevation, flow)
    clamp_levels(bodies, land_z, buildings=buildings)
    q = quay_edges(bodies, quay_lines or [], hard)
    st = steep_edges(bodies, land_z)
    lay.quays = unary_union([g for g in (q, st) if not g.is_empty]) if not (q.is_empty and st.is_empty) else q
    if not st.is_empty:
        lay.notes.append(f"{st.length:.0f} m of edge stand {STEEP_BANK_M:g} m or more over the water: walls")
    lay.bed = bed_grid(bodies, land_z, lay.quays, measured, extent, res=res, tunnels=tunnels)
    est = [b for b in bodies if "estimate" in b.level_source]
    if est:
        lay.notes.append(f"{len(est)} of {len(bodies)} water levels estimated from their banks less a freeboard "
                         f"by kind (twinmodel.water.FREEBOARD_M)")
    if lay.bed is not None and (lay.bed.source == SRC_ESTIMATE).any():
        lay.notes.append("beds without a survey are estimated: a depth by kind and width "
                         "(twinmodel.water.estimated_depth) with natural banks at 1:%.1f to the water and 1:%.1f under it, quay walls straight down"
                         % (BANK_TOP_RUN, BANK_RUN))
    return lay


# --------------------------------------------------------------------------- OpenDRIVE userData

USERDATA_RE = re.compile(r'[ \t]*<userData code="%s">.*?</userData>[ \t]*\r?\n?' % USERDATA_CODE, re.S)


def userdata(layer: WaterLayer, simplify: float = 0.5) -> str:
    """The bodies as ``<userData code="twinWater">``: one line per ring, "<body> <level> x,y x,y ..." in CARLA metres
    (x east, y = -north); a body's level is its surface at its centroid (a sloped river's mean). The same line format
    as coupled-carla's ``coupledcarla.water`` (placement.water_userdata)."""
    lines = []
    for b in layer.bodies:
        lv = float(b.level or 0.0)
        for p in _polys(b.geometry.simplify(simplify)):
            for ring in [p.exterior] + list(p.interiors):
                c = np.asarray(ring.coords)[:, :2]
                if len(c) < 4:
                    continue
                lines.append(f"{b.id} {lv:.3f} " + " ".join(f"{x:.1f},{-y:.1f}" for x, y in c))
    if not lines:
        return ""
    return f'<userData code="{USERDATA_CODE}">\n' + "\n".join(lines) + "\n</userData>\n"


def write_userdata(xodr: Path, layer: Optional[WaterLayer]) -> bool:
    """Puts the layer's ``twinWater`` element into the OpenDRIVE file (before ``</OpenDRIVE>``), replacing an earlier
    one; without water any earlier element is removed. Roads, junctions and the header stay byte for byte (the
    level checks compare roads and junctions only). Returns True when the file changed."""
    xodr = Path(xodr)
    text = xodr.read_text(encoding="utf-8")
    new = USERDATA_RE.sub("", text)
    ud = userdata(layer) if layer else ""
    if ud and "</OpenDRIVE>" in new:
        i = new.rindex("</OpenDRIVE>")
        new = new[:i] + ud + new[i:]
    if new != text:
        xodr.write_text(new, encoding="utf-8")
        return True
    return False


def read_userdata(text: str) -> list[dict]:
    """[{"body", "level", "rings": [[[x, y], ...], ...]}] from an OpenDRIVE text's ``twinWater`` element (CARLA m)."""
    m = re.search(r'<userData code="%s">(.*?)</userData>' % USERDATA_CODE, text, re.S)
    if not m:
        return []
    out: dict[int, dict] = {}
    for line in m.group(1).strip().splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        k, lv = int(parts[0]), float(parts[1])
        ring = [[float(a) for a in p.split(",")] for p in parts[2:]]
        out.setdefault(k, {"body": k, "level": lv, "rings": []})["rings"].append(ring)
    return list(out.values())
