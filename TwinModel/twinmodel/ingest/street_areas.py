"""Official street-surface maps: what each piece of the street space is (carriageway, cycle path, pavement, parking).

The lane graph builds a street canyon's cross section from the building faces and OSM's tags; the width left beside
the carriageway becomes parking lanes (lanegraph._building_cross_section). Where a country publishes a large-scale
map of its street surfaces, that leftover can be checked against what the strip next to the pavement really is: a
cycle path there makes it a biking lane, not parking (lanegraph._kerb_cycle_sides).

Sources (``SOURCES``, by ISO 3166-1 alpha-2):

* ``NL``: the BGT (Basisregistratie Grootschalige Topografie) ``wegdeel`` via PDOK's OGC API (CC BY 4.0): every
  current road part at ground level (``relatieve_hoogteligging`` 0) with its ``functie``: ``fietspad`` -> cycle,
  ``voetpad`` / ``voetpad op trap`` / ``voetgangersgebied`` -> pedestrian, ``parkeervlak`` -> parking, ``rijbaan *``
  -> carriageway, the rest (``inrit``, ``OV-baan``, ``woonerf``, ...) -> other. All surfaces, not only the asphalt
  paths tools/cycle_paths.py paints red: a tiled fietspad is a cycle path too. Cached in the build's cache folder as
  ``street_areas_bgt_wegdeel_<bbox>.json``, only the properties used (EhvCentre, 1.6 x 1.6 km: 4,866 parts, 27 s;
  EhvCity, 9 x 8 km: 87,691 parts, 3.5 min).

Elsewhere there is no source and the lane graph is built as before. A country with an equivalent map (a city's
surface plan with cycle tracks) adds a fetcher returning ``[(polygon in the model frame, kind), ...]``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Callable, Optional

from shapely.geometry.base import BaseGeometry

log = logging.getLogger("twinmodel.ingest.street_areas")

KINDS = ("cycle", "pedestrian", "parking", "carriageway", "other")
BGT_CREDIT = "Street surfaces (cycle paths beside canyon streets): BGT wegdeel via PDOK (CC BY 4.0)"
NL_BOX = (50.70, 3.20, 53.60, 7.30)      # s, w, n, e: where the BGT is tried when the country is not known

_BGT_KIND = {"fietspad": "cycle", "voetpad": "pedestrian", "voetpad op trap": "pedestrian",
             "voetgangersgebied": "pedestrian", "parkeervlak": "parking"}


def bgt_kind(props: dict) -> Optional[str]:
    """The street-area kind of a BGT wegdeel (its properties), None for one not at ground level or ended."""
    if (props.get("relatieve_hoogteligging") or 0) != 0 or props.get("eind_registratie"):
        return None
    f = str(props.get("functie") or "").strip().lower()
    if f in _BGT_KIND:
        return _BGT_KIND[f]
    return "carriageway" if f.startswith("rijbaan") else "other"


def _areas(feats: list[dict], frame) -> list[tuple[BaseGeometry, str]]:
    from .water_data import _to_model
    out: list[tuple[BaseGeometry, str]] = []
    for f in feats:
        g, kind = f.get("geometry"), bgt_kind(f.get("properties") or {})
        if g is None or kind is None or g.get("type") not in ("Polygon", "MultiPolygon"):
            continue
        try:
            poly = _to_model(g, frame).buffer(0)
        except Exception:  # noqa: BLE001 - a broken ring: skip that part
            continue
        if not poly.is_empty and poly.area > 0.2:
            out.append((poly, kind))
    return out


def fetch_bgt_wegdeel(bbox_swne, frame, cache_dir: Path) -> list[tuple[BaseGeometry, str]]:
    """[(polygon in the model frame, kind), ...] of the BGT's current wegdeel over the bbox (cached)."""
    from .water_data import _ogc_items
    key = "_".join(f"{v:.5f}" for v in bbox_swne)
    return _areas(_ogc_items("wegdeel", bbox_swne, "eind_registratie IS NULL",
                             Path(cache_dir) / f"street_areas_bgt_wegdeel_{key}.json",
                             keep=("functie", "relatieve_hoogteligging", "eind_registratie")), frame)


SOURCES: dict[str, tuple[str, Callable]] = {"NL": ("bgt_wegdeel", fetch_bgt_wegdeel)}


def source_for(iso2: Optional[str], bbox_swne, profile_name: str = "") -> Optional[str]:
    """The country whose street-area source serves this twin: its ISO code when known, else NL for an ``nl_``
    profile or a box inside the Netherlands' (a pinned profile leaves the country unknown)."""
    cc = (iso2 or "").upper()
    if cc:
        return cc if cc in SOURCES else None
    if profile_name.startswith("nl_"):
        return "NL"
    s, w, n, e = bbox_swne
    bs, bw, bn, be = NL_BOX
    return "NL" if bs <= s and n <= bn and bw <= w and e <= be else None


def fetch(iso2: Optional[str], bbox_swne, frame, cache_dir: Path,
          profile_name: str = "") -> tuple[Optional[list[tuple[BaseGeometry, str]]], dict]:
    """(areas or None, record for the build report). Never raises: no source, or a failed fetch, is None."""
    cc = source_for(iso2, bbox_swne, profile_name)
    if cc is None:
        return None, {"source": None}
    name, fn = SOURCES[cc]
    try:
        areas = fn(bbox_swne, frame, cache_dir)
    except Exception as exc:  # noqa: BLE001 - network: the lane graph is built without
        log.warning("street areas: %s unavailable (%s); canyon leftovers from OSM only", name, exc)
        return None, {"source": None, "error": f"{name}: {exc}"}
    counts = {k: sum(1 for _, kk in areas if kk == k) for k in KINDS}
    log.info("street areas: %s, %d parts (%s)", name, len(areas), ", ".join(f"{k} {v}" for k, v in counts.items()))
    return areas, {"source": name, "parts": len(areas), "kinds": counts}


def load_cached(path: Path, frame) -> list[tuple[BaseGeometry, str]]:
    """The areas of a cached BGT wegdeel file (tools and measurements without the network)."""
    return _areas(json.loads(Path(path).read_text()), frame)
