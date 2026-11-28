"""LocalFrame: WGS84 <-> local ENU metres (transverse mercator centred at the origin)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pyproj import CRS, Transformer


@dataclass(frozen=True)
class LocalFrame:
    origin_lat: float
    origin_lon: float

    @property
    def proj4(self) -> str:
        return (f"+proj=tmerc +lat_0={self.origin_lat} +lon_0={self.origin_lon} +k=1 "
                f"+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")

    @property
    def crs(self) -> CRS:
        return CRS.from_proj4(self.proj4)

    def _to_local(self) -> Transformer:
        return Transformer.from_crs("EPSG:4326", self.crs, always_xy=True)

    def _to_wgs(self) -> Transformer:
        return Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True)

    def to_local(self, lon, lat):
        """(lon, lat) -> (x, y) metres. Scalars or arrays."""
        return self._to_local().transform(np.asarray(lon), np.asarray(lat))

    def to_wgs84(self, x, y):
        """(x, y) metres -> (lon, lat)."""
        return self._to_wgs().transform(np.asarray(x), np.asarray(y))

    def transformer_from(self, crs: str | CRS) -> Transformer:
        """Transformer from an arbitrary CRS (e.g. EPSG:25831 for ICGC) into model space."""
        return Transformer.from_crs(CRS.from_user_input(crs), self.crs, always_xy=True)

    @classmethod
    def from_bbox(cls, south: float, west: float, north: float, east: float) -> "LocalFrame":
        return cls(origin_lat=(south + north) / 2.0, origin_lon=(west + east) / 2.0)


class ProjFrame:
    """A model frame given by any projection string (a generated map's OpenDRIVE geoReference with its header offset
    folded in as a false easting/northing), with LocalFrame's interface: ``crs``, ``proj4``, ``to_local``,
    ``to_wgs84``, ``transformer_from`` and an ``origin_lat``/``origin_lon`` (the model origin in WGS84)."""

    def __init__(self, proj4: str):
        self.proj4 = proj4
        self.crs = CRS.from_proj4(proj4)
        self.origin_lon, self.origin_lat = (float(v) for v in self.to_wgs84(0.0, 0.0))

    @classmethod
    def from_georef(cls, georef: str, offset=(0.0, 0.0)) -> "ProjFrame":
        """A frame whose model xy = projected xy - ``offset`` (OpenDRIVE: the header's <offset x y>). UTM is rewritten
        as the equivalent transverse mercator so the offset can be a false easting/northing."""
        toks = [t for t in georef.split() if not t.startswith(("+geoidgrids", "+vunits"))]
        p = dict(t[1:].split("=", 1) if "=" in t else (t[1:], True) for t in toks if t.startswith("+"))
        ox, oy = float(offset[0]), float(offset[1])
        if p.get("proj") == "utm":
            zone = int(p["zone"])
            south = "south" in p
            return cls(f"+proj=tmerc +lat_0=0 +lon_0={zone * 6 - 183} +k=0.9996 +x_0={500000.0 - ox} "
                       f"+y_0={(10000000.0 if south else 0.0) - oy} +datum=WGS84 +units=m +no_defs")
        x0 = float(p.get("x_0", 0.0)) - ox
        y0 = float(p.get("y_0", 0.0)) - oy
        rest = [t for t in toks if not t.startswith(("+x_0", "+y_0"))]
        return cls(" ".join(rest + [f"+x_0={x0}", f"+y_0={y0}"]))

    def to_local(self, lon, lat):
        return Transformer.from_crs("EPSG:4326", self.crs, always_xy=True).transform(np.asarray(lon), np.asarray(lat))

    def to_wgs84(self, x, y):
        return Transformer.from_crs(self.crs, "EPSG:4326", always_xy=True).transform(np.asarray(x), np.asarray(y))

    def transformer_from(self, crs) -> Transformer:
        return Transformer.from_crs(CRS.from_user_input(crs), self.crs, always_xy=True)
