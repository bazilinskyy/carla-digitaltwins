"""Lane outlines from an OpenDRIVE file: the area each lane covers, in the file's own x/y frame (no CARLA needed).

A twin's OpenDRIVE (twinmodel.export.xodr) is in the model frame, as are its ``ue/`` meshes once read with
``gltf_to_model``, so a lane outline lies exactly on the level's road meshes. Used where the road surface itself is
painted per lane (tools/cycle_paths.py: red asphalt on cycle lanes) and wherever a tool needs "is this point on a
car lane".

Supported: planView ``line``, ``arc``, ``spiral`` (numerically), ``poly3`` and ``paramPoly3`` (normalized and
arcLength ranges); ``laneOffset``; lane ``width`` records (``border`` lanes are treated as width 0). Lanes are
stacked from the centre lane outwards per section, as OpenDRIVE 1.4-1.8 defines.

    for lane in lanes("map.xodr", types={"biking"}):
        lane.polygon   # shapely Polygon, lane.road, lane.lane, lane.type, lane.s0, lane.s1
"""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

import numpy as np


@dataclass
class Geometry:
    s: float
    x: float
    y: float
    hdg: float
    length: float
    kind: str
    p: dict = field(default_factory=dict)

    def at(self, ds: float):
        """(x, y, heading) at ds metres along this piece."""
        ds = min(max(ds, 0.0), self.length)
        c, s_ = math.cos(self.hdg), math.sin(self.hdg)
        if self.kind == "line":
            return self.x + c * ds, self.y + s_ * ds, self.hdg
        if self.kind == "arc":
            k = self.p["curvature"]
            if abs(k) < 1e-12:
                return self.x + c * ds, self.y + s_ * ds, self.hdg
            h = self.hdg + k * ds
            return self.x + (math.sin(h) - s_) / k, self.y - (math.cos(h) - c) / k, h
        if self.kind == "spiral":
            k0, k1 = self.p["curvStart"], self.p["curvEnd"]
            n = max(2, int(math.ceil(ds / 0.25)))
            t = np.linspace(0.0, ds, n + 1)
            h = self.hdg + k0 * t + (k1 - k0) / (2.0 * max(self.length, 1e-9)) * t * t
            dx, dy = np.cos(h), np.sin(h)
            x = self.x + np.trapezoid(dx, t) if hasattr(np, "trapezoid") else self.x + np.trapz(dx, t)
            y = self.y + np.trapezoid(dy, t) if hasattr(np, "trapezoid") else self.y + np.trapz(dy, t)
            return float(x), float(y), float(h[-1])
        if self.kind == "poly3":
            a, b, cc, d = (self.p[k] for k in ("a", "b", "c", "d"))
            u = ds                     # u along the start heading: good for the gentle curves poly3 is used for
            v = a + b * u + cc * u * u + d * u ** 3
            dv = b + 2 * cc * u + 3 * d * u * u
            return self.x + c * u - s_ * v, self.y + s_ * u + c * v, self.hdg + math.atan(dv)
        if self.kind == "paramPoly3":
            q = self.p
            pr = ds / self.length if q.get("pRange", "normalized") == "normalized" and self.length > 0 else ds
            u = q["aU"] + q["bU"] * pr + q["cU"] * pr * pr + q["dU"] * pr ** 3
            v = q["aV"] + q["bV"] * pr + q["cV"] * pr * pr + q["dV"] * pr ** 3
            du = q["bU"] + 2 * q["cU"] * pr + 3 * q["dU"] * pr * pr
            dv = q["bV"] + 2 * q["cV"] * pr + 3 * q["dV"] * pr * pr
            return self.x + c * u - s_ * v, self.y + s_ * u + c * v, self.hdg + math.atan2(dv, du)
        return self.x + c * ds, self.y + s_ * ds, self.hdg


@dataclass
class Lane:
    road: int
    lane: int
    type: str
    s0: float
    s1: float
    polygon: object       # shapely Polygon (may be empty for a zero-width lane)
    junction: int = -1


def _poly(rec, ds):
    a, b, c, d = rec
    return a + b * ds + c * ds * ds + d * ds ** 3


def _records(elems, key):
    out = []
    for e in elems:
        out.append((float(e.get(key, 0.0)), (float(e.get("a", 0)), float(e.get("b", 0)), float(e.get("c", 0)),
                                             float(e.get("d", 0)))))
    out.sort(key=lambda r: r[0])
    return out


def _value(records, s):
    """The polynomial records [(start, (a, b, c, d))] evaluated at s (the last record starting at or before s)."""
    if not records:
        return 0.0
    cur = records[0]
    for r in records:
        if r[0] <= s + 1e-9:
            cur = r
        else:
            break
    return _poly(cur[1], s - cur[0])


class Road:
    def __init__(self, el):
        self.id = int(el.get("id"))
        self.length = float(el.get("length"))
        self.junction = int(el.get("junction", "-1") or -1)
        self.geoms = []
        for g in el.findall("./planView/geometry"):
            kid = next(iter(g), None)
            kind = kid.tag if kid is not None else "line"
            p = {k: (float(v) if k != "pRange" else v) for k, v in (kid.attrib.items() if kid is not None else [])}
            self.geoms.append(Geometry(float(g.get("s")), float(g.get("x")), float(g.get("y")), float(g.get("hdg")),
                                       float(g.get("length")), kind, p))
        self.geoms.sort(key=lambda g: g.s)
        self.offsets = _records(el.findall("./lanes/laneOffset"), "s")
        self.sections = []
        secs = el.findall("./lanes/laneSection")
        for k, sec in enumerate(secs):
            s0 = float(sec.get("s"))
            s1 = float(secs[k + 1].get("s")) if k + 1 < len(secs) else self.length
            lanes = []
            for side in ("left", "right"):
                for ln in sec.findall(f"./{side}/lane"):
                    lanes.append((int(ln.get("id")), ln.get("type", "none"),
                                  _records(ln.findall("width"), "sOffset")))
            self.sections.append((s0, s1, lanes))

    def ref(self, s):
        """(x, y, heading) of the reference line at s."""
        g = self.geoms[0]
        for gg in self.geoms:
            if gg.s <= s + 1e-9:
                g = gg
            else:
                break
        return g.at(s - g.s)

    def lane_bounds(self, sec, s):
        """{lane id: (t_inner, t_outer)} at s in a section: lanes stacked outwards from the centre lane, which lies
        at the lane offset (t positive to the left)."""
        s0, _s1, lanes = sec
        off = _value(self.offsets, s)
        out = {}
        for sign in (1, -1):
            side = sorted((ln for ln in lanes if (ln[0] > 0) == (sign > 0)), key=lambda ln: abs(ln[0]))
            t = off
            for lid, _typ, widths in side:
                w = max(0.0, _value(widths, s - s0))
                out[lid] = (t, t + sign * w)
                t += sign * w
        return out


def roads(xodr) -> list:
    root = ET.parse(str(xodr)).getroot()
    return [Road(r) for r in root.iter("road")]


def lanes(xodr, types: Optional[Iterable[str]] = None, step: float = 0.5, road_list=None) -> list:
    """Every lane (of ``types``, all when None) per road section as a polygon sampled every ``step`` metres."""
    from shapely.geometry import Polygon
    want = set(types) if types is not None else None
    out = []
    for rd in (road_list if road_list is not None else roads(xodr)):
        for sec in rd.sections:
            s0, s1, lns = sec
            if s1 - s0 < 1e-3:
                continue
            sel = [ln for ln in lns if want is None or ln[1] in want]
            if not sel:
                continue
            n = max(2, int(math.ceil((s1 - s0) / step)) + 1)
            ss = np.linspace(s0, s1, n)
            refs = [rd.ref(s) for s in ss]
            bounds = [rd.lane_bounds(sec, s) for s in ss]
            for lid, typ, _w in sel:
                inner, outer = [], []
                for (x, y, h), b in zip(refs, bounds):
                    ti, to = b[lid]
                    nx, ny = -math.sin(h), math.cos(h)
                    inner.append((x + nx * ti, y + ny * ti))
                    outer.append((x + nx * to, y + ny * to))
                ring = inner + outer[::-1]
                poly = Polygon(ring)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                out.append(Lane(rd.id, lid, typ, s0, s1, poly, rd.junction))
    return out


def lane_union(xodr, types, step: float = 0.5, road_list=None):
    """The union of all lanes of these types (a shapely geometry; empty when none)."""
    from shapely.ops import unary_union
    polys = [ln.polygon for ln in lanes(xodr, types, step, road_list) if not ln.polygon.is_empty
             and ln.polygon.area > 1e-3]
    return unary_union(polys) if polys else None


def read_user_data(xodr, code: str) -> Optional[str]:
    """The value of the header's <userData code="..."/> (e.g. twinPaving), or None."""
    text = Path(xodr).read_text(encoding="utf-8", errors="replace")[:20000]
    import re
    m = re.search(r'<userData\s+code="%s"\s+value="([^"]*)"' % re.escape(code), text)
    return m.group(1) if m else None
