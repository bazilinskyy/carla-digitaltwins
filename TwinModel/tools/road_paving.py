"""Brick and sett roads in a twin's ``ue/`` export: the road surface itself, not overlays on it.

OSM tags many carriageways ``surface=paving_stones`` (Dutch klinkers), ``bricks`` or ``sett``. The export paints
every road with asphalt; this splits the road meshes (kinds drivable, parking, crossing) by the surface of the road
each triangle belongs to and gives the paved pieces their own textured material (tools/paving_textures.py):

* ``clinker``: red-brown fired clay bricks in herringbone (paving_stones / bricks / clinker in the Netherlands);
* ``pavers``: grey concrete paving blocks in herringbone (paving_stones elsewhere, or ``colour=grey``);
* ``sett``: granite setts in courses (sett, cobblestone).

The geometry is the export's own road surface, so the paving is as smooth as the asphalt it replaces (overlays laid
on the road showed their edges, steps and seams). The road surface belongs to the highest-class car road whose
carriageway (its estimated half width + 0.5 m) covers it, else to the highest-class car road within 12 m: an asphalt
main road keeps its surface through a junction and a brick side street starts at its edge, as in the street. The
meshes are cut along those outlines (style_regions, cycle_paths.split_mesh): until 2026-11-29 whole triangles went by
their centre, and a brick street's paving ended in a sawtooth reaching into the junction (twin_eindhoven 19 s, where
it read as red spilling over the carriageway).

UVs are metres / TILE_M (2 m) in world axes; herringbone reads the same in every direction. The bake needs no change:
the new assets keep their kind, material and semantic and carry a ``texture`` key (bake_level.asset_key). With
``--xodr IN OUT`` the OpenDRIVE header gets ``<userData code="twinPaving" value="clinker,sett"/>`` so a simulator
that lays its own paving overlays (coupled-carla) knows the level has them built in.

Run after tools/landmarks.py (its passage fill is part of the road meshes); re-running landmarks restores the road
meshes it touched, so run this again after it. Re-running this restores from ``paving_backup/`` first.

    python tools/road_paving.py <build>/ue [--region NL] [--xodr IN OUT] [--restore]
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from shapely import STRtree  # noqa: E402
from shapely.geometry import LineString, Point  # noqa: E402

import osm_detail  # noqa: E402
import paving_textures  # noqa: E402
from twinmodel.export.ue import gltf_to_model, read_glb, write_glb  # noqa: E402

BACKUP = "paving_backup"
MIN_PAVED_M = 2.0     # a paved region's pieces narrower than this stay asphalt (open_narrow)
ROAD_KINDS = ("drivable", "parking", "crossing")
TILE_M = paving_textures.TILE_M
PROVENANCE = "road paving: OSM surface of the carriageway, procedural texture (tools/road_paving.py)"

# car roads by class (higher wins in a junction) and their default half width (m) when OSM has no lanes/width
CAR_ROADS = {"motorway": (9, 7.0), "trunk": (8, 6.0), "primary": (7, 5.0), "secondary": (6, 4.5),
             "tertiary": (5, 3.8), "unclassified": (4, 3.2), "residential": (4, 3.2), "busway": (4, 3.2),
             "living_street": (3, 3.0), "service": (2, 2.8), "pedestrian": (1, 3.0), "road": (3, 3.0),
             "track": (0, 2.0)}
for _k in ("motorway", "trunk", "primary", "secondary", "tertiary"):
    CAR_ROADS[_k + "_link"] = (CAR_ROADS[_k][0], CAR_ROADS[_k][1] * 0.7)
BRICKS = {"paving_stones", "bricks", "brick", "clinker", "paved:bricks", "paving_stones:30"}
SETT = {"sett", "cobblestone", "unhewn_cobblestone", "cobblestone:flattened"}


def style_of(tags: dict, region: str) -> str | None:
    """The paving style of a road from its OSM tags, or None (asphalt, concrete, unpaved, untagged)."""
    s = (tags.get("surface") or "").strip()
    if s in SETT:
        return "sett"
    if s in BRICKS:
        colour = (tags.get("surface:colour") or tags.get("colour") or "").lower()
        if colour in ("grey", "gray", "#808080", "black", "white"):
            return "pavers"
        if colour in ("red", "brown", "#a52a2a") or region == "NL" or s in ("bricks", "brick", "clinker"):
            return "clinker"
        return "pavers"
    return None


def half_width(tags: dict, default: float) -> float:
    w = osm_detail._num(tags.get("width"), 0.0)
    if w > 0:
        return w / 2
    lanes = osm_detail._num(tags.get("lanes"), 0.0)
    return max(default, lanes * 1.6) if lanes else default


def car_roads(data: dict, to_xy, region: str) -> list:
    """[{line, style, rank, half, layer}] of the car roads in the OSM elements."""
    out = []
    for e in data["elements"]:
        t = e.get("tags", {})
        hw = t.get("highway")
        if e["type"] != "way" or hw not in CAR_ROADS or len(e.get("geometry") or []) < 2:
            continue
        if t.get("area") == "yes":
            continue
        rank, dh = CAR_ROADS[hw]
        line = LineString([to_xy(p["lat"], p["lon"]) for p in e["geometry"]])
        out.append({"id": e["id"], "line": line, "style": style_of(t, region), "rank": rank,
                    "half": half_width(t, dh), "layer": street_layer(t)})
    return out


def street_layer(tags: dict) -> int:
    """The OSM layer of a way as the road meshes have it: a passage through a building (tunnel=building_passage,
    covered=yes) is mapped on layer -1 only to pass under the building, but it lies at street level, on the same
    road mesh as the street it continues. Read as layer -1, De Zaale's paving stopped at the passage under Atlas in a
    round end cap, and the rest of the passage's road stayed grey asphalt around a red half disc
    (twin_tue_campus, 2026-12-12)."""
    layer = int(osm_detail._num(tags.get("layer"), 0))
    if layer < 0 and (tags.get("tunnel") == "building_passage" or tags.get("covered") == "yes"):
        return 0
    return layer


def style_regions(roads: list, layer: int, reach: float = 12.0) -> dict:
    """{style: (multi)polygon} of the paved surface on this OSM layer (see the module doc): the carriageways (half
    width + 0.5 m, round ends: no wedge where two ways meet at an angle) claimed by road class, highest first, then
    a 12 m reach around them (flat ends) for what is left. Within a class asphalt claims first. Pieces and spurs
    narrower than MIN_PAVED_M stay asphalt (open_narrow)."""
    import shapely
    same = [r for r in roads if r["layer"] == layer] or roads    # a level fill over a layer -1 way: any layer
    ranks = sorted({r["rank"] for r in same}, reverse=True)
    claimed, out = None, {}
    for extra, cap in ((0.5, "round"), (reach, "flat")):
        for rk in ranks:
            grp = [r for r in same if r["rank"] == rk]
            for st in [None] + sorted({r["style"] for r in grp if r["style"]}):
                geoms = [r["line"].buffer(r["half"] + extra, cap_style=cap) for r in grp if r["style"] == st]
                if not geoms:
                    continue
                u = shapely.union_all(geoms)
                claim = u if claimed is None else u.difference(claimed)
                claimed = u if claimed is None else shapely.union_all([claimed, u])
                if st and not claim.is_empty:
                    out[st] = claim if st not in out else shapely.union_all([out[st], claim])
    return {st: g for st, g in ((st, open_narrow(g)) for st, g in out.items()) if not g.is_empty}


def open_narrow(g, width: float = None):
    """The paved region without its pieces and spurs narrower than ``width`` (MIN_PAVED_M): what the claims leave
    between two asphalt carriageways is a strip no car drives on. A brick side street's way along Delft's
    Phoenixstraat, between its asphalt carriageways, left a 1 m strip of clinkers in the middle of the asphalt at
    j24 and a stepped clinker patch in front of it (net80, 2026-12-23). Mitred buffers: corners stay square."""
    w = (MIN_PAVED_M if width is None else width) / 2
    if g.is_empty:
        return g
    o = g.buffer(-w, join_style="mitre").buffer(w, join_style="mitre")
    return o.intersection(g).buffer(0)


def classify(points: np.ndarray, layer: int, roads: list, tree: STRtree, reach: float = 12.0) -> list:
    """The paving style (or None) at each point (model x, y) of a road mesh on this OSM layer."""
    out = []
    for x, y in points:
        p = Point(x, y)
        cand = [roads[i] for i in tree.query(p.buffer(reach))]
        if not cand:
            out.append(None)
            continue
        same = [r for r in cand if r["layer"] == layer] or cand     # a level fill over a layer -1 way: any layer
        d = [(r["line"].distance(p), r) for r in same]
        inside = [(r["rank"], -dd, r) for dd, r in d if dd <= r["half"] + 0.5]
        if inside:
            out.append(max(inside, key=lambda z: (z[0], z[1]))[2]["style"])
        else:
            dd, r = min(d, key=lambda z: z[0])
            out.append(r["style"] if dd <= reach else None)
    return out


def _backup(ue: Path, rel: str):
    src, dst = ue / rel, ue / BACKUP / rel
    if src.exists() and not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def keep_later(saved: dict, current: dict, own=(), own_textures=()) -> dict:
    """The backed-up manifest ``saved`` with what later steps added to ``current`` since the backup: top-level keys
    and texture entries it lacks, and fields of its textures it lacks (a restore that put the whole old manifest back
    dropped ground_photo's lawn masks and lawn_material: bake47's lawns were photo, 2026-11-29). ``own`` (top-level
    keys) and ``own_textures`` (texture key prefixes) are the restoring step's own and are not carried."""
    man = dict(saved)
    for k, v in current.items():
        if k not in man and k not in own:
            man[k] = v
    tex = dict(man.get("textures") or {})
    for k, v in (current.get("textures") or {}).items():
        if any(k.startswith(p) for p in own_textures):
            continue
        if k not in tex:
            tex[k] = v
        elif isinstance(v, dict) and isinstance(tex[k], dict):
            tex[k] = dict(tex[k], **{kk: vv for kk, vv in v.items() if kk not in tex[k]})
    if tex:
        man["textures"] = tex
    return man


def restore(ue: Path) -> bool:
    """Undo a previous run: the road meshes from the backup, paving assets and textures out of the manifest (what
    later steps added to the manifest stays: keep_later)."""
    bk = ue / BACKUP
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    if not bk.exists() and not man.get("paving"):
        return False
    if bk.exists():
        for p in bk.rglob("*"):
            if p.is_file() and p.name != "manifest.json":
                dst = ue / p.relative_to(bk)
                shutil.copy2(p, dst)
        saved = bk / "manifest.json"
        if saved.exists():
            man = keep_later(json.loads(saved.read_text()), man, own=("paving",), own_textures=("paving_",))
    for a in [a for a in man["assets"] if a.get("paving")]:
        (ue / a["file"]).unlink(missing_ok=True)
    man["assets"] = [a for a in man["assets"] if not a.get("paving")]
    for k in [k for k in man.get("textures", {}) if k.startswith("paving_")]:
        del man["textures"][k]
    man.pop("paving", None)
    mp.write_text(json.dumps(man, indent=1))
    if bk.exists():
        shutil.rmtree(bk)
    return True


def _subset(v, n, f, keep):
    """Vertices, normals and re-indexed faces of the kept triangles."""
    ff = f[keep]
    used, inv = np.unique(ff.reshape(-1), return_inverse=True)
    return v[used], n[used], inv.reshape(-1, 3)


def apply(ue: Path, region: str = "NL", log=print) -> dict:
    ue = Path(ue)
    restore(ue)
    mp = ue / "manifest.json"
    man = json.loads(mp.read_text())
    (ue / BACKUP).mkdir(exist_ok=True)
    shutil.copy2(mp, ue / BACKUP / "manifest.json")
    data = osm_detail.fetch(man, ue / "osm_detail.json", log)
    roads = car_roads(data, osm_detail.project(man), region)
    paved = [r for r in roads if r["style"]]
    if not paved:
        log("road paving: no paved car roads in OSM")
        return {"paved_m2": {}}
    import shapely
    from shapely.geometry import box as _box
    from cycle_paths import split_mesh
    regions_by_layer = {}
    name = man["name"]
    styles_used, area, new_assets = set(), {}, []
    for a in [a for a in man["assets"] if a["kind"] in ROAD_KINDS]:
        g = read_glb(ue / a["file"])
        v = gltf_to_model(g["positions"].astype(float))
        nrm = gltf_to_model(g["normals"].astype(float))
        f = g["faces"].astype(np.int64)
        if len(f) == 0:
            continue
        c = v[f].mean(axis=1)
        # quick reject: no paved road near this mesh at all
        x0, y0 = c[:, 0].min() - 15, c[:, 1].min() - 15
        x1, y1 = c[:, 0].max() + 15, c[:, 1].max() + 15
        if not any(r["line"].bounds[0] < x1 and r["line"].bounds[2] > x0 and r["line"].bounds[1] < y1
                   and r["line"].bounds[3] > y0 for r in paved):
            continue
        if a["layer"] not in regions_by_layer:
            regions_by_layer[a["layer"]] = style_regions(roads, a["layer"])
        bb = _box(x0, y0, x1, y1)
        parts = {st: shapely.intersection(reg, bb) for st, reg in regions_by_layer[a["layer"]].items()
                 if reg.intersects(bb)}
        parts = {st: p for st, p in parts.items() if not p.is_empty and p.area > 0}
        if not parts:
            continue
        rest = (v, nrm, g["uvs"].astype(float), f)
        cut = {}
        for st in sorted(parts):
            shapely.prepare(parts[st])
            rest, (vs, ns, fs), m2 = split_mesh(*rest, parts[st], prepared=True)
            if len(fs):
                cut[st] = (vs, ns, fs, m2)
        if not cut:
            continue
        _backup(ue, a["file"])
        for s in sorted(cut):
            vs, ns, fs, m2 = cut[s]
            uv = vs[:, :2] / TILE_M
            asset = f"{a['asset']}_pv_{s}"
            rel = f"meshes/paving/{asset}.glb"
            key = f"paving_{s}"
            (ue / rel).parent.mkdir(parents=True, exist_ok=True)
            bbox = write_glb(ue / rel, asset, vs, ns, uv, fs, key)
            new_assets.append({"file": rel, "asset": asset, "layer": a["layer"], "kind": a["kind"],
                               "material": a.get("material", "road"), "semantic": a.get("semantic", "Road"),
                               "tile": list(a["tile"]), "vertices": int(len(vs)), "triangles": int(len(fs)),
                               "bbox_ue": bbox, "texture": key, "paving": s, "provenance": PROVENANCE})
            styles_used.add(s)
            area[s] = area.get(s, 0.0) + float(m2)
        vr, nr, uvr, fr = rest
        if len(fr) == 0:    # every triangle is paved: keep one degenerate triangle so the asset stays valid
            vr, nr, fr, uvr = v[:1], nrm[:1], np.zeros((1, 3), np.int64), g["uvs"].astype(float)[:1]
        bbox = write_glb(ue / a["file"], a["asset"], vr, nr, uvr, fr, g["material"])
        a.update(vertices=int(len(vr)), triangles=int(len(fr)), bbox_ue=bbox)
    man["assets"].extend(new_assets)
    tex_dir = ue / "textures"
    for s in sorted(styles_used):
        man.setdefault("textures", {})[f"paving_{s}"] = paving_textures.write(s, tex_dir, name)
    report = {"paved_m2": {k: round(v_, 1) for k, v_ in sorted(area.items())}, "assets": len(new_assets),
              "region": region, "roads": {s: sum(1 for r in paved if r["style"] == s) for s in sorted(styles_used)}}
    man["paving"] = {"version": 1, "report": report, "files": [a["file"] for a in new_assets]}
    mp.write_text(json.dumps(man, indent=1))
    log(f"road paving: {report}")
    return report


def mark_xodr(src: Path, dst: Path, styles) -> None:
    """Copy the OpenDRIVE with <userData code="twinPaving" value="..."/> in its header."""
    text = Path(src).read_text(encoding="utf-8")
    text = re.sub(r'[ \t]*<userData code="twinPaving"[^>]*/>\r?\n?', "", text)
    tag = f'<userData code="twinPaving" value="{",".join(sorted(styles))}"/>'
    m = re.search(r"<header\b[^>]*?(/?)>", text)
    if m is None:
        raise ValueError("no <header> in " + str(src))
    if m.group(1) == "/":       # <header .../> -> <header ...>tag</header>
        text = text[:m.start()] + m.group(0)[:-2] + ">\n        " + tag + "\n    </header>" + text[m.end():]
    else:
        text = text[:m.end()] + "\n        " + tag + text[m.end():]
    Path(dst).write_text(text, encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ue")
    ap.add_argument("--region", default="NL", help="ISO country of the twin (NL: paving_stones are red klinkers)")
    ap.add_argument("--xodr", nargs=2, metavar=("IN", "OUT"))
    ap.add_argument("--restore", action="store_true")
    args = ap.parse_args(argv)
    if args.restore:
        print("restored" if restore(Path(args.ue)) else "nothing to restore")
        return
    rep = apply(Path(args.ue), args.region)
    if args.xodr and rep.get("paved_m2"):
        mark_xodr(Path(args.xodr[0]), Path(args.xodr[1]), rep["paved_m2"].keys())
        print("xodr marked:", args.xodr[1])


if __name__ == "__main__":
    main()
