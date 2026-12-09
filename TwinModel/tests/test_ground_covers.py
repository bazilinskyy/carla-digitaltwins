"""Roofs, canopies and bridges taken out of the aerial-photo ground (tools/ground_covers.py, groundphoto.fill_plain;
realism round 74). No network."""
from __future__ import annotations

import importlib.util
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from twinmodel.export import groundphoto as gp
from twinmodel.export.ue import write_glb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))


def _tool(name="ground_covers"):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_what_counts_as_a_cover():
    gc = _tool()
    assert gc.area_kind({"building": "roof"}) == "building:roof"
    assert gc.area_kind({"building": "train_station"}) == "building:train_station"
    assert gc.area_kind({"building": "yes"}) == "building"
    assert gc.area_kind({"building:part": "yes"}) == "building:part"
    assert gc.area_kind({"man_made": "canopy"}) == "man_made:canopy"
    assert gc.area_kind({"amenity": "shelter"}) == "shelter"
    assert gc.area_kind({"railway": "platform", "covered": "yes"}) == "covered"
    assert gc.area_kind({"amenity": "parking", "parking": "multi-storey"}) == "parking:multi-storey"
    assert gc.area_kind({"amenity": "parking", "parking": "carports"}) == "parking:carports"
    assert gc.area_kind({"amenity": "bicycle_parking", "bicycle_parking": "shed"}) == "bicycle_parking:shed"
    assert gc.area_kind({"man_made": "bridge"}) == "man_made:bridge"
    # not over the ground: open car and bike parks, underground things, no building
    assert gc.area_kind({"amenity": "parking", "parking": "surface"}) is None
    assert gc.area_kind({"amenity": "parking", "parking": "underground", "building": "yes"}) is None
    assert gc.area_kind({"amenity": "bicycle_parking", "bicycle_parking": "stands", "covered": "no"}) is None
    assert gc.area_kind({"building": "no"}) is None and gc.area_kind({"building": "construction"}) is None
    assert gc.area_kind({"building": "yes", "layer": "-1"}) is None
    assert gc.area_kind({"building": "yes", "location": "underground"}) is None
    assert gc.area_kind({"landuse": "railway"}) is None
    # ways: on a bridge or covered, with the width of their kind; tunnels never
    k, w = gc.line_kind({"highway": "footway", "bridge": "yes"})
    assert k == "bridge:footway" and w == 2.0
    k, w = gc.line_kind({"railway": "rail", "bridge": "viaduct"})
    assert k == "bridge:rail" and w == 4.0
    assert gc.line_kind({"highway": "service", "covered": "yes", "width": "6"}) == ("covered:service", 6.0)
    assert gc.line_kind({"highway": "primary", "tunnel": "yes"}) is None
    assert gc.line_kind({"highway": "primary"}) is None
    assert gc.line_kind({"highway": "steps", "bridge": "yes"}) is None
    # decks (their top may be the twin's ground) need height evidence; roofs never do
    assert gc.is_deck("bridge") and gc.is_deck("man_made:bridge") and gc.is_deck("bridge:rail")
    assert gc.is_deck("covered:service")
    assert not gc.is_deck("building:roof") and not gc.is_deck("covered") and not gc.is_deck("man_made:canopy")


def _osm():
    """Nodes in lon/lat = model x/y (metres); a roof, a canopy with a skylight, a bridge line, an open car park, a tunnel."""
    nodes, ways, nid = [], [], [0]

    def way(pts, tags, closed=True, wid=[100]):
        ids = []
        for x, y in pts:
            nid[0] += 1
            nodes.append({"type": "node", "id": nid[0], "lon": float(x), "lat": float(y)})
            ids.append(nid[0])
        if closed:
            ids.append(ids[0])
        wid[0] += 1
        ways.append({"type": "way", "id": wid[0], "nodes": ids, "tags": tags})
        return wid[0]
    way([(10, 10), (40, 10), (40, 30), (10, 30)], {"building": "roof"})
    way([(60, 60), (90, 60), (90, 90), (60, 90)], {"man_made": "canopy"})
    way([(0, 50), (50, 50)], {"highway": "footway", "bridge": "yes"}, closed=False)
    way([(10, 70), (40, 70), (40, 90), (10, 90)], {"amenity": "parking", "parking": "surface"})
    way([(70, 0), (70, 40)], {"highway": "primary", "tunnel": "yes"}, closed=False)
    inner = way([(70, 70), (74, 70), (74, 74), (70, 74)], {}, closed=True)
    outer = way([(60, 60), (90, 60), (90, 90), (60, 90)], {}, closed=True)
    rel = {"type": "relation", "id": 1, "tags": {"type": "multipolygon", "building": "roof"},
           "members": [{"type": "way", "ref": outer, "role": "outer"}, {"type": "way", "ref": inner, "role": "inner"}]}
    return {"elements": nodes + ways + [rel]}


def _ident(lon, lat):
    return np.asarray(lon, float), np.asarray(lat, float)


def test_cover_shapes_and_tile_raster():
    gc = _tool()
    shapes = gc.cover_shapes(_osm(), _ident)
    kinds = sorted(k for _, k in shapes)
    assert kinds == ["bridge:footway", "building:roof", "building:roof", "man_made:canopy", "under"]
    roof = [g for g, k in shapes if k == "building:roof" and g.area > 800][0]
    assert abs(roof.area - (30 * 30 - 16)) < 1e-6          # the multipolygon keeps its 4 x 4 m skylight
    m, per = gc.tile_cover(shapes, (0, 0), 100.0, 100, grow_m=0.0, kinds=True)

    def at(mask, x, y):
        return bool(mask[int(100 - y - 0.5), int(x)])
    assert at(m, 25, 20) and at(m, 75, 80) and at(m, 25, 50)        # roof, canopy, bridge
    assert not at(m, 25, 80) and not at(m, 70, 20)                  # open car park, tunnel ("under" never paints)
    assert at(per["bridge:footway"], 25, 50) and not at(per["bridge:footway"], 25, 20)
    grown = gc.tile_cover(shapes, (0, 0), 100.0, 100, grow_m=1.0)
    assert grown.sum() > m.sum()


def test_beside_buildings_drops_the_rim_of_a_twin_building():
    gc = _tool()
    building = np.zeros((100, 100), bool)
    building[20:60, 20:60] = True
    osm = np.zeros((100, 100), bool)
    osm[19:61, 19:61] = True            # the same building in OSM, a little larger: a 1 px rim
    osm[70:90, 10:40] = True            # a canopy beside it
    m = gc.beside_buildings(osm, building, px_m=0.5, grow_m=1.0)
    assert not m[19, 30] and not m[40, 60]      # rim gone
    assert m[80, 25]                            # the canopy stays


def test_an_osm_building_beside_the_twins_own_counts_only_where_wider_than_a_sliver(tmp_path):
    from shapely.geometry import box
    gc = _tool()
    man, out = _export(tmp_path, deck=False)
    man["buildings"] = [{"raw_ring_ue": [[x * 100, -y * 100] for x, y in ((10, 10), (50, 10), (50, 50), (10, 50))]}]
    shapes = [(box(8, 8, 52, 52), "building"),              # the same building, outlined 2 m larger: a sliver
              (box(60, 10, 90, 40), "building"),            # a building the twin has not: counts
              (box(52, 60, 54.5, 80), "building:canopy")]   # a narrow canopy: counts as it is
    m = gc.tile_masks(man, out, shapes, (0, 0), 100.0, 200)

    def at(mask, x, y):
        return bool(mask[int(2 * (100 - y) - 0.5), int(2 * x)])
    assert not at(m["osm"], 9, 30) and not at(m["fill"], 30, 30)    # sliver gone; inside the twin's building: never
    assert at(m["osm"], 75, 25) and at(m["osm"], 53, 70)


def test_terrain_gap_rims_along_the_twins_buildings_are_not_covers(tmp_path):
    gc = _tool()
    man, out = _export(tmp_path, deck=False)
    man["buildings"] = [{"raw_ring_ue": [[x * 100, -y * 100] for x, y in ((10, 10), (50, 10), (50, 50), (10, 50))]}]
    dtm = np.full((200, 200), 10.0, np.float32)
    dsm = dtm.copy()

    def put(x0, y0, x1, y1, z):          # model metres on a 0.5 m grid, row 0 north
        r0, r1 = int(2 * (100 - y1)), int(2 * (100 - y0))
        dtm[r0:r1, int(2 * x0):int(2 * x1)] = np.nan
        dsm[r0:r1, int(2 * x0):int(2 * x1)] = z
    put(9, 9, 51, 51, 20.0)              # the building in AHN, its gap 1 m wider than the twin's footprint
    put(70, 20, 73, 60, 14.0)            # a 3 m bus canopy away from buildings
    m = gc.tile_masks(man, out, [], (0, 0), 100.0, 200, ahn=(dsm, dtm))

    def at(mask, x, y):
        return bool(mask[int(2 * (100 - y) - 0.5), int(2 * x)])
    assert not at(m["fill"], 9.5, 30) and at(m["fill"], 71.5, 40)


def test_gap_cover_mask_takes_roofs_over_terrain_gaps_not_decks_on_the_ground_or_water():
    px_m = 0.5
    dtm = np.full((120, 120), 10.0, np.float32)
    dsm = dtm.copy()
    dtm[20:60, 20:60] = np.nan
    dsm[20:60, 20:60] = 16.0            # a 6 m station roof: no ground points under it
    dtm[80:110, 80:110] = np.nan
    dsm[80:110, 80:110] = np.nan        # water: no surface either
    dtm[70:76, 10:60] = np.nan
    dsm[70:76, 10:60] = 10.5            # a low deck over a culvert (0.5 m): not a cover
    m = gp.gap_cover_mask(dsm, dtm, px_m)
    assert m[40, 40] and m[20, 40]                       # the roof, grown a little at its edge
    assert not m[95, 95] and not m[73, 30] and not m[5, 5]
    # with the twin's own ground as the base: a roof the twin's ground lies on (tracks over an underpass) is no cover
    base = np.full((120, 120), 10.0, np.float32)
    base[20:60, 20:60] = 15.5
    assert not gp.gap_cover_mask(dsm, dtm, px_m, base=base)[40, 40]


def test_a_woods_terrain_gap_is_not_a_roof():
    mask = np.zeros((100, 100), bool)
    mask[10:40, 10:40] = True           # a roof
    mask[60:90, 60:90] = True           # a wood: AHN has no ground points under its crowns
    photo = np.full((100, 100, 3), 120.0)
    photo[60:90, 60:90] = [70, 110, 50]
    m = gp.drop_vegetation(mask, photo)
    assert m[20, 20] and not m[70, 70]
    assert gp.drop_vegetation(mask, photo[::2, ::2])[20, 20]       # a photo on another grid


def test_close_covers_fills_skylights_not_courtyards():
    m = np.zeros((200, 200), bool)
    m[20:180, 20:180] = True
    m[50:54, 50:54] = False             # a 2 x 2 m skylight at 0.5 m per px
    m[100:170, 100:170] = False         # a 35 x 35 m courtyard
    c = gp.close_covers(m, 0.5)
    assert c[51, 51] and not c[130, 130]


def test_plain_colour_picks_the_larger_of_red_and_grey():
    grey = np.tile([[120.0, 120.0, 118.0]], (300, 1))
    red = np.tile([[150.0, 90.0, 80.0]], (200, 1))
    dark = np.tile([[30.0, 30.0, 30.0]], (60, 1))           # the cover's shadow: left out
    c = gp.plain_colour(np.concatenate([grey, red, dark]))
    assert np.allclose(c, [120, 120, 118], atol=1)
    c = gp.plain_colour(np.concatenate([grey[:100], red, dark]))
    assert np.allclose(c, [150, 90, 80], atol=1)


def _roof_photo(n=256):
    """Grey paving with a dark-blue solar roof in the middle and a red cycle path along its west side."""
    rng = np.random.default_rng(1)
    img = np.full((n, n, 3), 128.0) + rng.normal(0, 4, (n, n, 1))
    img[:, 40:56] = [160, 85, 75]
    img[80:176, 80:176] = [40, 50, 90]
    img[80:176, 80:176:12] = [200, 200, 205]            # panel frames
    roof = np.zeros((n, n), bool)
    roof[78:178, 78:178] = True
    return np.clip(img, 0, 255).astype(np.uint8), roof


def test_fill_plain_puts_the_surrounding_ground_under_a_roof():
    img, roof = _roof_photo()
    out = gp.fill_plain(img.astype(np.float32), roof, ~roof, px_m=0.25, seed=3)
    assert (out[~roof] == img[~roof]).all()                 # nothing outside the cover changes
    centre = out[110:150, 110:150].reshape(-1, 3)
    assert np.abs(centre.mean(axis=0) - 128).max() < 4      # grey paving, not the roof's blue
    assert centre.std(axis=0).max() < 8                     # no panel frames left: plain, with a little grain
    assert centre.std(axis=0).max() > 0.5


def test_process_tile_fills_overhead_and_reports_it():
    img, roof = _roof_photo()
    covered = np.zeros(roof.shape, bool)
    covered[:, 200:230] = True                               # a road over the ground: its photo is never drawn
    over = roof.copy()
    over[100:120, 190:240] = True                           # a canopy partly over that road
    out, st = gp.process_tile(img, 0.25, None, None, covered, seed=1, shadows=False, overhead=over)
    assert abs(out[128, 128].astype(float).mean() - 128) < 10
    assert (out[110, 215] == img[110, 215]).all()           # under the road: left as it was
    assert st.cover_frac == round(float((over & ~covered).mean()), 4)
    out0, st0 = gp.process_tile(img, 0.25, None, None, covered, seed=1, shadows=False)
    assert st0.cover_frac == 0 and (out0[128, 128] == img[128, 128]).all()


def test_jpeg_source_comes_out_of_a_texture_asset(tmp_path):
    from PIL import Image
    gc = _tool()
    img = np.zeros((64, 64, 3), np.uint8)
    img[:, :32] = [200, 30, 30]
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format="JPEG", quality=95)
    asset = tmp_path / "Textures" / "T_Synth_ground_-1_0_d.uasset"
    asset.parent.mkdir()
    asset.write_bytes(b"\xc1\x83\x2a\x9e" + b"\x00" * 100 + buf.getvalue() + b"\x00" * 20 + b"\x01\x02")
    (tmp_path / "Textures" / "T_Synth_ground_-1_0_l.uasset").write_bytes(b"no jpeg here")
    got = gc.extract(asset.parent, "Synth", tmp_path / "out")
    assert list(got) == ["-1_0"]
    back = np.asarray(Image.open(got["-1_0"]).convert("RGB")).astype(int)
    assert np.abs(back - img).mean() < 3


def _glb(path, z, x0, y0, x1, y1):
    pos = np.array([[x0, y0, z], [x1, y0, z], [x1, y1, z], [x0, y1, z]], float)
    nrm = np.tile([[0.0, 0.0, 1.0]], (4, 1))
    write_glb(path, path.stem, pos, nrm, pos[:, :2].copy(), np.array([[0, 1, 2], [0, 2, 3]]), "M")


def _export(tmp_path, deck=True):
    """A 100 m tile with its ground at z 10, a road deck at z 16 over x 20..40 (when ``deck``), a roof and a bridge."""
    out = tmp_path / "ue"
    (out / "meshes").mkdir(parents=True)
    assets = [{"kind": "ground", "file": "meshes/g.glb", "asset": "g", "tile": [0, 0]}]
    _glb(out / "meshes" / "g.glb", 10.0, 0, 0, 100, 100)
    if deck:
        _glb(out / "meshes" / "d.glb", 16.0, 20, 40, 40, 60)
        assets.append({"kind": "drivable", "file": "meshes/d.glb", "asset": "d", "tile": [0, 0]})
    man = {"name": "Synth", "tile_m": 100.0, "assets": assets, "buildings": [],
           "bbox_wgs84": [0, 0, 0, 0], "geo_reference": "+proj=tmerc +lat_0=0 +lon_0=0 +k=1 +x_0=0 +y_0=0 +datum=WGS84"}
    (out / "manifest.json").write_text(json.dumps(man))
    return man, out


def test_mesh_height_interpolates_the_highest_surface(tmp_path):
    gc = _tool()
    man, out = _export(tmp_path)
    z = gc.mesh_height(man, out, (0, 0), 100.0, 100, ("ground", "drivable"))
    assert abs(z[100 - 80, 50] - 10.0) < 1e-4 and abs(z[100 - 50, 30] - 16.0) < 1e-4
    assert np.isfinite(z).all()
    assert np.isnan(gc.mesh_height(man, out, (1, 0), 100.0, 50, ("ground",))).all()


def test_a_bridge_is_a_cover_only_where_it_stands_above_the_twins_ground(tmp_path):
    """Without a surface model: a road bridge counts where the twin draws its deck above the ground; a deck the twin
    has no mesh for (a footbridge) is left; a railway bridge counts unless a road tunnel runs under it (then its top
    is the twin's ground, as Eindhoven's tracks over the Vestdijktunnel)."""
    from shapely.geometry import LineString, box
    gc = _tool()
    man, out = _export(tmp_path)
    shapes = [(box(15, 38, 45, 62), "man_made:bridge"),          # around the twin's deck
              (box(60, 10, 64, 40), "bridge:footway"),           # no deck mesh under it
              (box(70, 60, 90, 64), "bridge:rail"),              # a viaduct
              (box(10, 80, 40, 95), "building:roof")]
    m = gc.tile_masks(man, out, shapes, (0, 0), 100.0, 100)

    def at(mask, x, y):
        return bool(mask[int(100 - y - 0.5), int(x)])
    assert at(m["osm"], 17, 50)                      # the bridge's edge beside the deck mesh
    assert not at(m["fill"], 30, 50)                 # under the deck mesh itself: covered, never filled
    assert not at(m["osm"], 62, 25)                  # a footbridge the twin does not draw
    assert at(m["osm"], 80, 62)                      # the viaduct
    assert at(m["fill"], 25, 88)                     # a roof always
    shapes.append((LineString([(80, 50), (80, 75)]).buffer(2.0), "under"))
    m = gc.tile_masks(man, out, shapes, (0, 0), 100.0, 100)
    assert not at(m["osm"], 75, 62)                  # tracks over a road tunnel: the twin's ground


def test_outside_the_twins_box_the_photo_stays(tmp_path):
    from shapely.geometry import box
    gc = _tool()
    man, out = _export(tmp_path, deck=False)
    from pyproj import Transformer
    tr = Transformer.from_crs(man["geo_reference"], "EPSG:4326", always_xy=True)
    (w, s), (e, n) = tr.transform(0.0, 0.0), tr.transform(50.0, 100.0)
    man["bbox_wgs84"] = [s, w, n, e]                         # the twin covers x 0..50 of the tile
    m = gc.tile_masks(man, out, [(box(10, 10, 90, 30), "building:roof")], (0, 0), 100.0, 100)
    assert m["fill"][80, 25] and not m["fill"][80, 75] and m["osm"][80, 75]


def test_baked_tile_fix_changes_only_the_covers():
    gc = _tool()
    img, roof = _roof_photo()
    masks = {"osm": roof, "gap": np.zeros_like(roof), "building": np.zeros_like(roof),
             "covered": np.zeros_like(roof), "fill": roof}
    new, m2 = gc.baked_tile_fix(img, masks, 0.25, seed=2)
    assert (new[~roof] == img[~roof]).all()
    assert abs(m2 - roof.sum() * 0.0625) < 1e-6
    assert np.abs(new[128, 128].astype(float) - 128).max() < 12
    same, z = gc.baked_tile_fix(img, {**masks, "fill": np.zeros_like(roof)}, 0.25)
    assert z == 0 and (same == img).all()


def test_retile_lists_the_changed_tiles(tmp_path):
    d = tmp_path / "tiles" / "Synth"
    d.mkdir(parents=True)
    (d / "changes.json").write_text(json.dumps({"name": "Synth", "tiles": {"-1_0": 120.0, "0_0": 5.0}}))
    for tag in ("-1_0", "0_0"):
        (d / f"T_Synth_ground_{tag}_d.jpg").write_bytes(b"x")
    r = subprocess.run([sys.executable, str(ROOT / "ue" / "twin_ground_retile.py"), "--tiles", str(tmp_path / "tiles"),
                        "Synth"], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == "Synth: -1_0, 0_0"
    src = (ROOT / "ue" / "twin_ground_retile.py").read_text()
    bake = (ROOT / "ue" / "bake_level.py").read_text()
    assert '"base_color": (True, "TC_DEFAULT")' in bake and 'SRGB, COMPRESSION = True, "TC_DEFAULT"' in src
    assert "configure_texture" in src and "replace_existing" in src


def test_ground_photo_takes_covers_out_by_default():
    src = (ROOT / "tools" / "ground_photo.py").read_text()
    assert "--no-covers" in src and "ground_covers.tile_masks" in src and "overhead=over" in src
    assert "ground_covers.ahn_tile" in src
