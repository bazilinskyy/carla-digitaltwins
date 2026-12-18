"""The water step (twinmodel.water, twinmodel.export.water_mesh, ingest.water_data's offline parts).

A synthetic place: flat land at 10 m with a 20 m wide river running east-west through it (y -10..10), a bridge
deck over it (layer 1), a street along its north bank (a quay), a pavement poking into the water, a pond and a
culverted stream. Without the water step the export lays the land slab over the river; with it the slab is cut,
the bed goes down, the surfaces stand at their level and the roads stay where they are."""
from __future__ import annotations

import json

import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import unary_union

from twinmodel import water as W
from twinmodel.export import ue
from twinmodel.export import water_mesh as WM
from twinmodel.ingest import water_data as WD
from twinmodel.model import Building, Elevation, Surface, TwinModel

LAND = 10.0
RIVER = box(-150, -10, 150, 10)
POND = Point(60, -85).buffer(10)


def _model() -> TwinModel:
    m = TwinModel(name="WaterTest", origin_lat=51.44, origin_lon=5.48, bbox_wgs84=(51.438, 5.477, 51.442, 5.483))
    n = 161
    m.elevation = Elevation(np.full((n, n), LAND), -160.0, -160.0, 2.0, 2.0, source="ahn_wcs")
    S = Surface
    m.surfaces = [
        S("bridge", "drivable", box(-4, -25, 4, 25), tags={"layer": 1}),          # over the river
        S("quay_street", "drivable", box(-150, 10, -10, 17), tags={"layer": 0}),   # on the north bank
        S("pier", "sidewalk", box(50, 6, 70, 12), z_offset=0.15, tags={"layer": 0}),   # pokes into the water
        S("south", "drivable", box(-150, -60, 150, -53), tags={"layer": 0}),
        S("fill", "ground", box(-150, -53, 150, 10), z_offset=0.0, tags={"layer": 0}),  # fill over the river
    ]
    m.buildings = [Building("b1", box(20, 17, 40, 37), height=10.0)]
    return m


def _cands():
    return [W.Candidate(RIVER, "river", "osm", name="Testrivier"), W.Candidate(POND, "pond", "osm")]


def _layer(m):
    def land_z(x, y):
        return np.asarray(m.sample_z(x, y, layer=0), dtype=float) - ue.GROUND_PLANE_DROP
    return W.build_layer(_cands(), m.elevation, land_z, box(-210, -210, 210, 210),
                         hard=WM.hard_ground(m), tunnels=WM.tunnels(m), res=1.0)


def _assets(out, man, kind):
    tris = []
    for a in man["assets"]:
        if a["kind"] == kind:
            g = ue.read_glb(out / a["file"])
            tris.append(ue.gltf_to_model(g["positions"].astype(float))[g["faces"].astype(int)])
    return np.concatenate(tris) if tris else np.zeros((0, 3, 3))


def _under(tris, x, y):
    """z of the triangles covering (x, y) (barycentric), sorted."""
    out = []
    for t in tris:
        a, b, c = t
        v0, v1, v2 = b[:2] - a[:2], c[:2] - a[:2], np.array([x, y]) - a[:2]
        d = v0[0] * v1[1] - v1[0] * v0[1]
        if abs(d) < 1e-12:
            continue
        u = (v2[0] * v1[1] - v1[0] * v2[1]) / d
        v = (v0[0] * v2[1] - v2[0] * v0[1]) / d
        if u >= -1e-9 and v >= -1e-9 and u + v <= 1 + 1e-9:
            out.append(round(float(a[2] + u * (b[2] - a[2]) + v * (c[2] - a[2])), 4))
    return sorted(set(out))


@pytest.fixture(scope="module")
def exports(tmp_path_factory):
    m = _model()
    base = tmp_path_factory.mktemp("base")
    wat = tmp_path_factory.mktemp("water")
    man0 = ue.export_ue(m, base, buildings=False)
    lay = _layer(m)
    man1 = ue.export_ue(m, wat, buildings=False, water=lay)
    return m, lay, (base, man0), (wat, man1)


# --------------------------------------------------------------------------- data -> bodies

def test_kinds_from_tags():
    assert W.kind_of({"natural": "water", "water": "river"}) == "river"
    assert W.kind_of({"waterway": "riverbank"}) == "river"
    assert W.kind_of({"natural": "water", "water": "pond"}) == "pond"
    assert W.kind_of({"natural": "water"}) == "water"
    assert W.kind_of({"natural": "water", "tunnel": "culvert"}) is None
    assert W.kind_of({"natural": "water", "covered": "yes"}) is None
    assert W.kind_of({"natural": "water", "layer": "-1"}) is None
    assert W.kind_of_bgt({"type": "waterloop", "plus_type": "rivier"}) == "river"
    assert W.kind_of_bgt({"type": "greppel, droge sloot"}) is None
    assert W.kind_of_bgt({"type": "zee"}) == "sea"


def test_bodies_merge_and_rank():
    # a river split into pieces by two sources is one body; the better source's outline wins where they overlap
    a = W.Candidate(box(0, 0, 50, 10), "river", "bgt")
    b = W.Candidate(box(50, 0, 100, 10), "river", "bgt")
    c = W.Candidate(box(-5, -2, 105, 12), "water", "osm")       # sloppier OSM outline of the same river
    bodies = W.merge_bodies([c, a, b])
    assert len(bodies) == 1
    assert bodies[0].kind == "river"
    assert bodies[0].sources[0] == "bgt"
    assert bodies[0].geometry.area == pytest.approx(110 * 14, rel=0.02)
    # two separate ponds stay two bodies
    assert len(W.merge_bodies([W.Candidate(Point(0, 0).buffer(5), "pond", "osm"),
                               W.Candidate(Point(30, 0).buffer(5), "pond", "osm")])) == 2


def test_culverts_cut_the_areas_over_them():
    # a BGT river polygon runs on over the culvert that OSM maps (tunnel=culvert): no water there
    covered = LineString([(40, 5), (60, 5)]).buffer(6 + WD.COVERED_PAD_M)
    bodies = W.merge_bodies([W.Candidate(box(0, 0, 100, 10), "river", "bgt")], covered=covered)
    assert len(bodies) == 2
    assert not any(b.geometry.contains(Point(50, 5)) for b in bodies)


def test_osm_parts_drop_culverts_and_build_multipolygons():
    from twinmodel.frame import LocalFrame
    fr = LocalFrame(51.44, 5.48)
    lat0, lon0 = 51.44, 5.48
    d = 0.0005
    nodes = [(1, lon0 - d, lat0 - d), (2, lon0 + d, lat0 - d), (3, lon0 + d, lat0 + d), (4, lon0 - d, lat0 + d),
             (5, lon0 - d / 4, lat0 - d / 4), (6, lon0 + d / 4, lat0 - d / 4), (7, lon0 + d / 4, lat0 + d / 4),
             (8, lon0 - d / 4, lat0 + d / 4), (9, lon0 - 2 * d, lat0), (10, lon0 + 2 * d, lat0)]
    els = [{"type": "node", "id": i, "lon": x, "lat": y} for i, x, y in nodes]
    els += [{"type": "way", "id": 100, "nodes": [1, 2, 3, 4, 1]},
            {"type": "way", "id": 101, "nodes": [5, 6, 7, 8, 5]},
            {"type": "relation", "id": 1, "tags": {"type": "multipolygon", "natural": "water", "water": "lake"},
             "members": [{"type": "way", "ref": 100, "role": "outer"}, {"type": "way", "ref": 101, "role": "inner"}]},
            {"type": "way", "id": 102, "nodes": [9, 10], "tags": {"waterway": "stream", "tunnel": "culvert"}},
            {"type": "way", "id": 103, "nodes": [9, 10], "tags": {"waterway": "canal", "width": "6"}}]
    parts = WD.osm_parts({"elements": els}, fr)
    lakes = [c for c in parts["cands"] if c.kind == "lake"]
    assert len(lakes) == 1 and len(lakes[0].geometry.interiors) == 1        # the island is a hole
    canals = [c for c in parts["cands"] if c.kind == "canal"]
    assert len(canals) == 1 and canals[0].source == "osm line"
    assert canals[0].geometry.area == pytest.approx(6 * parts["flow"][0].length, rel=0.05)
    assert not [c for c in parts["cands"] if c.kind == "stream"]               # the culvert is no water
    assert len(parts["covered"]) == 1
    assert len(parts["flow"]) == 1


def test_coastline_sea_is_on_the_right():
    ext = box(0, 0, 100, 100)
    # coastline running north along x=50: land on its left (west), sea on its right (east)
    sea = W.coastline_sea([LineString([(50, -10), (50, 110)])], ext)
    assert sea.area == pytest.approx(5000, rel=0.01)
    assert sea.contains(Point(75, 50))


# --------------------------------------------------------------------------- levels and bed

def test_level_is_under_the_banks_with_a_freeboard():
    m = _model()
    lay = _layer(m)
    river = next(b for b in lay.bodies if b.kind == "river")
    # AHN has no water: the level comes from the banks less the river freeboard (0.8 m)
    assert "banks" in river.level_source
    assert river.level == pytest.approx(LAND - W.FREEBOARD_M["river"], abs=0.05)
    pond = next(b for b in lay.bodies if b.kind == "pond")
    assert pond.level == pytest.approx(LAND - W.FREEBOARD_M["pond"], abs=0.05)


def test_terrain_model_that_measures_water_gives_the_level():
    m = _model()
    z = m.elevation.z.copy()
    xs = m.elevation.x0 + np.arange(z.shape[1]) * 2.0
    ys = m.elevation.y0 + np.arange(z.shape[0]) * 2.0
    X, Y = np.meshgrid(xs, ys)
    z[np.abs(Y) < 10] = 8.7                                  # Copernicus-like: the water surface is in the model
    el = Elevation(z, m.elevation.x0, m.elevation.y0, 2.0, 2.0, source="copernicus_aws")
    bodies = W.merge_bodies([W.Candidate(RIVER, "river", "osm")])
    W.estimate_levels(bodies, el)
    assert bodies[0].level == pytest.approx(8.7, abs=0.05)
    assert bodies[0].level_source == "terrain model on the water"


def test_sea_and_port_tile_levels_are_given():
    bodies = W.merge_bodies([W.Candidate(box(0, 0, 100, 100), "sea", "osm coastline", level=0.0),
                             W.Candidate(box(200, 0, 300, 100), "harbour", "port tile", navigable=True, level=0.0)])
    W.estimate_levels(bodies, None)
    assert all(b.level == 0.0 for b in bodies)


def test_fountains_stay_dry():
    assert W.kind_of({"natural": "water", "amenity": "fountain"}) is None
    assert W.kind_of({"natural": "water", "water": "fountain"}) is None
    assert W.kind_of({"natural": "water", "water": "basin"}) == "basin"


def test_estimated_depth_by_kind_and_width():
    assert W.estimated_depth("river", 20) == pytest.approx(1.7)
    assert W.estimated_depth("river", 300) == 10.0
    assert W.estimated_depth("canal", 20) == pytest.approx(2.1)
    assert W.estimated_depth("ditch", 1) == pytest.approx(0.3)
    assert W.estimated_depth("harbour", 100) == pytest.approx(6.0)


def test_bed_profile_quay_straight_natural_bank_sloped():
    m = _model()
    lay = _layer(m)
    river = next(b for b in lay.bodies if b.kind == "river")
    depth = W.estimated_depth("river", 20)
    bottom = river.level - depth
    # the centre line is at the bottom
    assert lay.bed.sample(-80, 0)[0] == pytest.approx(bottom, abs=0.15)
    # the north bank west of x=-10 is a quay (the street on it): already deep 1 m from the wall
    assert lay.bed.sample(-80, 9.0)[0] < river.level - 0.5 * depth
    # the south bank is natural (ground fill only): from the land down to the water at 1:1.5, then 1:2.5 under it
    land = LAND - ue.GROUND_PLANE_DROP
    z1, z2, z3 = (lay.bed.sample(-80, y)[0] for y in (-9.5, -8.5, -6.5))
    assert land - 1.0 / W.BANK_TOP_RUN - 0.1 <= z1 <= land + 1e-6       # 0.5-1 m in: the bank over the water
    assert river.level > z2 > river.level - 2.0 / W.BANK_RUN            # just under the waterline: shallow
    assert z1 > z2 > z3 > bottom
    # measured beds override the estimate (clamped under the surface)
    meas = W.Measured(-160.0, -20.0, 5.0, np.full((9, 65), 4.0), np.full((9, 65), W.SRC_MEASURED, np.uint8))
    lay2 = W.build_layer(_cands(), m.elevation, lambda x, y: np.full(np.shape(x), land), box(-210, -210, 210, 210),
                         hard=WM.hard_ground(m), measured=[meas], res=1.0)
    assert lay2.bed.sample(-80, 0)[0] == pytest.approx(4.0, abs=0.05)
    assert (lay2.bed.source == W.SRC_MEASURED).any()


def test_estimated_bed_has_no_step_where_a_canal_widens():
    """A canal opening into a basin (the Eindhovensch Kanaal's end, 2026-12-05): the estimated depth follows the
    width, but changes gradually, not in an axis-aligned step under the water (a lighter strip in the render)."""
    channel, basin = box(-150, -8, 150, 8), box(-150, -8, -100, 30)
    land = LAND - ue.GROUND_PLANE_DROP
    m = _model()
    m.surfaces = [Surface("fill", "ground", box(-200, -200, 200, 200), tags={"layer": 0})]
    lay = W.build_layer([W.Candidate(unary_union([channel, basin]), "canal", "osm")], m.elevation,
                        lambda x, y: np.full(np.shape(x), land), box(-210, -210, 210, 210), res=1.0)
    canal = lay.bodies[0]
    xs = np.arange(-140.0, 140.0, 1.0)
    z = lay.bed.sample(xs, np.zeros_like(xs))
    depth = canal.level - z
    assert depth[xs == -125][0] > depth[xs == 100][0] + 0.5                     # the basin is deeper ...
    assert np.max(np.abs(np.diff(depth))) < 0.08                                # ... without a step on the way
    far = (xs > 20) & (xs < 120)                                                # the channel keeps its own depth
    assert np.ptp(depth[far]) < 0.05
    assert depth[far].mean() == pytest.approx(W.estimated_depth("canal", 16), abs=0.15)


def test_bed_stays_over_a_tunnel():
    m = _model()
    m.surfaces.append(Surface("tunnel_roof", "tunnel_ceiling", box(-100, -30, -90, 30), z_offset=-3.0,
                              tags={"layer": -1}))
    lay = _layer(m)
    z = lay.bed.sample(-95, 0)[0]
    assert z >= LAND - 3.0 + 0.5 - 1e-6
    assert lay.bed.sample(-60, 0)[0] < z


def test_estimated_level_never_above_its_banks():
    m = _model()
    bodies = W.merge_bodies([W.Candidate(RIVER, "river", "osm")])
    bodies[0].level, bodies[0].level_source = LAND + 1.0, "banks less a freeboard (estimate)"
    W.clamp_levels(bodies, lambda x, y: np.full(np.shape(x), LAND))
    assert bodies[0].level < LAND


def test_level_stays_under_the_ground_of_a_building_on_the_edge():
    """A building on a canal's end with its ground lower than the rest of the banks (EhvCentre's Eindhovensch Kanaal,
    water62): a few metres of its wall are under 5 % of the edge, so the banks' rule let the water stand over its
    ground floor. The water polygon also reached under it. Now no water inside the building and the level stands
    BUILDING_FREEBOARD_M under the ground along it."""
    bld = box(80, 6, 100, 30)                     # its south wall 4 m into the river's polygon
    low = LAND - 1.2

    def land(x, y):
        x, y = np.asarray(x, float), np.asarray(y, float)
        z = np.full(np.shape(x), LAND)
        z[(x > 76) & (x < 104) & (y > 3)] = low   # the low ground around the building
        return z
    cands = [W.Candidate(RIVER, "canal", "osm")]
    ext = box(-210, -210, 210, 210)
    dem = _model().elevation                      # the terrain model's banks stand at LAND all round
    old = W.build_layer(cands, dem, land, ext, res=1.0)
    assert old.bodies[0].level > low               # before: the water over the building's ground
    lay = W.build_layer(cands, dem, land, ext, hard=bld, buildings=bld, res=1.0)
    b = lay.bodies[0]
    assert not b.geometry.intersects(bld.buffer(-0.01))                # no water inside the building
    assert b.level <= low - W.BUILDING_FREEBOARD_M + 1e-6
    assert "buildings on its edge" in b.level_source
    assert lay.quays.intersection(bld.boundary.buffer(0.1)).length > 15   # its wall is a quay
    # a measured level only has to stay under the ground
    bodies = W.cut_buildings(W.merge_bodies(cands), bld)
    bodies[0].level, bodies[0].level_source = low + 0.5, "terrain model on the water"
    W.clamp_levels(bodies, land, buildings=bld)
    assert low - W.BUILDING_FREEBOARD_M < bodies[0].level <= low - 0.05 + 1e-6
    # a building over a whole pond takes it
    assert W.cut_buildings([W.WaterBody(0, POND)], POND.buffer(1)) == []


# --------------------------------------------------------------------------- the export

def test_without_the_step_the_slab_covers_the_river(exports):
    _, _, (base, man0), _ = exports
    slab = _assets(base, man0, "groundplane")
    assert _under(slab, -80, 0)[0] == pytest.approx(LAND - ue.GROUND_PLANE_DROP, abs=1e-6)
    assert "water" not in man0


def test_terrain_under_the_water_is_lowered(exports):
    _, lay, _, (wat, man) = exports
    river = next(b for b in lay.bodies if b.kind == "river")
    slab = _assets(wat, man, "groundplane")
    fill = _assets(wat, man, "ground")
    bed = _assets(wat, man, "waterbed")
    for x in (-80, -30, 100):
        assert _under(slab, x, 0) == []                    # no land slab over the river
        assert _under(fill, x, 0) == []                    # nor the ground fill
        zb = _under(bed, x, 0)
        assert zb and max(zb) < river.level - 1.0           # the bed is well under the water
    assert _under(slab, -80, -30)                           # the land stays
    assert man["water"]["burn_m2"] > 0.9 * (RIVER.area + POND.area - 20 * 6)


def test_a_high_bank_reaches_the_water_within_a_metre(tmp_path, monkeypatch):
    # a bank 1.45 m over the water (EhvCentre's Dommel: land 1.5 m over the level): the bank falls to the waterline
    # within BANK_TOP_MAX_M of the outline and the bed mesh follows it (1 m cells near the banks); before, a 1:1.5 or
    # 1:2.5 top slope and 4 m cells left a dry shelf of 2-4 m inside the mapped water
    monkeypatch.setitem(W.FREEBOARD_M, "river", 1.8)
    m = _model()
    lay = _layer(m)
    river = next(b for b in lay.bodies if b.kind == "river")
    assert LAND - ue.GROUND_PLANE_DROP - river.level > 1.4
    man = ue.export_ue(m, tmp_path, buildings=False, water=lay)
    bed = _assets(tmp_path, man, "waterbed")
    for x in (-120.3, -80.3, -30.6, 100.2, 130.7):
        zb = _under(bed, x, -8.8)                            # 1.2 m in from the natural south bank
        assert zb and max(zb) < river.level, (x, zb)
        assert max(_under(bed, x, -9.95)) > river.level      # the bank top itself stands over the water


def test_water_surface_at_the_level(exports):
    _, lay, _, (wat, man) = exports
    river = next(b for b in lay.bodies if b.kind == "river")
    pond = next(b for b in lay.bodies if b.kind == "pond")
    s = _assets(wat, man, "water")
    still = _assets(wat, man, "water_still")
    assert _under(s, -80.3, 0.7) == [pytest.approx(river.level, abs=1e-6)]
    assert _under(still, 60.3, -84.7) == [pytest.approx(pond.level, abs=1e-6)]
    kinds = {a["kind"]: (a["material"], a["semantic"]) for a in man["assets"]}
    assert kinds["water"] == ("water", "Water")
    assert kinds["water_still"] == ("water_still", "Water")
    assert kinds["waterbed"] == ("waterbed", "Terrain")


def test_bridges_kept_and_water_runs_under_them(exports):
    _, lay, (base, man0), (wat, man) = exports
    deck = [t for a in man["assets"] if a["kind"] == "drivable" and a["layer"] == 1
            for t in _assets(wat, {"assets": [a]}, "drivable")]
    deck0 = [t for a in man0["assets"] if a["kind"] == "drivable" and a["layer"] == 1
             for t in _assets(base, {"assets": [a]}, "drivable")]
    assert len(deck) == len(deck0) > 0                     # the deck is exported as before
    assert _under(np.array(deck), 0, 0)
    assert _under(_assets(wat, man, "water"), 0, 0)         # and the river runs under it


def test_no_water_on_roads_or_pavements(exports):
    _, _, _, (wat, man) = exports
    s = np.concatenate([_assets(wat, man, "water"), _assets(wat, man, "water_still")])
    bed = _assets(wat, man, "waterbed")
    # the pavement that pokes into the river and the quay street stay dry and on their own surfaces
    for x, y in ((60, 9), (60, 11), (-80, 13)):
        assert _under(s, x, y) == []
        assert _under(bed, x, y) == []
    pier = _assets(wat, man, "sidewalk")
    assert _under(pier, 60, 9)
    # every water triangle is inside the water polygons
    cen = s.mean(axis=1)
    w = unary_union([RIVER, POND]).buffer(0.01)
    from shapely import contains_xy
    assert contains_xy(w, cen[:, 0], cen[:, 1]).all()


def test_the_wall_at_the_twins_edge_stays_under_the_water(tmp_path):
    # a river that runs out of the twin on both sides: where it leaves the slab a wall closes the bed; reaching the
    # surface, its top edge drew a dark line along the twin's edge through the water (EuropoortPort, 2026-12-18)
    m = _model()

    def land_z(x, y):
        return np.asarray(m.sample_z(x, y, layer=0), dtype=float) - ue.GROUND_PLANE_DROP
    lay = W.build_layer([W.Candidate(box(-400, -10, 400, 10), "river", "osm")], m.elevation, land_z,
                        box(-210, -210, 210, 210), hard=WM.hard_ground(m), tunnels=WM.tunnels(m), res=1.0)
    man = ue.export_ue(m, tmp_path, buildings=False, water=lay)
    assert man["water"]["mesh"]["rim_wall_m"] > 30
    river = lay.bodies[0]
    bed = _assets(tmp_path, man, "waterbed")
    v = bed.reshape(-1, 3)
    for x_edge in (v[:, 0].min(), v[:, 0].max()):
        on = (np.abs(v[:, 0] - x_edge) < 0.01) & (np.abs(v[:, 1]) < 6.0)    # the channel, off its bank profile
        assert on.any() and v[on, 2].max() <= river.level - 0.3      # well under the surface, not in its plane


def test_quay_walls_along_the_street_bank(exports):
    _, lay, _, (wat, man) = exports
    q = _assets(wat, man, "quay")
    assert len(q)
    assert man["water"]["mesh"]["quay_wall_m"] > 100       # the street bank (-150..-10, ~140 m) and the pier
    from shapely import distance, points
    xy = np.unique(np.round(q[:, :, :2].reshape(-1, 2), 2), axis=0)
    hard = WM.hard_ground(_model())
    assert (distance(points(xy[:, 0], xy[:, 1]), hard) < W.QUAY_REACH_M + WM.WALL_STEP_M + 0.1).all()    # only where hard ground is
    on_bank = xy[(np.abs(xy[:, 1] - 10) < 0.01)]
    assert on_bank[:, 0].min() <= -148 and on_bank[:, 0].max() >= -11                     # the whole street bank


def test_quay_wall_uvs_measure_up_from_the_water_line(exports):
    """The brick quays' v is the height over the water surface (level courses, the bake's real-size bricks), u the
    metres along the wall."""
    _, lay, _, (wat, man) = exports
    river = next(b for b in lay.bodies if b.kind == "river")
    n = 0
    for a in man["assets"]:
        if a["kind"] != "quay":
            continue
        g = ue.read_glb(wat / a["file"])
        z = ue.gltf_to_model(g["positions"].astype(float))[:, 2]
        uv = np.asarray(g["uvs"], dtype=float)
        near = np.abs(z - river.level) < 5.0
        assert np.allclose(np.abs(uv[near, 1]), np.abs(z[near] - river.level), atol=0.01)
        n += int(near.sum())
    assert n > 0


def test_quay_water_line_fills_vertices_outside_the_bed_grid():
    """A wall vertex whose nearest bed cell lies outside the body takes the water line of its neighbours, not the
    land height (that sheared the brick courses)."""
    from twinmodel.export.water_mesh import water_line
    surf = np.array([16.5, np.nan, 16.5, 16.5, np.nan, np.nan, 16.6])
    land = np.full(7, 19.0)
    v = water_line(surf, land)
    assert np.allclose(v, [16.5, 16.5, 16.5, 16.5, 16.533333, 16.566667, 16.6], atol=1e-5)
    assert np.allclose(water_line(np.full(3, np.nan), land[:3]), 19.0)
    assert np.allclose(water_line(np.array([np.nan, 12.0]), land[:2]), 12.0)


def test_manifest_water_section_and_files(exports):
    _, _, _, (wat, man) = exports
    w = man["water"]
    assert {b["kind"] for b in w["bodies"]} == {"river", "pond"}
    assert (wat / "water" / "water.json").exists()
    d = json.loads((wat / "water" / "water.json").read_text())
    assert d["schema"] == W.SCHEMA and len(d["bodies"]["features"]) == 2
    lay = W.WaterLayer.load(wat / "water")
    assert len(lay.bodies) == 2 and lay.bed is not None
    assert man["stats"]["water_bodies"] == 2


def test_empty_layer_changes_nothing(tmp_path):
    m = _model()
    a = ue.export_ue(m, tmp_path / "a", buildings=False)
    b = ue.export_ue(m, tmp_path / "b", buildings=False, water=W.WaterLayer())
    assert [x["asset"] for x in a["assets"]] == [x["asset"] for x in b["assets"]]
    assert a["stats"]["triangles"] == b["stats"]["triangles"]
    assert "water" not in b


# --------------------------------------------------------------------------- OpenDRIVE userData

XODR = """<?xml version="1.0" standalone="yes"?>
<OpenDRIVE>
  <header revMajor="1" revMinor="4"/>
  <road name="r" length="10" id="1" junction="-1"><planView/></road>
  <userData code="twinPaving">x</userData>
</OpenDRIVE>
"""


def test_userdata_round_trip_keeps_roads(tmp_path):
    m = _model()
    lay = _layer(m)
    p = tmp_path / "t.xodr"
    p.write_text(XODR)
    assert W.write_userdata(p, lay)
    text = p.read_text()
    assert '<road name="r" length="10" id="1" junction="-1"><planView/></road>' in text
    assert '<userData code="twinPaving">x</userData>' in text
    bodies = W.read_userdata(text)
    assert len(bodies) == 2
    river = next(b for b in bodies if b["level"] == pytest.approx(LAND - 0.8, abs=0.05))
    ys = [y for ring in river["rings"] for _, y in ring]
    assert min(ys) == pytest.approx(-10, abs=0.2) and max(ys) == pytest.approx(10, abs=0.2)   # CARLA y = -north
    # rewriting replaces, an empty layer removes
    assert not W.write_userdata(p, lay)
    assert text.count('code="twinWater"') == 1
    W.write_userdata(p, None)
    assert p.read_text() == XODR


def test_a_region_sized_box_skips_the_water_step(monkeypatch):
    # a placeholder or city-region bbox (2 x 2 degrees) must not fetch and rasterize a whole region's water: the
    # export goes on without it (bake-export --water auto); found when the project tests' 2-degree twin took 45 min
    def no_fetch(*a, **k):
        raise AssertionError("gather must not run for a region-sized box")
    monkeypatch.setattr(WD, "gather", no_fetch)
    m = TwinModel(name="region", origin_lat=41, origin_lon=2, bbox_wgs84=(40, 1, 42, 3))
    with pytest.raises(ValueError, match="larger than the water step"):
        WM.water_layer_for(m, "/nonexistent-cache")

