"""ue/grass_look.py: the grass blades' meshes, sizes and colours per place (no Unreal)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ue"))
import grass_look as gl  # noqa: E402


def test_pick_lawn_carpet_and_tufts_never_seed_heads():
    info = {"SM_SmallGrassv2": (11.2, 101.6, 1160, ("MI_Grass01_v1",)),
            "SM_SmallGrassv3": (11.2, 101.6, 1160, ("MI_Grass01_v2",)),
            "SM_Grass02_B": (17.9, 20.1, 64, ("MI_Grass",)), "SM_Grass03_A": (14.0, 18.5, 64, ("MI_Grass",)),
            "SM_Grass03_B": (10.0, 19.0, 65, ("MI_GrassSeeds05",)),
            "SM_GrassCluster03_A": (92.0, 289.7, 14090, ("MI_Grass05", "MI_GrassSeeds05"))}
    carpet, tufts = gl.pick(info)
    assert carpet == ["SM_SmallGrassv2", "SM_SmallGrassv3"]
    assert tufts == ["SM_Grass02_B", "SM_Grass03_A"]
    # round 78 picked the meadow clusters (squattest): seed heads are out whatever their shape
    del info["SM_SmallGrassv2"], info["SM_SmallGrassv3"]
    carpet, _ = gl.pick(info)
    assert "SM_GrassCluster03_A" not in carpet and "SM_Grass03_B" not in carpet
    assert carpet and set(carpet) <= {"SM_Grass02_B", "SM_Grass03_A"}
    # old 3-tuples (no material names) still work
    assert gl.pick({"SM_Grass04_A": (20.0, 40.0, 2000)})[0] == ["SM_Grass04_A"]


def test_lawn_height_and_cover():
    lo, hi = gl.heights(0.12)
    assert (lo, hi) == gl.H_CM
    dlo, dhi = gl.heights(0.45)
    assert dhi < hi
    assert hi <= 10.0                             # mown: the carpet stays under 10 cm
    sxy, sz, n = gl.scales(60.0, 60.0, 10.0, 0.5)
    assert abs(sz * 60.0 - 10.0) < 1e-6           # mown height
    assert sxy <= sz * gl.SQUAT_MAX + 1e-9 and sxy >= sz
    assert 1 <= n <= gl.PER_POINT_MAX
    # a SmallGrass patch (11 cm, 1 m across) covers a 0.5 m cell alone
    assert gl.scales(11.2, 101.6, 7.0, 0.5)[2] == 1
    assert gl.TUFT_H_CM[0] >= hi and 0 < gl.TUFT_SHARE < 0.2


def test_blades_take_the_lawns_colour_never_orange():
    tex = gl.TEX_MEANS["T_SmallGrass_d"]
    lawn = gl.lawn_albedo()
    ga, gb, var = gl.blade_colours(None, tex)
    mean_a = [g * t for g, t in zip(ga, tex)]
    assert all(abs(a - b * gl.BLADE_GAIN) < 1e-9 for a, b in zip(mean_a, lawn))   # the lawn's colour
    mean_b = [g * t for g, t in zip(gb, tex)]
    for c in (mean_a, mean_b):
        assert c[1] > c[0] > c[2]                                        # green, the olive one too: no orange
    assert 0 < var < 0.3
    # a dry lawn's second colour leans to straw, a temperate one's stays green
    _, gbd, _ = gl.blade_colours({"Lawn Dryness": 0.45}, tex)
    dry_b = [g * t for g, t in zip(gbd, tex)]
    assert dry_b[0] / dry_b[1] > mean_b[0] / mean_b[1]
    # tufts are a touch paler than the carpet, and an unknown texture still gets a gain
    ta, _, _ = gl.blade_colours(None, tex, tuft=True)
    assert ta[1] > ga[1]
    assert all(g > 0 for g in gl.blade_colours(None, None)[0])
    assert gl.bucket(0.45) == "D45" and gl.bucket(0.12) == "D10"


def test_box_keys_only_needed_buckets():
    idx = gl.need_index([(0, 0), (0, 1), (2, 5), (3, -1), (900, 900), (0, 1)])
    assert idx[0] == [0, 1]
    assert sorted(gl.box_keys(0, 2, 0, 5, idx)) == [(0, 0), (0, 1), (2, 5)]
    assert gl.box_keys(1, 1, 0, 10, idx) == []
    # a far-ring triangle kilometres across: only the needed buckets, without walking its whole box
    huge = gl.box_keys(-10 ** 6, 10 ** 6, -10 ** 6, 10 ** 6, idx)
    assert sorted(huge) == sorted([(0, 0), (0, 1), (2, 5), (3, -1), (900, 900)])
    assert gl.box_keys(3, 3, -1, -1, idx) == [(3, -1)]


def test_ground_meshes_include_the_slab_not_the_far_ring():
    assert gl.is_ground_mesh("EhvCentre_L0_ground_1_0")
    assert gl.is_ground_mesh("EhvCentre_L0_ground_1_0_cy")
    assert gl.is_ground_mesh("EhvCentre_L0_groundplane_m4_m4")       # gardens, parks: round 78 skipped them
    assert gl.is_ground_mesh("TUeCampus_L0_groundplane_0_1_cy")
    assert gl.is_ground_mesh("NycMidtown_L0_verge_1_1")              # street grass strips: round 78 skipped them
    assert not gl.is_ground_mesh("NycMidtown_FR_ground_n1_0")
    assert not gl.is_ground_mesh("EhvCentre_L0_sidewalk_1_0")
    assert not gl.is_ground_mesh("EhvCentre_L0_waterbed_m4_1")


def test_lawn_kinds_agree_with_the_scatter():
    from tools import grass_scatter as gs
    assert tuple(gs.GROUND_KINDS) == tuple(gl.GROUND_KINDS)


def test_lawn_albedo_is_the_masters_green():
    c = gl.lawn_albedo()
    assert c[1] > c[0] > c[2] > 0                                   # yellow-green, never orange
    assert 0.05 < 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2] < 0.1
    d = gl.lawn_albedo({"Lawn Dryness": 0.45})
    assert d[0] / d[1] > c[0] / c[1]                                 # a dry lawn is yellower
    v = gl.lawn_albedo({"Lawn Value": 0.36})
    assert abs(v[1] - c[1] / 2) < 1e-9
    assert gl.lawn_albedo({"Grass B Share": 0.0})[1] > c[1]         # Grass001 is the darker grass


def test_lawn_constants_match_the_export():
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from twinmodel.export import lawn
    import twin_materials as tm
    assert tuple(gl.BASE_TINT) == tuple(lawn.BASE_TINT) and gl.GAMMA == lawn.GAMMA
    for k, v in gl.LAWN_DEFAULTS.items():
        assert tm.LOOK_SCALARS[k] == v, k


def test_lod_blades_only_in_the_main_view():
    """grassfps80: ~1 M blades in the ray tracing scene, distance fields and Lumen's surface cache cost TU/e 50 -> 34 fps."""
    ft = dict(gl.lod_props(kind="foliage_type"))
    comp = dict(gl.lod_props(kind="component"))
    for props in (ft, comp):
        for k in ("cast_shadow", "affect_distance_field_lighting", "affect_dynamic_indirect_lighting",
                  "visible_in_ray_tracing", "evaluate_world_position_offset"):
            assert props[k] is False, k
    assert ft["include_in_hlod"] is False and ft["visible_in_reflections"] is False
    assert ft["enable_density_scaling"] is True and ft["enable_cull_distance_scaling"] is True    # scalability knobs
    assert "enable_density_scaling" not in comp           # a foliage type's setting only
    start, end = ft["cull_distance"]
    assert (comp["instance_start_cull_distance"], comp["instance_end_cull_distance"]) == (start, end)
    assert 0 < start <= end <= 5000             # bounded whatever the lawn's area
    assert isinstance(start, int) and isinstance(end, int)


def test_lod_props_trial_values_and_errors():
    lod = dict(gl.LOD, ray_tracing=True, cull_start_cm=1000.0, cull_end_cm=2000.0)
    comp = dict(gl.lod_props(lod))
    assert comp["visible_in_ray_tracing"] is True and comp["visible_in_reflection_captures"] is True
    assert comp["instance_end_cull_distance"] == 2000
    assert "on: ray_tracing" in gl.lod_text(lod) and "culled 10-20 m" in gl.lod_text(lod)
    import pytest
    with pytest.raises(ValueError):
        gl.lod_props(dict(gl.LOD, cull_start_cm=3000, cull_end_cm=2000))
    with pytest.raises(ValueError):
        gl.lod_props(kind="actor")


def test_twin_grass_sets_lod_on_its_foliage_types():
    """The plant code and the in-place script take the same settings (no second copy of the cull distances)."""
    ue = Path(__file__).resolve().parent.parent / "ue"
    plant = (ue / "twin_grass.py").read_text()
    assert 'gl.lod_props(gl.LOD, "foliage_type")' in plant and "START_CM" not in plant
    inplace = (ue / "twin_grass_lod.py").read_text()
    assert 'gl.lod_props(lod, "foliage_type")' in inplace and 'gl.lod_props(lod, "component")' in inplace
