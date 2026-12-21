"""ue/grass_look.py: the grass blades' meshes, sizes and colours per place (no Unreal)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ue"))
import grass_look as gl  # noqa: E402


def test_pick_keeps_squat_usable_meshes():
    info = {"SM_Grass04_A": (20.0, 40.0, 2000), "SM_GrassCluster02_A": (50.0, 150.0, 20000),
            "SM_GrassCluster01_A": (60.0, 900.0, 3000000), "SM_SmallGrassv2": (2.0, 30.0, 500),
            "SM_Grass05_A": (70.0, 35.0, 4000)}
    got = gl.pick(info)
    assert got[0] == "SM_GrassCluster02_A"
    assert "SM_GrassCluster01_A" not in got and "SM_SmallGrassv2" not in got
    assert set(got) == {"SM_GrassCluster02_A", "SM_Grass04_A", "SM_Grass05_A"}


def test_lawn_height_and_cover():
    lo, hi = gl.heights(0.12)
    assert (lo, hi) == gl.H_CM
    dlo, dhi = gl.heights(0.45)
    assert dhi < hi
    sxy, sz, n = gl.scales(60.0, 60.0, 10.0, 0.5)
    assert abs(sz * 60.0 - 10.0) < 1e-6           # mown height
    assert sxy <= sz * gl.SQUAT_MAX + 1e-9 and sxy >= sz
    assert 1 <= n <= gl.PER_POINT_MAX
    # a wide cluster covers its cell with one tuft
    assert gl.scales(40.0, 200.0, 10.0, 0.5)[2] == 1


def test_dry_lawns_turn_straw_temperate_stay_green():
    albedo = (0.8, 1.0, 0.6, 1.0)
    var = [(0.3, 0.5, 0.1, 1.0)] * 3
    t, (v1, v2, v3), amount = gl.colours(0.45, albedo, var)
    assert v1[0] / v1[1] > 1.1 and v1[2] < v1[1]        # straw: red over green, little blue
    assert amount > gl.colours(0.12, albedo, var)[2]
    t2, (w1, _, _), _ = gl.colours(0.12, albedo, var)
    assert w1[1] > w1[0]                                  # a Dutch lawn's first variation stays green
    assert v3 == var[2]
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
