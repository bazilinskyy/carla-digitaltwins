"""twinmodel.xodrlanes: lane outlines read back from OpenDRIVE."""
import math

from twinmodel import xodrlanes

XODR = """<?xml version="1.0"?>
<OpenDRIVE><header revMajor="1" revMinor="4"><userData code="twinPaving" value="clinker"/></header>
<road id="1" length="100" junction="-1">
 <planView><geometry s="0" x="0" y="0" hdg="0" length="100"><line/></geometry></planView>
 <lanes><laneOffset s="0" a="0" b="0" c="0" d="0"/>
  <laneSection s="0">
   <left><lane id="2" type="sidewalk"><width sOffset="0" a="2" b="0" c="0" d="0"/></lane>
         <lane id="1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane></left>
   <center><lane id="0" type="none"/></center>
   <right><lane id="-1" type="driving"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>
          <lane id="-2" type="biking"><width sOffset="0" a="2" b="0" c="0" d="0"/></lane></right>
  </laneSection></lanes></road>
<road id="2" length="31.4159265" junction="-1">
 <planView><geometry s="0" x="0" y="50" hdg="0" length="31.4159265"><arc curvature="0.05"/></geometry></planView>
 <lanes><laneSection s="0"><center><lane id="0" type="none"/></center>
   <right><lane id="-1" type="biking"><width sOffset="0" a="2" b="0" c="0" d="0"/></lane></right>
 </laneSection></lanes></road>
<road id="3" length="10" junction="-1">
 <planView><geometry s="0" x="0" y="-50" hdg="0" length="10">
   <paramPoly3 aU="0" bU="10" cU="0" dU="0" aV="0" bV="0" cV="0" dV="0" pRange="normalized"/></geometry></planView>
 <lanes><laneOffset s="0" a="1" b="0" c="0" d="0"/><laneSection s="0"><center><lane id="0" type="none"/></center>
   <left><lane id="1" type="biking"><width sOffset="0" a="2" b="0" c="0" d="0"/></lane></left>
 </laneSection></lanes></road>
</OpenDRIVE>
"""


def test_lanes_stack_outwards_from_the_centre(tmp_path):
    p = tmp_path / "m.xodr"
    p.write_text(XODR)
    got = {(ln.road, ln.lane): ln for ln in xodrlanes.lanes(p)}
    bike = got[(1, -2)].polygon
    assert bike.bounds == (0.0, -5.5, 100.0, -3.5)          # right of the right driving lane
    assert abs(got[(1, 2)].polygon.bounds[3] - 5.5) < 1e-9  # the sidewalk outside lane 1
    assert got[(1, -2)].type == "biking"


def test_an_arc_lane_follows_the_curve(tmp_path):
    p = tmp_path / "m.xodr"
    p.write_text(XODR)
    arc = [ln for ln in xodrlanes.lanes(p, {"biking"}) if ln.road == 2][0].polygon
    # 31.4 m at curvature 0.05 turns left by pi/2 around (0, 70); the right lane is the ring 20-22 m from it
    assert abs(arc.area - 0.25 * math.pi * (22 ** 2 - 20 ** 2)) < 0.5
    assert abs(arc.bounds[2] - 22.0) < 0.05


def test_lane_offset_and_param_poly3(tmp_path):
    p = tmp_path / "m.xodr"
    p.write_text(XODR)
    ln = [ln for ln in xodrlanes.lanes(p, {"biking"}) if ln.road == 3][0].polygon
    x0, y0, x1, y1 = ln.bounds
    assert abs(x1 - 10) < 1e-6 and abs(y0 - (-49.0)) < 1e-6 and abs(y1 - (-47.0)) < 1e-6
    assert xodrlanes.read_user_data(p, "twinPaving") == "clinker"
    u = xodrlanes.lane_union(p, {"driving"})
    assert abs(u.area - 700.0) < 1e-6
