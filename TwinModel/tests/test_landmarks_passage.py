"""tools/landmarks.py patch_xodr: a passage's roads are found by where they start, so it survives OpenDRIVE ids
shifting between builds (2026-12-12: the TU/e campus passage hit road "277", by then a 166 m street elsewhere)."""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import landmarks  # noqa: E402


def _road(rid, x, y, length, z, junction="-1", slope=0.0):
    return f"""<road name="r{rid}" length="{length}" id="{rid}" junction="{junction}"><link/>
<planView><geometry s="0" x="{x}" y="{y}" hdg="0" length="{length}"><line/></geometry></planView>
<elevationProfile><elevation s="0" a="{z}" b="{slope}" c="0" d="0"/></elevationProfile>
<lanes><laneSection s="0"><center><lane id="0" type="none"/></center>
<right><lane id="-1" type="driving"><link/></lane></right></laneSection></lanes></road>"""


def _xodr(path, roads):
    path.write_text('<?xml version="1.0"?><OpenDRIVE><header/>' + "".join(_road(*r) for r in roads) + "</OpenDRIVE>")


SPEC = {"p": {"type": "passage", "road_at": [0.0, 0.0], "to_at": [20.0, 0.0], "max_m": 40.0, "z": 5.0}}


def test_the_passage_roads_are_found_by_position_whatever_their_ids(tmp_path):
    src, dst = tmp_path / "a.xodr", tmp_path / "b.xodr"
    # the passage road (diving to z -1 over 4 m) is "8" here, the far side "3"; "5" is a long street elsewhere
    _xodr(src, [("3", 20.0, 0.0, 30.0, 5.0), ("5", 100.0, 400.0, 166.0, 7.0), ("8", 0.0, 0.0, 4.0, -1.0)])
    done = landmarks.patch_xodr(src, dst, SPEC)
    assert done == [{"road": "8", "to": "3", "length_m": 20.0, "z": 5.0}]
    roads = {r.get("id"): r for r in ET.parse(dst).getroot().findall("road")}
    assert float(roads["8"].get("length")) == pytest.approx(20.0)
    assert roads["8"].find("link/successor").get("elementId") == "3"
    assert roads["3"].find("link/predecessor").get("elementId") == "8"
    assert float(roads["5"].get("length")) == pytest.approx(166.0)          # untouched
    assert roads["5"].find("planView/geometry").get("x") == "100.0"


def test_no_road_at_the_position_or_a_too_long_join_writes_nothing(tmp_path):
    src, dst = tmp_path / "a.xodr", tmp_path / "b.xodr"
    _xodr(src, [("3", 20.0, 0.0, 30.0, 5.0), ("5", 100.0, 400.0, 166.0, 7.0)])
    with pytest.raises(ValueError, match="no OpenDRIVE road starts"):
        landmarks.patch_xodr(src, dst, SPEC)
    far = {"p": dict(SPEC["p"], road_at=[100.0, 400.0])}
    with pytest.raises(ValueError, match="wrong roads"):
        landmarks.patch_xodr(src, dst, far)
    assert not dst.exists()


def test_a_junction_connector_starting_at_the_same_place_is_not_taken(tmp_path):
    src, dst = tmp_path / "a.xodr", tmp_path / "b.xodr"
    # "9" is a junction's connecting road out of the passage road's start (same start point), listed after it
    _xodr(src, [("3", 20.0, 0.0, 30.0, 5.0), ("8", 0.0, 0.0, 4.0, -1.0), ("9", 0.0, 0.0, 6.0, -1.0, "40")])
    done = landmarks.patch_xodr(src, dst, SPEC)
    assert done[0]["road"] == "8"
    roads = {r.get("id"): r for r in ET.parse(dst).getroot().findall("road")}
    assert float(roads["9"].get("length")) == pytest.approx(6.0)             # the connector untouched


def test_a_far_road_still_in_the_dive_is_levelled_to_the_street(tmp_path):
    src, dst = tmp_path / "a.xodr", tmp_path / "b.xodr"
    # "4" (2.7 m) climbs from 0 back to the street (5.0 at its end) and leads on to "3"
    _xodr(src, [("8", 0.0, 0.0, 4.0, -1.0), ("4", 20.0, 0.0, 2.7, 0.0, "-1", 5.0 / 2.7), ("3", 22.7, 0.0, 30.0, 5.0)])
    done = landmarks.patch_xodr(src, dst, SPEC)
    assert done[0]["road"] == "8" and done[0]["to"] == "4"
    roads = {r.get("id"): r for r in ET.parse(dst).getroot().findall("road")}
    assert landmarks._elevation_at(roads["4"], 0.0) == pytest.approx(5.0)
    assert landmarks._elevation_at(roads["4"], 2.7) == pytest.approx(5.0)
    assert landmarks._elevation_at(roads["8"], 20.0) == pytest.approx(5.0)       # flat through the passage
