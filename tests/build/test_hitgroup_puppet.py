"""The hit-group tries of the measurement puppet: the line they log reads as the reader's rows, the engine
check runs them, and their grid of rays covers a player in every stance."""

import re
from pathlib import Path

from mapgen.build.engine_check import LADDER_RUN, LADDER_STEPS, plan
from mapgen.build.measure import read_measurements
from mapgen.build.measure_hitgroup import GROUP_NAMES, MAX_CELLS

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"


def _source() -> str:
    return (SOURCEMOD / "mapgen_hitgroup.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _define(name: str) -> float:
    found = re.search(rf"#define {name} (-?[\d.]+)\n", _source())
    assert found is not None, name
    return float(found.group(1))


def test_the_plugin_s_hit_group_line_reads_as_the_reader_s_rows() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure hitgroup [^"]*)"', _source())
    assert len(formats) == 1
    row = str(formats[0])
    lines = [
        row % ("fixture_measure", 7, 0, "front", "weapon_m4a1", 0.0, 64.0, -32.0, 2.0, "." * 15 + "111" + "." * 15),
        row % ("fixture_measure", 7, 0, "front", "weapon_m4a1", 0.0, 40.0, -32.0, 2.0, "." * 16 + "2" + "." * 16),
    ]
    rows = read_measurements(lines, {})["hitgroup"]
    assert isinstance(rows, list)
    (section,) = rows
    assert section["stance"] == 0
    assert section["view"] == "front"
    assert section["area"] == {"chest": 4.0, "head": 12.0}
    assert [r["z"] for r in section["rows"]] == [40.0, 64.0]


def test_each_ray_reads_the_hit_group_of_the_puppet_through_the_hitboxes() -> None:
    ray = _function(_source(), "HitGroupRay")
    assert "MASK_SHOT" in ray
    assert "TR_GetEntityIndex() != client" in ray
    assert "return TR_GetHitGroup();" in ray
    assert "return entity == data;" in _function(_source(), "HitGroupOnlyPuppet")
    # A miss and a group the reader cannot hold as one hexadecimal digit are '.'.
    scan = _function(_source(), "HitGroupScan")
    assert "cells[i] = '.';" in scan
    assert "if (group >= 0 && group <= 15)" in scan
    assert 'char MEASURE_HITGROUP_DIGITS[] = "0123456789abcdef";' in _source()
    assert max(GROUP_NAMES) <= 15


def test_the_grid_covers_a_player_in_every_stance_and_fits_one_line() -> None:
    step = _define("MEASURE_HITGROUP_STEP")
    # A head hitbox is about 8 units across: at least four rays across it.
    assert 8.0 / step >= 4
    # A standing player is 72 units tall and 32 wide; a prone one lies along x, about 70 long.
    assert _define("MEASURE_HITGROUP_LOW") <= 0.0
    assert _define("MEASURE_HITGROUP_HIGH") >= 72.0
    assert _define("MEASURE_HITGROUP_FRONT_SPAN") >= 16.0
    assert _define("MEASURE_HITGROUP_SIDE_SPAN") >= 40.0
    # The rays start and end beyond the grid, so a body that reaches past the span still meets them.
    assert _define("MEASURE_HITGROUP_REACH") > _define("MEASURE_HITGROUP_SIDE_SPAN")
    for span in ("MEASURE_HITGROUP_FRONT_SPAN", "MEASURE_HITGROUP_SIDE_SPAN"):
        cells = int(2 * _define(span) / step) + 1
        assert cells <= _define("MEASURE_HITGROUP_CELLS") <= MAX_CELLS


def test_a_try_settles_in_its_stance_then_scans_the_front_and_the_side() -> None:
    act = _function(_source(), "HitGroupAct")
    assert 'MeasureFail(client, "stance");' in act
    assert "now - g_hitGroupPosedAt < MEASURE_HITGROUP_POSE" in act
    assert act.index("MEASURE_HITGROUP_VIEW_FRONT") < act.index("MEASURE_HITGROUP_VIEW_SIDE")
    assert act.rstrip().endswith("MeasureNext(client);")
    adds = _function(_source(), "HitGroupAddTries")
    assert "stance < sizeof(STANCE_NAMES)" in adds
    assert 'MeasureStation("measure_jump", station)' in adds
    ladder = (SOURCEMOD / "mapgen_ladder.inc").read_text()
    assert "|| kind == MEASURE_LEAN || kind == MEASURE_HITGROUP;" in _function(ladder, "LadderKind")
    assert "g_tryKind[t] == MEASURE_HITGROUP" in _function(ladder, "LadderStance")
    assert "HitGroupAct(client, buttons, now, map, uid);" in _function(ladder, "LadderAct")


def test_the_hit_group_step_is_planned_and_runs_in_the_ladder_run() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names.group(1))
    step = re.search(r"#define MEASURE_STEP_HITGROUP (\d+)", measure)
    assert step is not None
    assert listed[int(step.group(1))] == "hitgroup"
    assert "return MEASURE_STEP_HITGROUP;" in _function(measure, "MeasureStepOf")
    assert "LeanAddTries();\n        HitGroupAddTries();" in measure
    assert '#include "mapgen_hitgroup.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert "images/builder/sourcemod/mapgen_hitgroup.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_hitgroup.inc" in (ROOT / ".dockerignore").read_text().splitlines()
    assert "hitgroup" in LADDER_STEPS
    runs = [run for lane in plan({"weapon_m4a1": "rifle"}) for run in lane]
    planned = [
        run.name for run in runs if "hitgroup" in dict(run.convars).get("mapgen_puppet_measure_steps", "").split(",")
    ]
    assert planned == [LADDER_RUN]
