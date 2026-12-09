"""The ladder and crouch tries of the measurement puppet: the lines they log read as the reader's rows, and
the ladder and low-gap stations of fixture_measure are where the tries expect them."""

import json
import re
from pathlib import Path

from srctools import VMF, Keyvalues, Vec

from mapgen.build.engine_check import LADDER_RUN, LADDER_STEPS, plan, planned_seconds
from mapgen.build.measure import STEP_NAMES, read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"
# Half the width of a player's hull.
HALF_WIDTH = 16.0
STEPS = ("ladder", "ladder_exit", "crouch", "crouch_gap")


def _ladder_source() -> str:
    return (SOURCEMOD / "mapgen_ladder.inc").read_text()


def _measure_source() -> str:
    return (SOURCEMOD / "mapgen_measure.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _define(source: str, name: str) -> float:
    found = re.search(rf"#define {name} (\S+)", source)
    assert found is not None, name
    return float(int(found.group(1), 0)) if found.group(1).startswith("0x") else float(found.group(1))


def _format(kind: str) -> str:
    formats = re.findall(rf'LogToGame\("(mapgen_puppet measure {kind} [^"]*)"', _ladder_source())
    assert len(formats) == 1, kind
    return str(formats[0])


def _fixture() -> VMF:
    return VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))


def test_the_plugin_s_ladder_and_crouch_lines_read_as_the_reader_s_rows() -> None:
    ladder, leave, crouch, gap = (_format(kind) for kind in STEPS)
    lines = [
        ladder % ("fixture_measure", 7, "up", 180.0, 2.0, 0.25, 0.5, 60.0, 64.0, -1, -1),
        ladder % ("fixture_measure", 7, "up", 180.0, 2.0, 0.25, 0.5, 59.0, 64.0, 1, 0),
        ladder % ("fixture_measure", 7, "down", 190.0, 1.0, 0.75, 0.0, 61.0, 63.0, 0, 1),
        leave % ("fixture_measure", 7, "jump", 1, 250.0),
        leave % ("fixture_measure", 7, "crouch", 0, 0.0),
        crouch % ("fixture_measure", 7, 44.0),
        gap % ("fixture_measure", 7, 1, 52, 1),
        gap % ("fixture_measure", 7, 1, 48, 0),
        *(
            f"mapgen_puppet measure step map=fixture_measure uid=7 name={name} weapon=none status=ok reason=none"
            " tries=1 failed=0"
            for name in STEPS
        ),
    ]
    document = read_measurements(lines, {})
    assert document["ladder"] == [
        {
            "direction": "down",
            "tries": 1,
            "height": 190.0,
            "seconds": 1.0,
            "speed": 190.0,
            "mount": 0.75,
            "dismount": 0.0,
            "eye_low": 61.0,
            "eye_high": 63.0,
            "fires": "no",
            "aims": "yes",
        },
        {
            "direction": "up",
            "tries": 2,
            "height": 180.0,
            "seconds": 2.0,
            "speed": 90.0,
            "mount": 0.25,
            "dismount": 0.5,
            "eye_low": 59.0,
            "eye_high": 64.0,
            "fires": "yes",
            "aims": "no",
        },
    ]
    assert document["ladder_exit"] == [
        {"input": "crouch", "tries": 1, "left": "no", "speed": 0.0},
        {"input": "jump", "tries": 1, "left": "yes", "speed": 250.0},
    ]
    assert document["crouch_eye"] == {"value": 44.0, "tries": 1}
    assert document["crouch_gap"] == [{"stance": 1, "tries": 2, "lowest_passed": 52.0, "highest_blocked": 48.0}]


def test_the_ladder_and_crouch_steps_are_the_reader_s_and_the_engine_check_runs_them() -> None:
    measure = _measure_source()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names.group(1))
    assert set(listed) <= set(STEP_NAMES)
    step_of = _function(measure, "MeasureStepOf")
    for step in STEPS:
        constant = f"MEASURE_STEP_{step.upper()}"
        assert listed[int(_define(measure, constant))] == step
        assert f"return {constant};" in step_of
    # A run that is not the wall or the aim-distance test adds the ladder and crouch tries.
    assert "DamageAddTries();\n        LadderAddTries();" in measure
    assert '#include "mapgen_ladder.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()


def test_the_engine_check_runs_the_ladder_steps_once_without_making_any_lane_longer_than_the_longest() -> None:
    # The weapons the check measures.
    weapons = json.loads((ROOT / "tests" / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))["weapons"]
    lanes = plan(weapons)
    runs = [run for lane in lanes for run in lane]
    # The lean and hit-group steps ride in the same run (tests/build/test_lean_puppet.py,
    # tests/build/test_hitgroup_puppet.py).
    assert (*STEPS, "lean", "hitgroup") == LADDER_STEPS
    for step in STEPS:
        planned = [
            run.name for run in runs if step in dict(run.convars).get("mapgen_puppet_measure_steps", "").split(",")
        ]
        assert planned == [LADDER_RUN]
    (lane,) = [lane for lane in lanes if any(run.name == LADDER_RUN for run in lane)]
    assert planned_seconds(lane, weapons) < max(planned_seconds(other, weapons) for other in lanes if other is not lane)


def test_the_aim_test_on_a_ladder_reads_the_iron_sights_bit_of_the_player_flags() -> None:
    source = _ladder_source()
    # CINSWeapon::InIronsights is CINSPlayer::GetPlayerFlags() & 1.
    assert _define(source, "MEASURE_IRONSIGHTS_FLAG") == 1
    climb = _function(source, "ClimbAct")
    assert 'GetEntProp(client, Prop_Send, "m_iPlayerFlags") & MEASURE_IRONSIGHTS_FLAG' in climb
    assert "buttons |= INS_AIM;" in climb
    assert "buttons |= INS_ATTACK1;" in climb
    # The pause for the test is not part of the climb time.
    assert "g_ladderMovedAt - g_ladderMountAt - g_ladderPaused" in climb
    # On the ladder is the ladder move type.
    assert "GetEntityMoveType(client) == MOVETYPE_LADDER" in climb


def test_the_fixture_has_the_ladder_stations_the_tries_use() -> None:
    targets = {e["targetname"]: Vec.from_str(e["origin"]) for e in _fixture().by_class["info_target"]}
    foot, top = targets["measure_ladder_foot"], targets["measure_ladder_top"]
    assert top.z - foot.z >= _define(_ladder_source(), "MEASURE_LADDER_TEST_RISE")
    assert top.z - foot.z >= _define(_ladder_source(), "MEASURE_LADDER_EXIT_RISE")
    add = _function(_ladder_source(), "LadderAddTries")
    assert 'MeasureStation("measure_ladder_foot", foot) && MeasureStation("measure_ladder_top", top)' in add
    assert "LadderAddOne(MEASURE_LADDER, foot, top, 0, MEASURE_LADDER_UP" in add
    assert "LadderAddOne(MEASURE_LADDER, top, foot, 0, MEASURE_LADDER_DOWN" in add


def test_every_fixture_gap_has_both_stations_and_a_pass_means_out_from_under_the_block() -> None:
    vmf = _fixture()
    targets = {e["targetname"]: Vec.from_str(e["origin"]) for e in vmf.by_class["info_target"]}
    heights = sorted(int(m.group(1)) for name in targets if (m := re.fullmatch(r"measure_gap_(\d+)", name)))
    assert heights
    source = _ladder_source()
    assert max(heights) <= _define(source, "MEASURE_GAP_MAX")
    arrive = _define(source, "MEASURE_GAP_ARRIVE")
    for height in heights:
        station, far = targets[f"measure_gap_{height}"], targets[f"measure_gap_{height}_far"]
        assert station.y == far.y
        # The far side of every brush over the lane between the two stations: the block the gap cuts through.
        overhead = [
            solid.get_bbox()
            for solid in vmf.brushes
            if solid.get_bbox()[0].y <= station.y <= solid.get_bbox()[1].y
            and station.x < solid.get_bbox()[0].x
            and solid.get_bbox()[1].x < far.x
        ]
        assert overhead
        assert min(low.z for low, _ in overhead) == height
        block_east = max(high.x for _, high in overhead)
        # The pass mark is past the block by more than half a hull, so a passed player is out from under it.
        assert far.x - arrive - HALF_WIDTH > block_east


def test_the_gap_tries_go_from_high_to_low_and_a_blocked_gap_ends_its_stance() -> None:
    source = _ladder_source()
    add = _function(source, "LadderAddTries")
    assert "for (int height = MEASURE_GAP_MAX; height > 0; height--)" in add
    gap = _function(source, "GapAct")
    assert "g_gapBlocked[stance] = true;" in gap
    assert "return g_tryKind[t] == MEASURE_CROUCH_GAP && g_gapBlocked[g_tryVariant[t]];" in _function(
        source, "LadderGapSkipped"
    )
    # The skip runs before the step's end is decided, so a step whose last tries are skipped still ends.
    next_try = _function(_measure_source(), "MeasureNext")
    assert next_try.index("LadderGapSkipped(next)") < next_try.index("MeasureEndStep(client, t);")


def test_the_crouch_try_reads_the_stance_the_game_reports() -> None:
    # The game keeps its own stance and never sets FL_DUCKING for it, so that flag would fail every try.
    crouch = _function(_ladder_source(), "CrouchAct")
    assert 'GetEntProp(client, Prop_Send, "m_iCurrentStance") != 1' in crouch
    assert "FL_DUCKING" not in crouch
