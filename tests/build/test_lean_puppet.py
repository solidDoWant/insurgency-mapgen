"""The lean tries of the measurement puppet: the buttons they press, the line they log reads as the reader's
rows, the engine check runs them, and their station leaves room to lean."""

import re
from pathlib import Path

import pytest
from srctools import VMF, Keyvalues, Vec

from mapgen.build.engine_check import LADDER_RUN, LADDER_STEPS, plan
from mapgen.build.measure import MeasureError, read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
FIXTURE = ROOT / "tests" / "fixtures" / "src" / "fixture_measure.vmf"


def _lean_source() -> str:
    return (SOURCEMOD / "mapgen_lean.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def test_the_lean_buttons_are_the_bits_the_game_s_bots_press() -> None:
    # CINSNextBot::PressLeanLeftButton ors 0x2000 into the bot's buttons, PressLeanRightButton 0x4000.
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert "#define INS_LEAN_LEFT (1 << 13)" in puppet
    assert "#define INS_LEAN_RIGHT (1 << 14)" in puppet
    buttons = _function(_lean_source(), "LeanButtons")
    assert re.search(r"== 1\)\s*\{\s*return INS_LEAN_LEFT;", buttons)
    assert re.search(r"== 2\)\s*\{\s*return INS_LEAN_RIGHT;", buttons)
    assert 'char MEASURE_LEAN_NAMES[][] = {"none", "left", "right"};' in _lean_source()
    # The measuring puppet presses no lean but the lean try's.
    assert "| INS_LEAN_LEFT | INS_LEAN_RIGHT);" in (SOURCEMOD / "mapgen_measure.inc").read_text()


def test_the_plugin_s_lean_line_reads_as_the_reader_s_rows() -> None:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure lean [^"]*)"', _lean_source())
    assert len(formats) == 1
    lean = str(formats[0])
    timings = re.findall(r'LogToGame\("(mapgen_puppet lean_ticks [^"]*)"', _lean_source())
    assert len(timings) == 1
    ticks = str(timings[0])
    lines = [
        ticks % ("fixture_measure", 7, 1, "left", 14),
        lean % ("fixture_measure", 7, 1, "left", 0.5, 18.0, -4.0, 1, 0.5, 17.0, -4.0, 0.0, 0.0, 1, 16.0, 1, 1, 1, -1.0),
        lean % ("fixture_measure", 7, 1, "none", 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0.0, -1, 0, 0, 0.0),
        "mapgen_puppet measure step map=fixture_measure uid=7 name=lean weapon=none status=ok reason=none"
        " tries=2 failed=0",
    ]
    document = read_measurements(lines, {})
    assert document["lean"] == [
        {
            "stance": 1,
            "lean": "left",
            "tries": 1,
            "moved": "yes",
            "eye_dx": 0.5,
            "eye_dy": 18.0,
            "eye_dz": -4.0,
            "shot_dx": 0.5,
            "shot_dy": 17.0,
            "shot_dz": -4.0,
            "hull_dx": 0.0,
            "hull_dy": 0.0,
            "head_dy": 16.0,
            "lean_type": [1],
            "desired": [1],
            "amount": -1.0,
            "ticks": 14,
        },
        {
            "stance": 1,
            "lean": "none",
            "tries": 1,
            "moved": "no",
            "eye_dx": 0.0,
            "eye_dy": 0.0,
            "eye_dz": 0.0,
            "shot_dx": None,
            "shot_dy": None,
            "shot_dz": None,
            "hull_dx": 0.0,
            "hull_dy": 0.0,
            "head_dy": None,
            "lean_type": [0],
            "desired": [0],
            "amount": 0.0,
            "ticks": None,
        },
    ]


def test_the_lean_rows_give_the_median_ticks_to_a_full_lean_and_null_without_a_timing() -> None:
    lean = (
        "mapgen_puppet measure lean map=fixture_measure uid=7 stance={stance} lean=right eye_dx=0 eye_dy=0"
        " eye_dz=0 shot=1 shot_dx=0 shot_dy=-17 shot_dz=0 hull_dx=0 hull_dy=0 head_hit=0 head_dy=0 group=-1"
        " lean_type=2 desired=2 amount=1.000"
    )
    ticks = "mapgen_puppet lean_ticks map=fixture_measure uid=7 stance={stance} lean=right ticks={ticks}"
    lines = [
        ticks.format(stance=0, ticks=12),
        lean.format(stance=0),
        ticks.format(stance=0, ticks=-1),
        lean.format(stance=0),
        ticks.format(stance=0, ticks=16),
        lean.format(stance=0),
        # A lean line with no timing before it, from a plugin that does not time the lean.
        lean.format(stance=1),
    ]
    rows = read_measurements(lines, {})["lean"]
    assert isinstance(rows, list)
    assert [(row["stance"], row["tries"], row["ticks"]) for row in rows] == [(0, 3, 14), (1, 1, None)]


def test_a_timing_counts_only_for_the_next_lean_line_of_its_stance_and_lean() -> None:
    lean = (
        "mapgen_puppet measure lean map=fixture_measure uid=7 stance=0 lean={lean} eye_dx=0 eye_dy=0"
        " eye_dz=0 shot=0 shot_dx=0 shot_dy=0 shot_dz=0 hull_dx=0 hull_dy=0 head_hit=0 head_dy=0 group=-1"
        " lean_type=0 desired=0 amount=0.000"
    )
    lines = [
        "mapgen_puppet lean_ticks map=fixture_measure uid=7 stance=0 lean=left ticks=9",
        lean.format(lean="none"),
        lean.format(lean="left"),
        lean.format(lean="left"),
    ]
    rows = read_measurements(lines, {})["lean"]
    assert isinstance(rows, list)
    assert [(row["lean"], row["tries"], row["ticks"]) for row in rows] == [("left", 2, 9), ("none", 1, None)]


def test_a_malformed_timing_line_stops_the_read() -> None:
    with pytest.raises(MeasureError):
        read_measurements(["mapgen_puppet lean_ticks map=fixture_measure uid=7 stance=0 lean=left"], {})
    with pytest.raises(MeasureError):
        read_measurements(
            [
                "mapgen_puppet lean_ticks map=fixture_measure uid=7 stance=0 lean=left ticks=many",
                "mapgen_puppet measure lean map=fixture_measure uid=7 stance=0 lean=left eye_dx=0 eye_dy=0"
                " eye_dz=0 shot=0 shot_dx=0 shot_dy=0 shot_dz=0 hull_dx=0 hull_dy=0 head_hit=0 head_dy=0"
                " group=-1 lean_type=0 desired=0 amount=0.000",
            ],
            {},
        )


def test_a_lean_try_counts_the_ticks_from_the_press_until_the_lean_stops_changing() -> None:
    act = _function(_lean_source(), "LeanAct")
    assert "g_leanPressTick = GetGameTickCount();" in act
    assert "if (lean != g_leanLast)" in act
    assert "g_leanChangeTick = GetGameTickCount();" in act
    assert "timed ? g_leanChangeTick - g_leanPressTick : -1);" in act


def test_the_lean_step_is_planned_in_every_stance_and_runs_in_the_ladder_run() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names.group(1))
    step = re.search(r"#define MEASURE_STEP_LEAN (\d+)", measure)
    assert step is not None
    assert listed[int(step.group(1))] == "lean"
    assert "return MEASURE_STEP_LEAN;" in _function(measure, "MeasureStepOf")
    assert "LadderAddTries();\n        LeanAddTries();" in measure
    adds = _function(_lean_source(), "LeanAddTries")
    assert "stance < sizeof(STANCE_NAMES)" in adds
    assert "lean < sizeof(MEASURE_LEAN_NAMES)" in adds
    puppet = (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert '#include "mapgen_lean.inc"' in puppet
    assert "images/builder/sourcemod/mapgen_lean.inc" in (ROOT / "images" / "builder" / "Dockerfile").read_text()
    assert "!images/builder/sourcemod/mapgen_lean.inc" in (ROOT / ".dockerignore").read_text().splitlines()
    assert "lean" in LADDER_STEPS
    runs = [run for lane in plan({"weapon_m4a1": "rifle"}) for run in lane]
    planned = [
        run.name for run in runs if "lean" in dict(run.convars).get("mapgen_puppet_measure_steps", "").split(",")
    ]
    assert planned == [LADDER_RUN]


def test_the_lean_station_has_no_brush_within_a_lean_of_the_player() -> None:
    vmf = VMF.parse(Keyvalues.parse(FIXTURE.read_text(encoding="utf-8")))
    (station,) = [ent for ent in vmf.by_class["info_target"] if ent["targetname"] == "measure_jump"]
    origin = Vec.from_str(station["origin"])
    # A standing player's hull and head, and as far to each side as the side ray reaches (64 units).
    low = origin + Vec(-32, -72, 4)
    high = origin + Vec(32, 72, 72)
    for solid in vmf.brushes:
        lo, hi = solid.get_bbox()
        overlaps = all(lo[i] < high[i] and hi[i] > low[i] for i in range(3))
        assert not overlaps, (lo, hi)


def test_the_lean_plan_says_whether_the_station_was_found_and_the_step_chosen() -> None:
    adds = _function(_lean_source(), "LeanAddTries")
    assert '"mapgen_puppet lean_plan station=%d chosen=%d added=%d steps=%s"' in adds
    assert "MeasureStepChosen(MEASURE_STEP_LEAN)" in adds
    assert "g_measureTries - before" in adds
    readme = (SOURCEMOD / "README.md").read_text()
    assert "| `mapgen_puppet lean_plan station=F chosen=C added=N steps=L` |" in readme


def test_the_shot_origin_is_read_with_the_eye_data_that_carries_the_lean() -> None:
    # CINSWeapon::FindMuzzle adds CINSPlayer::CalcPlayerLean only with useEyeData true; false reads the
    # model's muzzle, which a lean does not move.
    shot = _function(_lean_source(), "LeanShot")
    assert "SDKCall(g_findMuzzle, weapon, start, direction, true);" in shot
    assert "direction, false)" not in shot


def test_the_head_reading_counts_only_head_hits_over_a_grid_of_rays() -> None:
    source = _function(_lean_source(), "LeanHeadRay")
    assert "TR_GetHitGroup() != LEAN_HITGROUP_HEAD" in source
    assert "#define LEAN_HITGROUP_HEAD 1" in _lean_source()
    head = _function(_lean_source(), "LeanHead")
    assert "LeanHeadRay(client, from, 1.0, left) && LeanHeadRay(client, from, -1.0, right)" in head
    assert "dx <= MEASURE_LEAN_SCAN_X" in head
    assert "dz <= MEASURE_LEAN_SCAN_HIGH" in head


def test_a_lean_try_reads_after_the_lean_is_full_and_logs_how_long_it_held() -> None:
    act = _function(_lean_source(), "LeanAct")
    assert "FloatAbs(lean) >= MEASURE_LEAN_FULL" in act
    assert "now - g_leanFullAt >= MEASURE_LEAN_AFTER" in act
    assert "if (!settled && now - g_measureSince < MEASURE_LEAN_HOLD)" in act
    assert '"mapgen_puppet lean_held map=%s uid=%d stance=%d lean=%s held=%.3f"' in act
    assert "MEASURE_LEAN_NAMES[g_tryVariant[t]], now - g_measureSince);" in act


def test_a_standing_try_gets_a_prone_puppet_up() -> None:
    # Prone is a toggle: a puppet that the try before left prone stays prone until it presses prone again.
    # A settled prone player's m_iDesiredStance is -1, so the press waits only while the game already
    # takes the player up (desired stand or crouch), never for a desired prone.
    source = (SOURCEMOD / "mapgen_measure.inc").read_text()
    stance = _function(source, "MeasureWallStance")
    assert "bool rising = desired == 0 || desired == 1;" in stance
    assert "if (stance == 0 && prone && !rising && !g_wallProneDown)" in stance
    assert "STANCE_PRONE" not in stance.split("int desired")[1]
    desired = _function(source, "MeasureDesiredStance")
    assert 'GetEntProp(client, Prop_Send, "m_iDesiredStance") : -1;' in desired


def test_a_try_that_misses_its_stance_logs_the_stance_it_wanted_and_the_game_s_stances() -> None:
    fail = _function((SOURCEMOD / "mapgen_measure.inc").read_text(), "MeasureFail")
    assert 'else if (StrEqual(reason, "stance"))' in fail
    assert '" want=%d current=%d desired=%d"' in fail
    assert 'GetEntProp(client, Prop_Send, "m_iCurrentStance"), MeasureDesiredStance(client));' in fail
