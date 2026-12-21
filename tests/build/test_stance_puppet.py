"""The stance tries of the measurement puppet: the line they log reads as the reader's rows, a malformed line
stops the read, and the engine check runs them for each weapon."""

import json
import re
from pathlib import Path

import pytest

from mapgen.build.engine_check import WEAPON_STEPS, plan
from mapgen.build.golden import compare, flatten
from mapgen.build.measure import SCHEMA_VERSION, MeasureError, read_measurements

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
CLASSES = {"weapon_m4a1": "rifle"}


def _stance_source() -> str:
    return (SOURCEMOD / "mapgen_ladder.inc").read_text()


def _function(source: str, name: str) -> str:
    """The body of the plugin function `name`, up to the next top-level closing brace."""
    found = re.search(rf"\n[\w ]+ {name}\([^)]*\)\n\{{\n(.*?)\n\}}\n", source, re.S)
    assert found is not None, name
    return found.group(1)


def _format() -> str:
    formats = re.findall(r'LogToGame\("(mapgen_puppet stance_ticks [^"]*)"', _stance_source())
    assert len(formats) == 1
    return str(formats[0])


def test_the_plugin_s_stance_line_reads_as_the_reader_s_rows() -> None:
    line = _format()
    lines = [
        line % ("fixture_measure", 7, "weapon_m4a1", "stand", "crouch", 20, 64.0, 46.0, 1),
        line % ("fixture_measure", 7, "weapon_m4a1", "crouch", "stand", 12, 46.0, 64.0, 1),
        line % ("fixture_measure", 7, "weapon_m4a1", "stand", "crouch", 24, 64.0, 46.0, 1),
        line % ("fixture_measure", 7, "weapon_m4a1", "crouch", "stand", 192, 46.0, 50.0, 0),
        line % ("fixture_measure", 7, "weapon_m4a1", "stand", "crouch", 23, 64.0, 46.5, 1),
    ]
    document = read_measurements(lines, CLASSES)
    assert document["schema_version"] == SCHEMA_VERSION == 35
    assert document["stance_ticks"] == [
        {
            "weapon": "weapon_m4a1",
            "from": "crouch",
            "to": "stand",
            "tries": 2,
            "settled": 1,
            "ticks": 12,
            "ticks_min": 12,
            "ticks_max": 12,
            "z_start": 46.0,
            "z_end": 64.0,
        },
        {
            "weapon": "weapon_m4a1",
            "from": "stand",
            "to": "crouch",
            "tries": 3,
            "settled": 3,
            "ticks": 23,
            "ticks_min": 20,
            "ticks_max": 24,
            "z_start": 64.0,
            "z_end": 46.0,
        },
    ]


def test_without_a_settled_try_the_stance_row_has_no_ticks() -> None:
    line = _format() % ("fixture_measure", 7, "weapon_m4a1", "stand", "crouch", 192, 64.0, 50.0, 0)
    rows = read_measurements([line], CLASSES)["stance_ticks"]
    assert isinstance(rows, list)
    assert [(row["tries"], row["settled"], row["ticks"], row["z_end"]) for row in rows] == [(1, 0, None, None)]


def test_a_run_without_stance_lines_has_no_stance_rows() -> None:
    assert read_measurements([], CLASSES)["stance_ticks"] == []


@pytest.mark.parametrize(
    "line",
    [
        # A field missing.
        "mapgen_puppet stance_ticks map=fixture_measure uid=7 weapon=weapon_m4a1 from=stand to=crouch ticks=20"
        " z_start=64.00 z_end=46.00",
        # Ticks that are not a whole number.
        "mapgen_puppet stance_ticks map=fixture_measure uid=7 weapon=weapon_m4a1 from=stand to=crouch ticks=many"
        " z_start=64.00 z_end=46.00 settled=1",
        # A change the plugin does not make.
        "mapgen_puppet stance_ticks map=fixture_measure uid=7 weapon=weapon_m4a1 from=prone to=crouch ticks=20"
        " z_start=64.00 z_end=46.00 settled=1",
        # An eye height out of range.
        "mapgen_puppet stance_ticks map=fixture_measure uid=7 weapon=weapon_m4a1 from=stand to=crouch ticks=20"
        " z_start=nan z_end=46.00 settled=1",
        # A field the reader does not know.
        "mapgen_puppet stance_ticks map=fixture_measure uid=7 weapon=weapon_m4a1 from=stand to=crouch ticks=20"
        " z_start=64.00 z_end=46.00 settled=1 extra=1",
    ],
)
def test_a_malformed_stance_line_stops_the_read(line: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_a_stance_change_counts_the_ticks_from_the_press_until_the_eye_stops_changing() -> None:
    source = _stance_source()
    assert "g_stancePressTick = GetGameTickCount();" in _function(source, "StanceStart")
    watch = _function(source, "StanceWatch")
    assert "if (z != g_stanceLastZ)" in watch
    assert "g_stanceChangeTick = GetGameTickCount();" in watch
    assert "g_stanceChangeTick - g_stancePressTick" in _function(source, "StanceLog")
    act = _function(source, "StanceAct")
    assert 'StanceLog(map, uid, "stand", "crouch", now);' in act
    assert 'StanceLog(map, uid, "crouch", "stand", now);' in act
    assert "#define MEASURE_STANCE_TRIES 5" in source


def test_the_stance_step_runs_for_every_weapon_of_the_measurement_runs() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    step = re.search(r"#define MEASURE_STEP_STANCE (\d+)", measure)
    assert step is not None
    assert re.findall(r'"(\w+)"', names.group(1))[int(step.group(1))] == "stance"
    assert "StanceAddTries(weapons[w]);" in measure
    assert '#include "mapgen_ladder.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()
    assert "stance" in WEAPON_STEPS
    weapons = {
        "weapon_m4a1": "rifle",
        "weapon_mp5": "smg",
        "weapon_m590": "shotgun",
        "weapon_m40a1": "sniper",
        "weapon_m249": "lmg",
    }
    runs = [run for lane in plan(weapons) for run in lane]
    timed: list[str] = []
    for run in runs:
        convars = dict(run.convars)
        if "stance" in convars.get("mapgen_puppet_measure_steps", "").split(","):
            timed += convars["mapgen_puppet_measure_weapons"].split(",")
    assert sorted(timed) == sorted(weapons)


def test_stance_rows_flatten_to_the_ticks_of_each_weapon_and_change() -> None:
    doc = {
        "stance_ticks": [
            {"weapon": "weapon_m4a1", "from": "stand", "to": "crouch", "ticks": 14, "tries": 5},
            {"weapon": "weapon_m4a1", "from": "crouch", "to": "stand", "ticks": 13, "tries": 5},
        ]
    }
    assert flatten(doc) == {
        "stance_ticks.weapon_m4a1.stand.crouch.ticks": 14,
        "stance_ticks.weapon_m4a1.crouch.stand.ticks": 13,
    }


def test_the_golden_file_holds_the_measured_stance_ticks_of_every_weapon() -> None:
    golden = json.loads((ROOT / "tests" / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    entries = {e["name"]: e for e in golden["values"]}
    # The engine log gave 14 ticks to crouch and 13 to stand up, for every weapon and try.
    for weapon in golden["weapons"]:
        down = entries[f"stance_ticks.{weapon}.stand.crouch.ticks"]
        up = entries[f"stance_ticks.{weapon}.crouch.stand.ticks"]
        assert (down["expected"], down["status"], down["tolerance"]) == (14, "measured", 0)
        assert (up["expected"], up["status"], up["tolerance"]) == (13, "measured", 0)
    measured = {
        "stance_ticks": [
            {"weapon": w, "from": a, "to": b, "ticks": t}
            for w in golden["weapons"]
            for a, b, t in (("stand", "crouch", 14), ("crouch", "stand", 15))
        ]
    }
    rows = compare(golden, measured, None)["values"]
    assert isinstance(rows, list)
    results = {r["name"]: r["result"] for r in rows}
    weapon = sorted(golden["weapons"])[0]
    assert results[f"stance_ticks.{weapon}.stand.crouch.ticks"] == "ok"
    assert results[f"stance_ticks.{weapon}.crouch.stand.ticks"] == "mismatch"


def test_prone_changes_read_as_rows_with_their_end_eye_heights() -> None:
    line = _format()
    lines = [
        line % ("fixture_measure", 7, "weapon_m4a1", "stand", "prone", 30, 64.0, 24.0, 1),
        line % ("fixture_measure", 7, "weapon_m4a1", "stand", "prone", 34, 64.0, 24.0, 1),
        line % ("fixture_measure", 7, "weapon_m4a1", "crouch", "prone", 18, 46.0, 24.0, 1),
        line % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", 40, 24.0, 64.0, 1),
        line % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", 300, 24.0, 50.0, 0),
    ]
    rows = {(r["from"], r["to"]): r for r in read_measurements(lines, CLASSES)["stance_ticks"]}  # type: ignore[attr-defined]
    assert sorted(rows) == [("crouch", "prone"), ("prone", "stand"), ("stand", "prone")]
    assert rows[("stand", "prone")]["ticks"] == 32
    assert rows[("stand", "prone")]["z_end"] == 24.0
    assert rows[("crouch", "prone")]["z_start"] == 46.0
    assert rows[("crouch", "prone")]["tries"] == 1
    assert (rows[("prone", "stand")]["tries"], rows[("prone", "stand")]["settled"]) == (2, 1)
    assert rows[("prone", "stand")]["ticks"] == 40
    assert rows[("prone", "stand")]["z_end"] == 64.0


def test_prone_stance_rows_flatten_to_the_ticks_of_each_weapon_and_change() -> None:
    doc = {
        "stance_ticks": [
            {"weapon": "weapon_m4a1", "from": "stand", "to": "prone", "ticks": 30, "tries": 5},
            {"weapon": "weapon_m4a1", "from": "crouch", "to": "prone", "ticks": 18, "tries": 5},
            {"weapon": "weapon_m4a1", "from": "prone", "to": "stand", "ticks": 40, "tries": 5},
        ]
    }
    assert flatten(doc) == {
        "stance_ticks.weapon_m4a1.stand.prone.ticks": 30,
        "stance_ticks.weapon_m4a1.crouch.prone.ticks": 18,
        "stance_ticks.weapon_m4a1.prone.stand.ticks": 40,
    }


def test_the_plugin_adds_five_tries_of_each_prone_change_and_presses_prone_once_per_change() -> None:
    source = _stance_source()
    tries = _function(source, "StanceAddTries")
    for variant in ("MEASURE_STANCE_PRONE_FROM_STAND", "MEASURE_STANCE_PRONE_FROM_CROUCH"):
        assert re.search(
            rf"i < MEASURE_STANCE_TRIES.*?MeasureAdd\(MEASURE_STANCE, station, 0, {variant}, weapon\)", tries, re.S
        )
    assert "#define MEASURE_STANCE_TRIES 5\n" in source
    act = _function(source, "StanceAct")
    # Prone is a toggle: one press into prone from standing or crouched; the presses to get up are held.
    assert act.count("buttons |= INS_PRONE;") == 4
    assert act.count("buttons |= INS_DUCK | INS_PRONE;") == 1
    for change in ('"stand", "prone"', '"crouch", "prone"', '"prone", "stand"'):
        assert (
            change in act
            or change.replace(
                '"stand", "prone"', 'proneVariant == MEASURE_STANCE_PRONE_FROM_STAND ? "stand" : "crouch", "prone"'
            )
            in act
        )


def test_the_get_up_press_is_held_for_ten_commands_and_a_failed_stance_try_resets_to_standing() -> None:
    source = _stance_source()
    assert "#define MEASURE_STANCE_GET_UP_PRESS 10\n" in source
    act = _function(source, "StanceAct")
    assert act.count("g_measureShots < MEASURE_STANCE_GET_UP_PRESS") == 2
    # A puppet left prone gets up before the try starts, and fails "stance" only after the hold time.
    assert 'm_iCurrentStance") != 0 ? 6 : 1' in act
    measure = (ROOT / "images" / "builder" / "sourcemod" / "mapgen_measure.inc").read_text(encoding="utf-8")
    fail = _function(measure, "MeasureFail")
    log_at = fail.index("LogToGame")
    assert fail.index('SetEntProp(client, Prop_Send, "m_iCurrentStance", 0)') > log_at


def test_the_golden_file_holds_the_measured_stand_to_prone_ticks() -> None:
    golden = json.loads((ROOT / "tests" / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    entries = {e["name"]: e for e in golden["values"]}
    for weapon in ("weapon_m249", "weapon_m40a1", "weapon_ump45", "weapon_m4a1", "weapon_m590"):
        row = entries[f"stance_ticks.{weapon}.stand.prone.ticks"]
        assert (row["expected"], row["status"], row["tolerance"]) == (30, "measured", 0)
    assert not [n for n in entries if n.endswith(".prone.stand.ticks")]


def test_the_quiet_timer_of_a_stance_change_starts_at_the_first_change_of_the_eye_height() -> None:
    source = _stance_source()
    assert "g_stanceMoved = false;" in _function(source, "StanceStart")
    watch = _function(source, "StanceWatch")
    assert "g_stanceMoved = true;" in watch
    assert "(g_stanceMoved && now - g_stanceChangeAt >= MEASURE_STANCE_QUIET)" in watch
    assert "g_stanceMoved &&" in _function(source, "StanceLog")
