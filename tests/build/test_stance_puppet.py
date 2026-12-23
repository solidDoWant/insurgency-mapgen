"""The stance tries of the measurement puppet: the line they log reads as the reader's rows, a malformed line
stops the read, and the engine check runs them for each weapon."""

import json
import re
from pathlib import Path

import pytest

from mapgen.build.engine_check import WEAPON_STEPS, plan
from mapgen.build.golden import compare, flatten
from mapgen.build.measure import SCHEMA_VERSION, MeasureError, read_measurements
from mapgen.build.measure_stance import MAX_EYE_LINES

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
    assert document["schema_version"] == SCHEMA_VERSION == 44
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
    rows = {(r["from"], r["to"]): r for r in read_measurements(lines, CLASSES)["stance_ticks"]}  # ty: ignore[not-iterable]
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


def test_the_plugin_adds_five_tries_of_each_prone_change_and_presses_prone_once_to_go_down() -> None:
    source = _stance_source()
    tries = _function(source, "StanceAddTries")
    for variant in ("MEASURE_STANCE_PRONE_FROM_STAND", "MEASURE_STANCE_PRONE_FROM_CROUCH"):
        assert re.search(
            rf"i < MEASURE_STANCE_TRIES.*?MeasureAdd\(MEASURE_STANCE, station, 0, {variant}, weapon\)", tries, re.S
        )
    assert "#define MEASURE_STANCE_TRIES 5\n" in source
    act = _function(source, "StanceAct")
    # Prone is a toggle: one press into prone from standing or crouched.
    assert act.count("buttons |= INS_PRONE;") == 1
    assert act.count("buttons |= INS_DUCK | INS_PRONE;") == 1
    for change in ('"stand", "prone"', '"crouch", "prone"', '"prone", "stand"'):
        assert (
            change in act
            or change.replace(
                '"stand", "prone"', 'proneVariant == MEASURE_STANCE_PRONE_FROM_STAND ? "stand" : "crouch", "prone"'
            )
            in act
        )


def test_the_get_up_taps_one_command_then_releases_until_the_game_takes_the_change() -> None:
    act = _function(_stance_source(), "StanceAct")
    get_up = act[act.index("if (!g_stanceTaken)") :]
    # The game acts on a press edge only and refuses to stand a player up for a while after going prone,
    # so a released command must follow each press.
    assert re.search(r"if \(g_stanceTapDown\)\s*\{\s*g_stanceTapDown = false;", get_up)
    assert re.search(r"buttons \|= input;\s*g_stanceTapDown = true;\s*return;", get_up)
    assert "g_stanceTaken = StanceLeavingProne(client);" in act
    taken = _function(_stance_source(), "StanceLeavingProne")
    assert '"m_iCurrentStance") != STANCE_PRONE' in taken
    assert "desired == 0 || desired == 1" in taken


def test_the_get_up_time_counts_from_the_tap_that_took() -> None:
    act = _function(_stance_source(), "StanceAct")
    get_up = act[act.index("if (!g_stanceTaken)") :]
    assert get_up.index('StanceStart(client, now, "prone", "stand", name);') < get_up.index("buttons |= input;")


def test_the_get_up_tries_prone_then_crouch_then_jump() -> None:
    pick = _function(_stance_source(), "StanceGetUpInput")
    order = re.findall(r'strcopy\(name, size, "(\w+)"\);\s*return (INS_\w+);', pick)
    assert order == [("prone", "INS_PRONE"), ("duck", "INS_DUCK"), ("jump", "INS_JUMP")]


def test_a_crouch_or_jump_get_up_logs_no_timed_row() -> None:
    act = _function(_stance_source(), "StanceAct")
    end = act[act.index("if (!StanceWatch", act.index("if (!g_stanceTaken)")) :]
    check = 'm_iCurrentStance") != 0 || !StrEqual(g_stanceInput, "prone")'
    assert end.index(check) < end.index('StanceLog(map, uid, "prone", "stand", now);')


def test_a_puppet_left_prone_taps_its_way_up_before_the_next_try() -> None:
    act = _function(_stance_source(), "StanceAct")
    assert 'm_iCurrentStance") != 0 ? 6 : 1' in act
    first = act[act.index("if (g_measureStep == 6)") : act.index("if (g_measureStep == 1)")]
    assert "StanceGetUpInput(" in first
    # The only press is guarded by the same stop condition as the timed get-up, so no tap follows the one
    # the game took while the current stance still reads prone during the rise.
    assert first.count("buttons |=") == 1
    assert re.search(r"if \(!StanceLeavingProne\(client\) && !g_stanceTapDown\)\s*\{\s*buttons \|= input;", first)


def test_a_failed_stance_try_does_not_write_the_puppet_s_stance() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text(encoding="utf-8")
    fail = _function(measure, "MeasureFail")
    assert 'SetEntProp(client, Prop_Send, "m_iCurrentStance"' not in fail
    assert 'SetEntProp(client, Prop_Send, "m_iDesiredStance"' not in fail


def test_the_golden_file_holds_the_measured_ticks_into_and_out_of_prone() -> None:
    golden = json.loads((ROOT / "tests" / "fixtures" / "engine_golden.json").read_text(encoding="utf-8"))
    entries = {e["name"]: e for e in golden["values"]}
    for weapon in ("weapon_m249", "weapon_m40a1", "weapon_ump45", "weapon_m4a1", "weapon_m590"):
        for change, ticks in (("stand.prone", 30), ("prone.stand", 46)):
            row = entries[f"stance_ticks.{weapon}.{change}.ticks"]
            assert (row["expected"], row["status"], row["tolerance"]) == (ticks, "measured", 0)


def test_the_quiet_timer_of_a_stance_change_starts_at_the_first_change_of_the_eye_height() -> None:
    source = _stance_source()
    assert "g_stanceMoved = false;" in _function(source, "StanceStart")
    watch = _function(source, "StanceWatch")
    assert "g_stanceMoved = true;" in watch
    assert "(g_stanceMoved && now - g_stanceChangeAt >= MEASURE_STANCE_QUIET)" in watch
    assert "g_stanceMoved &&" in _function(source, "StanceLog")


def _eye_format() -> str:
    formats = re.findall(r'LogToGame\("(mapgen_puppet stance_eye [^"]*)"', _stance_source())
    assert len(formats) == 1
    return str(formats[0])


def _prone_to_stand_lines(delay: int, rise: int, *, final: float = 64.0) -> list[str]:
    """A synthetic get-up: the eye stays at 20 for `delay` ticks, then rises over `rise` ticks, then rests."""
    eye = _eye_format()
    lines = []
    for tick in range(1, delay + rise + 40):
        steps = tick - delay
        z = 20.0 if steps <= 0 else min(final, 20.0 + (final - 20.0) * steps / rise)
        lines.append(eye % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", tick, z, "prone"))
    summary = _format() % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", 1, 20.0, final, 1)
    return [*lines, summary]


def _row(lines: list[str]) -> dict[str, object]:
    rows = read_measurements(lines, CLASSES)["stance_ticks"]
    assert isinstance(rows, list)
    assert len(rows) == 1
    return dict(rows[0])


def test_ticks_come_from_the_per_tick_eye_log_through_the_start_delay() -> None:
    # The plugin's own count says 1; the log says the eye moved until tick 30 + 10.
    assert _row(_prone_to_stand_lines(delay=30, rise=10))["ticks"] == 40


def test_the_last_change_of_the_eye_sets_ticks_not_the_end_of_the_log() -> None:
    short = _row(_prone_to_stand_lines(delay=30, rise=10))["ticks"]
    long = _row(_prone_to_stand_lines(delay=30, rise=25))["ticks"]
    assert (short, long) == (40, 55)


def test_a_change_without_eye_lines_keeps_the_plugin_count() -> None:
    line = _format() % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", 33, 20.0, 64.0, 1)
    assert _row([line])["ticks"] == 33


def test_a_refused_tap_does_not_count_toward_the_get_up_time() -> None:
    eye = _eye_format()
    refused = [eye % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", 1, 20.0, "prone")] * 2
    assert _row(refused + _prone_to_stand_lines(delay=3, rise=10))["ticks"] == 13


@pytest.mark.parametrize("name", ["duck", "release", "prone", "jump"])
def test_an_eye_line_names_the_input_of_its_change(name: str) -> None:
    line = _eye_format() % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", 1, 20.0, name)
    assert line.endswith(f" input={name}")
    read_measurements([line], CLASSES)


def test_an_eye_line_from_before_the_input_field_still_reads() -> None:
    line = "mapgen_puppet stance_eye map=fixture_measure uid=7 weapon=weapon_m4a1 from=prone to=stand tick=3 z=20.00"
    read_measurements([line], CLASSES)


def test_eye_lines_of_one_change_do_not_leak_into_the_next() -> None:
    lines = _prone_to_stand_lines(delay=30, rise=10) + _prone_to_stand_lines(delay=5, rise=10)
    rows = read_measurements(lines, CLASSES)["stance_ticks"]
    assert isinstance(rows, list)
    assert (rows[0]["tries"], rows[0]["ticks_min"], rows[0]["ticks_max"]) == (2, 15, 40)


@pytest.mark.parametrize(
    "line",
    [
        "mapgen_puppet stance_eye map=fixture_measure uid=7 weapon=weapon_m4a1 from=prone to=stand tick=3",
        "mapgen_puppet stance_eye map=fixture_measure uid=7 weapon=weapon_m4a1 from=prone to=stand tick=3 z=20.00"
        " input=use",
        "mapgen_puppet stance_eye map=fixture_measure uid=7 weapon=weapon_m4a1 from=prone to=stand tick=x z=20.00",
        "mapgen_puppet stance_eye map=fixture_measure uid=7 weapon=weapon_m4a1 from=prone to=stand tick=3 z=nan",
        "mapgen_puppet stance_eye map=fixture_measure uid=7 weapon=weapon_m4a1 from=prone to=crouch tick=3 z=20.00",
    ],
)
def test_a_malformed_eye_line_stops_the_read(line: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_the_plugin_logs_the_eye_height_of_every_command_of_a_change() -> None:
    source = _stance_source()
    assert "StanceLogEye(" in _function(source, "StanceWatch")
    assert "GetGameTickCount() - g_stancePressTick" in _function(source, "StanceLogEye")


def test_eye_lines_without_a_summary_do_not_leak_into_the_next_press_of_the_change() -> None:
    # A change that logs eye lines and no stance_ticks line (the crouch settle before a prone press, a failed
    # try) is followed by the same change with its summary: only the second series counts.
    abandoned = _prone_to_stand_lines(delay=60, rise=50)[:-1]
    eye = _eye_format()
    flat = [eye % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", t, 20.0, "prone") for t in range(1, 30)]
    summary = _format() % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", 9, 20.0, 20.0, 1)
    # The eye never moves in the second press, so its ticks are 0, not the 1 of a drop from the abandoned series.
    assert _row([*abandoned, *flat, summary])["ticks"] == 0


def test_a_change_with_too_many_eye_lines_stops_the_read() -> None:
    eye = _eye_format()
    limit = MAX_EYE_LINES
    ok = [eye % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", t, 20.0, "prone") for t in range(1, limit + 1)]
    read_measurements(ok, CLASSES)
    with pytest.raises(MeasureError):
        read_measurements(
            [*ok, eye % ("fixture_measure", 7, "weapon_m4a1", "prone", "stand", limit + 1, 20.0, "prone")], CLASSES
        )
