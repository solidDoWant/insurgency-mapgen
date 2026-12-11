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
    assert document["schema_version"] == SCHEMA_VERSION == 30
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
        "mapgen_puppet stance_ticks map=fixture_measure uid=7 weapon=weapon_m4a1 from=stand to=prone ticks=20"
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
