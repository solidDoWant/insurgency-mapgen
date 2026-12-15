"""The kit-change tries of the measurement puppet: the lines the plugin logs read as ``kit_change_at`` rows,
and the plugin plans the waits, tries and delay that the step's documentation names."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json
from mapgen.build.measure_kit_change import BY

ROOT = Path(__file__).resolve().parents[2]
SOURCEMOD = ROOT / "images" / "builder" / "sourcemod"
CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/15/2026 - 10:00:00: "


def _source() -> str:
    return (SOURCEMOD / "mapgen_kit_change.inc").read_text()


def _format() -> str:
    formats = re.findall(r'LogToGame\("(mapgen_puppet measure kit_change_at [^"]*)"', _source())
    assert len(formats) == 1
    return str(formats[0])


def _line(
    wait: float,
    ticks: tuple[int, int, int],
    times: tuple[float, float],
    by: str,
    *,
    delay: int = 15,
    weapons: tuple[str, str] = ("weapon_m4a1", "weapon_m16a4"),
) -> str:
    """A line in the plugin's format: ``ticks`` are the resupply, change and took ticks, ``times`` the
    seconds from the change and from the resupply to the new weapon."""
    old, new = weapons
    return PREFIX + _format() % ("fixture_measure", 7, wait, delay, old, new, *ticks, *times, by)


def test_each_wait_reads_as_one_row_with_how_the_new_weapon_came_and_when() -> None:
    lines = [
        _line(5.0, (100, 260, 580), (10.0, 15.0), "resupply"),
        _line(5.0, (900, 1060, 1380), (10.0, 15.0), "resupply"),
        _line(5.0, (1700, 1860, 2196), (10.5, 15.5), "resupply"),
        _line(20.0, (3000, 3640, 3640), (0.0, 20.0), "buy"),
        _line(1.0, (4000, 4032, 5000), (30.25, 31.25), "respawn"),
    ]
    rows = read_measurements(lines, CLASSES)["kit_change_at"]
    assert rows == [
        {
            "delay": 15,
            "wait": 1.0,
            "old": "weapon_m4a1",
            "new": "weapon_m16a4",
            "tries": 1,
            "buy": 0,
            "resupply": 0,
            "respawn": 1,
            "seconds": 30.25,
            "seconds_min": 30.25,
            "seconds_max": 30.25,
            "after_resupply": 31.25,
            "after_resupply_min": 31.25,
            "after_resupply_max": 31.25,
        },
        {
            "delay": 15,
            "wait": 5.0,
            "old": "weapon_m4a1",
            "new": "weapon_m16a4",
            "tries": 3,
            "buy": 0,
            "resupply": 3,
            "respawn": 0,
            "seconds": 10.0,
            "seconds_min": 10.0,
            "seconds_max": 10.5,
            "after_resupply": 15.0,
            "after_resupply_min": 15.0,
            "after_resupply_max": 15.5,
        },
        {
            "delay": 15,
            "wait": 20.0,
            "old": "weapon_m4a1",
            "new": "weapon_m16a4",
            "tries": 1,
            "buy": 1,
            "resupply": 0,
            "respawn": 0,
            "seconds": 0.0,
            "seconds_min": 0.0,
            "seconds_max": 0.0,
            "after_resupply": 20.0,
            "after_resupply_min": 20.0,
            "after_resupply_max": 20.0,
        },
    ]


def test_the_kit_change_rows_are_the_same_bytes_in_any_line_order() -> None:
    lines = [
        _line(16.0, (10, 522, 530), (0.25, 16.25), "resupply"),
        _line(10.0, (10, 330, 490), (5.0, 15.0), "resupply"),
        _line(10.0, (10, 330, 500), (5.3, 15.3), "resupply", delay=0),
    ]
    first = to_json(read_measurements(lines, CLASSES))
    assert first == to_json(read_measurements(list(reversed(lines)), CLASSES))
    assert first == to_json(read_measurements(lines, CLASSES))


@pytest.mark.parametrize(
    ("wait", "ticks", "times", "by", "weapons"),
    [
        # The ticks go back.
        (5.0, (300, 260, 580), (10.0, 15.0), "resupply", ("weapon_m4a1", "weapon_m16a4")),
        (5.0, (100, 600, 580), (10.0, 15.0), "resupply", ("weapon_m4a1", "weapon_m16a4")),
        # The new weapon came sooner after the resupply than the wait and the seconds allow.
        (5.0, (100, 260, 580), (10.0, 14.9), "resupply", ("weapon_m4a1", "weapon_m16a4")),
        # A cause the plugin does not log.
        (5.0, (100, 260, 580), (10.0, 15.0), "pickup", ("weapon_m4a1", "weapon_m16a4")),
        # A buy gives the weapon at once.
        (5.0, (100, 260, 261), (0.0, 5.0), "buy", ("weapon_m4a1", "weapon_m16a4")),
        # No change of weapon.
        (5.0, (100, 260, 580), (10.0, 15.0), "resupply", ("weapon_m4a1", "weapon_m4a1")),
        # Out of range.
        (601.0, (100, 260, 580), (10.0, 611.0), "resupply", ("weapon_m4a1", "weapon_m16a4")),
    ],
)
def test_a_malformed_kit_change_line_stops_the_read(
    wait: float, ticks: tuple[int, int, int], times: tuple[float, float], by: str, weapons: tuple[str, str]
) -> None:
    with pytest.raises(MeasureError):
        read_measurements([_line(wait, ticks, times, by, weapons=weapons)], CLASSES)


def test_a_negative_tick_stops_the_read() -> None:
    line = _line(5.0, (100, 260, 580), (10.0, 15.0), "resupply").replace("resupply_tick=100", "resupply_tick=-1")
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_the_plugin_logs_every_cause_the_reader_names() -> None:
    causes = re.search(r"char KIT_CHANGE_BY\[\]\[\] = \{([^}]*)\};", _source())
    assert causes is not None
    assert tuple(re.findall(r'"(\w+)"', causes.group(1))) == BY


def test_the_plugin_runs_the_kit_change_step_by_default_at_the_checkpoint_delay() -> None:
    measure = (SOURCEMOD / "mapgen_measure.inc").read_text()
    names = re.search(r"char MEASURE_STEP_NAMES\[\]\[\] = \{([^}]*)\};", measure)
    assert names is not None
    listed = re.findall(r'"(\w+)"', names.group(1))
    step = re.search(r"#define MEASURE_STEP_KIT_CHANGE (\d+)", measure)
    assert step is not None
    assert listed[int(step.group(1))] == "kit_change_at"
    assert "kit_change_at" in STEP_NAMES
    source = _source()
    waits = re.search(r'"mapgen_puppet_measure_kit_change_waits", "([^"]*)"', source)
    tries = re.search(r'"mapgen_puppet_measure_kit_change_tries", "([^"]*)"', source)
    delay = re.search(r'"mapgen_puppet_measure_kit_change_delay", "([^"]*)"', source)
    assert waits is not None
    assert tries is not None
    assert delay is not None
    assert [float(w) for w in waits.group(1).split(",")] == [1.0, 5.0, 10.0, 15.0, 16.0, 20.0]
    assert tries.group(1) == "3"
    assert delay.group(1) == "15"
    assert '#include "mapgen_kit_change.inc"' in (SOURCEMOD / "mapgen_puppet.sp").read_text()


def test_the_kit_change_step_line_reads() -> None:
    step = (
        PREFIX + "mapgen_puppet measure step map=fixture_measure uid=7 name=kit_change_at weapon=weapon_m4a1"
        " status=ok reason=none tries=18 failed=0"
    )
    steps = read_measurements([step], CLASSES)["steps"]
    assert isinstance(steps, list)
    assert steps[0]["name"] == "kit_change_at"
