"""The suppression lines of an engine measurement run turn into the suppression sections of the document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.golden import flatten
from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/10/2026 - 11:00:00: mapgen_puppet measure"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
# The planned tries: miss distances that check the d-squared falloff inside the 64-unit near-miss radius
# and the cutoff at and past it, a bullet through a wall, and the spread at three held levels.
OPEN_DISTANCES = (16.0, 32.0, 48.0, 64.0, 128.0, 256.0)
WALL_DISTANCES = (16.0,)
SPREAD_LEVELS = (0.0, 50.0, 100.0)


def line(kind: str, **fields: str) -> str:
    return f"{PREFIX} {kind} " + " ".join(f"{key}={value}" for key, value in {"map": "m", "uid": "3", **fields}.items())


def rise_line(**changes: str) -> str:
    fields = {"weapon": "weapon_m4a1", "path": "open", "distance": "16", "before": "0", "after": "47.8"}
    return line("suppress", **{**fields, **changes})


def level_line(seconds: float, level: float, attempt: int = 1) -> str:
    return line("suppress_level", **{"try": str(attempt), "seconds": str(seconds), "level": str(level)})


def spread_line(**changes: str) -> str:
    return line("suppress_spread", **{"weapon": "weapon_m4a1", "level": "50", "angle": "1.0", **changes})


def sway_line(seconds: float, pitch: float, yaw: float, attempt: int = 1, **changes: str) -> str:
    fields = {"weapon": "weapon_m4a1", "level": "50", "try": str(attempt), "seconds": str(seconds)}
    return line("suppress_sway", **{**fields, "pitch": str(pitch), "yaw": str(yaw), **changes})


def read(lines: list[str]) -> dict[str, object]:
    return read_measurements(lines, CLASSES)


def test_a_suppression_row_gives_the_median_rise_of_each_weapon_path_and_distance() -> None:
    doc = read(
        [
            rise_line(after="40"),
            rise_line(before="10", after="70"),
            rise_line(path="wall", after="5"),
            rise_line(distance="64", after="0"),
        ]
    )
    assert doc["suppression"] == [
        {"weapon": "weapon_m4a1", "path": "open", "distance": 16.0, "tries": 2, "rise": 50.0},
        {"weapon": "weapon_m4a1", "path": "open", "distance": 64.0, "tries": 1, "rise": 0.0},
        {"weapon": "weapon_m4a1", "path": "wall", "distance": 16.0, "tries": 1, "rise": 5.0},
    ]


def test_the_decay_holds_until_the_last_tick_at_the_peak_and_falls_to_the_lowest_level() -> None:
    # Held at 50 for 0.5 s, then 50 down to 0 in 2 s: 25 per second. The trailing ticks at 0 do not count.
    samples = [(0.0, 50.0), (0.5, 50.0), (1.5, 25.0), (2.5, 0.0), (3.0, 0.0), (4.0, 0.0)]
    doc = read([level_line(s, v) for s, v in reversed(samples)])
    assert doc["suppression_decay"] == {"tries": 1, "hold": 0.5, "rate": 25.0}


def test_the_decay_gives_the_median_over_the_tries() -> None:
    lines = [level_line(0, 40, 1), level_line(1, 0, 1)]
    lines += [level_line(0, 40, 2), level_line(2, 0, 2)]
    lines += [level_line(0.2, 40, 3), level_line(4.2, 0, 3)]
    doc = read(lines)
    assert doc["suppression_decay"] == {"tries": 3, "hold": 0.0, "rate": 20.0}


def test_a_decay_try_whose_level_never_falls_has_no_rate() -> None:
    doc = read([level_line(0, 30), level_line(1, 30)])
    assert doc["suppression_decay"] == {"tries": 1, "hold": 1.0, "rate": None}


def test_a_spread_row_gives_the_median_and_largest_angle_at_each_level() -> None:
    doc = read([spread_line(angle="1"), spread_line(angle="3"), spread_line(angle="2"), spread_line(level="0")])
    assert doc["suppression_spread"] == [
        {"weapon": "weapon_m4a1", "level": 0.0, "shots": 1, "median": 1.0, "max": 1.0},
        {"weapon": "weapon_m4a1", "level": 50.0, "shots": 3, "median": 2.0, "max": 3.0},
    ]


def test_a_sway_row_gives_the_median_and_largest_offset_and_the_median_speed_at_each_level() -> None:
    # Offsets 0, 5 (3-4-5) and 10 degrees at 0.5 s steps: 10 and 10 degrees per second.
    lines = [sway_line(0, 0, 0), sway_line(0.5, 3, 4), sway_line(1, 6, 8), sway_line(0, 1, 0, level="0")]
    doc = read(list(reversed(lines)))
    assert doc["suppression_sway"] == [
        {"weapon": "weapon_m4a1", "level": 0.0, "ticks": 1, "median": 1.0, "max": 1.0, "speed": None},
        {"weapon": "weapon_m4a1", "level": 50.0, "ticks": 3, "median": 5.0, "max": 10.0, "speed": 10.0},
    ]


def test_the_sway_speed_is_measured_within_a_try_and_not_across_tries() -> None:
    # Two tries that each stand still: the jump from one try's offset to the other's is not a movement.
    lines = [sway_line(0, 0, 0, 1), sway_line(1, 0, 0, 1), sway_line(0, 20, 0, 2), sway_line(1, 20, 0, 2)]
    rows = read(lines)["suppression_sway"]
    assert isinstance(rows, list)
    assert rows[0]["speed"] == 0.0


def test_the_sway_speed_is_the_median_over_the_steps() -> None:
    # Steps of 1, 2 and 6 degrees in 1 s each: the median is 2 degrees per second.
    lines = [sway_line(0, 0, 0), sway_line(1, 1, 0), sway_line(2, 3, 0), sway_line(3, 9, 0)]
    rows = read(lines)["suppression_sway"]
    assert isinstance(rows, list)
    assert rows[0]["speed"] == 2.0


def test_a_run_without_suppression_lines_has_no_suppression_values() -> None:
    doc = read([])
    assert doc["suppression_sway"] == []
    assert doc["suppression"] == []
    assert doc["suppression_decay"] is None
    assert doc["suppression_spread"] == []


@pytest.mark.parametrize(
    "bad",
    [
        rise_line(path="door"),
        rise_line(weapon=""),
        rise_line(distance="-1"),
        rise_line(distance="32768.5"),
        rise_line(before="-0.1"),
        rise_line(after="100.1"),
        rise_line(after="nan"),
        level_line(0, 100.5),
        level_line(-1, 10),
        level_line(600.5, 10),
        spread_line(level="101"),
        spread_line(angle="-1"),
        spread_line(angle="180.5"),
        spread_line(angle="x"),
        sway_line(0, 0, 0, level="100.5"),
        sway_line(-1, 0, 0),
        sway_line(600.5, 0, 0),
        sway_line(0, 180.5, 0),
        sway_line(0, 0, -180.5),
        sway_line(0, float("inf"), 0),
        sway_line(0, 0, 0, weapon=""),
    ],
)
def test_a_suppression_line_out_of_its_bounds_stops_the_read(bad: str) -> None:
    with pytest.raises(MeasureError):
        read([bad])


@pytest.mark.parametrize(
    "edge",
    [
        rise_line(distance="0", before="100", after="100"),
        rise_line(distance="32768"),
        level_line(600, 100),
        level_line(0, 0),
        spread_line(level="100", angle="180"),
        spread_line(level="0", angle="0"),
        sway_line(600, 180, -180, level="100"),
        sway_line(0, -180, 180, level="0"),
    ],
)
def test_a_suppression_line_at_the_edge_of_its_bounds_is_read(edge: str) -> None:
    read([edge])


def test_two_levels_of_one_try_at_the_same_time_stop_the_read() -> None:
    with pytest.raises(MeasureError):
        read([level_line(1, 10), level_line(1, 20)])


def test_two_sway_ticks_of_one_try_at_the_same_time_stop_the_read() -> None:
    with pytest.raises(MeasureError):
        read([sway_line(1, 0, 0), sway_line(1, 2, 0)])


def test_a_suppression_line_without_a_field_stops_the_read() -> None:
    with pytest.raises(MeasureError):
        read([rise_line().replace(" path=open", "")])


def test_suppression_lines_give_the_same_bytes_in_any_order() -> None:
    lines = [
        rise_line(after="40"),
        rise_line(distance="32", after="30"),
        rise_line(path="wall"),
        level_line(0, 50, 1),
        level_line(2, 0, 1),
        level_line(0, 40, 2),
        level_line(1, 0, 2),
        spread_line(level="0"),
        spread_line(level="100", angle="4"),
        sway_line(0, 1, 1),
        sway_line(0.1, 2, 1),
        sway_line(0, 3, 0, 2),
        sway_line(0.1, 0, 3, 2, level="100"),
    ]
    assert to_json(read(lines)) == to_json(read(list(reversed(lines))))


def test_suppression_is_a_step_of_the_measurement_run() -> None:
    assert "suppression" in STEP_NAMES


def test_the_suppression_values_flatten_to_golden_names() -> None:
    doc = read(
        [rise_line(), level_line(0, 50), level_line(2, 0), spread_line(), sway_line(0, 0, 3), sway_line(1, 0, 5)]
    )
    values = flatten(doc)
    assert values["suppression.weapon_m4a1.open.16.0.rise"] == 47.8
    assert values["suppression_decay.hold"] == 0.0
    assert values["suppression_decay.rate"] == 25.0
    assert values["suppression_spread.weapon_m4a1.50.0.median"] == 1.0
    assert values["suppression_spread.weapon_m4a1.50.0.max"] == 1.0
    assert values["suppression_sway.weapon_m4a1.50.0.median"] == 4.0
    assert values["suppression_sway.weapon_m4a1.50.0.max"] == 5.0
    assert values["suppression_sway.weapon_m4a1.50.0.speed"] == 2.0


def test_the_fixture_log_gives_the_suppression_rows() -> None:
    lines = (FIXTURES / "puppet" / "measure_log.txt").read_text(encoding="utf-8").splitlines()
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(lines, classes)
    rows = doc["suppression"]
    assert isinstance(rows, list)
    assert [(row["path"], row["rise"]) for row in rows] == [("open", 47.8), ("wall", 0.0)]
    assert doc["suppression_decay"] == {"tries": 1, "hold": 0.5, "rate": 25.0}
    assert doc["suppression_spread"] == [
        {"weapon": "weapon_m4a1", "level": 100.0, "shots": 1, "median": 1.5, "max": 1.5}
    ]
    assert doc["suppression_sway"] == [
        {"weapon": "weapon_m4a1", "level": 100.0, "ticks": 2, "median": 1.5, "max": 2.0, "speed": 20.0}
    ]


def test_the_golden_file_lists_every_planned_suppression_value() -> None:
    golden = json.loads((FIXTURES / "engine_golden.json").read_text(encoding="utf-8"))
    names = {entry["name"] for entry in golden["values"]}
    planned = {f"suppression.weapon_m4a1.open.{d}.rise" for d in OPEN_DISTANCES}
    planned |= {f"suppression.weapon_m4a1.wall.{d}.rise" for d in WALL_DISTANCES}
    planned |= {"suppression_decay.hold", "suppression_decay.rate"}
    planned |= {f"suppression_spread.weapon_m4a1.{level}.{q}" for level in SPREAD_LEVELS for q in ("median", "max")}
    planned |= {
        f"suppression_sway.weapon_m4a1.{level}.{q}" for level in SPREAD_LEVELS for q in ("median", "max", "speed")
    }
    assert planned <= names
