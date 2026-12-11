"""The ladder and crouch lines of an engine measurement run turn into the ladder and crouch sections."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.golden import flatten
from mapgen.build.measure import MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/06/2026 - 10:00:00: mapgen_puppet measure"
FIXTURES = Path(__file__).parent.parent / "fixtures"


def line(kind: str, defaults: dict[str, str], changes: dict[str, str]) -> str:
    fields = {"map": "m", "uid": "2", **defaults, **changes}
    return f"{PREFIX} {kind} " + " ".join(f"{key}={value}" for key, value in fields.items())


def ladder_line(**changes: str) -> str:
    defaults = {
        "direction": "up",
        "height": "240",
        "seconds": "2",
        "mount": "0.25",
        "dismount": "0.5",
        "eye_low": "60",
        "eye_high": "64",
        "shots": "-1",
        "aim": "-1",
    }
    return line("ladder", defaults, changes)


def exit_line(**changes: str) -> str:
    return line("ladder_exit", {"input": "jump", "left": "1", "speed": "0"}, changes)


def crouch_line(**changes: str) -> str:
    return line("crouch", {"eye": "44"}, changes)


def gap_line(**changes: str) -> str:
    return line("crouch_gap", {"stance": "1", "gap": "56", "passed": "1"}, changes)


def section(lines: list[str], key: str) -> object:
    return read_measurements(lines, CLASSES)[key]


def test_a_ladder_row_gives_the_climb_speed_and_the_mount_and_dismount_times() -> None:
    rows = section(
        [
            ladder_line(height="240", seconds="2", mount="0.25", dismount="0.5", eye_low="60", eye_high="64"),
            ladder_line(height="240", seconds="3", mount="0.5", dismount="1", eye_low="58", eye_high="62"),
            ladder_line(height="120", seconds="1", mount="1", dismount="0.75", eye_low="61", eye_high="66"),
        ],
        "ladder",
    )
    assert rows == [
        {
            "direction": "up",
            "tries": 3,
            "height": 240.0,
            "seconds": 2.0,
            "speed": 120.0,
            "mount": 0.5,
            "dismount": 0.75,
            "eye_low": 58.0,
            "eye_high": 66.0,
            "fires": None,
            "aims": None,
        }
    ]


def test_each_climb_direction_has_its_own_row() -> None:
    rows = section([ladder_line(direction="up", seconds="2"), ladder_line(direction="down", seconds="1")], "ladder")
    assert isinstance(rows, list)
    assert [(row["direction"], row["speed"]) for row in rows] == [("down", 240.0), ("up", 120.0)]


@pytest.mark.parametrize(
    ("tries", "fires", "aims"),
    [
        ([("0", "0"), ("0", "0")], "no", "no"),
        ([("3", "1"), ("1", "1")], "yes", "yes"),
        ([("3", "1"), ("0", "0")], "mixed", "mixed"),
        ([("-1", "1"), ("2", "-1")], "yes", "yes"),
    ],
)
def test_fire_and_aim_on_a_ladder_count_only_the_tries_that_tested_them(
    tries: list[tuple[str, str]], fires: str, aims: str
) -> None:
    rows = section([ladder_line(shots=shots, aim=aim) for shots, aim in tries], "ladder")
    assert isinstance(rows, list)
    assert (rows[0]["fires"], rows[0]["aims"]) == (fires, aims)


@pytest.mark.parametrize(
    "changes",
    [
        {"direction": "sideways"},
        {"height": "0"},
        {"seconds": "0"},
        {"mount": "-1"},
        {"dismount": "-0.5"},
        {"eye_low": "65", "eye_high": "64"},
        {"shots": "-2"},
        {"aim": "2"},
    ],
)
def test_a_malformed_ladder_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([ladder_line(**changes)], CLASSES)


def test_a_ladder_line_with_equal_eye_heights_reads() -> None:
    rows = section([ladder_line(eye_low="64", eye_high="64")], "ladder")
    assert isinstance(rows, list)
    assert (rows[0]["eye_low"], rows[0]["eye_high"]) == (64.0, 64.0)


def test_a_ladder_exit_row_tells_whether_the_input_takes_the_player_off_the_ladder() -> None:
    rows = section(
        [
            exit_line(input="jump", left="1", speed="10"),
            exit_line(input="jump", left="1", speed="30"),
            exit_line(input="crouch", left="0", speed="200"),
            exit_line(input="crouch", left="1", speed="400"),
        ],
        "ladder_exit",
    )
    assert rows == [
        {"input": "crouch", "tries": 2, "left": "mixed", "speed": 300.0},
        {"input": "jump", "tries": 2, "left": "yes", "speed": 20.0},
    ]


@pytest.mark.parametrize("changes", [{"left": "2"}, {"speed": "-1"}, {"input": "a b"}, {"speed": "1000"}])
def test_a_malformed_ladder_exit_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([exit_line(**changes)], CLASSES)


def test_the_crouched_eye_height_is_the_median_of_the_crouch_lines() -> None:
    assert section([crouch_line(eye="44"), crouch_line(eye="40"), crouch_line(eye="45")], "crouch_eye") == {
        "value": 44.0,
        "tries": 3,
    }


def test_without_a_crouch_line_the_crouched_eye_height_is_null() -> None:
    assert section([], "crouch_eye") is None


def test_a_crouch_gap_row_brackets_the_hull_height_between_the_gaps_tried() -> None:
    rows = section(
        [
            gap_line(gap="64", passed="1"),
            gap_line(gap="56", passed="1"),
            gap_line(gap="48", passed="0"),
            gap_line(gap="40", passed="0"),
        ],
        "crouch_gap",
    )
    assert rows == [{"stance": 1, "tries": 4, "lowest_passed": 56.0, "highest_blocked": 48.0}]


def test_a_stance_that_passed_every_gap_has_no_blocked_gap() -> None:
    rows = section([gap_line(stance="2", gap="40"), gap_line(stance="1", gap="56", passed="0")], "crouch_gap")
    assert rows == [
        {"stance": 1, "tries": 1, "lowest_passed": None, "highest_blocked": 56.0},
        {"stance": 2, "tries": 1, "lowest_passed": 40.0, "highest_blocked": None},
    ]


@pytest.mark.parametrize("changes", [{"stance": "3"}, {"gap": "0"}, {"passed": "yes"}, {"gap": "1001"}])
def test_a_malformed_crouch_gap_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([gap_line(**changes)], CLASSES)


@pytest.mark.parametrize("name", ["ladder", "ladder_exit", "crouch", "crouch_gap"])
def test_a_ladder_or_crouch_step_reads(name: str) -> None:
    step = f"{PREFIX} step map=m uid=2 name={name} weapon=none status=ok reason=none tries=3 failed=0"
    steps = section([step], "steps")
    assert isinstance(steps, list)
    assert [s["name"] for s in steps] == [name]


def test_the_ladder_and_crouch_values_are_golden_values() -> None:
    lines = [
        ladder_line(direction="up", shots="2", aim="1"),
        exit_line(input="jump"),
        crouch_line(eye="44"),
        gap_line(gap="56", passed="1"),
        gap_line(gap="48", passed="0"),
    ]
    values = flatten(read_measurements(lines, CLASSES))
    assert {name: value for name, value in values.items() if name.split(".")[0] != "next_magazine"} == {
        "ladder.up.speed": 120.0,
        "ladder.up.mount": 0.25,
        "ladder.up.dismount": 0.5,
        "ladder.up.eye_low": 60.0,
        "ladder.up.eye_high": 64.0,
        "ladder.up.fires": "yes",
        "ladder.up.aims": "yes",
        "ladder_exit.jump.left": "yes",
        "ladder_exit.jump.speed": 0.0,
        "crouch_eye": 44.0,
        "crouch_gap.1.lowest_passed": 56.0,
        "crouch_gap.1.highest_blocked": 48.0,
    }


def test_the_ladder_and_crouch_sections_are_the_same_bytes_each_read() -> None:
    lines = [
        ladder_line(direction="down"),
        ladder_line(),
        exit_line(input="crouch"),
        exit_line(),
        crouch_line(),
        gap_line(stance="2"),
        gap_line(),
    ]
    first = to_json(read_measurements(lines, CLASSES))
    assert to_json(read_measurements(list(reversed(lines)), CLASSES)) == first
    assert to_json(read_measurements(lines, CLASSES)) == first


def test_the_ladder_and_crouch_lines_of_the_fixture_log_read_into_their_sections() -> None:
    log = FIXTURES / "puppet" / "measure_log.txt"
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(log.read_text(encoding="utf-8").splitlines(), classes)
    ladder, exits, gaps = doc["ladder"], doc["ladder_exit"], doc["crouch_gap"]
    assert isinstance(ladder, list)
    assert isinstance(exits, list)
    assert isinstance(gaps, list)
    assert [row["direction"] for row in ladder] == ["down", "up"]
    assert [(row["input"], row["left"]) for row in exits] == [("jump", "yes")]
    assert doc["crouch_eye"] == {"value": 44.0, "tries": 1}
    assert [(row["stance"], row["lowest_passed"], row["highest_blocked"]) for row in gaps] == [(1, 56.0, 48.0)]


def test_the_golden_file_holds_the_measured_ladder_and_crouch_values() -> None:
    golden = json.loads((FIXTURES / "engine_golden.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in golden["values"]}
    # The values of the operator's measurement run on fixture_measure.
    measured: dict[str, float | str] = {
        "ladder.up.speed": 119.95,
        "ladder.up.mount": 0.312,
        "ladder.up.dismount": 0.281,
        "ladder.up.eye_low": 69.0,
        "ladder.up.eye_high": 69.0,
        "ladder.up.fires": "no",
        "ladder.up.aims": "no",
        "ladder.down.speed": 119.2,
        "ladder.down.mount": 0.718,
        "ladder.down.dismount": 0.0,
        "ladder.down.eye_low": 69.0,
        "ladder.down.eye_high": 69.0,
        "ladder.down.fires": "no",
        "ladder.down.aims": "no",
        "ladder_exit.jump.left": "yes",
        "ladder_exit.jump.speed": 312.5,
        "ladder_exit.crouch.left": "no",
        "ladder_exit.crouch.speed": 0.0,
        "crouch_eye": 44.0,
        "crouch_gap.1.lowest_passed": 52.0,
        "crouch_gap.1.highest_blocked": 48.0,
    }
    for name, value in measured.items():
        entry = entries[name]
        assert (entry["status"], entry["expected"]) == ("measured", value), name
        # A number keeps a tolerance smaller than the step between the values it tells apart.
        if isinstance(value, float):
            assert 0 <= entry["tolerance"] < 4, name
    # The gaps are 4 units apart, so the hull height has no tolerance.
    assert entries["crouch_gap.1.lowest_passed"]["tolerance"] == 0
    assert entries["crouch_gap.1.highest_blocked"]["tolerance"] == 0


def test_lean_rows_flatten_to_ticks_and_whether_the_view_moved() -> None:
    doc = {
        "lean": [
            {"stance": 1, "lean": "left", "ticks": 17, "moved": "yes"},
            {"stance": 2, "lean": "right", "ticks": 0, "moved": "no"},
        ]
    }
    assert flatten(doc) == {
        "lean.1.left.ticks": 17,
        "lean.1.left.moved": "yes",
        "lean.2.right.ticks": 0,
        "lean.2.right.moved": "no",
    }
