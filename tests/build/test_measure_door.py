"""The door and breakable lines of an engine measurement run turn into the door sections of the document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.golden import flatten
from mapgen.build.measure import MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/05/2026 - 10:00:00: mapgen_puppet measure"
FIXTURES = Path(__file__).parent.parent / "fixtures"


def line(kind: str, defaults: dict[str, str], changes: dict[str, str]) -> str:
    fields = {"map": "m", "uid": "2", **defaults, **changes}
    return f"{PREFIX} {kind} " + " ".join(f"{key}={value}" for key, value in fields.items())


def door_line(**changes: str) -> str:
    defaults = {
        "door": "door_a",
        "class": "func_door_rotating",
        "input": "use",
        "opened": "1",
        "open": "1.0",
        "pass": "2.0",
        "closed": "1",
        "close": "4.0",
    }
    return line("door", defaults, changes)


def shot_line(**changes: str) -> str:
    defaults = {"door": "door_a", "class": "func_door_rotating", "weapon": "weapon_rifle_a", "shots": "5"}
    return line("door_shot", {**defaults, "through": "0"}, changes)


def break_line(**changes: str) -> str:
    defaults = {
        "target": "crate_a",
        "class": "func_breakable",
        "cause": "bullet",
        "weapon": "weapon_rifle_a",
        "health": "100",
        "damage": "120",
        "broke": "1",
    }
    return line("breakable", defaults, changes)


def section(lines: list[str], key: str) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)[key]
    assert isinstance(rows, list)
    return rows


def test_a_log_without_door_lines_has_no_door_rows() -> None:
    doc = read_measurements([], CLASSES)
    assert [doc[key] for key in ("door", "door_shot", "breakable")] == [[], [], []]


def test_a_door_row_gives_how_the_door_opened_and_closed() -> None:
    lines = [
        door_line(open="1.0", **{"pass": "2.0"}, close="4.0"),
        door_line(open="1.2", **{"pass": "2.4"}, close="4.2"),
        door_line(opened="0", open="-1", **{"pass": "-1"}, closed="0", close="-1"),
    ]
    (row,) = section(lines, "door")
    assert row == {
        "door": "door_a",
        "class": "func_door_rotating",
        "input": "use",
        "tries": 3,
        "opened": "mixed",
        "open_seconds": 1.1,
        "pass_seconds": 2.2,
        "closes": "yes",
        "close_seconds": 4.1,
    }


def test_a_door_that_stays_open_does_not_close() -> None:
    (row,) = section([door_line(closed="0", close="-1")], "door")
    assert (row["closes"], row["close_seconds"]) == ("no", None)


def test_a_door_that_never_opened_says_nothing_about_closing() -> None:
    lines = [door_line(input="near", opened="0", open="-1", **{"pass": "-1"}, closed="0", close="-1")]
    (row,) = section(lines, "door")
    assert (row["opened"], row["closes"], row["open_seconds"]) == ("no", None, None)


def test_each_input_at_a_door_is_its_own_row() -> None:
    rows = section([door_line(input="use"), door_line(input="bump"), door_line(input="near")], "door")
    assert [row["input"] for row in rows] == ["bump", "near", "use"]


@pytest.mark.parametrize(
    "changes",
    [
        {"opened": "0"},
        {"closed": "0"},
        {"class": "func_wall"},
        {"open": "x"},
        {"opened": "2"},
    ],
)
def test_a_malformed_door_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([door_line(**changes)], CLASSES)


def test_one_door_with_two_classes_stops_the_read() -> None:
    with pytest.raises(MeasureError):
        read_measurements([door_line(), door_line(**{"class": "func_door"})], CLASSES)


def test_bullets_pass_a_door_when_a_shot_went_through() -> None:
    lines = [shot_line(through="0"), shot_line(through="2")]
    (row,) = section(lines, "door_shot")
    assert row == {
        "door": "door_a",
        "class": "func_door_rotating",
        "tries": 2,
        "shots": 10,
        "through": 2,
        "bullets_pass": "mixed",
    }
    (closed,) = section([shot_line(through="0")], "door_shot")
    assert closed["bullets_pass"] == "no"


@pytest.mark.parametrize(("shots", "through"), [("5", "6"), ("0", "0")])
def test_a_door_shot_line_with_impossible_counts_stops_the_read(shots: str, through: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([shot_line(shots=shots, through=through)], CLASSES)


def test_a_door_shot_line_with_every_shot_through_reads() -> None:
    (row,) = section([shot_line(shots="5", through="5")], "door_shot")
    assert row["bullets_pass"] == "yes"


def test_a_breakable_row_gives_the_damage_it_took_to_break() -> None:
    lines = [
        break_line(damage="110"),
        break_line(damage="130"),
        break_line(damage="40", broke="0"),
    ]
    (row,) = section(lines, "breakable")
    assert row == {
        "target": "crate_a",
        "class": "func_breakable",
        "cause": "bullet",
        "tries": 3,
        "broke": "mixed",
        "health": 100,
        "damage": 120.0,
    }


def test_bullets_and_explosives_are_separate_breakable_rows() -> None:
    lines = [break_line(cause="explosive", weapon="weapon_frag_a", damage="200"), break_line()]
    rows = section(lines, "breakable")
    assert [(row["cause"], row["damage"]) for row in rows] == [("bullet", 120.0), ("explosive", 200.0)]


def test_a_breakable_without_health_has_no_health() -> None:
    target = {"target": "window_a", "class": "func_breakable_surf"}
    (row,) = section([break_line(**target, health="-1")], "breakable")
    assert row["health"] is None


@pytest.mark.parametrize(
    "changes",
    [{"cause": "fire"}, {"class": "prop_physics"}, {"damage": "-1"}, {"damage": "10001"}, {"broke": "yes"}],
)
def test_a_malformed_breakable_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([break_line(**changes)], CLASSES)


def test_a_breakable_line_at_the_damage_limit_reads() -> None:
    (row,) = section([break_line(damage="10000")], "breakable")
    assert row["damage"] == 10000.0


@pytest.mark.parametrize("name", ["door", "door_shot", "breakable"])
def test_door_and_breakable_steps_are_steps(name: str) -> None:
    text = f"{PREFIX} step map=m uid=2 name={name} weapon=none status=ok reason=none tries=3 failed=0"
    (step,) = section([text], "steps")
    assert step["name"] == name


def test_a_breakable_step_can_use_a_throwable() -> None:
    text = f"{PREFIX} step map=m uid=2 name=breakable weapon=weapon_frag_a status=ok reason=none tries=1 failed=0"
    (step,) = section([text], "steps")
    assert step["weapon"] == "weapon_frag_a"


def test_a_door_shot_step_still_needs_a_classed_weapon() -> None:
    text = f"{PREFIX} step map=m uid=2 name=door_shot weapon=weapon_frag_a status=ok reason=none tries=1 failed=0"
    with pytest.raises(MeasureError):
        read_measurements([text], CLASSES)


def test_the_door_sections_are_the_same_bytes_each_read() -> None:
    lines = [
        door_line(door="door_b", **{"class": "func_door"}),
        door_line(input="bump"),
        door_line(),
        shot_line(door="door_b", **{"class": "func_door"}, through="1"),
        shot_line(),
        break_line(target="window_a", **{"class": "func_breakable_surf"}),
        break_line(cause="explosive"),
        break_line(),
    ]
    first = to_json(read_measurements(lines, CLASSES))
    assert to_json(read_measurements(list(reversed(lines)), CLASSES)) == first
    assert to_json(read_measurements(lines, CLASSES)) == first


def test_the_door_values_are_golden_values() -> None:
    lines = [door_line(), shot_line(through="1"), break_line(cause="explosive")]
    values = flatten(read_measurements(lines, CLASSES))
    assert values["door.door_a.use.opened"] == "yes"
    assert values["door.door_a.use.open_seconds"] == 1.0
    assert values["door.door_a.use.pass_seconds"] == 2.0
    assert values["door.door_a.use.closes"] == "yes"
    assert values["door.door_a.use.close_seconds"] == 4.0
    assert values["door_shot.door_a.bullets_pass"] == "yes"
    assert values["breakable.crate_a.explosive.broke"] == "yes"
    assert values["breakable.crate_a.explosive.damage"] == 120.0
    assert values["breakable.crate_a.explosive.health"] == 100


def test_the_door_lines_of_the_fixture_log_read_into_the_door_sections() -> None:
    log = FIXTURES / "puppet" / "measure_log.txt"
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(log.read_text(encoding="utf-8").splitlines(), classes)
    doors, shots, breaks = doc["door"], doc["door_shot"], doc["breakable"]
    assert isinstance(doors, list)
    assert isinstance(shots, list)
    assert isinstance(breaks, list)
    assert [(row["door"], row["input"], row["opened"]) for row in doors] == [("door_prop_use", "use", "yes")]
    assert [(row["door"], row["bullets_pass"]) for row in shots] == [("door_prop_use", "no")]
    assert [(row["target"], row["cause"], row["broke"]) for row in breaks] == [("breakable_window", "bullet", "yes")]


def test_the_golden_file_lists_every_door_value_of_the_fixture() -> None:
    golden = json.loads((FIXTURES / "engine_golden.json").read_text(encoding="utf-8"))
    names = {entry["name"] for entry in golden["values"]}
    for door in (
        "door_prop_use",
        "door_rotating_use",
        "door_rotating_touch",
        "door_sliding_touch",
        "door_sliding_near",
    ):
        for door_input in ("near", "bump", "use"):
            for quantity in ("opened", "open_seconds", "pass_seconds", "closes", "close_seconds"):
                assert f"door.{door}.{door_input}.{quantity}" in names
        assert f"door_shot.{door}.bullets_pass" in names
    for target in ("breakable_crate", "breakable_window"):
        for cause in ("bullet", "explosive"):
            for quantity in ("broke", "health", "damage"):
                assert f"breakable.{target}.{cause}.{quantity}" in names
