"""The rack lines of an engine measurement run turn into the rack sections of the measurement document."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.build.golden import compare, flatten
from mapgen.build.measure import MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle", "weapon_lmg_a": "lmg"}
PREFIX = "L 12/04/2026 - 10:00:00: mapgen_puppet measure"


def rack_line(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "weapon": "weapon_rifle_a",
        "source": "give",
        "variant": "wait",
        "ready": "1.5",
        "press": "1.5",
        "shot": "0.05",
    }
    fields.update(changes)
    return PREFIX + " rack " + " ".join(f"{key}={value}" for key, value in fields.items())


def kit_line(**changes: str) -> str:
    fields = {"map": "m", "uid": "2", "kit": "class", "source": "spawn", "weapons": "2", "seconds": "3.0"}
    fields.update(changes)
    return PREFIX + " rack_kit " + " ".join(f"{key}={value}" for key, value in fields.items())


def section(lines: list[str], key: str) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)[key]
    assert isinstance(rows, list)
    return rows


def test_a_log_without_rack_lines_has_no_rack_rows() -> None:
    doc = read_measurements([], CLASSES)
    assert (doc["rack"], doc["rack_extra"], doc["rack_kit"]) == ([], [], [])


def test_a_rack_row_gives_the_medians_of_its_tries() -> None:
    lines = [
        rack_line(ready="1.0", press="1.0", shot="0.1"),
        rack_line(ready="2.0", press="2.0", shot="0.3"),
        rack_line(ready="1.5", press="1.5", shot="0.2"),
    ]
    (row,) = section(lines, "rack")
    assert row == {
        "weapon": "weapon_rifle_a",
        "class": "rifle",
        "source": "give",
        "variant": "wait",
        "tries": 3,
        "ready": 1.5,
        "press": 1.5,
        "shot": 0.2,
        "first_shot": 1.7,
    }


def test_a_try_without_a_time_leaves_it_out_of_the_median() -> None:
    lines = [
        rack_line(ready="1.0", press="-1", shot="-1"),
        rack_line(ready="-1", press="0.0", shot="2.0"),
        rack_line(ready="3.0", press="0.0", shot="4.0"),
    ]
    (row,) = section(lines, "rack")
    assert (row["tries"], row["ready"], row["press"], row["shot"], row["first_shot"]) == (3, 2.0, 0.0, 3.0, 3.0)
    (none,) = section([rack_line(ready="-1", press="-1", shot="-1")], "rack")
    assert (none["ready"], none["press"], none["shot"], none["first_shot"]) == (None, None, None, None)


def test_the_rack_rows_are_sorted_by_class_weapon_source_and_variant() -> None:
    classes = {"weapon_rifle_a": "rifle", "weapon_zz_lmg": "lmg"}
    lines = [
        rack_line(variant="wait"),
        rack_line(variant="fire", source="resupply"),
        rack_line(weapon="weapon_zz_lmg", variant="redraw"),
        rack_line(variant="fire"),
    ]
    rows = read_measurements(lines, classes)["rack"]
    assert isinstance(rows, list)
    assert [(r["weapon"], r["source"], r["variant"]) for r in rows] == [
        ("weapon_zz_lmg", "give", "redraw"),
        ("weapon_rifle_a", "give", "fire"),
        ("weapon_rifle_a", "give", "wait"),
        ("weapon_rifle_a", "resupply", "fire"),
    ]


def test_rack_extra_compares_a_first_draw_and_a_first_shot_with_a_racked_weapon() -> None:
    lines = [
        rack_line(variant="wait", ready="1.75"),
        rack_line(variant="fire", ready="1.75", press="0", shot="1.9"),
        rack_line(variant="redraw", ready="0.5", press="0.5", shot="0.15"),
    ]
    (extra,) = section(lines, "rack_extra")
    assert extra == {
        "weapon": "weapon_rifle_a",
        "class": "rifle",
        "source": "give",
        "draw_seconds": 1.25,
        "fire_seconds": 1.25,
        "reason": None,
    }


def test_rack_extra_needs_the_rows_of_the_same_weapon_and_source() -> None:
    lines = [
        rack_line(variant="wait", source="resupply", ready="1.75"),
        rack_line(variant="fire", weapon="weapon_lmg_a", press="0", shot="1.9"),
        rack_line(variant="redraw", ready="0.5", press="0.5", shot="0.15"),
    ]
    (extra,) = section(lines, "rack_extra")
    assert (extra["source"], extra["draw_seconds"], extra["fire_seconds"]) == ("give", None, None)
    assert section([rack_line(variant="wait"), rack_line(variant="fire")], "rack_extra") == []


def test_a_first_draw_that_takes_no_longer_gives_no_extra_time() -> None:
    lines = [
        rack_line(variant="wait", ready="0.5"),
        rack_line(variant="fire", press="0", shot="0.55"),
        rack_line(variant="redraw", ready="0.5", press="0.5", shot="0.05"),
    ]
    (extra,) = section(lines, "rack_extra")
    assert (extra["draw_seconds"], extra["fire_seconds"]) == (0.0, 0.0)


def test_a_rack_kit_row_gives_the_median_time_to_rack_the_kit() -> None:
    lines = [
        kit_line(seconds="3.0"),
        kit_line(seconds="4.0"),
        kit_line(seconds="5.0"),
        kit_line(source="resupply", seconds="1.0"),
    ]
    assert section(lines, "rack_kit") == [
        {"kit": "class", "source": "resupply", "weapons": 2, "tries": 1, "seconds": 1.0, "reason": None},
        {"kit": "class", "source": "spawn", "weapons": 2, "tries": 3, "seconds": 4.0, "reason": None},
    ]


def test_a_kit_that_changes_its_weapon_count_is_rejected() -> None:
    with pytest.raises(MeasureError):
        read_measurements([kit_line(weapons="2"), kit_line(weapons="3")], CLASSES)


@pytest.mark.parametrize(
    "line",
    [
        rack_line(source="drop"),
        rack_line(ready="abc"),
        rack_line(ready="-2"),
        rack_line(press="601"),
        rack_line(press="-1", shot="0.5"),
        rack_line(weapon="weapon_unknown"),
        rack_line(variant="bad/name"),
        rack_line().replace(" shot=0.05", ""),
        kit_line(source="drop"),
        kit_line(weapons="0"),
        kit_line(weapons="17"),
        kit_line(seconds="-1"),
        kit_line(kit="a.b"),
    ],
)
def test_a_malformed_rack_line_is_rejected(line: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_a_kit_of_sixteen_weapons_is_read() -> None:
    (row,) = section([kit_line(weapons="16")], "rack_kit")
    assert row["weapons"] == 16


@pytest.mark.parametrize(("name", "weapon"), [("rack", "weapon_rifle_a"), ("rack_kit", "none")])
def test_the_rack_steps_are_steps(name: str, weapon: str) -> None:
    line = f"{PREFIX} step map=m uid=2 name={name} weapon={weapon} status=ok reason=none tries=3 failed=0"
    (step,) = section([line], "steps")
    assert (step["name"], step["weapon"]) == (name, None if weapon == "none" else weapon)


def test_the_rack_sections_are_the_same_bytes_each_read() -> None:
    lines = [
        rack_line(weapon="weapon_lmg_a", variant="redraw", ready="0.5"),
        rack_line(variant="fire", source="pickup", press="0", shot="1.2"),
        rack_line(variant="redraw", source="pickup", ready="0.4"),
        kit_line(),
        kit_line(kit="pistol_only", weapons="1"),
        failed_line(variant="fire"),
        failed_line(kind="6", weapon="", variant=""),
    ]
    assert to_json(read_measurements(lines, CLASSES)) == to_json(read_measurements(list(lines), CLASSES))


def test_the_rack_values_are_golden_values() -> None:
    lines = [
        rack_line(variant="wait", ready="1.75"),
        rack_line(variant="fire", press="0", shot="1.9"),
        rack_line(variant="redraw", ready="0.5", press="0.5", shot="0.15"),
        kit_line(seconds="3.5"),
    ]
    doc = read_measurements(lines, CLASSES)
    values = flatten(doc)
    assert values["rack.weapon_rifle_a.give.wait.ready"] == 1.75
    assert values["rack.weapon_rifle_a.give.fire.shot"] == 1.9
    assert values["rack.weapon_rifle_a.give.fire.first_shot"] == 1.9
    assert values["rack_extra.weapon_rifle_a.give.draw_seconds"] == 1.25
    assert values["rack_extra.weapon_rifle_a.give.fire_seconds"] == 1.25
    assert values["rack_kit.spawn.class.weapons"] == 2
    assert values["rack_kit.spawn.class.seconds"] == 3.5
    golden = {
        "schema_version": 1,
        "values": [
            {
                "name": "rack_extra.weapon_rifle_a.give.draw_seconds",
                "status": "measured",
                "expected": 0.0,
                "tolerance": 0.1,
            }
        ],
    }
    assert compare(golden, doc, None)["pass"] is False


def test_the_rack_lines_of_the_fixture_log_read_into_the_rack_sections() -> None:
    log = Path(__file__).parent.parent / "fixtures" / "puppet" / "measure_log.txt"
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(log.read_text(encoding="utf-8").splitlines(), classes)
    rows = doc["rack"]
    assert isinstance(rows, list)
    assert [(r["variant"], r["ready"], r["first_shot"]) for r in rows] == [
        ("fire", 1.5, 1.55),
        ("redraw", 0.5, 0.55),
        ("wait", 1.5, 1.55),
    ]
    extra = doc["rack_extra"]
    assert isinstance(extra, list)
    assert (extra[0]["draw_seconds"], extra[0]["fire_seconds"]) == (1.0, 1.0)
    assert doc["rack_kit"] == [
        {"kit": "class", "source": "spawn", "weapons": 2, "tries": 1, "seconds": 3.25, "reason": None}
    ]


def failed_line(**changes: str) -> str:
    fields = {
        "uid": "2",
        "kind": "5",
        "weapon": "weapon_rifle_a",
        "active": "weapon_rifle_a",
        "reason": "no_resupply",
        "source": "resupply",
        "variant": "wait",
    }
    fields.update(changes)
    return PREFIX + "_failed " + " ".join(f"{key}={value}" for key, value in fields.items())


def test_a_resupply_try_of_each_input_gives_a_rack_row_and_its_extra_times() -> None:
    lines = [
        rack_line(source="resupply", variant="wait", ready="1.75"),
        rack_line(source="resupply", variant="fire", ready="-1", press="0", shot="1.9"),
        rack_line(source="resupply", variant="redraw", ready="0.5", press="0.5", shot="0.15"),
    ]
    rows = section(lines, "rack")
    assert [(r["source"], r["variant"]) for r in rows] == [
        ("resupply", "fire"),
        ("resupply", "redraw"),
        ("resupply", "wait"),
    ]
    (extra,) = section(lines, "rack_extra")
    assert extra == {
        "weapon": "weapon_rifle_a",
        "class": "rifle",
        "source": "resupply",
        "draw_seconds": 1.25,
        "fire_seconds": 1.25,
        "reason": None,
    }


def test_rack_extra_keeps_the_reason_of_the_first_failed_try_of_its_weapon_and_source() -> None:
    lines = [
        failed_line(variant="wait", reason="no_resupply_zone"),
        failed_line(variant="fire", reason="not_in_kit"),
        rack_line(source="resupply", variant="redraw", ready="0.5", press="0.5", shot="0.15"),
        rack_line(source="give", variant="redraw", ready="0.5", press="0.5", shot="0.15"),
    ]
    extra = section(lines, "rack_extra")
    assert [(e["source"], e["draw_seconds"], e["fire_seconds"], e["reason"]) for e in extra] == [
        ("give", None, None, None),
        ("resupply", None, None, "no_resupply_zone"),
    ]


def test_a_weapon_and_source_whose_every_try_failed_has_a_rack_extra_row_with_the_reason() -> None:
    lines = [failed_line(variant=variant, weapon="weapon_lmg_a") for variant in ("wait", "fire", "redraw")]
    assert section(lines, "rack") == []
    assert section(lines, "rack_extra") == [
        {
            "weapon": "weapon_lmg_a",
            "class": "lmg",
            "source": "resupply",
            "draw_seconds": None,
            "fire_seconds": None,
            "reason": "no_resupply",
        }
    ]


def test_the_rack_kit_tries_of_a_spawn_and_a_resupply_give_a_row_each_with_the_kit_weapons() -> None:
    lines = [kit_line(source="spawn", weapons="3", seconds="4.0"), kit_line(source="resupply", weapons="3")]
    rows = section(lines, "rack_kit")
    assert [(r["source"], r["weapons"], r["tries"], r["reason"]) for r in rows] == [
        ("resupply", 3, 1, None),
        ("spawn", 3, 1, None),
    ]


def test_a_failed_rack_kit_source_has_a_row_with_its_reason() -> None:
    lines = [kit_line(), failed_line(kind="6", weapon="", active="none", reason="no_resupply_zone", variant="")]
    assert section(lines, "rack_kit") == [
        {
            "kit": "class",
            "source": "resupply",
            "weapons": None,
            "tries": 0,
            "seconds": None,
            "reason": "no_resupply_zone",
        },
        {"kit": "class", "source": "spawn", "weapons": 2, "tries": 1, "seconds": 3.0, "reason": None},
    ]


def test_failed_lines_of_other_tries_or_without_a_source_are_not_rack_failures() -> None:
    lines = [
        failed_line(kind="2"),
        PREFIX + "_failed uid=2 kind=5 weapon=weapon_rifle_a active=none reason=give",
        PREFIX + "_failed uid=2 reason=no_stations steps=all",
        PREFIX + "_failed reason=puppet_create",
    ]
    doc = read_measurements(lines, CLASSES)
    assert (doc["rack"], doc["rack_extra"], doc["rack_kit"]) == ([], [], [])


@pytest.mark.parametrize(
    "line",
    [
        failed_line(source="drop"),
        failed_line(variant="hold"),
        failed_line(weapon="weapon_unknown"),
        failed_line(reason="bad/reason"),
        failed_line(reason=""),
        failed_line(kind="6", source="give2"),
        failed_line() + " source=give",
        failed_line() + " stray",
    ],
)
def test_a_malformed_rack_failure_line_is_rejected(line: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([line], CLASSES)


def test_a_first_shot_one_tick_before_a_racked_shot_gives_no_negative_fire_time() -> None:
    tick = "0.015625"
    lines = [
        rack_line(variant="wait", ready="0.90625"),
        rack_line(variant="fire", ready="-1", press=tick, shot="0.90625"),
        rack_line(variant="redraw", ready="0.90625", press="0.90625", shot="0.03125"),
    ]
    (extra,) = section(lines, "rack_extra")
    assert extra["fire_seconds"] == 0.0


def test_a_resupply_that_does_not_refill_keeps_its_own_reason_in_rack_extra() -> None:
    lines = [failed_line(variant=variant, reason="no_refill") for variant in ("wait", "fire", "redraw")]
    (extra,) = section(lines, "rack_extra")
    assert (extra["source"], extra["reason"]) == ("resupply", "no_refill")
