"""The pickup and drop lines of an engine measurement run turn into the pickup sections of the document."""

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


def pickup_line(**changes: str) -> str:
    defaults = {
        "weapon": "weapon_smg_b",
        "held": "weapon_rifle_a",
        "distance": "40",
        "picked": "1",
        "seconds": "0",
        "swapped": "1",
        "slot": "0",
        "clip": "17",
        "loaded": "17",
        "reserve": "0",
        "gained": "1",
    }
    return line("pickup", defaults, changes)


def load_line(**changes: str) -> str:
    return line("pickup_load", {"weapon": "weapon_smg_b", "carried": "weapon_smg_b", "loaded": "1"}, changes)


def life_line(**changes: str) -> str:
    return line("drop_life", {"weapon": "weapon_smg_b", "lasted": "30", "watch": "120"}, changes)


def limit_line(**changes: str) -> str:
    return line("drop_limit", {"weapon": "weapon_smg_b", "dropped": "20", "remaining": "12"}, changes)


def section(lines: list[str], key: str) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)[key]
    assert isinstance(rows, list)
    return rows


def test_a_pickup_row_gives_how_a_dropped_weapon_is_picked_up() -> None:
    rows = section(
        [
            pickup_line(distance="40", seconds="0"),
            pickup_line(distance="60", seconds="0.5"),
            pickup_line(distance="70", seconds="1.0"),
            pickup_line(distance="90", picked="0", seconds="-1", swapped="0", slot="-1", clip="-1", reserve="-1"),
        ],
        "pickup",
    )
    assert rows == [
        {
            "weapon": "weapon_smg_b",
            "held": "weapon_rifle_a",
            "tries": 4,
            "picked": "mixed",
            "longest_picked": 70.0,
            "shortest_missed": 90.0,
            "seconds": 0.5,
            "swapped": "yes",
            "slot": 0,
            "clip_kept": "yes",
            "reserve": 0.0,
            "gained": 1,
        }
    ]


def test_a_picked_up_weapon_with_a_different_clip_does_not_keep_its_clip() -> None:
    rows = section([pickup_line(clip="17", loaded="17"), pickup_line(clip="25", loaded="17")], "pickup")
    assert rows[0]["clip_kept"] == "mixed"
    rows = section([pickup_line(clip="25", loaded="17")], "pickup")
    assert rows[0]["clip_kept"] == "no"


def test_a_pickup_that_brought_reserve_ammo_shows_it() -> None:
    rows = section([pickup_line(reserve="60"), pickup_line(reserve="60")], "pickup")
    assert rows[0]["reserve"] == 60.0


def test_the_items_a_grenade_pickup_gives_are_counted() -> None:
    grenade = {"weapon": "weapon_frag_a", "clip": "-1", "loaded": "-1", "reserve": "-1", "swapped": "0"}
    rows = section([pickup_line(**grenade, gained="1"), pickup_line(**grenade, gained="2")], "pickup")
    assert rows[0]["gained"] == "mixed"
    assert rows[0]["clip_kept"] is None
    assert rows[0]["reserve"] is None


def test_the_swap_and_slot_come_only_from_the_tries_that_picked_up() -> None:
    missed = pickup_line(distance="200", picked="0", seconds="-1", swapped="0", slot="-1", clip="-1", reserve="-1")
    rows = section([pickup_line(swapped="1", slot="0"), missed], "pickup")
    assert rows[0]["swapped"] == "yes"
    assert rows[0]["slot"] == 0


def test_a_pickup_that_never_picked_up_has_no_values() -> None:
    missed = pickup_line(picked="0", seconds="-1", swapped="0", slot="-1", clip="-1", reserve="-1", gained="0")
    row = section([missed], "pickup")[0]
    assert row["picked"] == "no"
    assert row["longest_picked"] is None
    assert row["shortest_missed"] == 40.0
    assert all(row[key] is None for key in ("seconds", "swapped", "slot", "clip_kept", "reserve", "gained"))


@pytest.mark.parametrize(
    "changes",
    [
        {"picked": "0"},
        {"picked": "1", "seconds": "-1"},
        {"picked": "0", "seconds": "-1", "swapped": "1"},
        {"picked": "0", "seconds": "-1", "swapped": "0", "slot": "0", "clip": "-1", "reserve": "-1"},
        {"picked": "2"},
        {"slot": "6"},
        {"distance": "-5"},
        {"weapon": "weapon/../x"},
        {"gained": "x"},
    ],
)
def test_a_malformed_pickup_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([pickup_line(**changes)], CLASSES)


def test_a_slot_at_the_limit_reads() -> None:
    rows = section([pickup_line(slot="5")], "pickup")
    assert rows[0]["slot"] == 5


def test_a_pickup_load_row_says_whether_a_carried_magazine_loads() -> None:
    rows = section(
        [
            load_line(carried="weapon_smg_b", loaded="1"),
            load_line(carried="weapon_smg_b", loaded="1"),
            load_line(carried="weapon_smg_c", loaded="0"),
            load_line(carried="weapon_smg_d", loaded="1"),
            load_line(carried="weapon_smg_d", loaded="0"),
        ],
        "pickup_load",
    )
    assert rows == [
        {"weapon": "weapon_smg_b", "carried": "weapon_smg_b", "tries": 2, "loads": "yes"},
        {"weapon": "weapon_smg_b", "carried": "weapon_smg_c", "tries": 1, "loads": "no"},
        {"weapon": "weapon_smg_b", "carried": "weapon_smg_d", "tries": 2, "loads": "mixed"},
    ]


def test_a_drop_life_row_gives_how_long_a_dropped_item_stays() -> None:
    rows = section(
        [life_line(lasted="30"), life_line(lasted="32"), life_line(lasted="40"), life_line(lasted="-1", watch="150")],
        "drop_life",
    )
    assert rows == [{"weapon": "weapon_smg_b", "tries": 4, "removed": "mixed", "lasted": 32.0, "watch": 150.0}]


def test_a_dropped_item_that_stayed_the_whole_watch_has_no_life() -> None:
    rows = section([life_line(lasted="-1")], "drop_life")
    assert rows[0]["removed"] == "no"
    assert rows[0]["lasted"] is None


@pytest.mark.parametrize("changes", [{"lasted": "121"}, {"watch": "0"}, {"lasted": "x"}])
def test_a_malformed_drop_life_line_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read_measurements([life_line(**changes)], CLASSES)


def test_a_drop_life_at_the_end_of_the_watch_reads() -> None:
    assert section([life_line(lasted="120")], "drop_life")[0]["lasted"] == 120.0


def test_a_drop_limit_row_gives_how_many_dropped_items_remain() -> None:
    rows = section([limit_line(remaining="12"), limit_line(remaining="12"), limit_line(remaining="14")], "drop_limit")
    assert rows == [{"weapon": "weapon_smg_b", "tries": 3, "dropped": 20, "remaining": 12.0, "capped": "yes"}]


def test_a_drop_limit_with_every_item_left_is_not_capped() -> None:
    assert section([limit_line(remaining="20")], "drop_limit")[0]["capped"] == "no"


@pytest.mark.parametrize("remaining", ["21", "x"])
def test_more_items_remaining_than_dropped_stops_the_read(remaining: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([limit_line(remaining=remaining)], CLASSES)


def test_one_drop_limit_weapon_with_two_drop_counts_stops_the_read() -> None:
    with pytest.raises(MeasureError):
        read_measurements([limit_line(dropped="20"), limit_line(dropped="30")], CLASSES)


@pytest.mark.parametrize("name", ["pickup", "pickup_load", "drop_life", "drop_limit"])
def test_a_pickup_step_names_an_item_the_class_table_need_not_list(name: str) -> None:
    step = line(
        "step",
        {"name": name, "weapon": "weapon_frag_a", "status": "ok", "reason": "none", "tries": "1", "failed": "0"},
        {},
    )
    steps = read_measurements([step], CLASSES)["steps"]
    assert isinstance(steps, list)
    assert steps[0]["name"] == name


def test_the_pickup_values_are_golden_values() -> None:
    lines = [pickup_line(), load_line(), life_line(), limit_line()]
    values = flatten(read_measurements(lines, CLASSES))
    prefix = "pickup.weapon_smg_b.weapon_rifle_a"
    assert values[f"{prefix}.picked"] == "yes"
    assert values[f"{prefix}.longest_picked"] == 40.0
    assert values[f"{prefix}.seconds"] == 0.0
    assert values[f"{prefix}.swapped"] == "yes"
    assert values[f"{prefix}.slot"] == 0
    assert values[f"{prefix}.clip_kept"] == "yes"
    assert values[f"{prefix}.reserve"] == 0.0
    assert values[f"{prefix}.gained"] == 1
    assert values["pickup_load.weapon_smg_b.weapon_smg_b.loads"] == "yes"
    assert values["drop_life.weapon_smg_b.removed"] == "yes"
    assert values["drop_life.weapon_smg_b.lasted"] == 30.0
    assert values["drop_limit.weapon_smg_b.remaining"] == 12.0
    assert values["drop_limit.weapon_smg_b.capped"] == "yes"


def test_the_pickup_sections_are_the_same_bytes_each_read() -> None:
    lines = [
        pickup_line(weapon="weapon_smg_b"),
        pickup_line(weapon="weapon_frag_a", clip="-1", loaded="-1", reserve="-1"),
        load_line(carried="weapon_smg_c", loaded="0"),
        load_line(),
        life_line(weapon="weapon_frag_a"),
        life_line(),
        limit_line(),
    ]
    first = to_json(read_measurements(lines, CLASSES))
    assert to_json(read_measurements(list(reversed(lines)), CLASSES)) == first
    assert to_json(read_measurements(lines, CLASSES)) == first


def test_the_pickup_lines_of_the_fixture_log_read_into_the_pickup_sections() -> None:
    log = FIXTURES / "puppet" / "measure_log.txt"
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(log.read_text(encoding="utf-8").splitlines(), classes)
    pickups, loads, lives, limits = doc["pickup"], doc["pickup_load"], doc["drop_life"], doc["drop_limit"]
    assert isinstance(pickups, list)
    assert isinstance(loads, list)
    assert isinstance(lives, list)
    assert isinstance(limits, list)
    assert [(row["weapon"], row["held"], row["picked"]) for row in pickups] == [
        ("weapon_shotgun_a", "weapon_rifle_a", "yes")
    ]
    assert [(row["weapon"], row["carried"], row["loads"]) for row in loads] == [
        ("weapon_shotgun_a", "weapon_shotgun_a", "yes")
    ]
    assert [(row["weapon"], row["removed"]) for row in lives] == [("weapon_shotgun_a", "yes")]
    assert [(row["weapon"], row["capped"]) for row in limits] == [("weapon_shotgun_a", "no")]


def test_the_golden_file_lists_the_pickup_and_drop_values() -> None:
    golden = json.loads((FIXTURES / "engine_golden.json").read_text(encoding="utf-8"))
    names = {entry["name"]: entry["status"] for entry in golden["values"]}
    wanted = [
        *(
            f"pickup.{weapon}.weapon_m4a1.{quantity}"
            for weapon in ("weapon_m4a1", "weapon_m67", "weapon_ump45")
            for quantity in ("picked", "longest_picked", "shortest_missed", "seconds", "swapped", "slot", "gained")
        ),
        *(
            f"pickup.{weapon}.weapon_m4a1.{quantity}"
            for weapon in ("weapon_m4a1", "weapon_ump45")
            for quantity in ("clip_kept", "reserve")
        ),
        *(f"pickup_load.weapon_m4a1.{carried}.loads" for carried in ("weapon_m249", "weapon_m4a1", "weapon_ump45")),
        *(f"drop_life.{weapon}.{q}" for weapon in ("weapon_m4a1", "weapon_m67") for q in ("removed", "lasted")),
        *(f"drop_limit.weapon_m4a1.{q}" for q in ("remaining", "capped")),
    ]
    # A dropped item outlived the whole watch, so the time until the game removes it has no value yet.
    unmeasured = {name for name in wanted if name.endswith(".lasted")}
    expected = {name: "pending" if name in unmeasured else "measured" for name in wanted}
    assert {name: names.get(name) for name in wanted} == expected
