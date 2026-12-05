"""The throwable lines of an engine measurement run turn into the grenade sections of the measurement document."""

from __future__ import annotations

from pathlib import Path

import pytest

from mapgen.build.golden import flatten
from mapgen.build.measure import MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/05/2026 - 10:00:00: mapgen_puppet measure"


def line(kind: str, defaults: dict[str, str], changes: dict[str, str]) -> str:
    fields = {"map": "m", "uid": "2", **defaults, **changes}
    return f"{PREFIX} {kind} " + " ".join(f"{key}={value}" for key, value in fields.items())


def throw_line(**changes: str) -> str:
    defaults = {
        "weapon": "weapon_frag_a",
        "mode": "overhand",
        "cook": "0",
        "release": "0.5",
        "detonate": "4.0",
        "distance": "900",
    }
    return line("grenade", defaults, changes)


def cancel_line(**changes: str) -> str:
    defaults = {"weapon": "weapon_frag_a", "input": "switch", "held": "1.0", "detonated": "0", "kept": "1"}
    return line("grenade_cancel", {**defaults, "seconds": "0.8"}, changes)


def death_line(**changes: str) -> str:
    defaults = {
        "weapon": "weapon_frag_a",
        "held": "1.0",
        "dropped": "1",
        "offset": "12",
        "detonate": "3.0",
        "fire": "-1",
        "damage": "160",
    }
    return line("grenade_death", defaults, changes)


def section(lines: list[str], key: str) -> list[dict[str, object]]:
    rows = read_measurements(lines, CLASSES)[key]
    assert isinstance(rows, list)
    return rows


def test_a_log_without_grenade_lines_has_no_grenade_rows() -> None:
    doc = read_measurements([], CLASSES)
    assert [doc[key] for key in ("grenade", "grenade_fuse", "grenade_cancel", "grenade_death")] == [[], [], [], []]


def test_a_throw_row_gives_the_medians_of_its_tries() -> None:
    lines = [
        throw_line(release="0.4", detonate="4.0", distance="800"),
        throw_line(release="0.6", detonate="4.1", distance="1000"),
        throw_line(release="0.5", detonate="-1", distance="-1"),
    ]
    (row,) = section(lines, "grenade")
    assert row == {
        "weapon": "weapon_frag_a",
        "mode": "overhand",
        "cook": 0.0,
        "tries": 3,
        "detonated": 2,
        "release": 0.5,
        "from_pin": 4.05,
        "from_release": 3.55,
        "distance": 900.0,
    }


def test_a_fuse_that_runs_from_the_pin_keeps_its_time_from_the_pin_whatever_the_cook() -> None:
    lines = [
        throw_line(cook="0", release="0.5", detonate="4.0"),
        throw_line(cook="2", release="2.5", detonate="4.0156"),
    ]
    (fuse,) = section(lines, "grenade_fuse")
    assert fuse == {"weapon": "weapon_frag_a", "mode": "overhand", "fuse_seconds": 4.0, "fuse_start": "pin"}


def test_a_fuse_that_runs_from_the_release_keeps_its_flight_whatever_the_cook() -> None:
    lines = [
        throw_line(cook="0", release="0.5", detonate="4.5"),
        throw_line(cook="2", release="2.5", detonate="6.5"),
    ]
    (fuse,) = section(lines, "grenade_fuse")
    assert (fuse["fuse_seconds"], fuse["fuse_start"]) == (4.5, "release")


@pytest.mark.parametrize(
    ("second_detonate", "expected"),
    [
        # Two ticks after the uncooked time from the pin is still the same fuse; one more tick is not.
        ("4.03125", "pin"),
        ("4.05", "mixed"),
    ],
)
def test_the_fuse_start_allows_two_ticks_between_tries(second_detonate: str, expected: str) -> None:
    lines = [
        throw_line(cook="0", release="0.5", detonate="4.0"),
        throw_line(cook="2", release="2.5", detonate=second_detonate),
    ]
    (fuse,) = section(lines, "grenade_fuse")
    assert fuse["fuse_start"] == expected


def test_the_fuse_start_needs_two_cooks() -> None:
    (fuse,) = section([throw_line(), throw_line(detonate="4.1")], "grenade_fuse")
    assert (fuse["fuse_seconds"], fuse["fuse_start"]) == (4.05, None)


def test_a_grenade_that_goes_off_in_the_hand_has_no_time_from_the_release() -> None:
    lines = [throw_line(cook="0", release="-1", detonate="4.0", distance="0"), throw_line(cook="5", release="-1")]
    rows = section(lines, "grenade")
    assert [(r["release"], r["from_pin"], r["from_release"]) for r in rows] == [(None, 4.0, None), (None, 4.0, None)]
    (fuse,) = section(lines, "grenade_fuse")
    assert fuse["fuse_start"] is None


def test_each_throw_mode_has_its_own_rows() -> None:
    lines = [throw_line(mode="underhand", distance="400"), throw_line(mode="overhand", distance="900")]
    rows = section(lines, "grenade")
    assert [(r["mode"], r["distance"]) for r in rows] == [("overhand", 900.0), ("underhand", 400.0)]
    assert [f["mode"] for f in section(lines, "grenade_fuse")] == ["overhand", "underhand"]


def test_a_cancel_row_says_whether_the_grenade_went_off_and_was_kept() -> None:
    lines = [
        cancel_line(seconds="0.7"),
        cancel_line(kept="0", seconds="0.9"),
        cancel_line(input="reload", seconds="-1"),
    ]
    assert section(lines, "grenade_cancel") == [
        {
            "weapon": "weapon_frag_a",
            "input": "reload",
            "tries": 1,
            "detonated": "no",
            "kept": "yes",
            "seconds": None,
        },
        {
            "weapon": "weapon_frag_a",
            "input": "switch",
            "tries": 2,
            "detonated": "no",
            "kept": "mixed",
            "seconds": 0.8,
        },
    ]


def test_a_death_row_gives_where_and_when_the_dropped_grenade_went_off() -> None:
    lines = [
        death_line(held="1.0", detonate="3.0", offset="10", damage="150"),
        death_line(held="2.0", detonate="2.0", offset="14", damage="170"),
    ]
    assert section(lines, "grenade_death") == [
        {
            "weapon": "weapon_frag_a",
            "tries": 2,
            "dropped": "yes",
            "offset": 12.0,
            "detonate": 2.5,
            "from_pin": 4.0,
            "fire": None,
            "teammate_damage": 160.0,
        }
    ]


def test_a_death_row_says_whether_a_fire_grenade_burned_where_it_landed() -> None:
    lines = [death_line(weapon="weapon_fire_a", fire="1"), death_line(weapon="weapon_fire_a", fire="0")]
    (row,) = section(lines, "grenade_death")
    assert row["fire"] == "mixed"


def test_a_death_without_a_live_grenade_has_no_detonation() -> None:
    (row,) = section([death_line(dropped="0", offset="-1", detonate="-1", damage="0")], "grenade_death")
    assert (row["dropped"], row["offset"], row["detonate"], row["from_pin"]) == ("no", None, None, None)


@pytest.mark.parametrize(
    "text",
    [
        throw_line(cook="-1"),
        throw_line(release="x"),
        throw_line(detonate="-1", distance="900"),
        throw_line(distance="40000"),
        throw_line(mode="over hand"),
        throw_line(weapon="weapon/frag"),
        throw_line(cook="0", extra="1"),
        cancel_line(detonated="2"),
        cancel_line(kept="yes"),
        cancel_line(held="-1"),
        death_line(fire="2"),
        death_line(damage="10001"),
        death_line(dropped="-1"),
        death_line(offset="x"),
    ],
)
def test_a_malformed_grenade_line_is_rejected(text: str) -> None:
    with pytest.raises(MeasureError):
        read_measurements([text], CLASSES)


@pytest.mark.parametrize(("damage", "ok"), [("10000", True), ("10001", False)])
def test_the_teammate_damage_is_at_most_ten_thousand(damage: str, ok: bool) -> None:
    lines = [death_line(damage=damage)]
    if ok:
        assert section(lines, "grenade_death")[0]["teammate_damage"] == float(damage)
    else:
        with pytest.raises(MeasureError):
            read_measurements(lines, CLASSES)


@pytest.mark.parametrize("name", ["grenade", "grenade_cancel", "grenade_death"])
def test_the_grenade_steps_name_a_throwable_without_a_class(name: str) -> None:
    text = f"{PREFIX} step map=m uid=2 name={name} weapon=weapon_frag_a status=ok reason=none tries=3 failed=0"
    (step,) = section([text], "steps")
    assert (step["name"], step["weapon"]) == (name, "weapon_frag_a")


def test_a_firearm_step_still_needs_a_class() -> None:
    text = f"{PREFIX} step map=m uid=2 name=rack weapon=weapon_frag_a status=ok reason=none tries=3 failed=0"
    with pytest.raises(MeasureError):
        read_measurements([text], CLASSES)


def test_the_grenade_sections_are_the_same_bytes_each_read() -> None:
    lines = [
        throw_line(weapon="weapon_smoke_a", cook="1.5"),
        throw_line(mode="underhand"),
        throw_line(cook="2", release="2.5"),
        cancel_line(input="reload"),
        cancel_line(weapon="weapon_fire_a"),
        death_line(weapon="weapon_fire_a", fire="1"),
        death_line(),
    ]
    first = to_json(read_measurements(lines, CLASSES))
    assert to_json(read_measurements(list(reversed(lines)), CLASSES)) == first
    assert to_json(read_measurements(lines, CLASSES)) == first


def test_the_grenade_values_are_golden_values() -> None:
    lines = [
        throw_line(cook="0", release="0.5", detonate="4.0", distance="950"),
        throw_line(cook="2", release="2.5", detonate="4.0"),
        cancel_line(),
        death_line(weapon="weapon_fire_a", fire="1"),
    ]
    values = flatten(read_measurements(lines, CLASSES))
    assert values["grenade.weapon_frag_a.overhand.0.0.distance"] == 950.0
    assert values["grenade.weapon_frag_a.overhand.2.0.from_pin"] == 4.0
    assert values["grenade.weapon_frag_a.overhand.2.0.from_release"] == 1.5
    assert values["grenade_fuse.weapon_frag_a.overhand.fuse_seconds"] == 4.0
    assert values["grenade_fuse.weapon_frag_a.overhand.fuse_start"] == "pin"
    assert values["grenade_cancel.weapon_frag_a.switch.kept"] == "yes"
    assert values["grenade_cancel.weapon_frag_a.switch.seconds"] == 0.8
    assert values["grenade_death.weapon_fire_a.fire"] == "yes"
    assert values["grenade_death.weapon_fire_a.from_pin"] == 4.0


def test_the_grenade_lines_of_the_fixture_log_read_into_the_grenade_sections() -> None:
    log = Path(__file__).parent.parent / "fixtures" / "puppet" / "measure_log.txt"
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    doc = read_measurements(log.read_text(encoding="utf-8").splitlines(), classes)
    assert doc["grenade_fuse"] == [
        {"weapon": "weapon_frag_a", "mode": "overhand", "fuse_seconds": 4.0, "fuse_start": "pin"}
    ]
    cancels = doc["grenade_cancel"]
    deaths = doc["grenade_death"]
    assert isinstance(cancels, list)
    assert isinstance(deaths, list)
    assert (cancels[0]["kept"], deaths[0]["dropped"]) == ("yes", "yes")
