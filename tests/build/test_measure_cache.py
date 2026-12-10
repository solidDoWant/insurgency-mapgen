"""The cache lines of an engine measurement run turn into the cache sections of the measurement document."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.golden import flatten
from mapgen.build.measure import STEP_NAMES, MeasureError, read_measurements, to_json

CLASSES = {"weapon_rifle_a": "rifle"}
PREFIX = "L 12/09/2026 - 22:00:00: mapgen_puppet measure"
FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
# The tries that the measurement plans: for each cause, the weapons and the distances from the cache.
PLAN: dict[str, dict[str, tuple[int, ...]]] = {
    "blast": {"weapon_m67": (100, 300, 600), "weapon_rpg7": (100, 300, 600)},
    "fire": {"weapon_molotov": (50, 200), "weapon_anm14": (50, 200)},
}


def cache_line(**changes: str) -> str:
    fields = {
        "map": "m",
        "uid": "2",
        "team": "attacker",
        "weapon": "weapon_m67",
        "cause": "blast",
        "distance": "100",
        "seconds": "2",
        "health": "200",
        "lost": "120",
        **changes,
    }
    return f"{PREFIX} cache " + " ".join(f"{key}={value}" for key, value in fields.items())


def read(lines: list[str]) -> dict[str, object]:
    return read_measurements(lines, CLASSES)


def test_a_cache_row_gives_the_median_loss_of_each_cause_weapon_and_distance() -> None:
    lines = [
        cache_line(lost="100"),
        cache_line(lost="140", seconds="3"),
        cache_line(lost="200"),
        cache_line(distance="300", lost="90"),
        cache_line(cause="fire", weapon="weapon_molotov", distance="50", seconds="15", lost="60"),
    ]
    assert read(lines)["cache"] == [
        {
            "team": "attacker",
            "cause": "blast",
            "weapon": "weapon_m67",
            "distance": 100.0,
            "tries": 3,
            "lost": 140.0,
            "destroyed": "mixed",
            "seconds": 3.0,
        },
        {
            "team": "attacker",
            "cause": "blast",
            "weapon": "weapon_m67",
            "distance": 300.0,
            "tries": 1,
            "lost": 90.0,
            "destroyed": "no",
            "seconds": 2.0,
        },
        {
            "team": "attacker",
            "cause": "fire",
            "weapon": "weapon_molotov",
            "distance": 50.0,
            "tries": 1,
            "lost": 60.0,
            "destroyed": "no",
            "seconds": 15.0,
        },
    ]


@pytest.mark.parametrize(("losses", "destroyed"), [(("200", "200"), "yes"), (("199", "199"), "no")])
def test_a_cache_is_destroyed_only_when_it_lost_all_its_health(losses: tuple[str, ...], destroyed: str) -> None:
    rows = read([cache_line(lost=lost) for lost in losses])["cache"]
    assert isinstance(rows, list)
    assert rows[0]["destroyed"] == destroyed


def test_the_cache_health_is_the_median_starting_health_over_every_try() -> None:
    lines = [cache_line(health="200"), cache_line(health="200", distance="300"), cache_line(health="250", lost="0")]
    assert read(lines)["cache_health"] == {"value": 200.0, "tries": 3}


def test_a_run_without_cache_lines_has_no_cache_health() -> None:
    document = read([])
    assert document["cache"] == []
    assert document["cache_health"] is None


@pytest.mark.parametrize(
    "changes",
    [
        {"team": "security"},
        {"cause": "melee"},
        # Only the defending side has caches, and bullets do no damage to one.
        {"team": "defender"},
        {"cause": "bullet"},
        {"weapon": ""},
        {"distance": "-1"},
        {"distance": "32769"},
        {"distance": "nan"},
        {"seconds": "0"},
        {"seconds": "601"},
        {"health": "0"},
        {"health": "100001"},
        {"lost": "-1"},
        {"lost": "201"},
        {"lost": "x"},
    ],
)
def test_a_cache_line_out_of_its_bounds_stops_the_read(changes: dict[str, str]) -> None:
    with pytest.raises(MeasureError):
        read([cache_line(**changes)])


@pytest.mark.parametrize(
    "changes", [{"distance": "0"}, {"distance": "32768"}, {"seconds": "600"}, {"health": "100000"}, {"lost": "200"}]
)
def test_a_cache_line_at_the_edge_of_its_bounds_is_read(changes: dict[str, str]) -> None:
    rows = read([cache_line(**changes)])["cache"]
    assert isinstance(rows, list)
    assert len(rows) == 1


def test_a_cache_line_without_a_field_stops_the_read() -> None:
    with pytest.raises(MeasureError):
        read([cache_line().replace(" seconds=2", "")])


def test_cache_lines_give_the_same_bytes_in_any_order() -> None:
    lines = [
        cache_line(weapon="weapon_rpg7", distance="600", lost="10"),
        cache_line(distance="300", lost="50"),
        cache_line(cause="fire", weapon="weapon_anm14", distance="50", lost="70"),
    ]
    assert to_json(read(lines)) == to_json(read(lines[::-1]))
    assert to_json(read(lines)) == to_json(read(lines))


def test_cache_is_a_step_of_the_measurement_run() -> None:
    assert "cache" in STEP_NAMES


def test_the_cache_values_flatten_to_golden_names() -> None:
    lines = [cache_line(weapon="weapon_rpg7", distance="300", lost="200")]
    values = flatten(read(lines))
    assert values["cache_health"] == 200.0
    assert values["cache.attacker.blast.weapon_rpg7.300.0.lost"] == 200.0
    assert values["cache.attacker.blast.weapon_rpg7.300.0.destroyed"] == "yes"


def test_the_fixture_log_gives_the_cache_rows() -> None:
    lines = (FIXTURES / "puppet" / "measure_log.txt").read_text(encoding="utf-8").splitlines()
    classes = {"weapon_rifle_a": "rifle", "weapon_shotgun_a": "shotgun", "weapon_lmg_a": "lmg"}
    document = read_measurements(lines, classes)
    cache = document["cache"]
    assert isinstance(cache, list)
    assert [(row["team"], row["cause"], row["weapon"], row["destroyed"]) for row in cache] == [
        ("attacker", "blast", "weapon_m67", "yes"),
        ("attacker", "fire", "weapon_molotov", "no"),
    ]
    assert document["cache_health"] == {"value": 200.0, "tries": 2}


def test_the_golden_file_lists_every_planned_cache_value_of_the_attackers_only() -> None:
    golden = json.loads((FIXTURES / "engine_golden.json").read_text(encoding="utf-8"))
    entries = {entry["name"]: entry for entry in golden["values"]}
    assert "cache_health" in entries
    planned = {
        f"cache.attacker.{cause}.{weapon}.{float(distance)}.{quantity}"
        for cause, weapons in PLAN.items()
        for weapon, distances in weapons.items()
        for distance in distances
        for quantity in ("lost", "destroyed")
    }
    assert {name for name in entries if name.startswith("cache.")} == planned
