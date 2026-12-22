"""Comparing measured fire cycles and magazine capacities with a theater report."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.theater_compare import TICK_SECONDS, compare, failure_lines, main, to_json

# Today's measured values: weapon -> (cycle seconds, magazine).
MEASURED = {
    "weapon_m4a1": (0.0937, 30),
    "weapon_m249": (0.0781, 200),
    "weapon_ump45": (0.1093, 25),
    "weapon_m590": (0.9201, 8),
    "weapon_m40a1": (1.7677, 5),
}
# A synthetic theater: rounds per minute (None: the theater sets none) and rounds per magazine.
THEATER = {
    "weapon_m4a1": (740, 30),
    "weapon_m249": (775, 200),
    "weapon_ump45": (600, 25),
    "weapon_m590": (None, 8),
    "weapon_m40a1": (None, 5),
}


def _theater(overrides: dict[str, tuple[int | None, int]] | None = None) -> dict[str, object]:
    weapons = []
    for name, (rpm, rounds) in {**THEATER, **(overrides or {})}.items():
        values: dict[str, object] = {"ammo_clip/clip_max_rounds": {"file": "f", "key": "k", "value": rounds}}
        if rpm is not None:
            values["rounds_per_minute"] = {"file": "f", "key": "k", "value": rpm}
        weapons.append({"name": name, "values": values})
    return {"schema_version": 1, "records": {"weapons": weapons}}


def _measure(cycles: dict[str, float] | None = None, magazines: dict[str, int] | None = None) -> dict[str, object]:
    fire = [
        {
            "weapon": name,
            "cycle_seconds": (cycles or {}).get(name, cycle),
            "magazine": (magazines or {}).get(name, magazine),
        }
        for name, (cycle, magazine) in MEASURED.items()
    ]
    return {"fire": fire}


def test_matching_values_pass_and_weapons_without_a_rate_are_compared_on_capacity_only() -> None:
    report = compare(_theater(), _measure())
    assert report["pass"] is True
    rows = report["rows"]
    assert isinstance(rows, list)
    assert [(r["weapon"], r["quantity"]) for r in rows if r["weapon"] == "weapon_m590"] == [
        ("weapon_m590", "magazine_capacity")
    ]
    assert len(rows) == 8


def test_cycle_off_by_more_than_one_tick_fails_and_names_both_values() -> None:
    # 740 rpm is 0.081081 s; one tick more than that (plus a little) is out.
    measured = 60 / 740 + TICK_SECONDS + 0.001
    report = compare(_theater(), _measure(cycles={"weapon_m4a1": measured}))
    assert report["pass"] is False
    (line,) = failure_lines(report)
    assert all(part in line for part in ("weapon_m4a1", "0.081081", str(measured)))


def test_cycle_exactly_one_tick_off_passes() -> None:
    report = compare(_theater({"weapon_m4a1": (960, 30)}), _measure(cycles={"weapon_m4a1": 0.0625 + TICK_SECONDS}))
    rows = [r for r in report["rows"] if r["weapon"] == "weapon_m4a1" and r["quantity"] == "fire_cycle_seconds"]  # ty: ignore[not-iterable]
    assert rows[0]["result"] == "ok"


def test_capacity_off_by_one_fails_and_names_both_values() -> None:
    report = compare(_theater(), _measure(magazines={"weapon_m249": 199}))
    assert report["pass"] is False
    (line,) = failure_lines(report)
    assert all(part in line for part in ("weapon_m249", "theater 200.0", "measured 199.0"))


def test_a_weapon_missing_from_the_theater_is_not_compared() -> None:
    theater = _theater()
    theater["records"]["weapons"] = theater["records"]["weapons"][:1]  # ty: ignore[invalid-assignment]
    assert len(compare(theater, _measure())["rows"]) == 2  # ty: ignore[invalid-argument-type]


def test_output_is_identical_across_runs(tmp_path: Path) -> None:
    assert to_json(compare(_theater(), _measure())) == to_json(compare(_theater(), _measure()))


def test_main_exit_code_follows_the_comparison(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    theater = tmp_path / "theater.json"
    theater.write_text(json.dumps(_theater()))
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text(json.dumps(_measure()))
    bad.write_text(json.dumps(_measure(magazines={"weapon_ump45": 30})))
    assert main([str(good), str(theater)]) == 0
    assert main([str(bad), str(theater)]) == 1
    assert "weapon_ump45" in capsys.readouterr().out
