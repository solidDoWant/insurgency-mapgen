"""The bot speed report: which sample pairs count and how the numbers are summarised."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mapgen.build.bot_speeds import MAX_GAP, MIN_GAP, measure, render, round_speeds, summarise


def row(uid: int, t: float, x: float, team: int = 3) -> dict[str, object]:
    return {"uid": uid, "team": team, "t": t, "x": x, "y": 0, "z": 0}


def test_speed_is_distance_over_time() -> None:
    assert round_speeds([row(1, 5.0, 0), row(1, 10.0, 500)], {}, 288.0) == [100.0]


def test_only_insurgents_count() -> None:
    assert round_speeds([row(1, 5.0, 0, team=2), row(1, 10.0, 500, team=2)], {}, 288.0) == []


@pytest.mark.parametrize(
    ("gap", "kept"), [(MIN_GAP - 0.01, False), (MIN_GAP, True), (MAX_GAP, True), (MAX_GAP + 0.01, False)]
)
def test_pairs_outside_the_sample_spacing_are_left_out(gap: float, kept: bool) -> None:
    assert bool(round_speeds([row(1, 5.0, 0), row(1, 5.0 + gap, 10)], {}, 288.0)) is kept


def test_a_pair_across_a_death_is_left_out() -> None:
    rows = [row(1, 5.0, 0), row(1, 10.0, 100), row(1, 15.0, 200)]
    assert round_speeds(rows, {1: [7.0]}, 288.0) == [20.0]  # only the pair after the death
    assert round_speeds(rows, {2: [7.0]}, 288.0) == [20.0, 20.0]


def test_a_pair_faster_than_the_limit_is_left_out() -> None:
    rows = [row(1, 5.0, 0), row(1, 10.0, 1440), row(1, 15.0, 2880)]
    assert round_speeds(rows, {}, 288.0) == [288.0, 288.0]
    assert round_speeds([row(1, 5.0, 0), row(1, 10.0, 1445)], {}, 288.0) == []


def test_summary_separates_still_from_moving() -> None:
    summary = summarise([0.0, 30.0, 40.0, 100.0])
    assert summary["pairs"] == 4
    assert summary["still_share"] == 0.5
    assert summary["moving_pairs"] == 2
    assert summary["moving_quantiles"]["p50"] == 70.0  # ty: ignore[not-subscriptable]


def test_measure_is_byte_identical_and_versioned(tmp_path: Path) -> None:
    run = tmp_path / "a_map" / "run1"
    run.mkdir(parents=True)
    rows = [row(1, 5.0, 0), row(1, 10.0, 500), row(1, 15.0, 500)]
    (run / "telemetry-1.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    first, second = render(measure(tmp_path)), render(measure(tmp_path))
    assert first == second
    document = json.loads(first)
    assert document["schema"] == {"name": "bot-speeds", "version": 1}
    assert document["maps"]["a_map"]["pairs"] == 2
    assert document["maps"]["a_map"]["still_share"] == 0.5
