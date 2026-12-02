"""The stuck-rate gate, on summaries built in code and on the operator's baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.build.gate import GateError, check
from mapgen.cli import _loop_gate

EXPECTED = Path(__file__).parents[1] / "corpus" / "expected.json"


def baselines() -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = json.loads(EXPECTED.read_text())["stuck_baselines"]
    return found


def summary(rounds: list[tuple[int, float, int]], timescale: int = 4, bots: int = 12) -> dict[str, object]:
    """Rounds as ``(stuck count, game minutes, kills)``; the count is both events and episodes."""
    return {
        "timescale": timescale,
        "rounds": [
            {"stuck_events": s, "stuck_episodes": s, "minutes": m, "kills": k, "bots": bots} for s, m, k in rounds
        ],
    }


def test_operator_baselines_give_the_operators_median_and_limit() -> None:
    result = check(summary([(0, 15, 1)] * 3), baselines())
    assert result.baseline_median == pytest.approx(7 / (12 * 45), abs=0.0005)
    assert result.limit == 0.2


def test_one_round_over_the_limit_passes_when_the_pooled_rate_is_under_it() -> None:
    # Round one alone: 60 / (12 x 15) = 0.33; pooled: 60 / (12 x 45) = 0.11.
    result = check(summary([(60, 15, 3), (0, 15, 3), (0, 15, 3)]), baselines())
    assert result.passed
    assert result.rate == pytest.approx(60 / (12 * 45))


def test_pooled_rate_over_the_limit_fails() -> None:
    assert not check(summary([(100, 15, 3), (100, 15, 3), (100, 15, 3)]), baselines()).passed


def test_rate_exactly_at_the_limit_passes_and_just_over_fails() -> None:
    at = check(summary([(36, 15, 1)] * 3), baselines())  # 108 / (12 x 45) = 0.2
    over = check(summary([(36, 15, 1), (36, 15, 1), (37, 15, 1)]), baselines())
    assert at.passed
    assert not over.passed


def test_a_round_that_ended_early_counts_its_actual_minutes() -> None:
    # 12 stuck over 12 x 6 bot-minutes = 0.1667, not 12 / (12 x 15).
    assert check(summary([(12, 6, 1)] * 3), baselines()).rate == pytest.approx(36 / (12 * 18))


def test_limit_has_a_floor_of_two_tenths() -> None:
    low = [{**b, "stuck_events": 0, "stuck_episodes": 0} for b in baselines()]
    assert check(summary([(0, 15, 1)] * 3), low).limit == 0.2


def test_limit_is_twice_the_median_above_the_floor() -> None:
    high = [
        {**b, "stuck_events": 216, "stuck_episodes": 216} for b in baselines()
    ]  # 216 / (12 x 45) = 0.4 on ministry only
    result = check(summary([(0, 15, 1)] * 3), [high[0], high[0], high[0]])
    assert result.limit == pytest.approx(0.8, abs=0.01)


def test_different_time_scales_are_refused() -> None:
    with pytest.raises(GateError, match="time scale"):
        check(summary([(0, 15, 1)] * 3, timescale=1), baselines())


@pytest.mark.parametrize("count", [1, 2])
def test_a_summary_with_fewer_than_three_rounds_is_refused(count: int) -> None:
    with pytest.raises(GateError, match="--rounds 3"):
        check(summary([(0, 15, 1)] * count), baselines())


def test_a_summary_without_rounds_is_refused() -> None:
    with pytest.raises(GateError):
        check({"timescale": 4, "rounds": []}, baselines())


def test_baselines_pooled_rates_match_their_totals() -> None:
    for entry in baselines():
        assert entry["timescale"] == 4
        assert entry["round_count"] == len(entry["rounds"])
        assert entry["stuck_events"] == sum(r["stuck_events"] for r in entry["rounds"])


def test_rounds_with_no_kills_fail_even_under_the_stuck_limit() -> None:
    result = check(summary([(0, 15, 0), (0, 15, 0), (0, 15, 0)]), baselines())
    assert result.rate <= result.limit
    assert not result.passed


def test_a_single_kill_in_any_round_passes_under_the_stuck_limit() -> None:
    assert check(summary([(0, 15, 0), (0, 15, 1), (0, 15, 0)]), baselines()).passed


def test_loop_gate_step_says_no_kills_were_logged(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    summary_path = tmp_path / "summary.json"
    summary_path.write_text(json.dumps(summary([(0, 15, 0)] * 3)))
    assert _loop_gate(summary_path, EXPECTED) == 1
    assert "no kills were logged" in capsys.readouterr().err


def test_operator_baselines_make_the_gate_compare_episodes() -> None:
    rounds = [
        {"stuck_events": 90, "stuck_episodes": 3, "minutes": 15, "kills": 1, "bots": 12},
    ] * 3
    result = check({"timescale": 4, "rounds": rounds}, baselines())
    # Episodes, not the 90 log lines per round, set both sides of the comparison.
    assert result.rate == pytest.approx(9 / (12 * 45))
    assert result.baseline_median == pytest.approx(
        sorted(b["stuck_episodes"] / (b["bots"] * b["game_minutes"]) for b in baselines())[1]
    )
