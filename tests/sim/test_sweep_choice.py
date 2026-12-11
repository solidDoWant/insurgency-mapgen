from __future__ import annotations

from typing import Any

import pytest

from mapgen.sim.sweep_choice import choose, comparisons


def _t(number: int, score: float, half: float = 0.05, **settings: Any) -> dict[str, Any]:
    return {
        "number": number,
        "status": "done",
        "score": score,
        "seed_spread": [score - half, score + half],
        "settings": settings,
    }


def test_a_larger_model_inside_the_band_loses_to_the_smaller_one() -> None:
    trials = [_t(0, 0.80, hidden=64), _t(1, 0.84, hidden=128)]
    assert choose(trials)["top"] == 1
    assert choose(trials)["chosen"] == 0


def test_a_larger_model_beyond_the_band_is_chosen() -> None:
    trials = [_t(0, 0.80, hidden=64), _t(1, 0.8501, hidden=128)]
    assert choose(trials)["chosen"] == 1


def test_a_score_exactly_one_band_below_the_top_is_a_tie() -> None:
    assert choose([_t(0, 0.80, hidden=64), _t(1, 0.85, hidden=128)])["chosen"] == 0


def test_the_encoder_is_a_size_setting() -> None:
    trials = [_t(0, 0.80, ring_encoder="concat"), _t(1, 0.82, ring_encoder="conv")]
    assert choose(trials)["chosen"] == 0


def test_the_smallest_within_the_band_wins_over_a_middle_one() -> None:
    trials = [_t(0, 0.80, hidden=64), _t(1, 0.82, hidden=128), _t(2, 0.84, hidden=256)]
    assert choose(trials)["chosen"] == 0


def test_equal_size_trials_inside_the_band_pick_the_higher_score() -> None:
    trials = [_t(0, 0.80, hidden=64), _t(1, 0.83, hidden=64), _t(2, 0.84, hidden=128)]
    assert choose(trials)["chosen"] == 1


def test_wider_and_deeper_without_an_order_falls_back_to_the_top_trial() -> None:
    trials = [_t(0, 0.80, hidden=128, depth=2), _t(1, 0.82, hidden=64, depth=3)]
    result = choose(trials)
    assert result["chosen"] == 1
    assert "no single smallest size" in result["reason"]


def test_only_finished_trials_count() -> None:
    pruned = {**_t(0, 0.99, hidden=64), "status": "pruned"}
    assert choose([pruned, _t(1, 0.5, hidden=128)])["chosen"] == 1
    assert choose([pruned])["chosen"] is None


def test_the_comparison_says_tie_or_which_size_won() -> None:
    trials = [_t(0, 0.80, hidden=64), _t(1, 0.84, hidden=128), _t(2, 0.95, hidden=256)]
    found = comparisons(trials)
    assert [(c["larger"]["value"], c["outcome"]) for c in found] == [(128, "tie"), (256, "larger won")]
    assert found[0]["smaller"]["score"] == 0.80
    assert found[0]["larger"]["noise"] == pytest.approx(0.05)


def test_a_smaller_value_that_scores_higher_beyond_the_band_is_reported() -> None:
    found = comparisons([_t(0, 0.9, depth=2), _t(1, 0.5, depth=3)])
    assert found[0]["outcome"] == "smaller won"
