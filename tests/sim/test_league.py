"""The level-1 league: opponent shares, prioritised draws, the pool size, the record and the memory check."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.league import (
    INITIAL_POLICY_NAME,
    SELF_PLAY,
    League,
    LeagueConfig,
    LeagueError,
    fits_budget,
    pool_memory_bytes,
    write_league,
)

N = 10_000


def _league(checkpoints: int = 3, *, history_rows: int = LeagueConfig.history_rows) -> League:
    league = League(LeagueConfig(history_rows=history_rows), seed=4)
    for i in range(checkpoints):
        league.add_checkpoint(f"c{i}")
    return league


def test_opponent_shares_follow_the_config() -> None:
    counts = _league().assign(N)
    past = sum(v for k, v in counts.items() if k.startswith("c") or k == INITIAL_POLICY_NAME)
    assert counts[SELF_PLAY] / N == pytest.approx(0.5, abs=0.02)
    assert past / N == pytest.approx(0.3, abs=0.02)
    assert counts[BENCHMARK_NAME] / N == pytest.approx(0.2, abs=0.02)


def test_past_share_plays_the_warm_start_without_checkpoints() -> None:
    counts = _league(checkpoints=0).assign(N)
    assert set(counts) == {SELF_PLAY, INITIAL_POLICY_NAME, BENCHMARK_NAME}
    assert counts[INITIAL_POLICY_NAME] / N == pytest.approx(0.3, abs=0.02)


def test_warm_start_stays_in_the_pool_after_the_checkpoints_roll_over() -> None:
    league = _league(checkpoints=20)
    assert INITIAL_POLICY_NAME in league.past_members
    assert league.assign(N)[INITIAL_POLICY_NAME] > 0
    assert len(league.past_members) == 9


def test_history_stays_pool_sized() -> None:
    league = _league(checkpoints=1, history_rows=5)
    for step in range(30):
        league.add_checkpoint(f"n{step}")
        league.record(step, {BENCHMARK_NAME: (1.0, 2), f"n{step}": (1.0, 2)})
    document = league.document()
    assert len(document["history"]) == 5
    members = {m for h in document["history"] for m in h["win_rate"]}
    assert members <= set(document["pool"])
    assert len(document["pool"]) == 10


def test_checkpoints_that_beat_the_policy_are_drawn_more() -> None:
    league = _league()
    league.record(1, {"c0": (9.0, 10), "c1": (5.0, 10), "c2": (1.0, 10)})
    counts = league.assign(N)
    assert counts["c2"] > counts["c1"] > counts["c0"] > 0


def test_equal_win_rates_give_equal_weights() -> None:
    weights = _league().weights()
    assert list(weights.values()) == [pytest.approx(1 / 4)] * 4


def test_pool_keeps_the_last_checkpoints_only() -> None:
    league = _league(checkpoints=10)
    assert league.checkpoints == tuple(f"c{i}" for i in range(2, 10))
    with pytest.raises(LeagueError):
        league.record(1, {"c0": (1.0, 2)})


def test_draws_repeat_for_the_same_seed_and_differ_between_seeds() -> None:
    assert _league().assign(500) == _league().assign(500)
    other = League(LeagueConfig(), seed=5)
    other.add_checkpoint("c0")
    assert [other.opponent(i) for i in range(50)] != [_league(1).opponent(i) for i in range(50)]


@pytest.mark.parametrize(
    "bad", [{"self_play": 0.5, "past": 0.5, "scripted": 0.5}, {"self_play": -0.1, "past": 0.6, "scripted": 0.5}]
)
def test_shares_must_sum_to_one_and_not_be_negative(bad: dict[str, Any]) -> None:
    with pytest.raises(LeagueError):
        LeagueConfig(**bad)


def test_record_rejects_impossible_scores() -> None:
    with pytest.raises(LeagueError):
        _league().record(1, {"c0": (11.0, 10)})


def test_memory_budget_counts_the_pool_and_both_live_copies() -> None:
    config = LeagueConfig()
    assert pool_memory_bytes(1000, config) == 11_000
    assert fits_budget(1000, config, budget=11_000)
    assert not fits_budget(1000, config, budget=10_999)


def test_document_is_the_same_bytes_and_keeps_the_history(tmp_path: Path) -> None:
    def build() -> bytes:
        league = _league()
        league.record(100, {BENCHMARK_NAME: (3.0, 10), "c1": (5.0, 10)})
        league.record(200, {"c1": (7.0, 10)})
        write_league(tmp_path / "exams" / "league.json", league)
        return (tmp_path / "exams" / "league.json").read_bytes()

    first = build()
    assert first == build()
    document = json.loads(first)
    assert document["schema"] == {"name": "league", "version": 1}
    assert [h["step"] for h in document["history"]] == [100, 200]
    assert document["history"][0]["win_rate"] == {"c1": 0.5, BENCHMARK_NAME: 0.3}


def test_a_checkpoint_that_leaves_the_pool_leaves_the_record() -> None:
    league = _league(checkpoints=8)
    league.record(1, {"c0": (1.0, 2), "c7": (1.0, 2)})
    league.add_checkpoint("c8")
    rates = league.document()["history"][0]["win_rate"]
    assert rates == {"c7": 0.5}
