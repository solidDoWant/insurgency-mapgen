"""The Elo pool: ratings follow known win rates, the benchmark stays anchored, output is repeatable."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from mapgen.report.dashboard import _read_exams
from mapgen.sim.elo import (
    BENCHMARK_NAME,
    BENCHMARK_RATING,
    EloError,
    EloPool,
    MatchResult,
    exam_document,
    expected_score,
    fit_ratings,
    write_exam,
)

TRUE = {BENCHMARK_NAME: 1000.0, "ckpt-a": 1150.0, "ckpt-b": 1400.0, "ckpt-c": 900.0}
TOLERANCE = 40.0


def _pool(seed: int = 3) -> EloPool:
    pool = EloPool(seed=seed)
    for name in ("ckpt-a", "ckpt-b", "ckpt-c"):
        pool.add(name)

    def play(a: str, b: str, game: int) -> float:
        return 1.0 if random.Random(game).random() < expected_score(TRUE[a], TRUE[b]) else 0.0

    pool.play_round(play, games=400)
    return pool


def test_ratings_follow_known_win_rates_within_tolerance() -> None:
    ratings = _pool().ratings()
    assert ratings[BENCHMARK_NAME] == BENCHMARK_RATING
    assert sorted(ratings, key=ratings.__getitem__) == ["ckpt-c", BENCHMARK_NAME, "ckpt-a", "ckpt-b"]
    for name, rating in TRUE.items():
        assert abs(rating - ratings[name]) < TOLERANCE


def test_fit_is_exact_for_a_known_win_rate() -> None:
    # 10 wins in 11 games is a 400-point gap.
    ratings = fit_ratings([MatchResult("x", BENCHMARK_NAME, 1100, 1000.0)])
    assert ratings["x"] == pytest.approx(1400.0, abs=3.0)


def test_player_that_won_every_game_gets_a_finite_rating() -> None:
    ratings = fit_ratings([MatchResult("x", BENCHMARK_NAME, 20, 20.0)])
    assert BENCHMARK_RATING < ratings["x"] < 5000.0


def test_same_inputs_give_the_same_bytes(tmp_path: Path) -> None:
    def write(name: str) -> bytes:
        path = tmp_path / name / "exams" / "e.json"
        write_exam(path, exam_document("ckpt-a", "L1", "ok", {"win_rate": 0.5}, _pool().ratings()))
        return path.read_bytes()

    assert write("one") == write("two")


def test_exam_rating_is_read_by_the_dashboard(tmp_path: Path) -> None:
    ratings = _pool().ratings()
    write_exam(tmp_path / "exams" / "e.json", exam_document("ckpt-a", "L1", "ok", {"win_rate": 0.5}, ratings))
    exams = _read_exams(tmp_path)
    assert dict(exams[0]["elo"])[BENCHMARK_NAME] == "1000"
    assert json.loads((tmp_path / "exams" / "e.json").read_text())["schema"]["version"] == 1


def test_impossible_results_are_refused() -> None:
    with pytest.raises(EloError):
        MatchResult("a", "b", 10, 11.0)
    with pytest.raises(EloError):
        EloPool().record(MatchResult("a", BENCHMARK_NAME, 1, 1.0))
