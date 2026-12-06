"""An Elo pool of frozen checkpoints and the fit of their ratings from match results.

The pool holds frozen players: past checkpoints and the scripted benchmark. The benchmark is anchored
at `BENCHMARK_RATING`, so every other rating reads as a distance from it. `play_round` plays a fixed
number of games for each pair through a caller-supplied `play(a, b, game)` that returns the score of
`a` (1 win, 0.5 draw, 0 loss), so the same pool, players and seed give the same results.

`fit_ratings` fits a Bradley-Terry model to the totals by the minorisation-maximisation iteration
(Hunter 2004) with a fixed stopping rule. Each player also gets `PRIOR_GAMES` drawn games against the
anchor, which keeps the fit finite for a player that won or lost every game. Ratings use the Elo scale:
a gap of 400 points means the stronger player wins 10 games in 11.
"""

from __future__ import annotations

import itertools
import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

from mapgen.analyze.output import dumps

BENCHMARK_NAME: Final = "scripted_benchmark"
BENCHMARK_RATING: Final = 1000.0
PRIOR_GAMES: Final = 0.5
MAX_ITERATIONS: Final = 100_000
TOLERANCE: Final = 1e-13
SCHEMA_VERSION: Final = 1

PlayFn = Callable[[str, str, int], float]


class EloError(ValueError):
    """A pool or a result that cannot be rated."""


@dataclass(frozen=True)
class MatchResult:
    """`games` games between `a` and `b`; `score_a` is the points of `a` (a win is 1, a draw 0.5)."""

    a: str
    b: str
    games: int
    score_a: float

    def __post_init__(self) -> None:
        if self.a == self.b:
            raise EloError(f"a player cannot play itself: {self.a!r}")
        if self.games < 1 or not 0.0 <= self.score_a <= self.games:
            raise EloError(f"score {self.score_a} is not possible in {self.games} games")


def expected_score(rating_a: float, rating_b: float) -> float:
    """The expected score of a player rated `rating_a` against one rated `rating_b`."""
    return float(1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0)))


def fit_ratings(results: Iterable[MatchResult]) -> dict[str, float]:
    """The rating of every player in `results`, with the benchmark fixed at `BENCHMARK_RATING`."""
    wins: dict[str, float] = defaultdict(float)
    games: dict[tuple[str, str], float] = defaultdict(float)
    players: set[str] = {BENCHMARK_NAME}
    for r in results:
        players.update((r.a, r.b))
        wins[r.a] += r.score_a
        wins[r.b] += r.games - r.score_a
        games[(min(r.a, r.b), max(r.a, r.b))] += r.games
    for p in players - {BENCHMARK_NAME}:
        wins[p] += PRIOR_GAMES / 2
        wins[BENCHMARK_NAME] += PRIOR_GAMES / 2
        games[(min(p, BENCHMARK_NAME), max(p, BENCHMARK_NAME))] += PRIOR_GAMES
    order = sorted(players)
    opponents: dict[str, list[tuple[str, float]]] = {p: [] for p in order}
    for (x, y), n in sorted(games.items()):
        opponents[x].append((y, n))
        opponents[y].append((x, n))
    strength = dict.fromkeys(order, 1.0)
    for _ in range(MAX_ITERATIONS):
        new: dict[str, float] = {}
        for p in order:
            new[p] = wins[p] / sum(n / (strength[p] + strength[q]) for q, n in opponents[p])
        scale = new[BENCHMARK_NAME]
        new = {p: v / scale for p, v in new.items()}
        change = max(abs(math.log(new[p] / strength[p])) for p in order)
        strength = new
        if change < TOLERANCE:
            break
    return {p: BENCHMARK_RATING + 400.0 * math.log10(strength[p]) for p in order}


class EloPool:
    """Frozen players and the results of the games between them."""

    def __init__(self, seed: int = 0) -> None:
        self._players: list[str] = [BENCHMARK_NAME]
        self._results: list[MatchResult] = []
        self._seed = seed

    @property
    def players(self) -> tuple[str, ...]:
        return tuple(self._players)

    @property
    def results(self) -> tuple[MatchResult, ...]:
        return tuple(self._results)

    def add(self, name: str) -> None:
        """Freeze a checkpoint into the pool."""
        if name in self._players:
            raise EloError(f"{name!r} is already in the pool")
        self._players.append(name)

    def record(self, result: MatchResult) -> None:
        for name in (result.a, result.b):
            if name not in self._players:
                raise EloError(f"{name!r} is not in the pool")
        self._results.append(result)

    def play_round(self, play: PlayFn, games: int, pairs: Sequence[tuple[str, str]] | None = None) -> None:
        """Play `games` games for each pair (default: every pair), asking `play(a, b, game)` for the score.

        `game` is a seed that is the same for the same pair and game number, so a rerun repeats the games.
        """
        for a, b in pairs if pairs is not None else itertools.combinations(sorted(self._players), 2):
            rng = random.Random(f"{self._seed}:{a}:{b}")
            score = sum(play(a, b, rng.randrange(2**31)) for _ in range(games))
            self.record(MatchResult(a, b, games, score))

    def ratings(self) -> dict[str, float]:
        return fit_ratings(self._results)


def exam_document(
    checkpoint: str, stage: str, summary: str, scores: Mapping[str, float], ratings: Mapping[str, float]
) -> dict[str, object]:
    """The exam result the dashboard reads: the checkpoint's own rating plus the pool's ratings."""
    return {
        "schema": {"name": "exam", "version": SCHEMA_VERSION},
        "checkpoint": checkpoint,
        "stage": stage,
        "summary": summary,
        "scores": dict(scores),
        "elo": {name: round(value, 1) for name, value in sorted(ratings.items())},
    }


def write_exam(path: Path, document: Mapping[str, object]) -> None:
    """Write an exam result to `exams/<name>.json` as deterministic JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(document))
