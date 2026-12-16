"""The training opponents of a level-1 stage: a league of the current policy, past checkpoints and the benchmark.

Each training episode draws one opponent. `self_play` of the episodes play the current policy, `past` play the warm
start or one of the last `pool_size` checkpoints of the stage, and `scripted` play the frozen scripted benchmark. The
warm start and the benchmark stay in the pool for the whole stage. A past opponent is drawn with a weight that grows
as the current policy beats it less (prioritised fictitious self-play): `(1 - win_rate) ** pfsp_power`, plus a small
floor so none is ever dropped. A checkpoint that has not been played yet counts as an even match. With no checkpoint
yet, the `past` share plays the warm start.

The league only picks who plays. Every side learns from its own outcomes, and the exam (`mapgen.sim.level1exam`) does
not read the league. A draw is a function of the seed, the episode number and the results recorded so far (they set
the weights), so a rerun that records the same results repeats the draws. `League.document` is the run-folder record
of the win rate against each pool member over time, which shows cycling.
"""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final

from mapgen.analyze.output import dumps
from mapgen.sim.elo import BENCHMARK_NAME

SELF_PLAY: Final = "latest"
INITIAL_POLICY_NAME: Final = "initial_policy"
SCHEMA_VERSION: Final = 1
FLOOR: Final = 0.05
# The 4090 has 24 GiB; the league may use at most this much of it for the parameters of the pool.
GPU_POOL_BUDGET_BYTES: Final = 2 * 1024**3


class LeagueError(ValueError):
    """A league configuration or result that cannot be used."""


@dataclass(frozen=True)
class LeagueConfig:
    """The opponent shares (they sum to 1), the pool size and the prioritisation power."""

    self_play: float = 0.5
    past: float = 0.3
    scripted: float = 0.2
    pool_size: int = 8
    pfsp_power: float = 2.0
    history_rows: int = 200

    def __post_init__(self) -> None:
        shares = (self.self_play, self.past, self.scripted)
        if any(s < 0.0 for s in shares) or abs(sum(shares) - 1.0) > 1e-9:
            raise LeagueError(f"the shares must be 0 or more and sum to 1, not {shares}")
        if self.pool_size < 1 or self.pfsp_power < 0.0 or self.history_rows < 1:
            raise LeagueError("pool_size and history_rows must be at least 1 and pfsp_power 0 or more")


def pool_memory_bytes(param_bytes: int, config: LeagueConfig) -> int:
    """The GPU bytes of the pool's parameters: warm start, checkpoints, the latest and the learner's copy."""
    return param_bytes * (config.pool_size + 3)


def fits_budget(param_bytes: int, config: LeagueConfig, budget: int = GPU_POOL_BUDGET_BYTES) -> bool:
    return pool_memory_bytes(param_bytes, config) <= budget


class League:
    """The pool of one stage and the record of how the current policy fares against each member."""

    def __init__(self, config: LeagueConfig | None = None, seed: int = 0) -> None:
        self.config = config or LeagueConfig()
        self.seed = seed
        self._checkpoints: list[str] = []
        self._stats: dict[str, tuple[float, int]] = {}
        self._history: list[dict[str, Any]] = []

    @property
    def checkpoints(self) -> tuple[str, ...]:
        return tuple(self._checkpoints)

    @property
    def past_members(self) -> tuple[str, ...]:
        """The warm start (fixed) and the checkpoints."""
        return (INITIAL_POLICY_NAME, *self._checkpoints)

    def add_checkpoint(self, name: str) -> None:
        """Add a checkpoint; the oldest leaves when the pool is full."""
        if name in (SELF_PLAY, BENCHMARK_NAME, INITIAL_POLICY_NAME) or name in self._checkpoints:
            raise LeagueError(f"{name!r} cannot join the pool")
        self._checkpoints.append(name)
        while len(self._checkpoints) > self.config.pool_size:
            dropped = self._checkpoints.pop(0)
            self._stats.pop(dropped, None)
            for row in self._history:
                row["win_rate"].pop(dropped, None)
        self._history = [row for row in self._history if row["win_rate"]]

    def win_rate(self, member: str) -> float:
        """The current policy's win rate against a member; 0.5 before any game."""
        score, games = self._stats.get(member, (0.0, 0))
        return score / games if games else 0.5

    def record(self, step: int, results: Mapping[str, tuple[float, int]]) -> None:
        """Record `(score, games)` of the current policy against each member at a training step."""
        row: dict[str, float] = {}
        for member, (score, games) in sorted(results.items()):
            if member not in (BENCHMARK_NAME, INITIAL_POLICY_NAME) and member not in self._checkpoints:
                raise LeagueError(f"{member!r} is not in the pool")
            if games < 1 or not 0.0 <= score <= games:
                raise LeagueError(f"score {score} is not possible in {games} games")
            old_score, old_games = self._stats.get(member, (0.0, 0))
            self._stats[member] = (old_score + score, old_games + games)
            row[member] = round(score / games, 6)
        self._history.append({"step": step, "win_rate": row})
        del self._history[: -self.config.history_rows]

    def weights(self) -> dict[str, float]:
        """The chance of the warm start and each checkpoint, given that a past opponent is drawn."""
        raw = {c: (1.0 - self.win_rate(c)) ** self.config.pfsp_power + FLOOR for c in self.past_members}
        total = sum(raw.values())
        return {c: v / total for c, v in raw.items()}

    def opponent(self, episode: int) -> str:
        """The opponent of an episode: `latest`, a checkpoint name or the benchmark name."""
        rng = random.Random(f"{self.seed}:{episode}")
        cfg = self.config
        draw = rng.random()
        if draw < cfg.self_play:
            return SELF_PLAY
        if draw < cfg.self_play + cfg.past or cfg.scripted == 0.0:
            weights = self.weights()
            names = sorted(weights)
            return rng.choices(names, [weights[n] for n in names])[0]
        return BENCHMARK_NAME

    def assign(self, episodes: int, first: int = 0) -> Counter[str]:
        """How many of `episodes` episodes, from number `first`, each opponent plays."""
        return Counter(self.opponent(first + i) for i in range(episodes))

    def state(self) -> dict[str, Any]:
        """The pool and the record, as plain data that `restore` reads back."""
        return {
            "checkpoints": list(self._checkpoints),
            "stats": {name: [score, games] for name, (score, games) in sorted(self._stats.items())},
            "history": self._history,
        }

    def restore(self, state: Mapping[str, Any]) -> None:
        """Replace the pool and the record with those of `state` (from `state()`)."""
        self._checkpoints = [str(n) for n in state["checkpoints"]]
        self._stats = {str(n): (float(v[0]), int(v[1])) for n, v in state["stats"].items()}
        self._history = [dict(row) for row in state["history"]]

    def document(self) -> dict[str, Any]:
        cfg = self.config
        return {
            "schema": {"name": "league", "version": SCHEMA_VERSION},
            "shares": {"self_play": cfg.self_play, "past": cfg.past, "scripted": cfg.scripted},
            "pool_size": cfg.pool_size,
            "pool": [BENCHMARK_NAME, *self.past_members],
            "history": self._history,
        }


def write_league(path: Path, league: League) -> None:
    """Write `exams/league.json` (or any path) as deterministic JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(dumps(league.document()))
