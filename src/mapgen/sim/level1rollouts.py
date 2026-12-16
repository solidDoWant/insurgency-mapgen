"""The games of a level-1 training iteration, played by `spawn` worker processes.

The pool is the one the team exam uses (`level1team.start_pool`): each worker is started once with the regions, the
config and the network (`level1team.Shipped`) and keeps its own explosive tables. What changes between iterations is
the weights. The parent writes the learner's weights of an iteration, and each frozen opponent's weights once, to
files in a private folder; a job names the files, and a worker reads each file once and keeps it. So the weights
reach a worker once per iteration, not once per game, and a worker never holds more than the learner of the
iteration, the warm start and the checkpoints.

A game is played exactly as the serial trainer plays it (`play_recorded` with a `Sampler` on the game's own key),
so its rollout, rewards and scores are the serial ones whatever the number of workers; the parent takes the games
back in the serial order.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import Future
from pathlib import Path
from typing import Any, NamedTuple

import jax
import numpy as np

from mapgen.sim import level1exam
from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.league import INITIAL_POLICY_NAME, SELF_PLAY
from mapgen.sim.level1concentration import Concentration
from mapgen.sim.level1env import Level1Env, Level1Episode
from mapgen.sim.level1exam import Task
from mapgen.sim.level1league import Pair
from mapgen.sim.level1team import Progress, _worker, collect, start_pool


class GameJob(NamedTuple):
    """One game of a pair. `learner` and `other` are weight files (`other` None for the scripted benchmark)."""

    region: int
    swapped: bool
    tasks: tuple[Task, Task]
    episode: Level1Episode
    seed: int
    learner: str
    other: str | None
    train_seed: int
    rewards: Any
    gamma: float


class GameResult(NamedTuple):
    """What one recorded game gives back: the score, kills and deaths of each round, the learner's steps, the rewards
    and life ends, and the damage tally (None without bullet damage)."""

    score: np.ndarray[Any, Any]
    kills: np.ndarray[Any, Any]
    deaths: np.ndarray[Any, Any]
    steps: list[Any]
    reward: np.ndarray[Any, Any]
    ends: np.ndarray[Any, Any]
    damage: np.ndarray[Any, Any] | None


def _weights(path: str, keep: str | None = None) -> Any:
    """The weights in `path`, read once per worker. A learner file of an earlier iteration is dropped when a new one
    (`keep`) arrives."""
    from mapgen.sim.level1trainer import load_params  # noqa: PLC0415

    held: dict[str, Any] = _worker.setdefault("weights", {})
    if keep is not None and _worker.get("learner_file") != keep:
        held.pop(_worker.get("learner_file", ""), None)
        _worker["learner_file"] = keep
    if path not in held:
        held[path] = load_params(Path(path))
    return held[path]


def _play_game(job: GameJob) -> GameResult:
    from mapgen.sim.level1trainer import Sampler, play_recorded, policy_factory  # noqa: PLC0415

    shipped = _worker["shipped"]
    sim_map = shipped.regions[job.region]
    params = _weights(job.learner, keep=job.learner)
    net = shipped.net
    key = jax.random.fold_in(jax.random.fold_in(jax.random.PRNGKey(job.train_seed + 2), job.seed), int(job.swapped))
    other = level1exam.scripted_benchmark if job.other is None else policy_factory(_weights(job.other), net)
    damage = Concentration() if shipped.config.bullet_damage else None

    def make(env: Level1Env, task: Task) -> Any:
        return Sampler(env, task, net, params, key)

    score, kills, deaths, steps, reward, ends = play_recorded(
        sim_map,
        shipped.config,
        make,
        other,
        job.tasks,
        job.episode,
        job.seed,
        _worker["tables_for"](sim_map),
        job.rewards,
        job.swapped,
        damage,
        gamma=job.gamma,
    )
    return GameResult(score, kills, deaths, steps, reward, ends, None if damage is None else damage.totals)


class RolloutPool:
    """A pool of worker processes that plays the games of an iteration. Use it as a context manager: closing it
    stops the workers and removes the weight files."""

    def __init__(self, workers: int, shipped: Any, *, train_seed: int, rewards: Any, gamma: float, warm: Any) -> None:
        self.workers, self.shipped = workers, shipped
        self.train_seed, self.rewards, self.gamma = train_seed, rewards, gamma
        self._folder = Path(tempfile.mkdtemp(prefix="level1-weights-"))
        self._files: dict[str, str] = {}
        self._pool = start_pool(workers, shipped)
        self._write(INITIAL_POLICY_NAME, warm)
        print(f"{shipped.label}: starting {workers} workers (each imports JAX first)", file=sys.stderr, flush=True)

    def _write(self, name: str, params: Any) -> str:
        from mapgen.sim.level1trainer import save_params  # noqa: PLC0415

        path = str(self._folder / f"{name}.msgpack")
        save_params(Path(path), params)
        self._files[name] = path
        return path

    def __enter__(self) -> RolloutPool:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        self._pool.shutdown(wait=True, cancel_futures=True)
        shutil.rmtree(self._folder, ignore_errors=True)

    def play(
        self, iteration: int, params: Any, frozen: Mapping[str, Any], pairs: Sequence[Pair]
    ) -> list[tuple[GameResult, GameResult]]:
        """The two games of each pair, in the order of `pairs`. `frozen` gives the weights of the checkpoints by name;
        the file of each is written the first time it is named."""
        for stale in [n for n in self._files if n.startswith("learner-")]:
            Path(self._files.pop(stale)).unlink(missing_ok=True)
        learner = self._write(f"learner-{iteration}", params)
        for name, weights in frozen.items():
            if name not in self._files:
                self._write(name, weights)
        futures: list[Future[GameResult]] = []
        for pair in pairs:
            if pair.opponent == SELF_PLAY:
                other: str | None = learner
            elif pair.opponent == BENCHMARK_NAME:
                other = None
            else:
                other = self._files[pair.opponent]
            games = [
                GameJob(
                    pair.region,
                    swapped,
                    pair.tasks,
                    pair.episode_setup,
                    pair.seed,
                    learner,
                    other,
                    self.train_seed,
                    self.rewards,
                    self.gamma,
                )
                for swapped in (False, True)
            ]
            futures.extend(self._pool.submit(_play_game, game) for game in games)
        done = collect(futures, Progress(len(futures), f"{self.shipped.label} iteration {iteration}"))
        return [(done[i], done[i + 1]) for i in range(0, len(done), 2)]


__all__ = ["GameJob", "GameResult", "RolloutPool"]
