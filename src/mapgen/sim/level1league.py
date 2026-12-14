"""Level-1 training episodes played against a league (`mapgen.sim.league`).

`run_league_training` runs `iterations` rounds of training play. In each, every episode asks the league for its
opponent: the current policy (self-play), the warm start, a past checkpoint or the scripted benchmark, and plays the
learner against it with `level1exam.play_group`, on a region and goal pair that the seed and the episode number
fix. Each setup is played twice, the second time with the two policies swapped, and the pair counts as the games of
the episode (the record of each pool member counts pairs); `episodes_per_iteration` counts games, so it is even. Both
games go through `play`, so a trainer's recording sees the learner's rows from both seats. The learner's score
against each pool member goes into the league's record. Every `checkpoint_every` iterations the current policy is
frozen into the pool. The caller supplies the learner of each iteration (`learner(iteration)` gives its parameters,
`build` makes the policy), so a trainer that updates weights between iterations passes them; this module only picks
opponents, plays and records. The exam is not involved: it keeps its own frozen benchmark and pool.
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Protocol

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.league import SELF_PLAY, WARM_START_NAME, League, LeagueError, write_league
from mapgen.sim.level1env import Level1Config, Level1Episode
from mapgen.sim.level1exam import (
    LiveLevel0,
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    group_inputs,
    play_group,
    skill_knobs,
)
from mapgen.sim.map import SimMap
from mapgen.sim.settings import ROUND_SERVER, GameSettings

LEAGUE_FILE: Final = Path("exams") / "league.json"


# Plays one group of rounds: (map, config, learner, opponent, tasks, episode, seed, tables, swapped=False,
# level0=None) to the learner's score, kills and deaths of each round. `play_group` is the default; a trainer passes
# one that also records the rounds.
class PlayGroup(Protocol):
    def __call__(  # noqa: PLR0917
        self,
        sim_map: SimMap,
        config: Level1Config,
        learner: PolicyFactory,
        other: PolicyFactory,
        tasks: tuple[Task, Task],
        episode: Level1Episode,
        seed: int,
        tables: ExplosiveTables | None,
        /,
        *,
        swapped: bool = False,
        level0: LiveLevel0 | None = None,
    ) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


@dataclass(frozen=True)
class EpisodeResult:
    """One group of rounds: who the learner met, and the learner's points, kills and deaths over its rounds."""

    iteration: int
    episode: int
    opponent: str
    rounds: int
    points: float
    kills: float
    deaths: float


def run_league_training(  # noqa: PLR0917
    league: League,
    regions: Sequence[SimMap],
    config: Level1Config,
    learner: Callable[[int], Any],
    build: Callable[[Any], PolicyFactory],
    members: Mapping[str, PolicyFactory],
    *,
    iterations: int,
    episodes_per_iteration: int,
    checkpoint_every: int,
    seed: int,
    run_dir: Path | None = None,
    settings: GameSettings = ROUND_SERVER,
    tables_for: TablesFor = _no_tables,
    level0: LiveLevel0 | None = None,
    play: PlayGroup = play_group,
    start: int = 0,
    checkpoint_params: Mapping[str, Any] | None = None,
    after_iteration: Callable[[int, Mapping[str, Any]], None] | None = None,
    stop: threading.Event | None = None,
) -> list[EpisodeResult]:
    """Play the training episodes of `iterations` iterations against the league; write `exams/league.json`.

    `members` gives the factory of the warm start and the benchmark (`WARM_START_NAME`, `BENCHMARK_NAME`). A
    checkpoint added every `checkpoint_every` iterations is named `ckpt-<iteration>`. `learner(iteration)` gives the
    parameters of the current policy and `build(params)` the factory that plays them. A checkpoint is built from a copy
    of the parameters, so a trainer that updates them in place does not move it. `play` replaces `play_group` for a
    caller that also records the rounds (the trainer's rollouts). A `level0` plays the learners' team through the
    motor in every game (none: the batch's own walk).

    A run that restarts passes the `league` it saved, the first iteration still to play (`start`) and the parameters of
    the checkpoints in its pool (`checkpoint_params`). `after_iteration(iteration, checkpoint_params)` runs at the end
    of every iteration, once the league is up to date, so a caller can save what it needs to restart.
    `stop` is checked before each iteration: once set, the run returns with the iterations played so far."""
    if iterations < 1 or episodes_per_iteration < 1 or checkpoint_every < 1:
        raise LeagueError("iterations, episodes_per_iteration and checkpoint_every must each be at least 1")
    if episodes_per_iteration % 2:
        raise LeagueError(
            "episodes_per_iteration must be even: each setup is played as a pair of games, once with each seating"
        )
    frozen: dict[str, PolicyFactory] = dict(members)
    pool: dict[str, Any] = dict(checkpoint_params or {})
    frozen.update({name: build(p) for name, p in pool.items()})
    results: list[EpisodeResult] = []
    for iteration in range(start, iterations):
        if stop is not None and stop.is_set():
            break
        params = learner(iteration)
        current = build(params)
        points: dict[str, float] = {}
        games: dict[str, int] = {}
        for k in range(episodes_per_iteration // 2):
            # The setup is the pair's: the episode number counts pairs.
            episode = iteration * (episodes_per_iteration // 2) + k
            name = league.opponent(episode)
            other = current if name == SELF_PLAY else frozen[name]
            sim_map, tasks, group_seed = group_inputs(regions, config, episode, seed)
            learners, opponents = config.team_sizes()
            knobs = (*skill_knobs("mid", learners, group_seed), *skill_knobs("mid", opponents, group_seed + 1))
            setup = (sim_map, config, current, other, tasks, Level1Episode(knobs, settings), group_seed)
            score, kills, deaths = play(*setup, tables_for(sim_map), level0=level0)
            # The same setup again with the two policies in each other's seats, so its built-in advantage cancels.
            score_b, kills_b, deaths_b = play(*setup, tables_for(sim_map), swapped=True, level0=level0)
            score = np.concatenate([score, score_b])
            kills, deaths = np.concatenate([kills, kills_b]), np.concatenate([deaths, deaths_b])
            rounds = int(np.asarray(score).shape[0])
            result = EpisodeResult(
                iteration, episode, name, rounds, float(score.sum()), float(kills.sum()), float(deaths.sum())
            )
            results.append(result)
            if name != SELF_PLAY:
                points[name] = points.get(name, 0.0) + result.points
                games[name] = games.get(name, 0) + rounds
        if points:
            league.record(iteration, {n: (points[n], games[n]) for n in sorted(points)})
        if (iteration + 1) % checkpoint_every == 0:
            name = f"ckpt-{iteration}"
            pool[name] = jax.tree.map(jnp.copy, params)
            frozen[name] = build(pool[name])
            league.add_checkpoint(name)
            frozen = {n: f for n, f in frozen.items() if n in (WARM_START_NAME, BENCHMARK_NAME, *league.checkpoints)}
            pool = {n: p for n, p in pool.items() if n in league.checkpoints}
        if after_iteration is not None:
            after_iteration(iteration, pool)
    if run_dir is not None:
        write_league(run_dir / LEAGUE_FILE, league)
    return results


__all__ = ["LEAGUE_FILE", "EpisodeResult", "PlayGroup", "run_league_training"]
