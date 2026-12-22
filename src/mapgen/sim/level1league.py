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
from mapgen.sim.league import INITIAL_POLICY_NAME, SELF_PLAY, League, LeagueError, write_league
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
class Pair:
    """One setup of an iteration, drawn before the iteration plays: the episode number, the league's opponent, the
    region (index into the regions), the goals, the skill knobs and the setup seed. It is played twice, once with each
    seating."""

    episode: int
    opponent: str
    region: int
    tasks: tuple[Task, Task]
    episode_setup: Level1Episode
    seed: int


Games = tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]


# Plays all the pairs of one iteration, `(iteration, learner_params, pairs)`, to the two games of each pair (the
# learner's score, kills and deaths in each seating, the unswapped game first), in the order of `pairs`. A caller that
# plays them in worker processes gives one; the trainer's also records the rollouts, in the same order.
PlayPairs = Callable[[int, Any, Sequence[Pair]], list[tuple[Games, Games]]]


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


def _draw_pairs(  # noqa: PLR0917
    league: League,
    regions: Sequence[SimMap],
    config: Level1Config,
    iteration: int,
    episodes_per_iteration: int,
    seed: int,
    settings: GameSettings,
    cache_share: float = 0.0,
    supply_share: float = 0.0,
    unguarded_share: float = 0.0,
) -> list[Pair]:
    pairs: list[Pair] = []
    for k in range(episodes_per_iteration // 2):
        # The setup is the pair's: the episode number counts pairs.
        episode = iteration * (episodes_per_iteration // 2) + k
        sim_map, tasks, group_seed = group_inputs(
            regions, config, episode, seed, cache_share, supply_share, unguarded_share=unguarded_share
        )
        learners, opponents = config.team_sizes()
        knobs = (*skill_knobs("mid", learners, group_seed), *skill_knobs("mid", opponents, group_seed + 1))
        region = next(i for i, r in enumerate(regions) if r is sim_map)
        # Nobody plays against an attack on an unguarded cache, so it says nothing about a member of the league.
        opponent = league.opponent(episode) if tasks[1].guarded else SELF_PLAY
        pairs.append(Pair(episode, opponent, region, tasks, Level1Episode(knobs, settings), group_seed))
    return pairs


def _play_pair(  # noqa: PLR0917
    play: PlayGroup,
    tables_for: TablesFor,
    level0: LiveLevel0 | None,
    regions: Sequence[SimMap],
    config: Level1Config,
    current: PolicyFactory,
    frozen: Mapping[str, PolicyFactory],
    pair: Pair,
) -> tuple[Games, Games]:
    sim_map = regions[pair.region]
    other = current if pair.opponent == SELF_PLAY else frozen[pair.opponent]
    setup = (sim_map, config, current, other, pair.tasks, pair.episode_setup, pair.seed)
    first = play(*setup, tables_for(sim_map), level0=level0)
    # The same setup again with the two policies in each other's seats, so its built-in advantage cancels.
    return first, play(*setup, tables_for(sim_map), swapped=True, level0=level0)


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
    play_pairs: PlayPairs | None = None,
    cache_share: float = 0.0,
    supply_share: float = 0.0,
    unguarded_share: float = 0.0,
) -> list[EpisodeResult]:
    """Play the training episodes of `iterations` iterations against the league; write `exams/league.json`.

    `members` gives the factory of the warm start and the benchmark (`INITIAL_POLICY_NAME`, `BENCHMARK_NAME`). A
    checkpoint added every `checkpoint_every` iterations is named `ckpt-<iteration>`. `learner(iteration)` gives the
    parameters of the current policy and `build(params)` the factory that plays them. A checkpoint is built from a copy
    of the parameters, so a trainer that updates them in place does not move it. `play` replaces `play_group` for a
    caller that also records the rounds (the trainer's rollouts). A `level0` plays the learners' team through the
    motor in every game (none: the batch's own walk).

    A run that restarts passes the `league` it saved, the first iteration still to play (`start`) and the parameters of
    the checkpoints in its pool (`checkpoint_params`). `after_iteration(iteration, checkpoint_params)` runs at the end
    of every iteration, once the league is up to date, so a caller can save what it needs to restart.
    `stop` is checked before each iteration: once set, the run returns with the iterations played so far.

    The setups and opponents of an iteration are drawn before any game is played (the league changes only between
    iterations). With `play_pairs` the iteration's games are played by that function, in one call, and `play` is not
    used; the results are the serial ones. `cache_share` is the share of the setups whose goal is a weapon cache
    and `supply_share` that of the others that have a supply place. `unguarded_share` is the share of the cache games of
    a stage with a cache in which nobody guards it (`level1exam.group_inputs`)."""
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
        pairs = _draw_pairs(
            league,
            regions,
            config,
            iteration,
            episodes_per_iteration,
            seed,
            settings,
            cache_share,
            supply_share,
            unguarded_share,
        )
        if play_pairs is not None:
            played = play_pairs(iteration, params, pairs)
        else:
            played = [_play_pair(play, tables_for, level0, regions, config, current, frozen, pair) for pair in pairs]
        for pair, (first, second) in zip(pairs, played, strict=True):
            score = np.concatenate([first[0], second[0]])
            kills, deaths = np.concatenate([first[1], second[1]]), np.concatenate([first[2], second[2]])
            rounds = int(np.asarray(score).shape[0])
            result = EpisodeResult(
                iteration,
                pair.episode,
                pair.opponent,
                rounds,
                float(score.sum()),
                float(kills.sum()),
                float(deaths.sum()),
            )
            results.append(result)
            if pair.opponent != SELF_PLAY:
                points[pair.opponent] = points.get(pair.opponent, 0.0) + result.points
                games[pair.opponent] = games.get(pair.opponent, 0) + rounds
        if points:
            league.record(iteration, {n: (points[n], games[n]) for n in sorted(points)})
        if (iteration + 1) % checkpoint_every == 0:
            name = f"ckpt-{iteration}"
            pool[name] = jax.tree.map(jnp.copy, params)
            frozen[name] = build(pool[name])
            league.add_checkpoint(name)
            frozen = {
                n: f for n, f in frozen.items() if n in (INITIAL_POLICY_NAME, BENCHMARK_NAME, *league.checkpoints)
            }
            pool = {n: p for n, p in pool.items() if n in league.checkpoints}
        if after_iteration is not None:
            after_iteration(iteration, pool)
    if run_dir is not None:
        write_league(run_dir / LEAGUE_FILE, league)
    return results


__all__ = ["LEAGUE_FILE", "EpisodeResult", "Games", "Pair", "PlayGroup", "PlayPairs", "run_league_training"]
