"""Level-1 training episodes played against a league (`mapgen.sim.league`).

`run_league_training` runs `iterations` rounds of training play. In each, every episode asks the league for its
opponent: the current policy (self-play), the warm start, a past checkpoint or the scripted benchmark, and plays the
learner against it with `level1exam.play_group`, on a region and goal pair that the seed and the episode number
fix. The learner's score against each pool member goes into the league's record. Every `checkpoint_every`
iterations the current policy is frozen into the pool. The caller supplies the learner of each iteration
(`learner(iteration)`), so a trainer that updates weights between iterations passes its current policy; this module
only picks opponents, plays and records. The exam is not involved: it keeps its own frozen benchmark and pool.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from mapgen.sim.elo import BENCHMARK_NAME
from mapgen.sim.league import SELF_PLAY, WARM_START_NAME, League, write_league
from mapgen.sim.level1env import Level1Config, Level1Episode
from mapgen.sim.level1exam import PolicyFactory, TablesFor, _no_tables, group_inputs, play_group, skill_knobs
from mapgen.sim.map import SimMap
from mapgen.sim.settings import ROUND_SERVER, GameSettings

LEAGUE_FILE: Final = Path("exams") / "league.json"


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


def run_league_training(
    league: League,
    regions: Sequence[SimMap],
    config: Level1Config,
    learner: Callable[[int], PolicyFactory],
    members: Mapping[str, PolicyFactory],
    *,
    iterations: int,
    episodes_per_iteration: int,
    checkpoint_every: int,
    seed: int,
    run_dir: Path | None = None,
    settings: GameSettings = ROUND_SERVER,
    tables_for: TablesFor = _no_tables,
) -> list[EpisodeResult]:
    """Play the training episodes of `iterations` iterations against the league; write `exams/league.json`.

    `members` gives the factory of the warm start and the benchmark (`WARM_START_NAME`, `BENCHMARK_NAME`). A
    checkpoint added every `checkpoint_every` iterations is named `ckpt-<iteration>` and plays the factory
    `learner(iteration)` returned when it was frozen."""
    frozen: dict[str, PolicyFactory] = dict(members)
    results: list[EpisodeResult] = []
    for iteration in range(iterations):
        current = learner(iteration)
        points: dict[str, float] = {}
        games: dict[str, int] = {}
        for k in range(episodes_per_iteration):
            episode = iteration * episodes_per_iteration + k
            name = league.opponent(episode)
            other = current if name == SELF_PLAY else frozen[name]
            sim_map, tasks, group_seed = group_inputs(regions, config, episode, seed)
            learners, opponents = config.team_sizes()
            knobs = (*skill_knobs("mid", learners, group_seed), *skill_knobs("mid", opponents, group_seed + 1))
            score, kills, deaths = play_group(
                sim_map, config, current, other, tasks, Level1Episode(knobs, settings), group_seed, tables_for(sim_map)
            )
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
            frozen[name] = current
            league.add_checkpoint(name)
            frozen = {n: f for n, f in frozen.items() if n in (WARM_START_NAME, BENCHMARK_NAME, *league.checkpoints)}
    if run_dir is not None:
        write_league(run_dir / LEAGUE_FILE, league)
    return results


__all__ = ["LEAGUE_FILE", "EpisodeResult", "run_league_training"]
