"""The "progress under fire" cell of the level-1 exam: does urgency change level 1's risk trade?

With `Level1Config.contract` on, the exam adds this cell. Each setup gives the learner's team a take or a move goal
on an area X, against one scripted opponent that holds X and shoots on sight; the route to X ends in X, so it runs
into the holder's sight line. Every setup is played at urgency 0 and at urgency 1 with the same seeds, and with the
learner's team in either seat, so the two urgencies differ only in the order. The scripted benchmark plays the same
setups (it ignores urgency).

Per round it measures, for the learner's team:

- progress: the nav-path distance to X its bots gained in the first `PROGRESS_SECONDS`, divided by the distance at
  the start (the mean over the bots that did not start in X and have a path to X); a bot that died counts from the
  area it died in;
- done: whether the goal is done when the round ends (`level1exam.goal_done`);
- damage: the health its bots lost.

The rules (`rules`):

- `progress_rises_with_urgency`: the lower end of the 95% bootstrap interval (`BOOTSTRAP_RESAMPLES` resamples of
  the rounds, seeded by `BOOTSTRAP_SEED`) of the mean progress at urgency 1 minus that at urgency 0, round by round,
  is above 0;
- `no_refusal_at_full_urgency`: the goal-done rate at urgency 1 is at least the scripted benchmark's.

Damage at each urgency is reported, never graded. Every seed is fixed, so the same policy gives the same bytes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

import networkx as nx
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import (
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    give_orders,
    in_one_program,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.level1film import film
from mapgen.sim.level1learn import GOAL_KINDS, goal_done
from mapgen.sim.level1places import at_trained_size
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import GOAL_MOVE, GOAL_NAMES, GOAL_TAKE, URGENCIES
from mapgen.sim.settings import GameSettings
from mapgen.sim.sight import require_walls

PROGRESS_SECONDS: Final = 10.0
BOOTSTRAP_RESAMPLES: Final = 2000
BOOTSTRAP_SEED: Final = 20262
# The goals the cell gives the learner, in turn by setup.
GOALS: Final = (GOAL_NAMES[GOAL_TAKE], GOAL_NAMES[GOAL_MOVE])
LOW, HIGH = URGENCIES[0], URGENCIES[-1]
# Folded into the exam seed to draw the cell's setups without moving any other cell's draws.
SETUP_STREAM: Final = 0x0F1E


def bootstrap_lower(differences: Sequence[float], resamples: int = BOOTSTRAP_RESAMPLES) -> float:
    """The lower end of the 95% percentile bootstrap interval of the mean of `differences`."""
    values = np.asarray(differences, np.float64)
    if values.size == 0:
        return -math.inf
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = values[rng.integers(0, values.size, (resamples, values.size))].mean(axis=1)
    return float(np.quantile(means, 0.025))


def _distances(sim_map: SimMap, area: int) -> dict[int, float]:
    """The nav-path distance from each area to `area`."""
    graph = sim_map.graph()
    if area not in graph:
        return {}
    return dict(nx.single_source_dijkstra_path_length(graph.reverse(copy=False), area, weight="distance"))


def _progress(start: np.ndarray[Any, Any], now: np.ndarray[Any, Any], distance: Mapping[int, float]) -> float:
    """The mean share of the start distance to X that the bots gained (NaN when no bot counts)."""
    shares = []
    for a, b in zip(start.tolist(), now.tolist(), strict=True):
        d0 = distance.get(int(a), math.inf)
        if not 0.0 < d0 < math.inf:
            continue
        shares.append((d0 - distance.get(int(b), d0)) / d0)
    return float(np.mean(shares)) if shares else math.nan


def play_round_set(
    sim_map: SimMap,
    config: Level1Config,
    policy: PolicyFactory,
    task: Task,
    seed: int,
    *,
    settings: GameSettings,
    swapped: bool,
    tables_for: TablesFor = _no_tables,
    holder: PolicyFactory = scripted_benchmark,
) -> list[dict[str, float]]:
    """One group of rounds of `policy` on `task` against one `holder` of X: each round's progress, done and
    damage. With `swapped` the learner's team takes the second seat."""
    team, _ = config.team_sizes()
    seats = (1, team) if swapped else (team, 1)
    config = replace(config, opponents="goals", learners=seats[0], opponents_count=seats[1])
    mine, theirs = skill_knobs("mid", team, seed), skill_knobs("mid", 1, seed + 1)
    knobs = (*theirs, *mine) if swapped else (*mine, *theirs)
    require_walls(sim_map)
    env = Level1Env(
        sim_map,
        config,
        seed,
        episode=Level1Episode(knobs, settings),
        explosive_tables=tables_for(sim_map),
        record_blast_damage=config.live_grenades,
    )
    hold = Task("hold", task.area, LOW)
    tasks = (hold, task) if swapped else (task, hold)
    give_orders(env, tasks, seed)
    side = OPPONENT_TEAM if swapped else LEARNER_TEAM
    members = np.asarray(env.batch.team) == side
    first, second = (holder, policy) if swapped else (policy, holder)
    own, enemy = first(env, tasks[0]), second(env, tasks[1])
    played = film(env, (own, enemy), [("core", "area_index"), ("core", "alive")])
    assert played.taken is not None
    ids, alive = env.batch.geometry.ids[played.frames["area_index"]], played.frames["alive"]
    damage = played.taken[..., members].astype(np.float64).sum(axis=(0, 2))
    start = ids[0][:, members]
    at_mark = start
    for frame, tick in enumerate(played.ticks[1:], 1):
        at_mark = np.where(alive[frame][:, members], ids[frame][:, members], at_mark)
        if tick * TICK >= PROGRESS_SECONDS - 1e-6:
            break
    distance = _distances(sim_map, task.area)
    done = np.asarray(goal_done(GOAL_KINDS.index(task.kind), task.area, ids[-1], alive[-1], members))
    return [
        {"progress": _progress(start[r], at_mark[r], distance), "done": float(done[r]), "damage": float(damage[r])}
        for r in range(config.rounds)
    ]


def _setups(regions: Sequence[SimMap], games: int, rounds: int, seed: int) -> list[tuple[SimMap, str, int, int]]:
    """The setups of the cell: region, goal, area X and seed, enough for `games` rounds in pairs of seatings."""
    out = []
    for group in range(math.ceil(games / (2 * rounds))):
        sim_map = regions[group % len(regions)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, SETUP_STREAM, group]))
        area = int(rng.choice(sorted(a.id for a in sim_map.areas)))
        out.append((sim_map, GOALS[group % len(GOALS)], area, int(rng.integers(2**31 - 1))))
    return out


def _rounds(  # noqa: PLR0917
    setups: Sequence[tuple[SimMap, str, int, int]],
    config: Level1Config,
    policy: PolicyFactory,
    urgency: float,
    settings: GameSettings,
    tables_for: TablesFor,
    holder: PolicyFactory,
) -> list[dict[str, float]]:
    rounds: list[dict[str, float]] = []
    for sim_map, kind, area, group_seed in setups:
        for swapped in (False, True):
            rounds += play_round_set(
                sim_map,
                config,
                policy,
                Task(kind, area, urgency),
                group_seed,
                settings=settings,
                swapped=swapped,
                tables_for=tables_for,
                holder=holder,
            )
    return rounds


def _summary(rounds: Sequence[Mapping[str, float]]) -> dict[str, float]:
    progress = [r["progress"] for r in rounds if not math.isnan(r["progress"])]
    return {
        "rounds": float(len(rounds)),
        "progress": float(np.mean(progress)) if progress else 0.0,
        "done_rate": float(np.mean([r["done"] for r in rounds])) if rounds else 0.0,
        "damage": float(np.mean([r["damage"] for r in rounds])) if rounds else 0.0,
    }


def progress_under_fire(
    policy: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    benchmark: PolicyFactory = scripted_benchmark,
    tables_for: TablesFor = _no_tables,
) -> dict[str, Any]:
    """The cell's report: the measures at each urgency and of the benchmark, the paired progress gain with its
    bootstrap lower end, and the two rules."""
    players = in_one_program(policy, benchmark)
    if config.team_sizes()[0] > 1:  # the seatings are two programs, and a holder that is also the network enlarges both
        players = players._replace(holder=scripted_benchmark)
    policy, benchmark, holder = (at_trained_size(p, config) for p in players)
    setups = _setups(regions, games, config.rounds, seed)
    low = _rounds(setups, config, policy, LOW, settings, tables_for, holder)
    high = _rounds(setups, config, policy, HIGH, settings, tables_for, holder)
    bench = _rounds(setups, config, benchmark, HIGH, settings, tables_for, holder)
    gains = [
        h["progress"] - lo["progress"]
        for lo, h in zip(low, high, strict=True)
        if not (math.isnan(lo["progress"]) or math.isnan(h["progress"]))
    ]
    lower = bootstrap_lower(gains)
    by_urgency = {f"{LOW:g}": _summary(low), f"{HIGH:g}": _summary(high)}
    benchmark_summary = _summary(bench)
    return {
        "seconds": PROGRESS_SECONDS,
        "urgency": by_urgency,
        "benchmark": benchmark_summary,
        "progress_gain": {
            "pairs": float(len(gains)),
            "mean": float(np.mean(gains)) if gains else 0.0,
            "lower": lower if math.isfinite(lower) else None,
            "resamples": BOOTSTRAP_RESAMPLES,
        },
        "rules": rules(lower, by_urgency[f"{HIGH:g}"]["done_rate"], benchmark_summary["done_rate"]),
    }


def rules(gain_lower: float, done_at_high: float, done_of_benchmark: float) -> dict[str, bool]:
    """The cell's two rules from the bootstrap lower end of the progress gain and the goal-done rates."""
    return {
        "progress_rises_with_urgency": gain_lower > 0.0,
        "no_refusal_at_full_urgency": done_at_high >= done_of_benchmark - 1e-9,
    }
