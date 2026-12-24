"""The weapon cache cell of the level-1 exam: does the policy destroy a cache, and does it keep one?

In a stage with a cache in every round (`mapgen.sim.level1cache.is_cache_stage`) the exam adds this cell. Each setup is
a region and a place for the cache, played three times with the same seeds:

- `attack_unguarded`: the policy attacks, and the other team stands still and does nothing;
- `attack_guarded`: the policy attacks, and the scripted benchmark defends;
- `defence`: the policy defends, and the scripted benchmark attacks.

The scripted benchmark plays the same rounds in the policy's place. Only explosives and fires damage a cache
(`mapgen.sim.jaxexplosives`), so a policy that shoots at it or stands at it destroys none.

Per round it measures whether the cache fell, and after how many seconds. The rules (`rules`): the policy destroys an
unguarded cache and a guarded one at least as often as the benchmark, and its own cache falls at most as often. The
seconds are reported, never graded. Every seed is fixed, so the same policy gives the same bytes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Final

import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.level1cache import cache_round, with_sites
from mapgen.sim.level1env import Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import (
    LiveLevel0,
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    give_orders,
    group_inputs,
    in_one_program,
    live_arguments,
    opponent_policy,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.level1film import film
from mapgen.sim.map import SimMap
from mapgen.sim.settings import GameSettings

ATTACK_UNGUARDED: Final = "attack_unguarded"
ATTACK_GUARDED: Final = "attack_guarded"
DEFENCE: Final = "defence"
CASES: Final = (ATTACK_UNGUARDED, ATTACK_GUARDED, DEFENCE)
# Added to the exam seed to draw the cell's setups without repeating those of the win-rate cells.
SETUP_STREAM: Final = 0x0CEE


def seconds_to_fall(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    policy: PolicyFactory,
    tasks: tuple[Task, Task],
    seed: int,
    case: str,
    *,
    settings: GameSettings,
    tables_for: TablesFor = _no_tables,
    level0: LiveLevel0 | None = None,
    other: PolicyFactory = scripted_benchmark,
) -> list[float]:
    """The game second in which the cache of each round of one group fell (NaN: it stood to the end)."""
    tasks = (tasks[0], replace(tasks[1], guarded=case != ATTACK_UNGUARDED))
    learners, opponents = config.team_sizes()
    knobs = (*skill_knobs("mid", learners, seed), *skill_knobs("mid", opponents, seed + 1))
    round_map, config = cache_round(sim_map, replace(config, opponents="goals"), tasks)
    env = Level1Env(
        round_map,
        config,
        seed,
        episode=Level1Episode(knobs, settings),
        explosive_tables=tables_for(sim_map),
        record_blast_damage=config.live_grenades,
        **live_arguments(level0, sim_map),
    )
    give_orders(env, tasks, seed)
    if case == DEFENCE:
        own, enemy = opponent_policy(env, tasks[0], other), policy(env, tasks[1])
    else:
        own, enemy = policy(env, tasks[0]), opponent_policy(env, tasks[1], other)
    assert env._cache_health is not None
    played = film(env, (own, enemy), [(env.batch.hooks.index(env._cache_health), "left")])
    fallen = played.frames["left"][1:] <= 0.0  # T x R
    seconds = played.ticks[1:] * TICK
    return [float(seconds[r.argmax()]) if r.any() else math.nan for r in fallen.T]


def _summary(fell: Sequence[float]) -> dict[str, float | None]:
    times = [x for x in fell if not math.isnan(x)]
    return {
        "rounds": float(len(fell)),
        "destroyed_rate": len(times) / len(fell) if fell else 0.0,
        "mean_seconds": float(np.mean(times)) if times else None,
    }


def cache_attack(
    policy: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    benchmark: PolicyFactory = scripted_benchmark,
    tables_for: TablesFor = _no_tables,
    level0: LiveLevel0 | None = None,
) -> dict[str, Any]:
    """The cell's report: each case of the policy and of the benchmark over at least `games` rounds, and the rules."""
    policy, benchmark, holder = in_one_program(policy, benchmark)
    regions = with_sites(regions)
    setups = [group_inputs(regions, config, g, seed + SETUP_STREAM) for g in range(math.ceil(games / config.rounds))]

    def measure(player: PolicyFactory) -> dict[str, dict[str, float | None]]:
        report = {}
        for case in CASES:
            fell: list[float] = []
            for sim_map, tasks, group_seed in setups:
                fell += seconds_to_fall(
                    sim_map,
                    config,
                    player,
                    tasks,
                    group_seed,
                    case,
                    settings=settings,
                    tables_for=tables_for,
                    level0=level0,
                    other=holder,
                )
            report[case] = _summary(fell)
        return report

    own, reference = measure(policy), measure(benchmark)
    return {"policy": own, "benchmark": reference, "rules": rules(own, reference)}


def rules(policy: Mapping[str, Mapping[str, Any]], benchmark: Mapping[str, Mapping[str, Any]]) -> dict[str, bool]:
    """The cell's three rules, from the share of the rounds in which the cache fell."""

    def rates(case: str) -> tuple[float, float]:
        return policy[case]["destroyed_rate"], benchmark[case]["destroyed_rate"]

    unguarded, guarded, defence = (rates(case) for case in CASES)
    return {
        "destroys_an_unguarded_cache": unguarded[0] >= unguarded[1] - 1e-9,
        "destroys_a_guarded_cache": guarded[0] >= guarded[1] - 1e-9,
        "keeps_its_cache": defence[0] <= defence[1] + 1e-9,
    }


__all__ = ["CASES", "cache_attack", "rules", "seconds_to_fall"]
