"""The utility orders of the level-1 exam: does level 1 carry out the utility order it is given?

With `Level1Config.contract` on and a stage with a kind of utility explosive on, the exam adds this report. Each setup
gives the learner's team a take goal on an area X with a utility order on X (Y = X, the kind taken in turn from the
kinds the stage turns on), against a scripted team that holds X. An order is done when an item of the ordered kind
that the bot threw went off in Y within `ordercontract.UTILITY_DEADLINE` of the order's arrival
(`mapgen.sim.utilityorder`). The report gives, over the learner's bots, the number of orders, the share done and the
seconds from arrival to done. No pass rule reads it. Every seed is fixed, so the same policy gives the same bytes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final

import numpy as np

from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1Env, Level1Episode
from mapgen.sim.level1exam import (
    PolicyFactory,
    TablesFor,
    Task,
    _no_tables,
    give_orders,
    scripted_benchmark,
    skill_knobs,
)
from mapgen.sim.level1order import UTILITY_KINDS
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import URGENCIES, UTILITY_DEADLINE
from mapgen.sim.settings import GameSettings

# Why the report is empty when the stage turns no utility explosive on.
NO_UTILITY: Final = "the stage turns on no utility explosive"
# The urgency of the cell's take goal: the middle one, so neither the time nor the bot's safety dominates.
URGENCY: Final = URGENCIES[1]
# Folded into the exam seed to draw the setups without moving any other cell's draws.
SETUP_STREAM: Final = 0x0717


def stage_kinds(config: Level1Config) -> tuple[str, ...]:
    """The utility kinds an order can name that the stage turns on, in `UTILITY_KINDS` order."""
    features = config.stage.features
    switches = replace(features.explosives, flash=features.flash)
    return tuple(k for k in UTILITY_KINDS if getattr(switches, k))


def play_setup(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    policy: PolicyFactory,
    task: Task,
    seed: int,
    settings: GameSettings,
    tables_for: TablesFor = _no_tables,
) -> np.ndarray[Any, Any]:
    """One group of rounds of `policy` on `task` against scripted holders of X: the seconds from arrival to done of
    each learner's utility order (R x L, NaN where not done)."""
    config = replace(config, opponents="goals")
    team, other = config.team_sizes()
    knobs = (*skill_knobs("mid", team, seed), *skill_knobs("mid", other, seed + 1))
    env = Level1Env(sim_map, config, seed, episode=Level1Episode(knobs, settings), explosive_tables=tables_for(sim_map))
    tasks = (task, Task("hold", task.area, URGENCIES[0]))
    give_orders(env, tasks, seed)
    own, enemy = policy(env, tasks[0]), scripted_benchmark(env, tasks[1])
    while not env.done:
        env.step(own(env.observation()), enemy(env.observation(OPPONENT_TEAM)))
    return env.utility_done_seconds(LEARNER_TEAM)


def utility_orders(
    policy: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    tables_for: TablesFor = _no_tables,
) -> dict[str, Any]:
    """The report: the orders given, the share done and the seconds to done (mean and median of the done ones)."""
    kinds = stage_kinds(config)
    if not kinds:
        return {"not_measured": NO_UTILITY}
    seconds: list[float] = []
    for group in range(math.ceil(games / config.rounds)):
        sim_map = regions[group % len(regions)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, SETUP_STREAM, group]))
        area = int(rng.choice(sorted(a.id for a in sim_map.areas)))
        task = Task("take", area, URGENCY, utility_kind=kinds[group % len(kinds)], utility_area=area)
        done = play_setup(sim_map, config, policy, task, int(rng.integers(2**31 - 1)), settings, tables_for)
        seconds += [float(s) for s in done.ravel()]
    finished = [s for s in seconds if not math.isnan(s)]
    return {
        "deadline": UTILITY_DEADLINE,
        "orders": len(seconds),
        "done": len(finished),
        "share_done": len(finished) / len(seconds) if seconds else 0.0,
        "seconds_to_done": (
            {"mean": float(np.mean(finished)), "median": float(np.median(finished))} if finished else None
        ),
    }


__all__ = ["NO_UTILITY", "play_setup", "stage_kinds", "utility_orders"]
