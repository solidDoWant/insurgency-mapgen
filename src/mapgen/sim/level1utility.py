"""The utility orders of the level-1 exam: does level 1 carry out the utility order it is given?

With `Level1Config.contract` on and a stage with a kind of utility explosive on, the exam adds this report. Each setup
gives the learner's team a take goal on an area X with a utility order on X (Y = X, the kind taken in turn from the
kinds the stage turns on), against a scripted team that holds X. An order is done when an item of the ordered kind
that the bot threw went off in Y within `ordercontract.UTILITY_DEADLINE` of the order's arrival
(`mapgen.sim.utilityorder`). The report gives, over the learner's bots, the number of orders, the share done and the
seconds from arrival to done, and the orders failed: for want of the item at arrival (`no_kit`) or because the
deadline passed (`late`). No pass rule reads it. Every seed is fixed, so the same policy gives the same bytes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final

import numpy as np

from mapgen.sim.level1env import (
    LEARNER_TEAM,
    UTILITY_LATE,
    UTILITY_NO_KIT,
    Level1Config,
    Level1Env,
    Level1Episode,
)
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
from mapgen.sim.level1order import UTILITY_KINDS
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import URGENCIES, UTILITY_DEADLINE
from mapgen.sim.settings import GameSettings
from mapgen.sim.sight import require_walls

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
    # Some kinds share a switch: the bundle that of the frag, and both fire kinds one.
    on = dict(zip(switches.kinds(), switches.enabled(), strict=True))
    return tuple(k for k in UTILITY_KINDS if on.get(k, False))


def play_setup(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    policy: PolicyFactory,
    task: Task,
    seed: int,
    settings: GameSettings,
    tables_for: TablesFor = _no_tables,
    holder: PolicyFactory = scripted_benchmark,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """One group of rounds of `policy` on `task` against scripted holders of X: the seconds from arrival to done of
    each learner's utility order (R x L, NaN where not done) and why each failed (`Level1Env.utility_failed`)."""
    config = replace(config, opponents="goals")
    team, other = config.team_sizes()
    knobs = (*skill_knobs("mid", team, seed), *skill_knobs("mid", other, seed + 1))
    require_walls(sim_map)
    env = Level1Env(
        sim_map,
        config,
        seed,
        episode=Level1Episode(knobs, settings),
        explosive_tables=tables_for(sim_map),
        record_blast_damage=config.live_grenades,
    )
    tasks = (task, Task("hold", task.area, URGENCIES[0]))
    give_orders(env, tasks, seed)
    own, enemy = policy(env, tasks[0]), holder(env, tasks[1])
    film(env, (own, enemy))
    return env.utility_done_seconds(LEARNER_TEAM), env.utility_failed(LEARNER_TEAM)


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
    """The report: the orders given, the share done, the seconds to done (mean and median of the done ones) and the
    orders failed, by why."""
    kinds = stage_kinds(config)
    if not kinds:
        return {"not_measured": NO_UTILITY}
    policy, _, holder = in_one_program(policy)
    seconds: list[float] = []
    no_kit = late = 0
    for group in range(math.ceil(games / config.rounds)):
        sim_map = regions[group % len(regions)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, SETUP_STREAM, group]))
        area = int(rng.choice(sorted(a.id for a in sim_map.areas)))
        task = Task("take", area, URGENCY, utility_kind=kinds[group % len(kinds)], utility_area=area)
        done, failed = play_setup(
            sim_map, config, policy, task, int(rng.integers(2**31 - 1)), settings, tables_for, holder
        )
        seconds += [float(s) for s in done.ravel()]
        no_kit += int(np.count_nonzero(failed == UTILITY_NO_KIT))
        late += int(np.count_nonzero(failed == UTILITY_LATE))
    finished = [s for s in seconds if not math.isnan(s)]
    return {
        "deadline": UTILITY_DEADLINE,
        "orders": len(seconds),
        "done": len(finished),
        "share_done": len(finished) / len(seconds) if seconds else 0.0,
        "failed": {"no_kit": no_kit, "late": late},
        "seconds_to_done": (
            {"mean": float(np.mean(finished)), "median": float(np.median(finished))} if finished else None
        ),
    }


__all__ = ["NO_UTILITY", "play_setup", "stage_kinds", "utility_orders"]
