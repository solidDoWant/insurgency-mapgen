"""The pickup observation of the level-1 exam: how often does level 1 order a pickup again at a spot where it just
found nothing?

With `Level1Config.contract` on and a stage with drops on, the exam adds this report. Each setup gives the learner's
team a take goal on an area against a scripted team that holds it, and plays the rounds. The report gives, over the
learner's bots, the pickup orders given and the repeated ones (`mapgen.sim.level1items.RepeatedPickups`): a pickup
order within the search radius of the same bot's `not found` spot, at most 30 s after it, with no sighting of an item
there since. No pass rule reads it. Every seed is fixed, so the same policy gives the same bytes.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import Any, Final

import numpy as np

from mapgen.sim.level1env import Level1Config, Level1Env, Level1Episode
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
from mapgen.sim.map import SimMap
from mapgen.sim.ordercontract import URGENCIES
from mapgen.sim.settings import GameSettings
from mapgen.sim.sight import require_walls

# Why the report is empty when the stage plays no drops.
NO_DROPS: Final = "the stage turns drops off"
# Folded into the exam seed to draw the setups without moving any other cell's draws.
SETUP_STREAM: Final = 0x0919


def play_setup(  # noqa: PLR0917
    sim_map: SimMap,
    config: Level1Config,
    policy: PolicyFactory,
    task: Task,
    seed: int,
    settings: GameSettings,
    tables_for: TablesFor = _no_tables,
    holder: PolicyFactory = scripted_benchmark,
) -> tuple[int, int]:
    """One group of rounds of `policy` on `task` against scripted holders of X: the pickup orders the learners gave
    and how many of them were repeated at an empty spot."""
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
    return env.repeated_pickups


def repeated_pickups(
    policy: PolicyFactory,
    regions: Sequence[SimMap],
    config: Level1Config,
    *,
    settings: GameSettings,
    games: int,
    seed: int,
    tables_for: TablesFor = _no_tables,
) -> dict[str, Any]:
    """The report: the pickup orders given and the repeated ones."""
    if not config.stage.features.drops:
        return {"not_measured": NO_DROPS}
    policy, _, holder = in_one_program(policy)
    orders = repeated = 0
    for group in range(math.ceil(games / config.rounds)):
        sim_map = regions[group % len(regions)]
        rng = np.random.default_rng(np.random.SeedSequence([seed, SETUP_STREAM, group]))
        area = int(rng.choice(sorted(a.id for a in sim_map.areas)))
        task = Task("take", area, URGENCIES[1])
        given, again = play_setup(
            sim_map, config, policy, task, int(rng.integers(2**31 - 1)), settings, tables_for, holder
        )
        orders += given
        repeated += again
    return {"orders": orders, "repeated": repeated}


__all__ = ["NO_DROPS", "play_setup", "repeated_pickups"]
