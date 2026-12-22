"""Training rounds of level 1 with a supply place.

A region of level 1 has no spawn zone of its map, so its bots have no place to get a new kit, while level 2 sends the
bots that have nothing left back to theirs. In a share of the training rounds
(`level1trainer.Level1TrainConfig.supply_share`) each side has a zone: its bots get their whole kit again there
(`mapgen.sim.jaxresupply`), and in a stage with respawns they come back to life there. Some bots start with one loaded
gun and nothing else (`LOW_AMMO_SHARE`). The first side has the order that level 2 gives for a new kit: move to an area
of its zone. The other side must keep it out. Training plays each game with the learner on either side.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Final

from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config
from mapgen.sim.map import SimMap, SimStage, SimZone

if TYPE_CHECKING:
    from mapgen.sim.level1exam import Task

# The share of a region's areas in each side's zone: those nearest to the area of the order, and those farthest from it.
# A model choice.
ZONE_SHARE: Final = 1 / 6


def supply_stage(sim: SimMap, site: int) -> SimStage:
    """The one stage of a supply round, with no objective: the zone of the learners' side round the area `site`, and
    that of the other side as far from it as the region allows."""
    where = next(a.center for a in sim.areas if a.id == site)
    away = {a.id: math.dist(a.center, where) for a in sim.areas}
    order = sorted(away, key=lambda a: (away[a], a))
    count = max(1, round(len(order) * ZONE_SHARE))
    return SimStage(
        0,
        None,
        SimZone("supply", LEARNER_TEAM, (), tuple(sorted(order[:count]))),
        SimZone("supply", OPPONENT_TEAM, (), tuple(sorted(order[-count:]))),
    )


def supply_round(sim: SimMap, config: Level1Config, tasks: Sequence[Task]) -> tuple[SimMap, Level1Config]:
    """The map and the config that a supply round with `tasks` plays."""
    stage = supply_stage(sim, tasks[0].area)
    return replace(sim, attacking_team=LEARNER_TEAM, stages=(stage,)), replace(config, supply=True)


__all__ = ["ZONE_SHARE", "supply_round", "supply_stage"]
