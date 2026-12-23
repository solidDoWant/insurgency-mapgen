"""Training rounds of level 1 whose objective is a weapon cache.

A level-1 goal is an area: take it, hold it, move to it or leave it. In a share of the training rounds
(`level1trainer.Level1TrainConfig.cache_share`) the goal is a cache instead: one side must destroy it, the other side
keeps it. `cache_round` turns the region and the config of a game into those of such a round: the map gets one stage
with the cache and a spawn zone for each side, with frags and launchers on. What a bot carries comes from its own kit:
no rule makes sure that an attacker holds something that destroys a cache.

The rules are the ones of level 2 and of the game: only the attackers' explosives and fires damage a cache
(`mapgen.sim.jaxexplosives`), the checkpoint rules end the round when it falls, and a bot gets a new kit in its own
spawn zone (`mapgen.sim.jaxresupply`). The scripted side attacks as in level 2 (`mapgen.sim.cacheattack`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Final

import numpy as np

from mapgen.sim.cacheattack import NEAREST_CACHE_THROW
from mapgen.sim.level1env import LEARNER_TEAM, OPPONENT_TEAM, Level1Config, Level1EnvError
from mapgen.sim.level1supply import supply_round
from mapgen.sim.map import SimMap, SimObjective, SimStage, SimZone

if TYPE_CHECKING:
    from mapgen.sim.level1exam import Task

# The share of a region's areas that each side spawns in: the attackers in those furthest from the cache, the defenders
# in those nearest to it. A model choice.
SPAWN_SHARE: Final = 1 / 3


def cache_sites(sim: SimMap) -> tuple[int, ...]:
    """The areas of a region where a cache can stand, in ascending id order: from another area, far enough away to
    throw (`NEAREST_CACHE_THROW`), an attacker sees it. A small or closed region has none."""
    if sim.ray_visibility is None:
        return ()
    centers = np.asarray([a.center for a in sim.areas], np.float64)
    sees = np.unpackbits(np.asarray(sim.ray_visibility), axis=1)[:, : len(centers)].astype(bool)
    far = np.linalg.norm(centers[:, None] - centers[None], axis=-1) >= NEAREST_CACHE_THROW
    return tuple(sorted(a.id for a, some in zip(sim.areas, (sees & far).any(axis=0), strict=True) if some))


def is_cache_stage(config: Level1Config) -> bool:
    """Whether every round of the stage of `config` is about a cache."""
    return config.stage.features.objectives == "cache"


def area_rounds(config: Level1Config) -> Level1Config:
    """`config` for rounds whose goal is an area: in a stage with a cache they are played without one."""
    if not is_cache_stage(config):
        return config
    features = replace(config.stage.features, objectives="none")
    return replace(config, stage=replace(config.stage, features=features))


def with_sites(sims: Sequence[SimMap]) -> list[SimMap]:
    """The regions of `sims` that a cache can stand in, in their order."""
    return [sim for sim in sims if cache_sites(sim)]


def attacks_cache(task: Task) -> bool:
    """Whether the side with `task` must destroy the cache."""
    return task.cache and task.kind == "take"


def cache_stage(sim: SimMap, site: int, attackers: int, defenders: int) -> SimStage:
    """The one stage of a cache round: the cache in the area `site`, and the spawn zone of each team."""
    where = next(a.center for a in sim.areas if a.id == site)
    away = {a.id: math.dist(a.center, where) for a in sim.areas}
    order = sorted(away, key=lambda a: (away[a], a))
    count = max(1, round(len(order) * SPAWN_SHARE))
    return SimStage(
        0,
        SimObjective("cache", where, (site,)),
        SimZone("attackers", attackers, (), tuple(sorted(order[-count:]))),
        SimZone("defenders", defenders, (), tuple(sorted(order[:count]))),
    )


def cache_round(sim: SimMap, config: Level1Config, tasks: Sequence[Task]) -> tuple[SimMap, Level1Config]:
    """The map and the config that a game with `tasks` plays (the first task is the learners' team's): unchanged unless
    the goal is a cache or a supply place (`mapgen.sim.level1supply`). The side whose task is to take a cache
    attacks."""
    if any(task.supply for task in tasks):
        return supply_round(sim, config, tasks)
    if not any(task.cache for task in tasks):
        return sim, config
    if not config.heads:
        raise Level1EnvError("a round with a weapon cache needs Level1Config.heads: only an order throws at it")
    teams = (LEARNER_TEAM, OPPONENT_TEAM) if attacks_cache(tasks[0]) else (OPPONENT_TEAM, LEARNER_TEAM)
    features = config.stage.features
    features = replace(features, objectives="cache", explosives=replace(features.explosives, frag=True, launcher=True))
    stage = cache_stage(sim, tasks[0].area, *teams)
    return (
        replace(sim, attacking_team=teams[0], stages=(stage,)),
        replace(config, stage=replace(config.stage, features=features)),
    )


__all__ = [
    "SPAWN_SHARE",
    "area_rounds",
    "attacks_cache",
    "cache_round",
    "cache_sites",
    "cache_stage",
    "is_cache_stage",
    "with_sites",
]
