"""How scripted attackers destroy a cache: the one rule of the levels that play it.

A bot that has the cache in reach of an explosive it carries stops there and throws it, one item at a time, the
launcher first. When no living bot has one any more, all go back to their spawn zone for a new kit."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.sim.explosive_use import FIRE, FRAG, INCENDIARY, LAUNCHER
from mapgen.sim.explosives import ExplosiveTables
from mapgen.sim.kitreport import REPORTED_KINDS
from mapgen.sim.map import SimMap

# The kinds that destroy a cache, in the order they are used, and the nearest they are thrown from: half the blast
# radius of a frag, so the thrower and the bots with it live. Both are model choices.
CACHE_KINDS: Final = (LAUNCHER, FRAG, INCENDIARY, FIRE)
NEAREST_CACHE_THROW: Final = 375.0


class CachePlan(NamedTuple):
    """What each of P bots does about the cache (each ... x P)."""

    throws: Any  # it stops and throws now
    kind: Any  # the `REPORTED_KINDS` index of the item it throws
    stops: Any  # it stands: it throws, or it waits for the item it threw
    goes_back: Any  # it goes to `resupply_areas` for a new kit


def resupply_areas(sim: SimMap) -> np.ndarray[Any, Any]:
    """S x 2 nav area ids: where a bot of each side (attackers first) gets a new kit in each stage. Of the side's spawn
    zone it is the area nearest the objective; -1 with no zone."""
    centers = {a.id: np.asarray(a.center) for a in sim.areas}
    out = np.full((len(sim.stages), 2), -1, np.int32)
    for s, stage in enumerate(sim.stages):
        for k, zone in enumerate((stage.attacker_spawn, stage.defender_spawn)):
            areas = [a for a in zone.nav_areas if a in centers] if zone is not None else []
            if areas:
                goal = centers[areas[0]] if stage.objective is None else np.asarray(stage.objective.position)
                out[s, k] = min(areas, key=lambda a: (float(np.linalg.norm(centers[a] - goal)), a))
    return out


def cache_reach(sim: SimMap, tables: ExplosiveTables, on: Sequence[bool]) -> np.ndarray[Any, Any]:
    """S x A x len(REPORTED_KINDS): whether an item of each kind takes the cache of each stage from each area, the areas
    in ascending id order. A thrown kind reaches the cache's area by the throw table, a launcher round when the areas
    see each other. `on` are the switches of the kinds (`ExplosiveFeatures.enabled`). False in a stage with no cache."""
    count = len(sim.areas)
    order = np.argsort([a.id for a in sim.areas], kind="stable")
    index = {a.id: i for i, a in enumerate(sim.areas)}
    centers = np.asarray([a.center for a in sim.areas], np.float64)
    assert sim.ray_visibility is not None
    out = np.zeros((len(sim.stages), count, len(REPORTED_KINDS)), bool)
    for s, stage in enumerate(sim.stages):
        if stage.objective is None or stage.objective.kind != "cache":
            continue
        at = index[stage.objective_areas[0]]
        bit = 0x80 >> (at & 7)
        sees = (np.asarray(sim.ray_visibility)[:, at >> 3] & bit) > 0
        throws = (np.asarray(tables.throw)[:, at >> 3] & bit) > 0
        far = np.linalg.norm(centers - np.asarray(stage.objective.position), axis=1) >= NEAREST_CACHE_THROW
        for kind in CACHE_KINDS:
            if kind < len(on) and on[kind]:
                out[s, :, kind] = (sees if kind == LAUNCHER else throws) & far
    return out[:, order]


def cache_needs(sim: SimMap, on: Sequence[bool]) -> frozenset[str]:
    """The kinds of explosives of which the attackers of `sim` must have one in every round: those that destroy a cache
    and are switched on (`ExplosiveFeatures.enabled`). Empty on a map with no cache."""
    cache = any(s.objective is not None and s.objective.kind == "cache" for s in sim.stages)
    return frozenset(REPORTED_KINDS[k] for k in CACHE_KINDS if cache and k < len(on) and on[k])


def cache_plan(held: Any, reach: Any, alive: Any, waits: Any, known: Any = True) -> CachePlan:
    """What the bots of one side do at a stage with a cache. For each bot (... x P): the kinds it has left (`held`,
    ... x P x len(REPORTED_KINDS)), the kinds that take the cache from where it stands (`reach`, the same shape: a row
    of `cache_reach`), whether it lives, and whether an item it threw has not gone off yet. `known` (broadcast against
    ... x P) is False where nobody knows yet what the bots carry, so they do not go back."""
    kinds = jnp.asarray(CACHE_KINDS)
    can = (held & reach)[..., kinds] & alive[..., None]
    throws = can.any(axis=-1) & ~waits
    left = (held[..., kinds].any(axis=-1) & alive).any(axis=-1, keepdims=True)
    return CachePlan(throws, kinds[jnp.argmax(can, axis=-1)], throws | waits, known & ~left & ~waits)


__all__ = [
    "CACHE_KINDS",
    "NEAREST_CACHE_THROW",
    "CachePlan",
    "cache_needs",
    "cache_plan",
    "cache_reach",
    "resupply_areas",
]
