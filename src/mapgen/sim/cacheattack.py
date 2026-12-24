"""How scripted attackers destroy a cache: the one rule of the levels that play it.

A bot that has the cache in reach of an explosive it carries stops there and throws it, one item at a time, the
launcher first. A thrown item goes at the area whose middle, where a throw is aimed, is nearest the cache
(`cache_aim`). No bot throws one while it stands where a frag at the cache would kill it: it walks to the middle of its
area first, which is farther away. When no living bot has an explosive any more, all go back to their spawn zone for a
new kit. A bot that has thrown a charge (`c4`) goes away at once (`shelter_areas`): the charge goes off when its blast
does not reach the bot any more."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.explosive_use import C4, FIRE, FRAG, INCENDIARY, LAUNCHER
from mapgen.sim.explosives import ExplosiveTables, explosive_facts
from mapgen.sim.grenadeenv import ENTITIES
from mapgen.sim.kitreport import REPORTED_KINDS
from mapgen.sim.map import SimMap
from mapgen.sim.thrown import default_definitions

# The kinds that destroy a cache, in the order they are used, and the nearest they are thrown from: half the blast
# radius of a frag, so the thrower and the bots with it live. Both are model choices. A charge has no
# such distance, as its thrower goes away before it goes off; it comes last, for its throw is the shortest.
CACHE_KINDS: Final = (LAUNCHER, FRAG, INCENDIARY, FIRE, C4)
NEAREST_CACHE_THROW: Final = 375.0
# How much farther than the radius of the blast an area has to be from the cache to be out of it: the charge does not
# lie at the cache itself, nor the bot in the middle of the area.
SHELTER_MARGIN: Final = 200.0
# The kinds that are thrown by hand and go off where they land, near the thrower or not.
THROWN_KINDS: Final = (FRAG, INCENDIARY, FIRE)


def lethal_distance() -> float:
    """How near to the middle of a frag's blast a player with full health dies: damage x (1 - distance / radius)."""
    frag = explosive_facts()[default_definitions()["frag"]]
    return frag["radius"].value * (1.0 - FULL_HEALTH / frag["damage"].value)


def stands_near(position: Any, cache: Any) -> Any:
    """Whether each bot (... x 3) stands where a frag at its cache (... x 3) kills it."""
    return jnp.linalg.norm(position - cache, axis=-1) < lethal_distance()


class CachePlan(NamedTuple):
    """What each of P bots does about the cache (each ... x P)."""

    throws: Any  # it stops and throws now
    kind: Any  # the `REPORTED_KINDS` index of the item it throws
    stops: Any  # it stands: it throws, or it waits for the item it threw
    goes_back: Any  # it goes to `resupply_areas` for a new kit
    leaves: Any  # it goes to `shelter_areas`, away from its charge
    backs_off: Any  # it has a thrown item for here and stands too near: it walks to the middle of its area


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


def shelter_areas(sim: SimMap) -> np.ndarray[Any, Any]:
    """S nav area ids: where an attacker of each stage goes from the charge it laid at a cache. That is its place for a
    new kit (`resupply_areas`) when the blast does not get there, else the nearest area to it that is far from the cache
    or does not see it. With no such area it is the place for the kit; -1 in a stage with no cache or no zone."""
    ids = [a.id for a in sim.areas]
    centers = np.asarray([a.center for a in sim.areas], np.float64)
    radius = float(explosive_facts()[ENTITIES["c4"]]["radius"].value) + SHELTER_MARGIN
    homes = resupply_areas(sim)[:, 0]
    out = np.full(len(sim.stages), -1, np.int32)
    assert sim.ray_visibility is not None
    for s, stage in enumerate(sim.stages):
        if stage.objective is None or stage.objective.kind != "cache" or homes[s] < 0:
            continue
        at = ids.index(stage.objective_areas[0])
        sees = (np.asarray(sim.ray_visibility)[:, at >> 3] & (0x80 >> (at & 7))) > 0
        sees[at] = True  # an area is not in its own row
        far = np.linalg.norm(centers - np.asarray(stage.objective.position), axis=1) > radius
        way = np.linalg.norm(centers - centers[ids.index(int(homes[s]))], axis=1)
        safe = np.flatnonzero(far | ~sees)
        out[s] = ids[safe[np.argmin(way[safe])]] if len(safe) else homes[s]
    return out


def cache_aim(sim: SimMap, tables: ExplosiveTables) -> np.ndarray[Any, Any]:
    """S nav area ids: where the scripted attackers of each stage throw by hand. A throw is aimed at the middle of an
    area, so it is the area whose middle is nearest the cache, among those that see the cache's area and have a throw.
    -1 in a stage with no cache."""
    ids = [a.id for a in sim.areas]
    centers = np.asarray([a.center for a in sim.areas], np.float64)
    assert sim.ray_visibility is not None
    thrown_at = np.unpackbits(np.asarray(tables.throw), axis=1, count=len(ids)).any(axis=0)
    out = np.full(len(sim.stages), -1, np.int32)
    for s, stage in enumerate(sim.stages):
        if stage.objective is None or stage.objective.kind != "cache":
            continue
        out[s] = stage.objective_areas[0]
        at = ids.index(stage.objective_areas[0])
        sees = (np.asarray(sim.ray_visibility)[:, at >> 3] & (0x80 >> (at & 7))) > 0
        sees[at] = True
        off = np.linalg.norm(centers - np.asarray(stage.objective.position), axis=1)
        found = np.flatnonzero(sees & thrown_at)
        if len(found):
            out[s] = ids[found[np.argmin(off[found])]]
    return out


def cache_reach(sim: SimMap, tables: ExplosiveTables, on: Sequence[bool]) -> np.ndarray[Any, Any]:
    """S x A x len(REPORTED_KINDS): whether an item of each kind takes the cache of each stage from each area, the areas
    in ascending id order. A thrown kind reaches the cache's area by the throw table, a launcher round when the areas
    see each other, and a charge by its own landing table, and always in the cache's own area, where a bot plants it.
    `on` are the switches of the kinds (`ExplosiveFeatures.enabled`). False in a stage with no cache."""
    count = len(sim.areas)
    order = np.argsort([a.id for a in sim.areas], kind="stable")
    index = {a.id: i for i, a in enumerate(sim.areas)}
    centers = np.asarray([a.center for a in sim.areas], np.float64)
    assert sim.ray_visibility is not None
    aims = cache_aim(sim, tables)
    out = np.zeros((len(sim.stages), count, len(REPORTED_KINDS)), bool)
    for s, stage in enumerate(sim.stages):
        if stage.objective is None or stage.objective.kind != "cache":
            continue
        at = index[stage.objective_areas[0]]
        bit = 0x80 >> (at & 7)
        sees = (np.asarray(sim.ray_visibility)[:, at >> 3] & bit) > 0
        aim = [a.id for a in sim.areas].index(int(aims[s]))
        throws = (np.asarray(tables.throw)[:, aim >> 3] & (0x80 >> (aim & 7))) > 0
        far = np.linalg.norm(centers - np.asarray(stage.objective.position), axis=1) >= NEAREST_CACHE_THROW
        for kind in CACHE_KINDS:
            if kind != C4 and kind < len(on) and on[kind]:
                out[s, :, kind] = (sees if kind == LAUNCHER else throws) & far
        if len(on) > C4 and on[C4]:
            out[s, :, C4] = _charge_reaches(tables, at)
            out[s, at, C4] = True
    return out[:, order]


def _charge_reaches(tables: ExplosiveTables, target: int) -> np.ndarray[Any, Any]:
    """Per area whether a standing player there can throw a charge at the area with index `target`."""
    assert tables.landing is not None
    valid = np.asarray(tables.landing.valid)[..., list(ENTITIES).index("c4")]
    if tables.targets is None:
        return valid[:, target]
    column = np.flatnonzero(np.asarray(tables.targets) == target)
    return valid[:, column[0]] if len(column) else np.zeros(len(valid), bool)


def goes_on(held: Any, area: Any, cache: Any) -> Any:
    """Whether each bot (... x P) that is to use a charge walks on instead of stopping: in the area of the cache, where
    it plants the charge at the first surface that it comes near to. `area` and `cache` are the areas of the bots and
    of the cache."""
    return held[..., C4] & (area == cache)


def cache_plan(
    held: Any, reach: Any, alive: Any, waits: Any, known: Any = True, *, laid: Any = False, near: Any = False
) -> CachePlan:
    """What the bots of one side do at a stage with a cache. For each bot (... x P): the kinds it has left (`held`,
    ... x P x len(REPORTED_KINDS)), the kinds that take the cache from where it stands (`reach`, the same shape: a row
    of `cache_reach`), whether it lives, and whether an item it threw has not gone off yet. `known` (broadcast against
    ... x P) is False where nobody knows yet what the bots carry, so they do not go back. `laid` (the same) is True for
    a bot that threw a charge and has no new kit yet. `near` (the same) is True for a bot that stands where a frag at
    the cache kills it (`stands_near`)."""
    kinds = jnp.asarray(CACHE_KINDS)
    can = (held & reach)[..., kinds] & alive[..., None]
    laid = jnp.asarray(laid, jnp.bool_)
    waits = waits & ~laid
    near = jnp.broadcast_to(jnp.asarray(near, jnp.bool_), can.shape[:-1])
    by_hand = jnp.isin(kinds, jnp.asarray(THROWN_KINDS))
    close = (can & by_hand).any(axis=-1) & near & ~waits & ~laid
    can = can & ~(by_hand & near[..., None])
    throws = can.any(axis=-1) & ~waits & ~laid
    left = (held[..., kinds].any(axis=-1) & alive).any(axis=-1, keepdims=True)
    return CachePlan(
        throws,
        kinds[jnp.argmax(can, axis=-1)],
        throws | waits,
        known & ~left & ~waits & ~laid,
        laid & alive,
        close & ~throws,
    )


__all__ = [
    "CACHE_KINDS",
    "NEAREST_CACHE_THROW",
    "THROWN_KINDS",
    "CachePlan",
    "cache_aim",
    "cache_plan",
    "cache_reach",
    "goes_on",
    "lethal_distance",
    "resupply_areas",
    "shelter_areas",
    "stands_near",
]
