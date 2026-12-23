"""The way a stock bot walks to its goal, by the game's own path cost.

`CINSPathFollower::ComputePath` searches the nav with A* and the cost of `CINSNextBotPathCost` (static read of the
server library). While the cost of the way so far is at most `SIMPLE_FROM`, an area costs more than its length:

- a bot on its way to guard a place (route type `DEFAULT`) pays `1 + 50 (1 + cos(area id x bot x slot))` times as much,
  1 to 101 times. The slot is the number of the 10 seconds the round is in, so each bot has its own cheap and dear areas
  and gets others every 10 seconds;
- every living teammate in the area adds 5 times its length;
- a step up or down of more than the step height (`STEPS`) costs 3 times as much, and an area that the nav marks to be
  avoided 10 times;
- the paths of n teammates through the area add half its length to the power of n, n at most 3 (on the route types
  `FASTEST` and `SAFEST` half its length times n).

From there on an area costs its length alone. So a bot goes a cheap way out of where it is and then the shortest one.
A guard asks for a new path every `GUARD_EVERY` seconds, each time from where it then stands. That makes its walks much
longer than the shortest ones. The other walks keep a path for `PATH_FOR` seconds.

The walk tables of the policies hold the shortest walks. `first_edges` searches the part of the way that costs more and
gives its edges; after the last one the bot follows the table.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.model.navgraph import STEP_HEIGHT
from mapgen.sim.map import SimMap

# No path at all, the game's route types, and `FASTEST` for a bot that asks for a new path as often as a guard.
NO_PATH, DEFAULT, FASTEST, SAFEST, HELD = range(5)
# `ins_bot_path_simplify_range`, the same in the recorded rounds.
SIMPLE_FROM: Final = 1000.0
SLOT: Final = 10.0
SPREAD: Final = 50.0
MATE_COST: Final = 5.0
STEP_COST: Final = 3.0
STEPS: Final = ("jump", "drop")  # the kinds of links with such a step
AVOID_COST: Final = 10.0
AVOID: Final = 0x80  # the nav attribute
SHARED: Final = 0.5
MOST_SHARED: Final = 3
GUARD_EVERY: Final = 1.5
PATH_FOR: Final = 30.0
# The search opens the `POPS` most promising areas at once, `ROUNDS` times, and keeps `ADDS` new ones each time.
ROUNDS: Final = 8
POPS: Final = 4
ADDS: Final = 16
# So many of the best ends are tried, and so many areas of the shortest walk after each are looked at.
ENDS: Final = 4
AFTER: Final = 16


class PathTables(NamedTuple):
    """The links of a map as the search reads them, by area index (V) and edge index (E)."""

    edges: Any  # V x K: the edges that leave each area, -1 past the last one
    target: Any  # E
    length: Any  # E: units from center to center
    factor: Any  # E: what the step and the area at its end multiply that by
    ids: Any  # V: the nav's area numbers


def path_tables(sim_map: SimMap, pad: Callable[[Any, float, Sequence[int]], Any]) -> PathTables:
    """The links that a stock bot walks, each table padded by `pad` (`JaxBatch.padded`)."""
    index = {a.id: i for i, a in enumerate(sim_map.areas)}
    leaving: list[list[int]] = [[] for _ in sim_map.areas]
    for number, edge in sim_map.usable_edges("stock_bot"):
        leaving[index[edge.source]].append(number)
    edges = np.full((len(leaving), max(1, *map(len, leaving))), -1, np.int32)
    for row, numbers in zip(edges, leaving, strict=True):
        row[: len(numbers)] = numbers
    centers = np.array([a.center for a in sim_map.areas], np.float32).reshape(-1, 3)
    # A map without a link gets one blank one, as in the batch.
    ends = [(index[e.source], index[e.target], e.kind in STEPS) for e in sim_map.edges] or [(0, 0, False)]
    source, target, steep = (np.array(column) for column in zip(*ends, strict=True))
    avoid = np.array([bool(a.attributes & AVOID) for a in sim_map.areas], bool)
    factor = np.where(steep, STEP_COST, 1.0) * np.where(avoid[target], AVOID_COST, 1.0)
    return PathTables(
        jnp.asarray(pad(edges, -1, (0, 1))),
        jnp.asarray(pad(target.astype(np.int32), 0, (0,))),
        jnp.asarray(pad(np.linalg.norm(centers[target] - centers[source], axis=1).astype(np.float32), 0.0, (0,))),
        jnp.asarray(pad(factor.astype(np.float32), 1.0, (0,))),
        jnp.asarray(pad(np.array([a.id for a in sim_map.areas], np.int32), 0, (0,))),
    )


def nav_areas_under(sim_map: SimMap) -> np.ndarray[Any, np.dtype[np.int64]]:
    """For each area (by index) the one that the game's bots count as standing in: a surface that only a jump reaches
    (`mapgen.sim.climbs`) isn't in the game's nav. `CINSPathFollower::ComputePath` starts at the nav area nearest to the
    bot (`GetNearestNavArea`, static read), so there it is the highest one under the surface, else the nearest."""
    index = {a.id: i for i, a in enumerate(sim_map.areas)}
    walked = {a for e in sim_map.edges if e.stock_bots for a in (e.source, e.target)}
    jumped = {e.target for e in sim_map.edges if e.kind == "jump" and not e.stock_bots}
    under = np.arange(len(sim_map.areas))
    surfaces = np.array(sorted(index[a] for a in jumped - walked), np.int64)
    if not len(surfaces):
        return under
    corners = np.array([a.corners for a in sim_map.areas], np.float64)
    low, high = corners.min(axis=1), corners.max(axis=1)
    centers = np.array([a.center for a in sim_map.areas], np.float64)
    nav = np.setdiff1d(under, surfaces)
    for i in surfaces:
        beside = np.maximum(0.0, np.maximum(low[nav] - centers[i], centers[i] - high[nav]))
        over = (beside[:, :2] == 0.0).all(axis=1) & (low[nav, 2] <= centers[i][2] + STEP_HEIGHT)
        rank = np.where(over, -high[nav, 2], np.inf) if over.any() else np.linalg.norm(beside, axis=1)
        under[i] = nav[np.argmin(rank)]
    return under


def preference(area_id: Any, bot: Any, now: Any) -> Any:
    """How many times its length an area costs the bot with this entity number on the route type `DEFAULT`."""
    slot = jnp.floor(now / SLOT).astype(jnp.uint32) + 1
    drawn = area_id.astype(jnp.uint32) * jnp.asarray(bot).astype(jnp.uint32) * slot
    return 1.0 + SPREAD * (1.0 + jnp.cos(drawn.astype(jnp.float32)))


def step_cost(length: Any, *, kind: Any, factor: Any, wish: Any, mates: Any, paths: Any) -> Any:
    """What the way into an area costs while the way so far costs at most `SIMPLE_FROM`: its `length`, times the
    `factor` of `PathTables`, the bot's `preference` (`wish`) the living teammates in it and the paths of others."""
    shared = jnp.minimum(paths, MOST_SHARED).astype(jnp.float32)
    crowd = jnp.where(kind == DEFAULT, SHARED * length**shared, SHARED * length * shared)
    dear = length * factor * (1.0 + MATE_COST * mates)
    return jnp.where(shared > 0, crowd, 0.0) + jnp.where(kind == DEFAULT, wish, 1.0) * dear


def first_edges(  # noqa: PLR0915, PLR0917 - the pieces of one search
    tables: PathTables,
    left: Callable[[Any], Any],
    onward: Callable[[Any], Any],
    start: Any,
    kind: Any,
    bot: Any,
    now: Any,
    mates: Callable[[Any], Any],
    paths: Callable[[Any], Any],
) -> tuple[Any, Any]:
    """The edges at the start of one bot's path that costs least, last one first (`ROUNDS`, -1 for none), and the areas
    of the path (`ROUNDS + AFTER`, -1 for none).

    `left` gives how long the shortest walk from an area to the goal is, infinite without one, and `onward` its first
    edge, -1 at the end. `mates` and `paths` give how many living teammates are in an area and how many of their paths
    go through it."""
    size = 1 + ROUNDS * ADDS
    area = jnp.full(size, -1, jnp.int32).at[0].set(start)
    cost = jnp.full(size, jnp.inf, jnp.float32).at[0].set(1.0)
    came = jnp.full(size, -1, jnp.int32)  # the edge
    parent = jnp.zeros(size, jnp.int32)
    to_go = jnp.full(size, jnp.inf, jnp.float32).at[0].set(left(start))
    opened, dead = jnp.zeros(size, jnp.bool_), jnp.zeros(size, jnp.bool_)
    for step in range(ROUNDS):
        waits = jnp.where(opened | dead | (to_go <= 0.0), jnp.inf, cost + to_go)
        best, popped = jax.lax.top_k(-waits, POPS)
        good = jnp.isfinite(best)
        opened = opened.at[popped].max(good)
        edges = tables.edges[jnp.maximum(area[popped], 0)]
        links = jnp.maximum(edges, 0)
        ends = tables.target[links]
        length = tables.length[links]
        wish = preference(tables.ids[ends], bot, now)
        dear = step_cost(
            length, kind=kind, factor=tables.factor[links], wish=wish, mates=mates(ends), paths=paths(ends)
        )
        so_far = cost[popped][:, None]
        new = so_far + jnp.where(so_far <= SIMPLE_FROM, dear, length)
        ends, links, rest = ends.ravel(), links.ravel(), left(ends).ravel()
        new = jnp.where((good[:, None] & (edges >= 0)).ravel() & jnp.isfinite(rest), new.ravel(), jnp.inf)
        # Each area keeps its cheapest way alone.
        known = ((ends[:, None] == area[None, :]) & (cost[None, :] <= new[:, None])).any(axis=1)
        rank = jnp.arange(new.shape[0])
        beaten = (new[None, :] < new[:, None]) | ((new[None, :] == new[:, None]) & (rank[None, :] < rank[:, None]))
        known |= ((ends[:, None] == ends[None, :]) & beaten).any(axis=1)
        new = jnp.where(known, jnp.inf, new)
        total, taken = jax.lax.top_k(-(new + rest), min(ADDS, new.shape[0]))
        fine = jnp.isfinite(total)
        slots = 1 + step * ADDS + jnp.arange(taken.shape[0])
        dead |= ((area[:, None] == ends[taken][None, :]) & fine[None, :]).any(axis=1)
        area = area.at[slots].set(jnp.where(fine, ends[taken], -1))
        cost = cost.at[slots].set(jnp.where(fine, new[taken], jnp.inf))
        came = came.at[slots].set(jnp.where(fine, links[taken], -1))
        parent = parent.at[slots].set(popped[taken // edges.shape[1]])
        to_go = to_go.at[slots].set(jnp.where(fine, rest[taken], jnp.inf))
    # The path ends in the search where the way costs its length alone, or at the goal. The shortest walk from there
    # must not come back to an area that a cheaper way reached: the game's search does not enter one again.
    done = (cost > SIMPLE_FROM) | (to_go <= 0.0)
    # Where an area costs little more than its length the search ends before that. What is left counts as its length.
    done = ~dead & (done | ((kind != DEFAULT) & ~opened))
    total, last = jax.lax.top_k(-jnp.where(done, cost + to_go, jnp.inf), ENDS)
    at, back, after = area[last], jnp.zeros(ENDS, jnp.bool_), []
    for _ in range(AFTER):
        edge = onward(jnp.maximum(at, 0))
        at = jnp.where((at >= 0) & (edge >= 0), tables.target[jnp.maximum(edge, 0)], -1)
        after.append(at)
        inside = (at[:, None] == area[None, :]) & (cost[None, :] < cost[last][:, None]) & opened[None, :]
        back |= (inside & (at >= 0)[:, None]).any(axis=1)
    total = jnp.where(back, -jnp.inf, total)
    pick = jnp.argmax(total)
    found = jnp.isfinite(total[pick])
    slot, way, through = last[pick], [], []
    for _ in range(ROUNDS):
        way.append(came[slot])
        through.append(jnp.where(came[slot] >= 0, area[slot], -1))
        slot = parent[slot]
    # Without an end the bot takes the shortest walk.
    plain, at = [], start
    for _ in range(AFTER):
        edge = onward(at)
        at = jnp.where(edge >= 0, tables.target[jnp.maximum(edge, 0)], at)
        plain.append(jnp.where(edge >= 0, at, -1))
    walked = jnp.concatenate([jnp.stack(through), jnp.stack(after)[:, pick]])
    short = jnp.concatenate([jnp.full(ROUNDS, -1, jnp.int32), jnp.stack(plain)])
    return jnp.where(found, jnp.stack(way), -1).astype(jnp.int32), jnp.where(found, walked, short).astype(jnp.int32)
