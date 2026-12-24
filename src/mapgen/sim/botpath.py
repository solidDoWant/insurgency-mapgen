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

The game's search never enters an area again that it left on a cheaper way. So where the shortest walk from the end of
the dear part leads back through the areas the bot came by, the path goes round them. At the next path, from its new
place, the bot may turn back: guards walk to and fro and need twice the shortest walk and more.

The walk tables of the policies hold the shortest walks. `first_edges` searches until the shortest walk is what is left
and gives the edges up to there; after the last one the bot follows the table.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.model.navgraph import STEP_HEIGHT
from mapgen.sim.countedareas import counted_in, counted_links
from mapgen.sim.joined import rows_of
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
ROUNDS: Final = 16
POPS: Final = 6
ADDS: Final = 24
# So many of the best ends are tried, and so many areas of the shortest walk after each are looked at.
ENDS: Final = 4
AFTER: Final = 16


class PathTables(NamedTuple):
    """The links of a map as the search reads them, by area index (V) and edge index (E)."""

    edges: Any  # V x K: the edges that a bot in each area can take, -1 past the last one
    target: Any  # E: the area that a bot counts as standing in at the edge's end (`mapgen.sim.countedareas`)
    length: Any  # E: units from center to center
    factor: Any  # E: what the step and the area at its end multiply that by
    ids: Any  # V: the nav's area numbers


def path_tables(sim_map: SimMap, pad: Callable[[Any, float, Sequence[int]], Any]) -> PathTables:
    """The links that a stock bot walks, each table padded by `pad` (`JaxBatch.padded`)."""
    index = {a.id: i for i, a in enumerate(sim_map.areas)}
    leaving: list[list[int]] = [[] for _ in sim_map.areas]
    counted, usable = counted_in(sim_map, "stock_bot"), sim_map.usable_edges("stock_bot")
    ends = np.array([(index[e.source], index[e.target]) for _, e in usable], np.int64).reshape(-1, 2)
    none = np.zeros(max(len(usable), len(counted)))
    links = counted_links(ends[:, 0], ends[:, 1], none[: len(usable)], counted, none)
    for number, area in zip(links[0].tolist(), links[1].tolist(), strict=True):
        leaving[area].append(usable[number][0])
    edges = np.full((len(leaving), max(1, *map(len, leaving))), -1, np.int32)
    for row, numbers in zip(edges, leaving, strict=True):
        row[: len(numbers)] = numbers
    centers = np.array([a.center for a in sim_map.areas], np.float32).reshape(-1, 3)
    # A map without a link gets one blank one, as in the batch.
    every = [(index[e.source], index[e.target], e.kind in STEPS) for e in sim_map.edges] or [(0, 0, False)]
    source, target, steep = (np.array(column) for column in zip(*every, strict=True))
    avoid = np.array([bool(a.attributes & AVOID) for a in sim_map.areas], bool)
    factor = np.where(steep, STEP_COST, 1.0) * np.where(avoid[target], AVOID_COST, 1.0)
    return PathTables(
        jnp.asarray(pad(edges, -1, (0, 1))),
        jnp.asarray(pad(counted[target].astype(np.int32), 0, (0,))),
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


class _Search(NamedTuple):
    """The areas a search has reached, `1 + ROUNDS * ADDS`: each with its number (-1 for none), what the way to it
    costs, the edge and the slot it came from and the shortest walk left from it, whether the search has opened it,
    whether a cheaper way to it came later, and whether a path may end there."""

    area: Any
    cost: Any
    came: Any
    parent: Any
    to_go: Any
    opened: Any
    dead: Any
    ends: Any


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
    first = _Search(
        area=jnp.full(size, -1, jnp.int32).at[0].set(start),
        cost=jnp.full(size, jnp.inf, jnp.float32).at[0].set(1.0),
        came=jnp.full(size, -1, jnp.int32),
        parent=jnp.zeros(size, jnp.int32),
        to_go=jnp.full(size, jnp.inf, jnp.float32).at[0].set(left(start)),
        opened=jnp.zeros(size, jnp.bool_),
        dead=jnp.zeros(size, jnp.bool_),
        ends=jnp.zeros(size, jnp.bool_),
    )

    def comes_back(of: _Search, slots: Any) -> tuple[Any, Any]:
        """Whether the shortest walk from the areas in `slots` comes back to one that a cheaper way reached, which the
        game's search doesn't enter again, and the first areas of those walks."""
        at, back, after = of.area[slots], jnp.zeros(slots.shape, jnp.bool_), []
        for _ in range(AFTER):
            edge = onward(jnp.maximum(at, 0))
            at = jnp.where((at >= 0) & (edge >= 0), tables.target[jnp.maximum(edge, 0)], -1)
            after.append(at)
            inside = (at[:, None] == of.area[None, :]) & (of.cost[None, :] < of.cost[slots][:, None]) & of.opened
            back |= (inside & (at >= 0)[:, None]).any(axis=1)
        return back, jnp.stack(after)

    def search(step: Any, of: _Search) -> _Search:
        area, cost, came, parent, to_go, opened, dead, ends = of
        total = jnp.where(dead, jnp.inf, cost + to_go)
        best, popped = jax.lax.top_k(-jnp.where(opened, jnp.inf, total), POPS)
        # Nothing that costs more than the end it has is worth a look.
        good = jnp.isfinite(best) & (-best < jnp.where(ends, total, jnp.inf).min())
        opened = opened.at[popped].max(good)
        # The path ends in the search where the rest is the shortest walk: at the goal, or where the way costs its
        # length alone and that walk doesn't come back. Where it does, the search goes on and finds the way round.
        back, _ = comes_back(of._replace(opened=opened), popped)
        done = good & ((to_go[popped] <= 0.0) | ((cost[popped] > SIMPLE_FROM) & ~back))
        ends, good = ends.at[popped].max(done), good & ~done
        edges = rows_of(tables.edges, jnp.maximum(area[popped], 0), -1)
        links = jnp.maximum(edges, 0)
        heads = tables.target[links]
        length = tables.length[links]
        wish = preference(tables.ids[heads], bot, now)
        dear = step_cost(
            length, kind=kind, factor=tables.factor[links], wish=wish, mates=mates(heads), paths=paths(heads)
        )
        so_far = cost[popped][:, None]
        new = so_far + jnp.where(so_far <= SIMPLE_FROM, dear, length)
        heads, links, rest = heads.ravel(), links.ravel(), left(heads).ravel()
        new = jnp.where((good[:, None] & (edges >= 0)).ravel() & jnp.isfinite(rest), new.ravel(), jnp.inf)
        # Each area keeps its cheapest way alone.
        known = ((heads[:, None] == area[None, :]) & (cost[None, :] <= new[:, None])).any(axis=1)
        rank = jnp.arange(new.shape[0])
        beaten = (new[None, :] < new[:, None]) | ((new[None, :] == new[:, None]) & (rank[None, :] < rank[:, None]))
        known |= ((heads[:, None] == heads[None, :]) & beaten).any(axis=1)
        new = jnp.where(known, jnp.inf, new)
        least, taken = jax.lax.top_k(-(new + rest), min(ADDS, new.shape[0]))
        fine = jnp.isfinite(least)
        slots = 1 + step * ADDS + jnp.arange(taken.shape[0])
        return _Search(
            area=area.at[slots].set(jnp.where(fine, heads[taken], -1)),
            cost=cost.at[slots].set(jnp.where(fine, new[taken], jnp.inf)),
            came=came.at[slots].set(jnp.where(fine, links[taken], -1)),
            parent=parent.at[slots].set(popped[taken // edges.shape[1]]),
            to_go=to_go.at[slots].set(jnp.where(fine, rest[taken], jnp.inf)),
            opened=opened,
            dead=dead | ((area[:, None] == heads[taken][None, :]) & fine[None, :]).any(axis=1),
            ends=ends,
        )

    found_all = jax.lax.fori_loop(0, ROUNDS, search, first)
    area, cost, came, parent, to_go, opened, dead, ends = found_all
    # Where an area costs little more than its length the search ends before that. What is left counts as its length.
    done = ~dead & (ends | ((kind != DEFAULT) & ~opened))
    total, last = jax.lax.top_k(-jnp.where(done, cost + to_go, jnp.inf), ENDS)
    back, after = comes_back(found_all, last)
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
    walked = jnp.concatenate([jnp.stack(through), after[:, pick]])
    short = jnp.concatenate([jnp.full(ROUNDS, -1, jnp.int32), jnp.stack(plain)])
    return jnp.where(found, jnp.stack(way), -1).astype(jnp.int32), jnp.where(found, walked, short).astype(jnp.int32)
