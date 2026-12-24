"""A commander's orders as the learned level 1 holds them: what comes into force at a tick, the route of each, and what
the team knows of them.

Level 1's memory (`Level1Env.remembers`) keeps for each commanded team the orders its bots hold (`HeldRows`, entries
``held.TEAM.*``), the last `SHARE_DELAY` of them (``share.*``), those that the team knows (``told.*``) and what the
commander asked of each bot last (``asked.*``). The step of `Level2Env` and the play in one call share `start_due`."""

from __future__ import annotations

import functools
from collections.abc import Collection, Mapping
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level1watch
from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import SLACK
from mapgen.sim.level1areas import NONE
from mapgen.sim.level1held import ROUTE_ROOM, HeldRows
from mapgen.sim.level2orders import Orders, no_orders, order_fields
from mapgen.sim.level2reports import ticks_back
from mapgen.sim.limits import SHARE_DELAY
from mapgen.sim.ordercontract import GOAL_MOVE, GOAL_NONE, UTILITY_NONE

if TYPE_CHECKING:
    import networkx as nx

    from mapgen.sim.level2env import AreaCenters

SHARE_TICKS: Final = ticks_back(SHARE_DELAY)
ORDER_FIELDS: Final = order_fields(no_orders(1))
# What a team knows of the orders of its bots.
TOLD: Final = ("kind", "area", "route", "length")
# What `start_due` reads of the core state.
CORE_KEYS: Final = ("alive", "area_index", "explosive_count", "round_over")
_ASKED: Final = ("kind", "area", "urgency", "route", "watch", "has_watch")


class Starts(NamedTuple):
    """One commanded side: a part of the program."""

    team: int
    players: tuple[int, ...]


class RouteTables(NamedTuple):
    """What a map tells of the routes of orders. Areas are rows of level 1's area cache, the goals are the areas that a
    walk of the environment goes to."""

    row: Any  # the row of each nav area id, `NONE` for an id that no area has
    column: Any  # by nav area id: the column of a goal in `next`, `NONE` for an area that is no goal
    next: Any  # A x goals: the next area of the shortest path by distance to the goal, `NONE` with none
    waypoints: Any  # stages x routes x W: the areas of each route of a stage, `NONE` past its end
    ids: Any  # the nav area id of each area row of the batch
    room: Any  # W': as many zeros as the longest route has areas
    on: Any  # for each kind of explosive whether the stage has it


def next_on_paths(graph: nx.DiGraph[int], ids: np.ndarray[Any, Any], goals: np.ndarray[Any, Any]) -> Any:
    """`RouteTables.next` for the areas `ids` and the goals (nav area ids). Of two links on shortest paths the first one
    of the area is taken."""
    from scipy.sparse import csr_array  # noqa: PLC0415
    from scipy.sparse.csgraph import dijkstra  # noqa: PLC0415

    row = {int(a): k for k, a in enumerate(ids)}
    size = len(ids)
    links = [(row[a], row[b], d) for a, b, d in graph.edges(data="distance")]
    out = np.full((size, len(goals)), NONE, np.int32)
    if not links or not len(goals):
        return out
    source, target = (np.asarray(c, np.int64) for c in list(zip(*links, strict=True))[:2])
    distance = np.asarray([d for *_, d in links], np.float64)
    back = csr_array((distance, (target, source)), shape=(size, size))
    rest = np.atleast_2d(dijkstra(back, indices=[row[int(g)] for g in goals])).T  # A x goals
    best = np.full(out.shape, np.inf)
    # From the last link to the first, so that the first of equals stays.
    for a, b, d in zip(source[::-1], target[::-1], distance[::-1], strict=True):
        whole = d + rest[b]
        better = whole <= best[a]
        best[a] = np.where(better, whole, best[a])
        out[a] = np.where(better & np.isfinite(whole), b, out[a])
    out[[row[int(g)] for g in goals], np.arange(len(goals))] = NONE  # there already
    return out


def longest_path(following: np.ndarray[Any, Any]) -> int:
    """How many areas the longest path of `next_on_paths` has."""
    size, count = following.shape
    here = np.broadcast_to(np.arange(size)[:, None], following.shape).copy()
    column = np.arange(count)
    for areas in range(1, size + 2):
        here = np.where(here != NONE, following[here, column], NONE)
        if (here == NONE).all():
            return areas
    raise ValueError("the shortest paths go round in circles")


def route_tables(  # noqa: PLR0917
    graph: nx.DiGraph[int],
    cache_ids: Any,
    batch_ids: Any,
    goals: Collection[int],
    waypoints: Any,
    lengths: Any,
    on: Any,
) -> RouteTables:
    """The tables of a map with the areas `cache_ids`. `waypoints` and `lengths` are those of `AttackTables`."""
    ids, wanted = np.asarray(cache_ids, np.int64), np.asarray(sorted(goals), np.int64)
    waypoints, lengths = np.asarray(waypoints, np.int64), np.asarray(lengths)
    row = np.full(int(max(ids.max(initial=0), waypoints.max(initial=0))) + 1, NONE, np.int32)
    row[ids] = np.arange(len(ids))
    column = np.full(len(row), NONE, np.int32)
    column[wanted] = np.arange(len(wanted))
    following = next_on_paths(graph, ids, wanted)
    used = np.arange(waypoints.shape[2]) < lengths[..., None]
    assert ((waypoints >= 0) == used).all(), "a route has a gap"
    room, longest = ROUTE_ROOM, max(longest_path(following), waypoints.shape[2] + 1)
    while room < longest:
        room *= 2
    routes = np.where(used, row[np.maximum(waypoints, 0)], NONE)
    assert (routes[used] != NONE).all(), "a route goes through an area that the map lacks"
    # The device cannot index an empty table.
    following = following if len(wanted) else np.full((len(ids), 1), NONE, np.int32)
    each = (row, column, following, routes, np.asarray(batch_ids, np.int32), np.zeros(room, np.int32), np.asarray(on))
    return RouteTables(*(jnp.asarray(value) for value in each))


def _nobody(rounds: int, players: int, room: int) -> HeldRows:
    shape = rounds, players
    none, zero = np.full(shape, NONE, np.int32), np.zeros(shape, np.int32)
    return HeldRows(
        kind=none,
        area=none,
        urgency=np.zeros(shape, np.float32),
        route=np.full((*shape, room), NONE, np.int32),
        length=zero,
        watch=np.zeros((*shape, 3), np.float32),
        has_watch=np.zeros(shape, bool),
        utility=none,
        utility_area=none,
        arrived=zero,
    )


def no_holding(team: int, rounds: int, players: int, tables: RouteTables) -> dict[str, Any]:
    """The entries of level 1's memory for `team` before its commander's first order."""
    held = _nobody(rounds, players, tables.room.shape[0])
    out = {f"held.{team}.{name}": value for name, value in held._asdict().items()}
    for name in TOLD:
        value = getattr(held, name)
        out[f"told.{team}.{name}"] = value
        out[f"share.{team}.{name}"] = np.repeat(value[:, None], SHARE_TICKS, axis=1)
    asked = held._replace(route=np.full((rounds, players, tables.waypoints.shape[2]), NONE, np.int32))
    out |= {f"asked.{team}.{name}": getattr(asked, name) for name in _ASKED}
    return {name: jnp.array(value) for name, value in out.items()}


def held_in(memory: Mapping[str, Any], team: int) -> HeldRows:
    """The orders that the bots of `team` hold."""
    return HeldRows(*(memory[f"held.{team}.{name}"] for name in HeldRows._fields))


def told_in(memory: Mapping[str, Any], team: int) -> HeldRows:
    """`held_in` as the team knows them: those of `SHARE_DELAY` ago."""
    return held_in(memory, team)._replace(**{name: memory[f"told.{team}.{name}"] for name in TOLD})


def _walked(tables: RouteTables, area: Any, column: Any, goal: Any) -> tuple[Any, Any]:
    """The shortest path of one bot from `area` to `goal`, both included, and its length: the goal alone with none."""
    size = tables.room.shape[0]

    def go(here: Any, _: Any) -> tuple[Any, Any]:
        after = jnp.where(here == NONE, NONE, tables.next[jnp.maximum(here, 0), jnp.maximum(column, 0)])
        return after, here

    _, path = jax.lax.scan(go, area, None, length=size)
    length = (path != NONE).sum()
    reached = (length > 0) & (path[jnp.maximum(length - 1, 0)] == goal)
    alone = jnp.full(size, NONE, path.dtype).at[0].set(goal)
    return jnp.where(reached, path, alone), jnp.where(reached, length, 1)


def _by_waypoints(tables: RouteTables, waypoints: Any, goal: Any) -> tuple[Any, Any]:
    """The route of one bot over `waypoints` (W), which ends in the goal."""
    size = tables.room.shape[0]
    count = (waypoints != NONE).sum()
    route = jnp.full(size, NONE, waypoints.dtype).at[: waypoints.shape[0]].set(waypoints)
    ends = route[jnp.maximum(count - 1, 0)] == goal
    return jnp.where(ends, route, route.at[count].set(goal)), jnp.where(ends, count, count + 1)


def _id_at(table: Any, ids: Any) -> Any:
    size = table.shape[0]
    return jnp.where((ids >= 0) & (ids < size), table[jnp.clip(ids, 0, size - 1)], NONE)


def start_due(  # noqa: PLR0917 - the states an order goes through
    side: Starts,
    tables: RouteTables,
    centers: AreaCenters,
    given: Mapping[str, Any],
    memory: Mapping[str, Any],
    core: Mapping[str, Any],
    charge: Any,
    tick: Any,
) -> tuple[dict[str, Any], dict[str, Any], Any]:
    """Hand level 1 the orders of `side` whose start time has come after `tick`, by the rule of the scripted skills
    (`level2env._commanded_attack`): until then a bot goes on with the order it had, and a throw is ordered once. Only
    what is new goes down, so a bot keeps the route and the clock of an order it already has.

    `given` is level 2's memory with the standing orders (``state.TEAM.*``), `memory` level 1's and `core` the core
    state, all for every round. `charge` is the explosives' `charge_order`, None without charges. Returns what changes
    in `given`, the new `memory` and the new `charge`."""
    from mapgen.sim.level2env import watch_points  # noqa: PLC0415 - that module imports this one

    team, players, count = side.team, np.asarray(side.players), len(ORDER_FIELDS)
    keys = [f"state.{team}.{k}" for k in range(2 * count + 3)]
    own = [given[key] for key in keys]
    orders, playing = Orders(*own[:count]), Orders(*own[count + 2 : -1])
    due = tick * jnp.float32(TICK) >= own[count] - SLACK
    playing = jax.tree.map(lambda new, old: jnp.where(due, new, old), orders, playing)
    stage = jnp.where(due, own[count + 1], own[-1])
    alive = core["alive"][:, players] & ~core["round_over"][:, None]
    thrown = due & alive & (orders.utility > UTILITY_NONE) & (orders.utility_area >= 0)

    # What the commander asks of each bot. An order to an area that no walk goes to is none.
    column = _id_at(tables.column, playing.area)
    has = (playing.goal_kind != GOAL_NONE) & (column != NONE)
    watch, has_watch = jax.vmap(watch_points, in_axes=(0, None, 0))(playing, centers, orders)
    has_watch &= has
    stages, routes, _ = tables.waypoints.shape
    waypoints = tables.waypoints[jnp.clip(stage, 0, stages - 1), jnp.clip(playing.route, 0, routes - 1)]
    waypoints = jnp.where((has & (playing.route >= 0) & (playing.route < routes))[..., None], waypoints, NONE)
    asked = {
        "kind": jnp.where(has, playing.goal_kind - GOAL_MOVE, NONE),
        "area": jnp.where(has, _id_at(tables.row, playing.area), NONE),
        "urgency": jnp.where(has, playing.urgency, 0.0),
        "route": waypoints,
        "watch": jnp.where(has_watch[..., None], watch, 0.0),
        "has_watch": has_watch,
    }
    before = {name: memory[f"asked.{team}.{name}"] for name in _ASKED}
    asked = {name: value.astype(before[name].dtype) for name, value in asked.items()}
    fresh = thrown
    for name, value in asked.items():
        fresh |= (value != before[name]).reshape(*fresh.shape, -1).any(axis=-1)

    here = _id_at(tables.row, tables.ids[core["area_index"][:, players]])
    each = jax.vmap(jax.vmap(functools.partial(_walked, tables)))
    path, steps = each(here, column, asked["area"])
    over, stops = jax.vmap(jax.vmap(functools.partial(_by_waypoints, tables)))(asked["route"], asked["area"])
    routed = asked["route"][..., 0] != NONE
    new = HeldRows(
        kind=asked["kind"],
        area=asked["area"],
        urgency=asked["urgency"],
        route=jnp.where(has[..., None], jnp.where(routed[..., None], over, path), NONE),
        length=jnp.where(has, jnp.where(routed, stops, steps), 0),
        watch=asked["watch"],
        has_watch=has_watch,
        utility=jnp.where(thrown, orders.utility - 1, NONE),
        utility_area=jnp.where(thrown, _id_at(tables.row, orders.utility_area), NONE),
        arrived=jnp.full_like(stage, tick),
    )

    def put(now: Any, old: Any) -> Any:
        return jnp.where(fresh.reshape(fresh.shape + (1,) * (now.ndim - 2)), now.astype(old.dtype), old)

    held = jax.tree.map(put, new, held_in(memory, team))
    memory = {
        **memory,
        **{f"asked.{team}.{name}": value for name, value in asked.items()},
        **{f"held.{team}.{name}": value for name, value in held._asdict().items()},
    }
    slot = tick % SHARE_TICKS
    for name in TOLD:
        past = memory[f"share.{team}.{name}"]
        memory[f"told.{team}.{name}"] = past[:, slot]
        memory[f"share.{team}.{name}"] = past.at[:, slot].set(getattr(held, name))

    kinds = tables.on.shape[0]
    counts = core["explosive_count"][:, players] if "explosive_count" in core else jnp.zeros((*fresh.shape, kinds), int)
    memory = level1watch.hold(
        memory,
        team=team,
        new=fresh,
        kind=jnp.where(thrown, orders.utility - 1, -1),
        area=jnp.where(thrown, orders.utility_area, -1),
        tick=tick,
        counts=counts,
        on=tables.on,
    )
    if charge is not None:
        utility = (memory[f"utility.{team}.{name}"] for name in ("kind", "area"))
        charge = jnp.where(fresh.any(), level1watch.charge_order(charge, players, *utility), charge)
    spent = {
        keys[ORDER_FIELDS.index("utility")]: jnp.where(thrown, UTILITY_NONE, orders.utility),
        keys[ORDER_FIELDS.index("utility_area")]: jnp.where(thrown, -1, orders.utility_area),
    }
    changes = {**dict(zip(keys[count + 2 :], (*playing, stage), strict=True)), **spent}
    return {name: value.astype(given[name].dtype) for name, value in changes.items()}, memory, charge


start_due_now = jax.jit(start_due, static_argnums=0)


__all__ = [
    "CORE_KEYS",
    "SHARE_TICKS",
    "RouteTables",
    "Starts",
    "held_in",
    "longest_path",
    "next_on_paths",
    "no_holding",
    "route_tables",
    "start_due",
    "start_due_now",
    "told_in",
]
