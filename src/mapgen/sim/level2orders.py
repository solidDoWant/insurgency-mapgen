"""The orders of level 2 on the device: when each bot starts its order, whether the order can stand, and the wait of the
orders on their way (`mapgen.sim.level2memory`).

A commander's orders reach the bots `latency` seconds after the decision. Until then they lie in ``queue.TEAM.*``, one
slot for each decision under way, and the first tick at or after their due tick puts them in force (`given`). Two
decisions of a side are at least a second apart, so at most one falls due in a tick.

An order in force waits for its own start time (`departures`). The orders that the bots hold lie where the level below
reads them, in the leaves of `CommandedState`: ``state.TEAM.0`` and on."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import LAUNCHER
from mapgen.sim.kitreport import REPORTED_KINDS
from mapgen.sim.ordercontract import (
    GOAL_LEAVE,
    GOAL_NONE,
    UTILITY_NONE,
    UTILITY_STATUS_FAILED,
    UTILITY_STATUS_NONE,
    UTILITY_STATUS_PENDING,
)

if TYPE_CHECKING:
    from collections.abc import Mapping

    from mapgen.sim.jaxbatch import State

# The stream of the jitter of synced arrivals, apart from the other draws of the level-2 environment.
JITTER_STREAM: Final = 15
# A slot of the queue without orders.
FREE: Final = -1


class Orders(NamedTuple):
    """One order per attacker (P, or R x P in a batch): its `group`, goal `area` (a nav area id, -1 for
    none), `route` (an index in the stage's routes, -1 for the shortest walk), `start_delay` (game seconds after
    the decision) and `sync_with` (a group the bot arrives with, -1 for none), `utility` (`UTILITY_NONE`, or 1 + an
    explosive kind: the bot throws one at `utility_area`, a nav area id) and `utility_area` (-1 for none). A
    utility order the stage or the bot's kit does not allow is masked off when the orders are set.

    The level contract's fields: `goal_kind` (`GOAL_*`; none is no order), `urgency` (one of `URGENCIES`), and
    the watch, `watch_group` (a group whose goal area the bot watches, -1 for none) or else `watch_area` (a nav
    area id, -1 for none)."""

    group: Any
    area: Any
    route: Any
    start_delay: Any
    sync_with: Any
    utility: Any
    utility_area: Any
    goal_kind: Any
    urgency: Any
    watch_group: Any
    watch_area: Any


CONTRACT_FIELDS: Final = ("goal_kind", "urgency", "watch_group", "watch_area")


def order_fields(orders: Orders) -> tuple[str, ...]:
    """The names of the fields `orders` holds."""
    return tuple(name for name in Orders._fields if getattr(orders, name) is not None)


def ordered_of(orders: Orders) -> Any:
    """Whether each bot has an order: it has a goal kind."""
    return orders.goal_kind != GOAL_NONE


def no_orders(players: int) -> Orders:
    return Orders(
        jnp.zeros(players, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.zeros(players, jnp.float32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, UTILITY_NONE, jnp.int32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, GOAL_NONE, jnp.int32),
        jnp.zeros(players, jnp.float32),
        jnp.full(players, -1, jnp.int32),
        jnp.full(players, -1, jnp.int32),
    )


class OrderTables(NamedTuple):
    """What a map tells of the areas (N, by row) that an order can name. `goals` of them have their walks here."""

    row_of: Any  # the row of each nav area id; -1 for an id that no area has
    goal_of: Any  # N: the row of the area in `walks`; -1 without one
    walks: Any  # goals x N float32: the seconds of the walk from each area to the goal; inf with none
    walkable: Any  # goals: whether a walk of the environment goes to the area
    leaves: Any  # goals: whether a leave of the area goes to one that a walk goes to
    throwable: Any  # N: whether a grenade can be thrown at the area


@dataclass(frozen=True)
class Orderers:
    """How the commanded sides are led: a part of the program."""

    teams: tuple[tuple[int, tuple[int, ...]], ...]  # each commanded team with its bots, the attackers first
    held_by: int | None  # the index of the hook whose state holds the bots' orders; None: the memory's own
    kinds: tuple[bool, ...]  # for each kind of explosive whether the stage has it; empty without any


# A new or spent utility order is no change of the walk.
_UTILITY: Final = ("utility", "utility_area")


def departures(orders: Orders, travel: Any, now: Any, jitter: Any) -> Any:
    """When each bot of one round leaves (game seconds, P): `now` plus its start delay, and for a bot that syncs with a
    group, late enough that it arrives with the last bot of that group, give or take its `jitter` (P, seconds; never
    before `now`). `travel` (P) is how many seconds each bot walks to its goal area."""
    # Counted from now, so that little is lost to rounding late in a round.
    leave = jnp.asarray(orders.start_delay, jnp.float32)
    arrive = leave + travel
    ordered = ordered_of(orders)
    members = ordered[None, :] & (orders.group[None, :] == orders.sync_with[:, None])
    last = jnp.where(members, arrive[None, :], -jnp.inf).max(axis=1)
    synced = ordered & (orders.sync_with >= 0) & members.any(axis=1)
    late = jnp.maximum(jnp.maximum(leave, jnp.where(synced, last, 0.0) - travel + jitter), 0.0)
    return now + jnp.where(synced, late, leave)


def _rows(tables: OrderTables, area: Any) -> Any:
    """The rows of these nav areas; -1 for none."""
    size = tables.row_of.shape[0]
    return jnp.where((area >= 0) & (area < size), tables.row_of[jnp.clip(area, 0, size - 1)], -1)


def _at(values: Any, row: Any, none: Any) -> Any:
    return jnp.where(row >= 0, values[jnp.maximum(row, 0)], none)


def given(  # noqa: PLR0917 - what an order depends on when it comes into force
    who: Orderers,
    tables: OrderTables,
    side: int,
    own: State,
    held: list[Any],
    core: Mapping[str, Any],
    new: Orders,
    jitter: Any,
    told: Any,
    now: Any,
) -> tuple[State, list[Any]]:
    """The orders `new` come into force after tick `now` of one round, for the `side`-th commanded side. Returns what
    changes in the memory's state `own` and in `held`, the leaves of the orders that the bots hold: the fields, then the
    start time and the stage of each. `told` (P x kinds) is what the commander knows its bots to carry.

    A bot whose order is the same as its standing one keeps its start time, unless the stage changed. A throw that still
    waits stays ordered when the same order comes again without a utility. A utility order stands when the stage has the
    kind on, the bot is known to carry one and the order names an area of the map, for a grenade one that can be thrown
    at. A bot is blocked when its goal has no nav path from its area on the pre-round map, which every bot knows in
    full, or lies in an area that no walk of the environment goes to."""
    team, players = who.teams[side]
    names = order_fields(new)
    old = Orders(**dict(zip(names, held[: len(names)], strict=True)))
    depart, stages = held[len(names)], held[len(names) + 1]
    mine = f"side.{team}."
    stage = core["stage"].astype(jnp.int32)
    changed = jnp.stack([getattr(new, n) != getattr(old, n) for n in names if n not in _UTILITY]).any(axis=0)
    changed |= stage != own[f"{mine}ordered_stage"]
    here = core["area_index"][np.asarray(players)]
    place = _rows(tables, new.area)
    goal = _at(tables.goal_of, place, -1)
    seconds = jnp.where(goal >= 0, tables.walks[jnp.maximum(goal, 0), here], jnp.inf)
    seconds = jnp.where(place == here, 0.0, seconds)
    path = jnp.isfinite(seconds)
    time = now * jnp.float32(TICK)
    depart = jnp.where(changed, departures(new, jnp.where(path, seconds, 0.0), time, jitter), depart)
    # A throw that waits for its start.
    waits = (old.utility > UTILITY_NONE) & (new.utility == UTILITY_NONE)
    keep = waits & ~changed & (depart > time + 1e-6)
    utility = jnp.where(keep, old.utility, new.utility)
    target = jnp.where(keep, old.utility_area, new.utility_area)
    status = jnp.where(waits & ~keep, UTILITY_STATUS_NONE, own[f"{mine}utility_status"])
    # What the bot carries, and where it can throw.
    stands = jnp.zeros(len(players), bool)
    if who.kinds:
        kind = jnp.clip(utility - 1, 0, len(who.kinds) - 1)
        row = _rows(tables, target)
        stands = (utility > UTILITY_NONE) & (utility <= len(who.kinds)) & jnp.asarray(who.kinds)[kind]
        stands &= jnp.take_along_axis(told, kind[:, None], axis=1)[:, 0] > 0
        stands &= (row >= 0) & ((kind == LAUNCHER) | _at(tables.throwable, row, False))
    ordered = utility > UTILITY_NONE
    start = jnp.maximum(jnp.round(depart / jnp.float32(TICK)).astype(jnp.int32), now)
    status = jnp.where(ordered, jnp.where(stands, UTILITY_STATUS_PENDING, UTILITY_STATUS_FAILED), status)
    stays = (new.goal_kind != GOAL_LEAVE) & (place == here)
    walks = jnp.where(new.goal_kind == GOAL_LEAVE, _at(tables.leaves, goal, False), _at(tables.walkable, goal, False))
    blocked = (new.goal_kind != GOAL_NONE) & (~path | ~(stays | walks))
    changes = {
        "ordered_stage": stage,
        "goal_kind": new.goal_kind,
        "goal_area": new.area,
        "blocked": jnp.where(changed, blocked, own[f"{mine}blocked"]),
        "utility_status": status,
        "utility_kind": jnp.where(ordered, utility, own[f"{mine}utility_kind"]),
        "utility_area": jnp.where(ordered, target, own[f"{mine}utility_area"]),
        "utility_since": jnp.where(ordered, start, own[f"{mine}utility_since"]),
    }
    new = new._replace(utility=jnp.where(stands, utility, UTILITY_NONE), utility_area=jnp.where(stands, target, -1))
    leaves = [*(getattr(new, n) for n in names), depart, jnp.where(changed, jnp.maximum(stage, 0), stages)]
    return (
        {f"{mine}{n}": jnp.asarray(v, own[f"{mine}{n}"].dtype) for n, v in changes.items()},
        [jnp.asarray(value, before.dtype) for value, before in zip(leaves, held, strict=False)],
    )


def empty_queue(who: Orderers, rounds: int, slots: int) -> State:
    """The entries of the orders under way before the first decision."""
    state: State = {}
    for team, players in who.teams:
        none = no_orders(len(players))
        state[f"side.{team}.ordered_stage"] = np.full(rounds, -1, np.int32)
        state[f"queue.{team}.due"] = np.full((rounds, slots), FREE, np.int32)
        state[f"queue.{team}.decision"] = np.zeros((rounds, slots), np.int32)
        for name in order_fields(none):
            value = np.asarray(getattr(none, name))
            state[f"queue.{team}.{name}"] = np.broadcast_to(value, (rounds, slots, *value.shape)).copy()
    return state


def queued(own: State, team: int, orders: Orders, now: Any, decision: Any) -> State:
    """The orders of the `decision`-th decision, made after tick `now`, on their way to the bots of `team` (one
    round): what changes in the memory's state."""
    due = own[f"queue.{team}.due"]
    slot = jnp.argmin(due != FREE)
    entries = {"due": now + own[f"side.{team}.latency"], "decision": decision}
    entries |= {name: getattr(orders, name) for name in order_fields(orders)}
    new = {f"queue.{team}.{n}": own[f"queue.{team}.{n}"].at[slot].set(value) for n, value in entries.items()}
    return new | {f"side.{team}.decided": jnp.asarray(now, jnp.int32)}


def fallen_due(own: State, team: int, now: Any) -> tuple[Any, Orders, Any, State]:
    """Whether orders for `team` come into force after tick `now`, which ones, the number of their decision, and what
    changes in the queue."""
    due = own[f"queue.{team}.due"]
    ready = (due != FREE) & (due <= now)
    slot = jnp.argmax(ready)
    names = order_fields(no_orders(1))
    orders = Orders(**{name: own[f"queue.{team}.{name}"][slot] for name in names})
    return ready.any(), orders, own[f"queue.{team}.decision"][slot], {f"queue.{team}.due": jnp.where(ready, FREE, due)}


@functools.partial(jax.jit, static_argnames=("size",))
def _jitter(seed: Any, side: Any, spread: Any, size: tuple[int, ...]) -> Any:
    base = jax.random.fold_in(jax.random.fold_in(jax.random.key(seed), JITTER_STREAM), side)
    return spread * jax.random.uniform(base, size, jnp.float32, -1.0, 1.0)


def jitters(who: Orderers, rounds: int, decisions: int, *, seed: int, spread: float) -> State:
    """The jitter of every bot's synced arrival at each decision of the rounds (seconds, at most `spread` each way)."""
    state: State = {}
    for side, (team, players) in enumerate(who.teams):
        drawn = _jitter(seed, side, spread, (rounds, decisions, len(players)))
        state[f"draw2.{team}.jitter"] = drawn
    return state


def known_kit(own: State, team: int, now: Any) -> Any:
    """How many of each kind of explosive the commander of `team` knows its bots to carry after tick `now` (P x kinds),
    from the kit reports that it got by then."""
    told = own[f"report.{team}.kit_told"]
    at = now - own[f"side.{team}.delay"]
    return jnp.where(at >= 0, told[jnp.maximum(at, 0) % told.shape[0]][:, : len(REPORTED_KINDS)], 0)


__all__ = [
    "CONTRACT_FIELDS",
    "FREE",
    "JITTER_STREAM",
    "OrderTables",
    "Orderers",
    "Orders",
    "departures",
    "empty_queue",
    "fallen_due",
    "given",
    "jitters",
    "known_kit",
    "no_orders",
    "order_fields",
    "ordered_of",
    "queued",
]
