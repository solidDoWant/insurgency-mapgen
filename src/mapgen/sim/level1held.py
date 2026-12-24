"""What level 1 reads of the orders its bots hold, for many bots at once, as one compiled function.

`mapgen.sim.level1order` says what the rows mean. An order is resolved on the host when it is given (its route), and
goes to the device once (`HeldRows`); each reading works out the waypoints ahead of every bot there. Off its route a
bot takes the shortest path back to it: the first areas of that path come from the path lengths of the map
(`level1areas.AreaTables`), so with two paths of one length the bot may be shown either. Areas are rows of
`AreaFeatures.ids` (`-1`: none), for R rounds x L bots.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.level1areas import NONE, AreaTables
from mapgen.sim.level1order import GOALS, ROUTE_REJOIN, UTILITY_KINDS, WAYPOINTS, HeldOrder

# The routes are padded to this many areas, or to the next doubling that holds the longest.
ROUTE_ROOM = 64


class HeldRows(NamedTuple):
    """The orders of R x L bots; a bot without an order has `kind` and `utility` `NONE`."""

    kind: Any  # an index into `GOALS`
    area: Any
    urgency: Any
    route: Any  # R x L x W
    length: Any  # how many areas of `route` are used
    watch: Any  # R x L x 3
    has_watch: Any
    utility: Any  # an index into `UTILITY_KINDS`
    utility_area: Any
    arrived: Any  # the tick the order arrived


def held_rows(held: Sequence[Sequence[HeldOrder | None]], rows_of: Callable[[Any], Any]) -> HeldRows:
    """`held` (R rows of L orders) as arrays; `rows_of` gives the rows of area ids."""
    shape = len(held), len(held[0])
    longest, room = max((len(h.route) for row in held for h in row if h is not None), default=0), ROUTE_ROOM
    while room < longest:
        room *= 2
    kind, utility = np.full(shape, NONE, np.int32), np.full(shape, NONE, np.int32)
    area, utility_area = np.zeros(shape, np.int64), np.zeros(shape, np.int64)
    route, length, arrived = np.zeros((*shape, room), np.int64), np.zeros(shape, np.int32), np.zeros(shape, np.int32)
    urgency, watch, has_watch = np.zeros(shape, np.float32), np.zeros((*shape, 3), np.float32), np.zeros(shape, bool)
    for at in np.ndindex(shape):
        h = held[at[0]][at[1]]
        if h is None:
            continue
        order, arrived[at] = h.order, round(h.arrived / TICK)
        if order.kind is not None:
            kind[at], area[at], urgency[at] = GOALS.index(order.kind), order.area, order.urgency
            route[at][: len(h.route)], length[at] = h.route, len(h.route)
        if order.watch is not None:
            watch[at], has_watch[at] = order.watch, True
        if order.utility_kind is not None:
            utility[at], utility_area[at] = UTILITY_KINDS.index(order.utility_kind), order.utility_area
    ids = (np.asarray(rows_of(x), np.int32) for x in (area, route, utility_area))
    area, route, utility_area = ids
    rows = HeldRows(kind, area, urgency, route, length, watch, has_watch, utility, utility_area, arrived)
    return HeldRows(*map(jnp.asarray, rows))


def _toward(tables: AreaTables, area: Any, target: Any) -> Any:
    """The next area of the shortest path from `area` to `target`; `NONE` with no path."""
    near = tables.links[area]
    # Read from the area a bot counts as standing in there. A length of 0 between two areas is no path.
    there = tables.counted[near]
    rest = jnp.where(near == target, 0.0, tables.length[there, target])
    open_ = (near != NONE) & ((rest > 0.0) | (near == target) | (there == target))
    whole = jnp.where(open_, tables.link_length[area] + rest, jnp.inf)
    best = jnp.argmin(whole)
    return jnp.where(open_[best], near[best], NONE)


def _ahead(tables: AreaTables, route: Any, length: Any, position: Any, area: Any) -> Any:
    """`level1order.next_waypoints` for one bot: `WAYPOINTS` rows, `NONE` without a route."""
    points, last = tables.centers[route], jnp.maximum(length - 1, 0)
    starts, along = points[:-1], points[1:] - points[:-1]
    share = jnp.clip(((position - starts) * along).sum(-1) / jnp.maximum((along**2).sum(-1), 1e-9), 0.0, 1.0)
    gap = jnp.linalg.norm(starts + share[:, None] * along - position, axis=-1)
    gap = jnp.where(jnp.arange(gap.shape[0]) < last, gap, jnp.inf)
    segment = jnp.argmin(gap)
    first = jnp.where(length > 1, segment + 1, 0)
    off = jnp.where(length > 1, gap[segment], jnp.linalg.norm(position - points[0]))
    target = route[first]
    # Off the route the bot walks to its next area by the shortest path, and then on along it.
    ends = tables.counted[target]
    walking = (off > ROUTE_REJOIN) & (area != NONE) & (area != target) & (area != ends)
    walking &= _toward(tables, jnp.maximum(area, 0), target) != NONE
    out, here, at = [], jnp.maximum(area, 0), first
    for _ in range(WAYPOINTS):
        step = _toward(tables, here, target)
        out.append(jnp.where(walking, step, route[jnp.minimum(at, last)]))
        there = tables.counted[step]
        on = walking & (step != target) & (there != ends)
        at = jnp.where(on, at, at + 1)
        here = jnp.where(walking, there, here)
        walking = on
    return jnp.where(length > 0, jnp.stack(out), NONE)


@jax.jit
def waypoints_ahead(tables: AreaTables, held: HeldRows, position: Any, area: Any) -> Any:
    """R x L x `WAYPOINTS`: the next areas of each bot's route from its `position` in `area`; `NONE` with no goal."""
    one = jax.vmap(jax.vmap(lambda *bot: _ahead(tables, *bot)))
    return jnp.where((held.kind != NONE)[..., None], one(held.route, held.length, position, area), NONE)


@jax.jit
def order_rows(tables: AreaTables, held: HeldRows, position: Any, ahead: Any, tick: Any) -> dict[str, Any]:
    """`level1order.order_rows` for bots at `position` with the waypoints `ahead` (`waypoints_ahead`)."""
    has, uses = held.kind != NONE, held.utility != NONE
    age = jnp.maximum(tick - held.arrived, 0) * jnp.float32(TICK)

    def gap(area: Any, there: Any) -> Any:
        here = position if area.ndim == position.ndim - 1 else position[:, :, None]
        return jnp.where(there[..., None], tables.centers[jnp.maximum(area, 0)] - here, 0.0)

    return {
        "order_kind": jax.nn.one_hot(held.kind, len(GOALS), dtype=jnp.float32),
        "order_center": gap(held.area, has),
        "order_urgency": jnp.where(has, held.urgency, 0.0),
        "order_waypoints": gap(ahead, has[..., None]),
        "watch_point": jnp.where(held.has_watch[..., None], held.watch - position, 0.0),
        "has_watch": held.has_watch.astype(jnp.float32),
        "order_age": jnp.where(has, age, 0.0),
        "utility_kind": jax.nn.one_hot(held.utility, len(UTILITY_KINDS), dtype=jnp.float32),
        "utility_center": gap(held.utility_area, uses),
        "utility_age": jnp.where(uses, age, 0.0),
    }


@jax.jit
def ally_waypoints(tables: AreaTables, told: HeldRows, called: Any, position: Any) -> Any:
    """R x L x L x 3: the next waypoint of each teammate, relative to the reading bot: ahead of the place `called`
    (R x L x 3) that the teammate last called out, by the order `told` that the team knows of. 0 for the bot itself
    and with no order."""
    nearest = jax.vmap(jax.vmap(lambda at: jnp.argmin(((tables.centers - at) ** 2).sum(-1))))(called)
    ahead = waypoints_ahead(tables, told, called, nearest)[..., 0]
    gap = tables.centers[jnp.maximum(ahead, 0)][:, None] - position[:, :, None]
    others = ~jnp.eye(position.shape[1], dtype=bool)[None]
    return jnp.where((others & (ahead != NONE)[:, None])[..., None], gap, 0.0)


__all__ = ["ROUTE_ROOM", "HeldRows", "ally_waypoints", "held_rows", "order_rows", "waypoints_ahead"]
