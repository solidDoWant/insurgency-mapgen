"""How a commander's orders reach the learned level 1, order by order on the host: what
`level2held.start_due` must give."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import numpy as np

from mapgen.sim.jaxmotor import SLACK
from mapgen.sim.level1order import NO_ORDER, UTILITY_KINDS, GoalOrder
from mapgen.sim.level2env import Level2Env, watch_points
from mapgen.sim.level2orders import Orders
from mapgen.sim.ordercontract import GOAL_NAMES, GOAL_NONE, UTILITY_NONE

_watched = jax.jit(jax.vmap(watch_points, in_axes=(0, None, 0)))


def goal_orders(
    *,
    kind: Any,
    area: Any,
    urgency: Any,
    routes: Any,
    watch: Any,
    has_watch: Any,
    throw: Any,
    throw_area: Any,
    known: frozenset[int] | set[int],
) -> list[list[GoalOrder]]:
    """Level 2's orders as level 1 takes them: `routes` holds the waypoints of each bot's route (R x P x W, padded with
    -1; none for the shortest path) and `throw` the kind of an utility order (0: none). An order to an area that is not
    in `known` is none, as for the scripted skills."""
    out = []
    for r, row in enumerate(np.asarray(kind)):
        orders = []
        for b, goal in enumerate(row):
            order = NO_ORDER
            if goal != GOAL_NONE and int(area[r, b]) in known:
                x, y, z = (float(v) for v in watch[r, b])
                order = GoalOrder(
                    GOAL_NAMES[int(goal)],
                    int(area[r, b]),
                    float(urgency[r, b]),
                    tuple(int(a) for a in routes[r, b] if a >= 0),
                    (x, y, z) if has_watch[r, b] else None,
                )
            if throw[r, b] > 0:
                order = replace(
                    order, utility_kind=UTILITY_KINDS[int(throw[r, b]) - 1], utility_area=int(throw_area[r, b])
                )
            orders.append(order)
        out.append(orders)
    return out


def start_due_orders(self: Level2Env, side: Any, before: Any) -> Any:
    """Hand level 1 the orders of `side` whose start time has come, by the rule of the scripted skills
    (`_commanded_attack`): until then a bot goes on with the order it had, and a throw is ordered once."""
    count = len(self._order_names)
    keys = [f"state.{side.team}.{k}" for k in range(2 * count + 3)]
    own = self._order_state()
    held = [np.asarray(own[key]) for key in keys]
    orders, playing = Orders(*held[:count]), Orders(*held[count + 2 : -1])
    depart, given_stage, playing_stage = held[count], held[count + 1], held[-1]
    assert self.level1 is not None
    due = self.time >= depart - SLACK
    playing = Orders(*(np.where(due, new, old) for new, old in zip(orders, playing, strict=True)))
    stage = np.where(due, given_stage, playing_stage)
    own.update(zip(keys[count + 2 :], (*playing, stage), strict=True))
    alive = np.asarray(self.batch.state["alive"])[:, side.players] & ~np.asarray(self.batch.round_over)[:, None]
    thrown = due & alive & (orders.utility > UTILITY_NONE) & (orders.utility_area >= 0)
    watch, has_watch = _watched(playing, self._centers, orders)
    # The waypoints of each bot's route; none for the shortest path.
    waypoints, lengths = np.asarray(self.tables.waypoints), np.asarray(self.tables.lengths)
    picked = np.clip(playing.route, 0, waypoints.shape[1] - 1)
    routed = (playing.route >= 0) & (playing.route < waypoints.shape[1]) & (lengths[stage, picked] > 0)
    rows = goal_orders(
        kind=playing.goal_kind,
        area=playing.area,
        urgency=playing.urgency,
        routes=np.where(routed[..., None], waypoints[stage, picked], -1),
        watch=np.asarray(watch),
        has_watch=np.asarray(has_watch),
        throw=np.where(thrown, orders.utility, UTILITY_NONE),
        throw_area=orders.utility_area,
        known=self._walkable,
    )
    # Only what is new goes down, so a bot keeps the route and the clock of an order it already has.
    before = before or [[NO_ORDER] * len(side.players) for _ in rows]
    fresh = [[a if a != b else None for a, b in zip(*pair, strict=True)] for pair in zip(rows, before, strict=True)]
    if any(one is not None for row in fresh for one in row):
        self.level1.set_order(fresh, side.team)
    after = [[replace(o, utility_kind=None, utility_area=-1) for o in row] for row in rows]
    k, where = self._order_names.index("utility"), self._order_names.index("utility_area")
    own[keys[k]] = np.where(thrown, UTILITY_NONE, orders.utility).astype(np.int32)
    own[keys[where]] = np.where(thrown, -1, orders.utility_area).astype(np.int32)
    return after
