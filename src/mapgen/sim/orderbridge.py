"""Level 2's per-bot orders as the per-bot `GoalOrder` level 1 reads (`Level1Env.set_order`).

Level 2 writes one `Orders` row per attacker (arrays over the bots); level 1 holds one `GoalOrder` per bot. This is
the one place that turns the first into the second, so an order reaches the bot it names with the same goal kind,
area, route, urgency, watch and utility. The utility kinds are the same list on both sides (`ordercontract`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from mapgen.sim.level1order import GoalOrder
from mapgen.sim.level2env import AreaCenters, Orders, watch_points
from mapgen.sim.ordercontract import GOAL_NAMES, GOAL_NONE, UTILITY_NAMES, UTILITY_NONE


def goal_orders_of(orders: Orders, routes: Sequence[Sequence[int]], where: AreaCenters) -> list[GoalOrder]:
    """One `GoalOrder` per bot from one round's contract orders (P bots). `routes` is the stage's route table: the
    nav area ids of each route, in order. A route index of -1, or one the table lacks, is no route. A bot with no goal
    kind holds no goal but keeps its watch and its utility order."""
    if orders.goal_kind is None:
        raise ValueError("only orders with the level contract's fields can go to level 1")
    kind = np.asarray(orders.goal_kind)
    point, has_watch = watch_points(orders, where)
    point, has_watch = np.asarray(point), np.asarray(has_watch)
    out: list[GoalOrder] = []
    for b in range(kind.shape[0]):
        k = int(kind[b])
        index = int(orders.route[b])
        route = tuple(int(a) for a in routes[index]) if 0 <= index < len(routes) else ()
        utility = int(orders.utility[b])
        out.append(
            GoalOrder(
                None if k == GOAL_NONE else GOAL_NAMES[k],
                int(orders.area[b]) if k != GOAL_NONE else -1,
                float(orders.urgency[b]),
                route if k != GOAL_NONE else (),
                (float(point[b][0]), float(point[b][1]), float(point[b][2])) if has_watch[b] else None,
                None if utility == UTILITY_NONE else UTILITY_NAMES[utility],
                int(orders.utility_area[b]) if utility != UTILITY_NONE else -1,
            )
        )
    return out


def stage_routes(tables: Any, stage: int) -> list[tuple[int, ...]]:
    """The routes of one stage of `AttackTables` as tuples of nav area ids (a route with no waypoints is empty)."""
    waypoints, lengths = np.asarray(tables.waypoints[stage]), np.asarray(tables.lengths[stage])
    return [tuple(int(a) for a in row[: int(n)]) for row, n in zip(waypoints, lengths, strict=True)]


__all__ = ["goal_orders_of", "stage_routes"]
