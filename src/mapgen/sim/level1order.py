"""The order level 1 gets from above, and the goal and utility rows it reads from it.

With `Level1Config.contract` on, each learner holds one `GoalOrder`, apart from the policy's own `Action`: a goal kind
(`GOALS`), its area X, the urgency (the price of time against the bot's own safety; it stays with level 1 and never
reaches level 0), a route, a watch point and a utility order (kind and area Y). A level-1 stage sets it from the
task, and level 2 sets it later. The observation reads it as two rows:

- the goal row: the kind (one-hot over `GOALS`), the centre of X relative to the bot, the urgency, the next
  `WAYPOINTS` waypoints of the route relative to the bot, the watch point relative to the bot and its flag, and the
  seconds since the order arrived;
- the utility row: the kind (one-hot over `UTILITY_KINDS`), the centre of Y relative to the bot, and the order's age.

With no route in the order, the route is the shortest nav path from the bot's area to X when the order arrives.
The waypoints are the route's areas ahead of the bot's nearest point on the route. More than `ROUTE_REJOIN` units off
the route, they come from the shortest path to the route's next waypoint instead. With fewer than `WAYPOINTS` left,
the last one repeats (the centre of X), so the row keeps its width. With no watch, `has_watch` is 0 and the point
is 0: nothing fills it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final

import networkx as nx

from mapgen.sim.ordercontract import GOAL_MOVE, GOAL_NAMES, UTILITY_FRAG, UTILITY_NAMES

# The goal and utility kinds an order can name, from the shared order schema; no kind (None) is no order.
GOALS: Final = GOAL_NAMES[GOAL_MOVE:]
UTILITY_KINDS: Final = UTILITY_NAMES[UTILITY_FRAG:]
WAYPOINTS: Final = 3
# Units off the route beyond which the waypoints lead back to it by the shortest path (a starting value).
ROUTE_REJOIN: Final = 512.0

# The observation fields of the two rows, in order.
FIELDS: Final = (
    "order_kind",
    "order_center",
    "order_urgency",
    "order_waypoints",
    "watch_point",
    "has_watch",
    "order_age",
    "utility_kind",
    "utility_center",
    "utility_age",
)
# Folded into a game seed to draw a task's sampled urgency without moving any other draw.
URGENCY_STREAM: Final = 0x0E6C

# What a checkpoint trained with the contract on learned the order rows from: a change to any of it means retrain.
LAYOUT: Final = {
    "fields": list(FIELDS),
    "goals": list(GOALS),
    "utility_kinds": list(UTILITY_KINDS),
    "waypoints": WAYPOINTS,
    "route_rejoin": ROUTE_REJOIN,
    "urgency_stream": URGENCY_STREAM,
}


class OrderError(ValueError):
    """An order that names no known goal, utility kind or area, or an urgency outside [0, 1]."""


@dataclass(frozen=True)
class GoalOrder:
    """One bot's order. `kind` None is no goal. An empty `route` means the shortest nav path to `area`. `watch` is a
    world point or None. `utility_kind` None is no utility order."""

    kind: str | None
    area: int = -1
    urgency: float = 0.0
    route: tuple[int, ...] = ()
    watch: tuple[float, float, float] | None = None
    utility_kind: str | None = None
    utility_area: int = -1

    def __post_init__(self) -> None:
        if self.kind is not None and self.kind not in GOALS:
            raise OrderError(f"goal kind {self.kind!r} is not one of {GOALS}")
        if self.utility_kind is not None and self.utility_kind not in UTILITY_KINDS:
            raise OrderError(f"utility kind {self.utility_kind!r} is not one of {UTILITY_KINDS}")
        if not 0.0 <= self.urgency <= 1.0:
            raise OrderError(f"urgency {self.urgency} is outside [0, 1]")


NO_ORDER: Final = GoalOrder(None)


@dataclass(frozen=True)
class HeldOrder:
    """An order as a bot holds it: the order, its route resolved when it arrived (ending in X), and the game second
    it arrived."""

    order: GoalOrder
    route: tuple[int, ...]
    arrived: float


def shortest_path(graph: nx.DiGraph[int], source: int, target: int) -> tuple[int, ...]:
    """The shortest nav path by distance from `source` to `target`, both included; empty with no path."""
    if source not in graph or target not in graph:
        return ()
    try:
        return tuple(nx.shortest_path(graph, source, target, weight="distance"))
    except nx.NetworkXNoPath:
        return ()


def hold_order(order: GoalOrder, bot_area: int, now: float, graph: nx.DiGraph[int]) -> HeldOrder:
    """The order as the bot holds it from `now`: the route of the order, else the shortest path from `bot_area` to X,
    always ending in X (X alone when there is no path)."""
    if order.kind is None:
        return HeldOrder(order, (), now)
    route = order.route or shortest_path(graph, bot_area, order.area)
    if not route or route[-1] != order.area:
        route = (*route, order.area)
    return HeldOrder(order, route, now)
