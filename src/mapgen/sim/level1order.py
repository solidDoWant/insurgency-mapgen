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

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final

import networkx as nx
import numpy as np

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


def _nearest_on_route(position: np.ndarray[Any, Any], points: np.ndarray[Any, Any]) -> tuple[int, float]:
    """The index of the first route point ahead of the nearest point of the route's polyline, and the distance to
    that nearest point. A route of one point has that point ahead."""
    if len(points) == 1:
        return 0, float(np.linalg.norm(position - points[0]))
    starts, ends = points[:-1], points[1:]
    along = ends - starts
    length = np.maximum(np.einsum("ij,ij->i", along, along), 1e-9)
    t = np.clip(np.einsum("ij,ij->i", position - starts, along) / length, 0.0, 1.0)
    distance = np.linalg.norm(starts + t[:, None] * along - position, axis=1)
    segment = int(np.argmin(distance))
    return segment + 1, float(distance[segment])


def next_waypoints(
    held: HeldOrder,
    position: np.ndarray[Any, Any],
    bot_area: int,
    centers: Mapping[int, np.ndarray[Any, Any]],
    path: Callable[[int, int], Sequence[int]],
) -> tuple[int, ...]:
    """The next `WAYPOINTS` areas of the held route for a bot at `position` in `bot_area` (see the module)."""
    points = np.asarray([centers[a] for a in held.route], np.float64)
    ahead_from, off = _nearest_on_route(np.asarray(position, np.float64), points)
    ahead = list(held.route[ahead_from:])
    if off > ROUTE_REJOIN:
        rejoin = list(path(bot_area, ahead[0]))[1:]
        if rejoin:
            ahead = rejoin + ahead[1:]
    ahead = ahead[:WAYPOINTS]
    return tuple(ahead + [ahead[-1]] * (WAYPOINTS - len(ahead)))


def order_rows(
    held: Sequence[Sequence[HeldOrder | None]],
    position: np.ndarray[Any, Any],
    area: np.ndarray[Any, Any],
    now: float,
    *,
    centers: Mapping[int, np.ndarray[Any, Any]],
    graph: nx.DiGraph[int],
) -> dict[str, np.ndarray[Any, Any]]:
    """The goal and utility rows (`FIELDS`) of R x L bots, from each bot's held order (None: no order), its position
    (R x L x 3) and area (R x L). Positions are relative to the bot, in units."""
    rounds, learners = area.shape
    f = np.float32
    out = {
        "order_kind": np.zeros((rounds, learners, len(GOALS)), f),
        "order_center": np.zeros((rounds, learners, 3), f),
        "order_urgency": np.zeros((rounds, learners), f),
        "order_waypoints": np.zeros((rounds, learners, WAYPOINTS, 3), f),
        "watch_point": np.zeros((rounds, learners, 3), f),
        "has_watch": np.zeros((rounds, learners), f),
        "order_age": np.zeros((rounds, learners), f),
        "utility_kind": np.zeros((rounds, learners, len(UTILITY_KINDS)), f),
        "utility_center": np.zeros((rounds, learners, 3), f),
        "utility_age": np.zeros((rounds, learners), f),
    }

    def path(source: int, target: int) -> tuple[int, ...]:
        return shortest_path(graph, source, target)

    for r in range(rounds):
        for i in range(learners):
            h = held[r][i]
            if h is None:
                continue
            here = np.asarray(position[r, i], np.float64)
            order, age = h.order, max(now - h.arrived, 0.0)
            if order.kind is not None:
                out["order_kind"][r, i, GOALS.index(order.kind)] = 1.0
                out["order_center"][r, i] = centers[order.area] - here
                out["order_urgency"][r, i] = order.urgency
                waypoints = next_waypoints(h, here, int(area[r, i]), centers, path)
                out["order_waypoints"][r, i] = np.asarray([centers[a] for a in waypoints]) - here
                out["order_age"][r, i] = age
            if order.watch is not None:
                out["watch_point"][r, i] = np.asarray(order.watch, np.float64) - here
                out["has_watch"][r, i] = 1.0
            if order.utility_kind is not None:
                out["utility_kind"][r, i, UTILITY_KINDS.index(order.utility_kind)] = 1.0
                out["utility_center"][r, i] = centers[order.utility_area] - here
                out["utility_age"][r, i] = age
    return out
