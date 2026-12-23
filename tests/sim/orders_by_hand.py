"""The rows of level 1's orders worked out bot by bot in Python: what `mapgen.sim.level1held` is compared with."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import networkx as nx
import numpy as np

from mapgen.sim.level1order import (
    GOALS,
    ROUTE_REJOIN,
    UTILITY_KINDS,
    WAYPOINTS,
    HeldOrder,
    shortest_path,
)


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
