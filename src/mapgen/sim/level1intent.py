"""Intent error: how far level 0's execution is from level 1's order, as a diagnostic.

It is information only. No level-1 reward and no pass rule reads it (`SPEC.md`, layering rule). It measures two
things for the learner's living bots, from the order and the bot's state at each step:

- the path error: the distance from the bot to the route point that level 0 itself is graded against
  (`level0env`), so a bot that goes round a corner along the route has no error;
- the aim error: the angle between the bot's view and the bearing to the ordered aim point.

`alert` says whether a measure is over its limit (the scripted benchmark's value in the pinned level-0
checkpoint's exam), or grew by more than `MAX_GROWTH` since the earlier checkpoint.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np

MAX_GROWTH: Final = 0.25
MEASURES: Final = ("path_error", "aim_error")


@dataclass(frozen=True)
class IntentTrace:
    """T steps of A agents. `route_point` and `aim_point` are NaN where the order has none. Positions and points are
    (T, A, 3), `view_yaw` is in degrees (T, A)."""

    position: np.ndarray[Any, Any]
    route_point: np.ndarray[Any, Any]
    aim_point: np.ndarray[Any, Any]
    view_yaw: np.ndarray[Any, Any]


class RoutePoint:
    """The point that level 0 is graded against, for the bots of every round: it moves from where the bot stood when
    its ordered end point last changed towards that end point at the ordered pace, the way level 0's own route point
    moves along its route (the point `pace` times the seconds since the start). Arrays are (rounds, agents[, 3]); an
    end point of NaN (no order) gives NaN."""

    def __init__(self) -> None:
        self._start: np.ndarray[Any, Any] | None = None
        self._since = np.zeros(0)
        self._end = np.zeros(0)

    def at(
        self, end: np.ndarray[Any, Any], pace: np.ndarray[Any, Any], position: np.ndarray[Any, Any], now: float
    ) -> np.ndarray[Any, Any]:
        """The route point at second `now` for bots at `position` ordered to `end` at `pace` units per second."""
        end, position = np.asarray(end, float), np.asarray(position, float)
        if self._start is None:
            self._start = position.copy()
            self._since = np.full(end.shape[:-1], now)
            self._end = np.full_like(end, np.nan)
        changed = ~np.isclose(end, self._end, equal_nan=True).all(axis=-1)
        self._start[changed] = position[changed]
        self._since[changed] = now
        self._end[changed] = end[changed]
        span = end - self._start
        length = np.linalg.norm(span, axis=-1)
        walked = np.asarray(pace, float) * (now - self._since)
        share = np.where(length > 0, np.minimum(walked / np.where(length > 0, length, 1.0), 1.0), 1.0)
        return np.asarray(self._start + span * share[..., None])


def path_errors(trace: IntentTrace, live: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The path error in units of each (step, agent) where `live` holds and a route point is given."""
    error = np.linalg.norm(np.asarray(trace.position, float) - np.asarray(trace.route_point, float), axis=-1)
    return np.asarray(error[np.asarray(live, bool) & ~np.isnan(error)])


def aim_errors(trace: IntentTrace, live: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The aim error in degrees (0 to 180) of each (step, agent) where `live` holds and an aim point is ordered."""
    delta = np.asarray(trace.aim_point, float)[..., :2] - np.asarray(trace.position, float)[..., :2]
    bearing = np.degrees(np.arctan2(delta[..., 1], delta[..., 0]))
    error = np.abs((bearing - np.asarray(trace.view_yaw, float) + 180.0) % 360.0 - 180.0)
    return np.asarray(error[np.asarray(live, bool) & ~np.isnan(error)])


def alert(
    errors: Mapping[str, float | None],
    limits: Mapping[str, float] | None,
    previous: Mapping[str, float | None] | None,
) -> dict[str, Any]:
    """Which measures raise the alert. `limits` are the scripted benchmark's values in the pinned level-0
    checkpoint's exam, `previous` the errors of the earlier checkpoint; a missing limit, a missing earlier value or
    an unmeasured error cannot raise it."""
    over: list[str] = []
    grown: list[str] = []
    for name in MEASURES:
        now = errors.get(name)
        if now is None:
            continue
        limit = (limits or {}).get(name)
        before = (previous or {}).get(name)
        if limit is not None and now > limit:
            over.append(name)
        if before is not None and now > before * (1.0 + MAX_GROWTH):
            grown.append(name)
    return {"alert": bool(over or grown), "over_limit": over, "grown": grown}


__all__ = ["MAX_GROWTH", "MEASURES", "IntentTrace", "aim_errors", "alert", "path_errors"]
