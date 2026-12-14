"""Intent error: how far level 0's execution is from level 1's order, as a diagnostic.

It is information only. No level-1 reward and no pass rule reads it (`SPEC.md`, layering rule). It measures two
things for the learner's living bots, from the order and the bot's state at each step:

- the path error: the distance in the ground plane from the bot to the straight line between where it stood when
  the move point was ordered and the move point;
- the aim error: the angle between the bot's view and the bearing to the ordered aim point.

`alert` says whether a measure is over the level-0 exam's limit, or grew by more than `MAX_GROWTH` since the
earlier checkpoint.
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
    """T steps of A agents. `ordered_point` and `aim_point` are NaN where the order has none; `order_origin` is
    where the bot stood when the move point was ordered. Positions and points are (T, A, 3), `view_yaw` is in
    degrees (T, A)."""

    position: np.ndarray[Any, Any]
    order_origin: np.ndarray[Any, Any]
    ordered_point: np.ndarray[Any, Any]
    aim_point: np.ndarray[Any, Any]
    view_yaw: np.ndarray[Any, Any]


def path_errors(trace: IntentTrace, live: np.ndarray[Any, Any]) -> np.ndarray[Any, Any]:
    """The path error in units of each (step, agent) where `live` holds and a move point is ordered."""
    start, end, here = (
        np.asarray(x, float)[..., :2] for x in (trace.order_origin, trace.ordered_point, trace.position)
    )
    line = end - start
    length2 = (line * line).sum(axis=-1)
    along = np.where(length2 > 0.0, ((here - start) * line).sum(axis=-1) / np.where(length2 > 0.0, length2, 1.0), 0.0)
    nearest = start + np.clip(along, 0.0, 1.0)[..., None] * line
    error = np.linalg.norm(here - nearest, axis=-1)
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
    """Which measures raise the alert. `limits` are the level-0 exam's own, `previous` the errors of the earlier
    checkpoint; a missing limit, a missing earlier value or an unmeasured error cannot raise it."""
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
