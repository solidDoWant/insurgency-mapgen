"""Whether a player sees a point: the one rule for what a player takes in of a thing that has no body of its own
(a fire, a grenade).

A player sees a point when the map's area visibility reaches the point's area, no smoke cloud still up lies on the
line from its eye to the point (`explosive_use.smoke_blocks`), and a flash has not blinded it past `BLIND_LIMIT`.
There is no shortcut for the player's own area: the area table decides.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.explosive_use import EYE_HEIGHT, blind_strength

# A player blinded by a flash to at least this strength sees nothing (interim: the game has no hard limit).
BLIND_LIMIT: Final = 0.5
_EYE: Final = np.array([0.0, 0.0, EYE_HEIGHT], np.float32)


def sees_points(
    state: Any,
    visibility: Any,
    players: Any,
    points: Any,
    point_area: Any,
    *,
    smoke_radius: float | None,
    tick: int,
) -> Any:
    """R x P x K: whether each of `players` (agent numbers) sees each point of `points` (R x K x 3) that lies in
    the area of index `point_area` (R x K). `state` is the batch state, `visibility` the area-by-area table
    (N x N, bool)."""
    area = np.asarray(state["area_index"])[:, players]
    seen = np.asarray(visibility)[area[:, :, None], np.asarray(point_area)[:, None, :]]
    eyes = np.asarray(state["positions"])[:, players] + _EYE
    ends = np.asarray(points, np.float32) + _EYE
    smoke, until = state.get("smoke_center"), state.get("smoke_until")
    if smoke_radius is not None and smoke is not None and until is not None:
        line = ends[:, None, :, :] - eyes[:, :, None, :]  # R x P x K x 3
        length = np.maximum((line**2).sum(-1), 1e-6)
        centers = np.asarray(smoke)[:, None, None, :, :]  # R x 1 x 1 x S x 3
        along = np.clip(
            ((centers - eyes[:, :, None, None, :]) * line[:, :, :, None, :]).sum(-1) / length[..., None], 0, 1
        )
        nearest = eyes[:, :, None, None, :] + along[..., None] * line[:, :, :, None, :]
        inside = ((nearest - centers) ** 2).sum(-1) <= smoke_radius**2
        up = tick < np.asarray(until)[:, None, None, :]
        seen = seen & ~(inside & up).any(-1)
    if "blind_peak" in state:
        strength = blind_strength(
            np,
            np.asarray(state["blind_peak"]),
            np.asarray(state["blind_from"]),
            np.asarray(state["blind_ticks"]),
            tick,
        )[:, players]
        seen = seen & (strength < BLIND_LIMIT)[:, :, None]
    return seen
