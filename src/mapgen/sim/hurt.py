"""The triggers of a map that hurt (`trigger_hurt`): barbed wire and fire.

A trigger has one timer for everybody in it (`CTriggerHurt`). The first touch starts it: all who touch then are hurt
at once and again every half second for as long as somebody was hurt at the last pass. One who leaves without having
been hurt at the last pass is hurt as they leave, so a quick pass is not free. Each hit takes `HURT_SECONDS` times the
trigger's damage a second. The game keeps health in whole points and drops the rest, so 15 a second takes 8. It holds
for the game's own bots and for learned ones. A body is its standing box.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Final

import numpy as np

from mapgen.sim.constants import TICK

if TYPE_CHECKING:
    from collections.abc import Sequence

    from mapgen.sim.spawnpoints import HurtVolume

HURT_SECONDS: Final = 0.5
HURT_TICKS: Final = round(HURT_SECONDS / TICK)
_HALF_WIDTH: Final = 16.0
_HEIGHT: Final = 72.0
# The least rows of each axis of the tables, so that maps with few triggers or none have one shape.
_LEAST: Final = (16, 4, 20)


def tables(volumes: Sequence[HurtVolume], least: tuple[int, int, int] = _LEAST) -> tuple[Any, Any, Any]:
    """The planes of `volumes` for `step`: normals (V x B x P x 3) and limits (V x B x P) of the feet of a body that
    touches brush B of volume V, and the health that each volume takes at once (V). An unused brush holds nobody. Each
    axis has at least the rows of `least`."""
    v = max(least[0], len(volumes))
    b = max([least[1], *(len(h.brushes) for h in volumes)])
    p = max([least[2], *(len(rows) for h in volumes for rows in h.brushes)])
    normals = np.zeros((v, b, p, 3), np.float32)
    limits = np.full((v, b, p), -np.inf, np.float32)
    amounts = np.zeros(v, np.float32)
    for i, volume in enumerate(volumes):
        amounts[i] = volume.damage * HURT_SECONDS
        for j, rows in enumerate(volume.brushes):
            sides = np.asarray(rows, np.float64)
            n, d = sides[:, :3], sides[:, 3]
            limits[i, j] = np.inf
            normals[i, j, : len(sides)] = n
            limits[i, j, : len(sides)] = (
                d + _HALF_WIDTH * np.abs(n[:, :2]).sum(axis=1) - np.minimum(0.0, _HEIGHT * n[:, 2])
            )
    return normals, limits, amounts


def stacked(maps: Sequence[Sequence[HurtVolume]], sources: Sequence[Sequence[HurtVolume]]) -> Any:
    """The `tables` of each of `maps`, stacked on a first axis. They have the size of the largest of `sources`, so that
    every draw of maps from these has one shape. None when no source has a trigger."""
    if not any(sources):
        return None
    shapes = [tables(volumes, (1, 1, 1))[1].shape for volumes in sources]
    v, b, p = (max(axis) for axis in zip(*shapes, strict=True))
    return tuple(np.stack(rows) for rows in zip(*(tables(m, (v, b, p)) for m in maps), strict=True))


def step(  # noqa: PLR0917 - the tables and the state of one rule
    xp: Any, hurts: tuple[Any, Any, Any], feet: Any, health: Any, live: Any, state: tuple[Any, Any, Any], tick: Any
) -> tuple[Any, tuple[Any, Any, Any]]:
    """The health (A) after the triggers of `hurts` (`tables`) and their new state. `feet` (A x 3) are where the
    bodies stand and `live` (A) who can be hurt. `state` starts as zeros: the tick of each trigger's next pass (V, in
    the past when its timer is off), who touched it at the last tick (A x V) and whom its last pass hurt (A x V)."""
    normals, limits, amounts = hurts
    next_pass, touched, passed = state
    along = (normals[None] * feet[:, None, None, None, :]).sum(axis=-1)
    inside = live[:, None] & (amounts > 0.0) & (along <= limits[None]).all(axis=-1).any(axis=-1)
    due = (next_pass == tick) | ((next_pass < tick) & inside.any(axis=0))
    hits = due[None] & inside
    passed = xp.where(due[None], hits, passed)
    left = touched & ~inside & ~passed & live[:, None]
    # The game drops the fraction of each hit by itself.
    taken = xp.where(hits | left, xp.ceil(amounts), 0.0).sum(axis=-1)
    after = xp.where(taken > 0.0, xp.maximum(xp.floor(health - taken), 0.0), health)
    again = xp.where(hits.any(axis=0), tick + HURT_TICKS, tick)
    return after, (xp.where(due, again, next_pass).astype(xp.int32), inside, passed)


__all__ = ["HURT_SECONDS", "HURT_TICKS", "stacked", "step", "tables"]
