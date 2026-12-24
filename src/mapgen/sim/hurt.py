"""The triggers of a map that hurt (`trigger_hurt`): barbed wire and fire.

A body that touches one loses health at once and again every half second, `HURT_SECONDS` times the trigger's damage a
second (`CTriggerHurt`). The game keeps health in whole points and drops the rest, so 15 a second takes 8. It holds for
the game's own bots and for learned ones. A body is its standing box.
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
_LEAST: Final = (16, 4, 16)


def tables(volumes: Sequence[HurtVolume]) -> tuple[Any, Any, Any]:
    """The planes of `volumes` for `step`: normals (V x B x P x 3) and limits (V x B x P) of the feet of a body that
    touches brush B of volume V, and the health that each volume takes at once (V). An unused brush holds nobody."""
    v = max(_LEAST[0], len(volumes))
    b = max([_LEAST[1], *(len(h.brushes) for h in volumes)])
    p = max([_LEAST[2], *(len(rows) for h in volumes for rows in h.brushes)])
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


def step(  # noqa: PLR0917 - the tables and the state of one rule
    xp: Any, hurts: tuple[Any, Any, Any], feet: Any, health: Any, live: Any, ready: Any, tick: Any
) -> tuple[Any, Any]:
    """The health (A) after the triggers of `hurts` (`tables`) and the tick from which each body can be hurt again.
    `feet` (A x 3) are where the bodies stand, `live` (A) who can be hurt and `ready` (A) that tick."""
    normals, limits, amounts = hurts
    along = (normals[None] * feet[:, None, None, None, :]).sum(axis=-1)
    inside = (along <= limits[None]).all(axis=-1).any(axis=-1)
    taken = xp.where(inside, amounts, 0.0).sum(axis=-1)
    hit = live & (taken > 0.0) & (tick >= ready)
    after = xp.where(hit, xp.maximum(xp.floor(health - taken), 0.0), health)
    return after, xp.where(hit, tick + HURT_TICKS, ready).astype(xp.int32)


__all__ = ["HURT_SECONDS", "HURT_TICKS", "step", "tables"]
