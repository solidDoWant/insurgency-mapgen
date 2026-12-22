"""Water: how deep a player stands in it, and how it slows them.

A static read of the game's library (`CINSGameMovement::CheckWater` and `GetStanceMaxSpeed`). The game reads the depth
of the water over a player's feet and slows them by its level:

* from `SLOW_DEPTH` on, a standing player runs and sprints at `SPEED_FRACTION` of the speed;
* from `DEEP_DEPTH` on, a standing player goes no faster than a walk and a crouched one no faster than a crouch walk;
* a prone player is not slowed, but from `SLOW_DEPTH` on nobody can go prone;
* a burning player is put out from `OUT_DEPTH` on, and a molotov or an incendiary grenade does nothing in water.

The water of a map is a list of boxes (`mapgen.geometry.collision.water_volumes`: the bounding box of each brush). A
player with the eyes under water also drowns after `AIR_SECONDS`. The simulator does not play that: see the ledger row
`move.drowning`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Final

import numpy as np

from mapgen.sim.movement import CROUCH_WALK_SPEED, WALK_SPEED

Box = tuple[tuple[float, float, float], tuple[float, float, float]]

# Units of water over the feet.
OUT_DEPTH: Final = 1.0
SLOW_DEPTH: Final = 12.0
DEEP_DEPTH: Final = 42.0
# `speed/frac_speed_water` of the player settings. No theater in use sets it: this is the game's own default.
SPEED_FRACTION: Final = 0.72

LEAST_BOXES: Final = 8
# The places on the way from an area's centre to its side at which a map file's walk times read the depth.
WATER_SAMPLES: Final = 8


def boxes(maps: Sequence[Sequence[Box]]) -> np.ndarray[Any, Any]:
    """The water of each map as one array, M x W x 2 x 3 (the low and high corner), padded with empty boxes."""
    most = max([len(m) for m in maps] + [1])
    out = np.empty((len(maps), most, 2, 3), np.float32)
    out[:, :, 0], out[:, :, 1] = np.inf, -np.inf
    for i, m in enumerate(maps):
        for k, (low, high) in enumerate(m):
            out[i, k] = low, high
    return out


def batch_table(water: Sequence[Box]) -> np.ndarray[Any, Any]:
    """The water of one batch's map, W x 2 x 3. W is a power of two of at least `LEAST_BOXES`, so that nearly every
    region, wet or dry, has the same shape and batches of several regions can step together."""
    table = boxes([water])[0]
    size = LEAST_BOXES
    while size < len(table):
        size *= 2
    return np.concatenate([table, boxes([()])[0].repeat(size - len(table), axis=0)])


def touching(water: Sequence[Box], low: Any, high: Any) -> tuple[Box, ...]:
    """The boxes that reach into the rectangle from `low` to `high` (x and y)."""
    return tuple(b for b in water if all(b[0][k] <= high[k] and b[1][k] >= low[k] for k in (0, 1)))


def depth(xp: Any, water: Any, position: Any) -> Any:
    """How deep the water of `water` (W x 2 x 3) is over the feet at `position` (... x 3); 0 out of it."""
    point = position[..., None, :]
    low, high = water[:, 0], water[:, 1]
    inside = ((point >= low) & (point < high)).all(axis=-1)
    return xp.where(inside, high[:, 2] - point[..., 2], 0.0).max(axis=-1)


def slowed(xp: Any, speed: Any, over_feet: Any, crouched: Any, prone: Any = False) -> Any:
    """`speed`, cut to what a player with water `over_feet` deep over the feet can go."""
    waded = xp.where((over_feet >= SLOW_DEPTH) & ~xp.asarray(crouched, bool), speed * SPEED_FRACTION, speed)
    walk = xp.where(crouched, CROUCH_WALK_SPEED, WALK_SPEED)
    swum = xp.where(over_feet >= DEEP_DEPTH, xp.minimum(speed, walk), waded)
    return xp.where(prone, speed, swum)


def wet_speed(water: Sequence[Box], position: Any, speed: float, crouched: bool = False) -> Any:
    """What the water at each `position` (... x 3) leaves of the `speed` of a player."""
    return slowed(np, speed, depth(np, boxes([water])[0], np.asarray(position)), crouched)


__all__ = ["WATER_SAMPLES", "Box", "batch_table", "boxes", "depth", "slowed", "touching", "wet_speed"]
