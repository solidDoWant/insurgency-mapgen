"""How fire changes sight: a burning or backlit player is seen, flames block a line, and a fire is seen over its
whole burn radius.

All three rules come from one capture on a dark night map (chateau_tunnels_v3), made by the operator:

* A player who burns, stands in a fire or has a fire behind them on the viewer's line is easy to see: a
  silhouette. The viewer sees them at any range inside the view distance, with no fog or darkness penalty.
* Flames between viewer and target block the line, as an opaque volume `FLAME_HEIGHT` tall over the burn radius.
* Walls and closed doors block flames and their light, but the burning area itself reaches through a door. A fire
  is seen when any of `FLAME_POINTS` points spread over its current burn radius is seen, not only its centre.

Not measured, and not played: a burning player who walks away, and a half-open door.

The functions take `xp`, `numpy` or `jax.numpy`, and no per-agent loop: they work on arrays over agents and fires.
"""

from __future__ import annotations

from typing import Any, Final

import numpy as np

from mapgen.sim.constants import TICK

# The height of the opaque flame volume above the fire's floor: about one player tall (the capture).
FLAME_HEIGHT: Final = 72.0
# Flame points of one fire: its centre, then rings of points at `RING_FRACTIONS` of the burn radius.
RING_FRACTIONS: Final = (0.5, 1.0)
RING_POINTS: Final = 6
FLAME_POINTS: Final = 1 + len(RING_FRACTIONS) * RING_POINTS
# The heights over the floor at which a fire shows at each flame point: the middle of the flames and just under their
# top. A fire is seen as soon as its upper part shows over a wall.
FLAME_ENDS: Final = (FLAME_HEIGHT / 2, FLAME_HEIGHT - 6.0)


def flame_offsets() -> np.ndarray[Any, Any]:
    """FLAME_POINTS x 2: the offsets of the flame points as fractions of the burn radius, the centre first."""
    angles = 2.0 * np.pi * np.arange(RING_POINTS) / RING_POINTS
    ring = [(f * np.cos(angles[k]), f * np.sin(angles[k])) for f in RING_FRACTIONS for k in range(RING_POINTS)]
    return np.asarray([(0.0, 0.0), *ring], np.float64)


def value_rows(xp: Any, row: Any, kind: Any) -> Any:
    """The row of each fire's values: its own `row`, or that of its `kind` where it has none (-1)."""
    return xp.where(row >= 0, row, kind)


def fire_extent(  # noqa: PLR0917
    xp: Any, tick: Any, start: Any, kind: Any, lifetime: Any, spread: Any, start_radius: Any, radius: Any
) -> tuple[Any, Any]:
    """The burning fires at `tick` and their radius now. `start` and `kind` are per fire; `lifetime` (ticks),
    `spread` (seconds), `start_radius` and `radius` are the tables by kind."""
    since = tick - start
    live = (start >= 0) & (since < lifetime[kind])
    grown = xp.minimum(since.astype(xp.float32) * TICK / xp.maximum(spread[kind], 1e-6), 1.0)
    now = start_radius[kind] + (radius[kind] - start_radius[kind]) * grown
    return live, xp.where(live, now, 0.0)


def flames_block(xp: Any, eyes: Any, centres: Any, radius: Any, live: Any) -> Any:
    """A x A: whether the line from one eye to another crosses the flames of a live fire. A fire holding an end of
    the line does not block it (a player in a fire is seen, and one looking out of it sees). `eyes` is A x 3,
    `centres` F x 3 (the floor under each fire), `radius` and `live` F."""
    a = eyes[:, None, None, :2]
    b = eyes[None, :, None, :2]
    c = centres[None, None, :, :2]
    d, f = b - a, a - c
    dd = xp.maximum((d**2).sum(-1), 1e-6)
    half = (f * d).sum(-1) / dd
    gap = (half**2) - ((f**2).sum(-1) - radius[None, None, :] ** 2) / dd
    root = xp.sqrt(xp.maximum(gap, 0.0))
    low, high = xp.clip(-half - root, 0.0, 1.0), xp.clip(-half + root, 0.0, 1.0)
    crosses = (gap > 0.0) & (low < high)
    za, zb = eyes[:, None, None, 2], eyes[None, :, None, 2]
    z_low, z_high = za + low * (zb - za), za + high * (zb - za)
    floor = centres[None, None, :, 2]
    level = (xp.maximum(z_low, z_high) >= floor) & (xp.minimum(z_low, z_high) <= floor + FLAME_HEIGHT)
    inside_a = (f**2).sum(-1) < radius[None, None, :] ** 2
    inside_b = ((b - c) ** 2).sum(-1) < radius[None, None, :] ** 2
    return (crosses & level & ~inside_a & ~inside_b & live[None, None, :]).any(-1)


def backlit(  # noqa: PLR0917
    xp: Any, eyes: Any, floors: Any, centres: Any, radius: Any, live: Any, burning: Any
) -> Any:
    """A x A: whether the target (column) is a silhouette to the viewer (row): it burns, stands in a live fire, or
    a live fire lies behind it on the viewer's line (the flames' disc reaches the line past the target). A fire on
    another floor (more than `FLAME_HEIGHT` away in height) does not count. `floors` is A x 3 (feet)."""
    a = eyes[:, None, None, :2]
    b = eyes[None, :, None, :2]
    c = centres[None, None, :, :2]
    u = b - a
    length = xp.sqrt(xp.maximum((u**2).sum(-1), 1e-6))
    p = c - b
    along = (p * u).sum(-1) / length
    across = xp.abs(u[..., 0] * p[..., 1] - u[..., 1] * p[..., 0]) / length
    same_floor = xp.abs(floors[None, :, None, 2] - centres[None, None, :, 2]) <= FLAME_HEIGHT
    r = radius[None, None, :]
    behind = (along > 0.0) & (across < r)
    standing = (p**2).sum(-1) < r**2
    return ((behind | standing) & same_floor & live[None, None, :]).any(-1) | burning[None, :]
