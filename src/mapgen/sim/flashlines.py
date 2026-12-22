"""How much of a flashbang reaches each player: all of it over a clear line to the eye, a part of it round an edge.

The game (`CFlashBangGrenade::PercentageOfFlashForPlayer`, static read) looks along the line from the flash to the eye.
World brushes, props and other players stop it, and glass and grates do not. If it is blocked, the game tries three
points beside the flash, seen along that line: one above it and one up and to each side. It goes from the flash towards
the point, stops at a wall, and looks at the eye from there. Each point that sees the eye gives `CORNER_SHARE` of the
time of the flash."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.hullfield import blast_lines, players_on_line

# The share of the time of a flash that each of the three points gives.
CORNER_SHARE: Final = 0.167
# The three points, units to the right of the line to the eye and up from it.
CORNERS: Final = ((0.0, 50.0), (75.0, 10.0), (-75.0, 10.0))
# The way to a point is tried in this many steps: each is shorter than a cell of the field.
_STEPS: Final = 12
_LONGEST: Final = max(math.hypot(*corner) for corner in CORNERS)


def _corners(start: Any, eye: Any) -> jax.Array:
    """The way from a flash at `start` to each of the three points (3 x 3), for the player whose eye is at `eye`."""
    ahead = eye - start
    ahead = ahead / jnp.maximum(jnp.linalg.norm(ahead), 1e-6)
    right = jnp.asarray([ahead[1], -ahead[0], 0.0]) / jnp.maximum(jnp.linalg.norm(ahead[:2]), 1e-6)
    aside, up = jnp.asarray(CORNERS).T[:, :, None]
    return aside * right + up * jnp.cross(right, ahead)


def flash_shares(  # noqa: PLR0917
    grid: tuple[Any, ...],
    view: Any,
    start: Any,
    eyes: Any,
    feet: Any,
    heights: Any,
    solid: Any,
    reach: float,
    past: Callable[[Any, Any], Any] | None = None,
) -> jax.Array:
    """The share (0 to 1) of the time of a flash at `start` (3) that reaches each of `eyes` (k x 3). `grid` and `view`
    are the hull field and the sight field (`hullfield.blast_lines`), without glass. The players at `feet` (k x 3) of
    `heights` (k) that are marked in `solid` (k) stand in each other's way. `past` says which lines from a point (3) to
    others (k x 3) are open although the fields say no: those through a board that broke."""

    def open_lines(source: Any, ends: Any, longest: float) -> jax.Array:
        lines = blast_lines(grid, view, source, ends, longest)
        return lines if past is None else lines | past(source, ends)

    direct = open_lines(start, eyes, reach) & ~players_on_line(start, eyes, feet, heights, solid)
    steps = jnp.arange(_STEPS + 1, dtype=jnp.float32) / _STEPS

    def around(number: Any, eye: Any) -> jax.Array:
        others = solid & (jnp.arange(len(eyes)) != number)

        def sees(way: Any) -> jax.Array:
            # A step counts when the line is still open one step farther, so the point never lies in a wall.
            tried = start + way * (steps[:, None] + 1.0 / _STEPS)
            opened = jnp.cumprod(open_lines(start, tried, 1.2 * _LONGEST)).sum()
            point = start + way * steps[jnp.maximum(opened - 1, 0)]
            ends = jnp.broadcast_to(eye, feet.shape)
            hidden = players_on_line(point, ends, feet, heights, others)
            # Each row leaves its own player out, so two rows hold them all.
            clear: jax.Array = open_lines(point, eye[None], reach)[0] & ~jnp.any(hidden[:2])
            return clear

        return CORNER_SHARE * jax.vmap(sees)(_corners(start, eye)).sum()

    part = jax.vmap(around)(jnp.arange(len(eyes)), eyes)
    result: jax.Array = jnp.where(direct, 1.0, part).astype(jnp.float32)
    return result


__all__ = ["CORNERS", "CORNER_SHARE", "flash_shares"]
