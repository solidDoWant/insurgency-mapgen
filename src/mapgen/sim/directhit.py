"""The direct hit of a thrown grenade: it hurts the player it touches and falls down in front of them.

Measured in the game: a smoke takes health in proportion to its speed, 20 at 996 units a second and 12 at 598, and a
frag as much as a smoke. The grenade falls in front of that player and its fuse runs on. It bounces off a teammate and
takes nothing. A molotov does none of this: it flies through players and breaks on the ground behind them.

The simulator knows a throw by its start, its end and its time in the air. `contact` flies one tick of the arc between
them and finds the first player whose box it enters.
"""

from __future__ import annotations

from typing import Any, Final

import jax.numpy as jnp

from mapgen.sim.hullfield import HULL_HALF_WIDTH

# The health that a hit takes for each unit of speed (a second), measured from 598 to 996 units a second.
DAMAGE_PER_SPEED: Final = 0.0204
# How far in front of the middle of the player the grenade falls down: just outside the box.
FALLS_BEFORE: Final = 24.0
# The straight pieces that the arc of one tick is cut into.
PIECES: Final = 3


def contact(  # noqa: PLR0917 - the pieces of a throw
    start: Any, end: Any, air: Any, gravity: float, since: Any, until: Any, feet: Any, heights: Any, there: Any
) -> tuple[Any, Any, Any]:
    """The first of the players of `there` (A, bool; `feet` A x 3 and `heights` A) that a grenade touches from `since`
    to `until` seconds after it left `start`, on its way to `end` in `air` seconds: A, bool, at most one true. Then
    its speed there, and where it falls down (x, y and the height of the player's feet). It touches nobody whose hull
    overlaps the thrower's: teammates walk through each other, and such a grenade would fall at the thrower's feet."""
    there = there & (jnp.abs(feet[:, :2] - start[:2]).max(axis=-1) >= 2 * HULL_HALF_WIDTH)
    air = jnp.maximum(air, 1e-3)
    down = jnp.asarray([0.0, 0.0, gravity], jnp.float32)
    leaves = (end - start) / air + 0.5 * down * air
    times = (since + jnp.maximum(until - since, 0.0) * jnp.linspace(0.0, 1.0, PIECES + 1))[:, None]
    points = start + leaves * times - 0.5 * down * times**2
    first, step = points[:-1, None], (points[1:] - points[:-1])[:, None]  # P x 1 x 3
    half = jnp.asarray([HULL_HALF_WIDTH, HULL_HALF_WIDTH, 0.0], jnp.float32)
    low, high = feet - half, feet + half + heights[:, None] * jnp.asarray([0.0, 0.0, 1.0], jnp.float32)
    # The slab test: the share of each piece at which it enters and leaves each box.
    step = jnp.where(jnp.abs(step) < 1e-6, 1e-6, step)
    a, b = (low - first) / step, (high - first) / step
    enters, exits = jnp.minimum(a, b).max(axis=-1), jnp.maximum(a, b).min(axis=-1)
    hit = there & (enters <= exits) & (exits >= 0.0) & (enters <= 1.0)
    when = jnp.where(hit, jnp.arange(PIECES)[:, None] + jnp.maximum(enters, 0.0), jnp.inf).min(axis=0)
    who = (when == when.min()) & jnp.isfinite(when)
    who = who & (jnp.cumsum(who) == 1)
    seconds = since + jnp.where(who.any(), when.min(), 0.0) / PIECES * (until - since)
    body = feet[jnp.argmax(who)]
    ahead = leaves * jnp.asarray([1.0, 1.0, 0.0], jnp.float32)
    ahead = ahead / jnp.maximum(jnp.linalg.norm(ahead), 1e-3)
    return who, jnp.linalg.norm(leaves - down * seconds), body - FALLS_BEFORE * ahead


__all__ = ["DAMAGE_PER_SPEED", "FALLS_BEFORE", "PIECES", "contact"]
