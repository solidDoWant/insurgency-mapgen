"""How the level-0 target moves: a set of movement styles a real player might show.

Each episode draws a first style, and the style may change at every segment boundary (`SEGMENT_SECONDS`), so one
episode can show several. The styles are steady running along the route, a strafe jiggle (A-D, a random
period of 0.2 to 1.0 s), stop-and-go, crouching and standing while moving, sudden reversals of direction and
sprint bursts. Every style asks the motor for a move point, a crouch and a speed, and the motor cuts them to the
theater's speed limits, so the target is never faster than a player. The motor has no jump, and there is no stamina
model yet, so a sprint burst alternates the run speed with a walk.

The style is not learned: nothing rewards the target and it never reacts to the bot. A target that does not
move (its route is one point) stays steady, so a static target still stands still.
"""

from __future__ import annotations

from typing import Final

import jax
import jax.numpy as jnp

from mapgen.sim.limits import MAX_SPEED

STYLES: Final = ("steady", "strafe", "stop_and_go", "crouch", "direction_change", "sprint_burst")
STEADY, STRAFE, STOP_AND_GO, CROUCH, DIRECTION_CHANGE, SPRINT_BURST = range(len(STYLES))
SEGMENT_SECONDS: Final = 2.0
SEGMENTS: Final = 32
# The strafe period is drawn from this range (seconds); a side step is this far from the bot (units).
STRAFE_PERIOD_RANGE: Final = (0.2, 1.0)
STRAFE_OFFSET: Final = 48.0
# The share of segment boundaries where the style stays as it was.
KEEP_STYLE: Final = 0.5
WALK_SPEED_FACTOR: Final = 0.5


def draw(key: jax.Array, episodes: int) -> tuple[jax.Array, jax.Array]:
    """The styles (episodes x SEGMENTS, ints) and the timing numbers (same shape, in [0, 1)) of `episodes`."""

    def one(k: jax.Array) -> tuple[jax.Array, jax.Array]:
        k_style, k_keep, k_time = jax.random.split(k, 3)
        fresh = jax.random.randint(k_style, (SEGMENTS,), 0, len(STYLES))
        keep = jax.random.uniform(k_keep, (SEGMENTS,)) < KEEP_STYLE

        # Each segment plays the style of the last segment, up to it, that did not keep its style (the first
        # never keeps). An index scan, not a device loop: a GPU launches each pass of a loop on its own.
        index = jnp.arange(SEGMENTS)
        last_fresh = jax.lax.cummax(jnp.where(keep & (index > 0), 0, index))
        return fresh[last_fresh], jax.random.uniform(k_time, (SEGMENTS,))

    styles, timing = jax.vmap(one)(jax.random.split(key, episodes))
    return styles.astype(jnp.int32), timing.astype(jnp.float32)


def segment(time: jax.Array) -> jax.Array:
    return jnp.clip(jnp.floor(time / SEGMENT_SECONDS).astype(jnp.int32), 0, SEGMENTS - 1)


def style_at(styles: jax.Array, time: jax.Array, moves: jax.Array) -> jax.Array:
    """The style in play at `time` (one episode's `styles`); steady for a target that does not move."""
    return jnp.where(moves, styles[segment(time)], STEADY).astype(jnp.int32)


def _phase(time: jax.Array, period: jax.Array) -> jax.Array:
    """0 or 1: which half of a cycle of `period` seconds `time` is in."""
    return jnp.floor(time / period).astype(jnp.int32) % 2


def target_command(  # noqa: PLR0917
    style: jax.Array,
    timing: jax.Array,
    time: jax.Array,
    position: jax.Array,
    ahead: jax.Array,
    behind: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """What the target asks of its motor: the move point, whether it moves, whether it crouches, the requested
    speed (NaN for the most it can). `ahead` is the next route point and `behind` the one before it."""
    heading = ahead - position
    flat = jnp.hypot(heading[0], heading[1])
    unit = jnp.where(flat > 1e-6, heading / jnp.maximum(flat, 1e-6), jnp.zeros(3, jnp.float32))
    side = jnp.stack([-unit[1], unit[0], jnp.zeros((), jnp.float32)])
    low, high = STRAFE_PERIOD_RANGE
    strafe_sign = 1.0 - 2.0 * _phase(time, low + (high - low) * timing).astype(jnp.float32)
    strafe_point = position + side * strafe_sign * STRAFE_OFFSET + unit * 16.0
    cycle = 1.0 + timing
    going = (time % cycle) < cycle / 2.0
    reverse = _phase(time, 0.6 + 1.4 * timing) == 1
    burst = _phase(time, 0.8 + timing) == 0
    crouched = _phase(time, 0.5 + timing) == 1

    point = jnp.where(style == STRAFE, strafe_point, jnp.where((style == DIRECTION_CHANGE) & reverse, behind, ahead))
    moving = jnp.where(style == STOP_AND_GO, going, jnp.bool_(True))
    crouch = (style == CROUCH) & crouched
    speed = jnp.where((style == SPRINT_BURST) & ~burst, WALK_SPEED_FACTOR * MAX_SPEED, jnp.float32(jnp.nan))
    return point, moving, crouch, speed.astype(jnp.float32)


__all__ = ["SEGMENTS", "SEGMENT_SECONDS", "STYLES", "draw", "style_at", "target_command"]
