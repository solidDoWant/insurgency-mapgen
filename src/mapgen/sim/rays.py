"""The level-0 policy's local perception: a ring of rays marched through the hull field.

The ring holds `N` rays. Layout (kept stable for the networks that read it): yaw-relative, slot 0 straight
ahead, slots going counter-clockwise (slot `i` points `i * 360 / N` degrees left of the view). Per ray there
are three numbers, each laid out as its own run of `N` values in `ray_features`:

- `dist`: how far a standing hull walks along the ray before the field blocks it, over `RANGE` (0 to 1);
- `floor`: the lowest floor under the hull along the ray, relative to the bot's feet, over `FLOOR_SCALE` and
  clipped to -1 .. 1 (a drop reads negative, a step up positive);
- `low`: how much farther a crouched hull gets than a standing one, over `RANGE` (a low ceiling or vent).

The bot keeps the ring by world direction, and the network reads it by view. Kept slot `i` points `i * 360 / N`
degrees in the world, whatever the bot looks at (`recast` casts it there). At each read `turned` puts the kept rays
in the view's order: slot 0 of the input is the kept ray nearest to straight ahead, at most half a slot off. So a
turn never leaves an old value under a wrong direction, and it casts no ray. A walk does: a kept value holds for the
place it was cast from. The environment of level 0, level 0 under level 1 and a live controller all do this.

The two hulls are the heights the mover uses (`hullfield.STANCE_HEIGHTS`), not point rays, so the rays agree
with collision. They come from the bot's own place only: nothing is known through a wall.

Budget in the game. Each ray is an engine trace there, and the game logic runs on one thread. The traces per
second are `rays x TRACES_PER_RAY x refreshes per second x bots`, where a ray costs one trace per hull height
plus one for its floor sample. The target is under `TRACE_BUDGET` for `BOTS` bots.
Rays refresh at 10 Hz (the decision rate), even when the level-0 network runs every tick on the last ring;
`ray_refresh` = k refreshes 1/k of the ring on each decision (slots `j` with `j % k == step % k`), and the other
slots keep their last values. A life starts with the whole ring cast once. Training, level 0 under level 1 and the
live controller use the same pattern.
The default setting (32 rays, k = 8, no crouch hull, so 2 traces a ray) is 32 x 2 x 1.25 x 32 = 2,560. With the
crouch hull, 16 rays at k = 2 is 16 x 3 x 5 x 32 = 7,680.
"""

from __future__ import annotations

from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import hullfield

RANGE: Final = 384.0
# The distance between samples along a ray: under the hull's width, so no wall at least a cell thick is skipped.
STEP: Final = 16.0
SAMPLES: Final = round(RANGE / STEP)
FLOOR_SCALE: Final = 128.0
# Engine traces per ray in the game: the standing hull, the crouched hull and the floor sample.
TRACES_PER_RAY: Final = 3
BOTS: Final = 32
TRACE_BUDGET: Final = 10_000
# The decision rate of level 0, per second.
DECISIONS_PER_SECOND: Final = 10
# The decisions a full sweep of the ring takes, in the game and by default in training.
REFRESH: Final = 8


def traces_per_ray(crouch: bool = True) -> int:
    """Engine traces one ray costs. Without `crouch` there is no crouched hull trace."""
    return TRACES_PER_RAY if crouch else TRACES_PER_RAY - 1


def traces_per_second(rays: int, refresh: int, bots: int = BOTS, crouch: bool = True) -> float:
    """Engine traces per second for `bots` bots with a ring of `rays` refreshed in `refresh` parts, one part per
    decision. Rays refresh at the decision rate, not every tick: the level-0 network runs every tick on the last
    refreshed ring. The traces run on the game thread, outside the level-0 inference budget."""
    return rays * traces_per_ray(crouch) * DECISIONS_PER_SECOND / refresh * bots


def ray_features(rays: int) -> int:
    """The network inputs the ring adds."""
    return 3 * rays


def refreshed(slots: int, refresh: int, step: Any) -> jax.Array:
    """Which of `slots` ray slots a decision at `step` refreshes: the ones with `slot % refresh == step % refresh`."""
    mine: jax.Array = (jnp.arange(slots) % refresh) == (step % refresh)
    return mine


def stride(slots: int, refresh: int) -> jax.Array:
    """The offsets, from the decision's first slot, of the `slots // refresh` slots one decision refreshes."""
    return jnp.arange(0, slots, refresh, dtype=jnp.int32)


def due(offsets: Any, refresh: Any, step: Any) -> jax.Array:
    """The indices of the ray slots a decision at `step` refreshes (the ones `refreshed` marks), given the
    `offsets` of `stride`: a decision casts only these, not the whole ring."""
    first: jax.Array = step % refresh + offsets
    return first


def turned(ring: Any, yaw: Any, axis: int = -1) -> jax.Array:
    """The kept `ring` (its slots, by world direction, on `axis`) in the order of a view along `yaw` degrees: slot 0
    is the ray nearest to straight ahead."""
    ring = jnp.asarray(ring)
    count = ring.shape[axis]
    if count == 0:
        return ring
    ahead = jnp.round(yaw * (count / 360.0)).astype(jnp.int32)
    return jnp.take(ring, (jnp.arange(count) + ahead) % count, axis=axis)


def recast(
    kept: tuple[Any, Any, Any], grid: tuple[Any, ...], position: Any, slots: Any, *, reach: Any, heights: Any
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The `kept` runs (`dist`, `floor` and `low`, by world direction) with the rays of `slots` cast anew from
    `position`."""
    dist, floor, low = kept
    new = cast(grid, position, 0.0, dist.shape[-1], slots=slots, reach=reach, heights=heights)
    return dist.at[slots].set(new[0]), floor.at[slots].set(new[1]), low.at[slots].set(new[2])


def reach_samples(step: float = STEP) -> jax.Array:
    """The distances along a ray, from the bot, at which a cast reads the field: every `step` out to `RANGE`."""
    return jnp.arange(1, round(RANGE / step) + 1, dtype=jnp.float32) * step


def stance_heights(crouch: bool = True) -> jax.Array:
    """The hull heights a cast walks: the standing hull and, with `crouch`, the crouched one."""
    return jnp.asarray(hullfield.STANCE_HEIGHTS[: 2 if crouch else 1], jnp.float32)


def cast(
    grid: tuple[Any, ...],
    position: Any,
    yaw: Any,
    rays: int,
    *,
    slots: Any = None,
    reach: Any = None,
    heights: Any = None,
) -> tuple[Any, Any, Any]:
    """The `dist`, `floor` and `low` of a bot at `position` (feet) looking along `yaw` degrees, on the field
    `grid`, for each of the ring's `slots` (default: all `rays`, in order). A bot with no field reads open
    space: full distance, level floor. `reach` (default `reach_samples()`) are the distances sampled and `heights`
    (default both stances) the hulls walked: fewer of either cut the work. Without the crouched hull, `low` is 0."""
    slots = jnp.arange(rays) if slots is None else slots
    reach = reach_samples() if reach is None else reach
    heights = stance_heights() if heights is None else heights
    angles = jnp.deg2rad(yaw) + slots * (2 * jnp.pi / rays)
    directions = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)

    def one(direction: Any, height: Any) -> tuple[Any, Any]:
        def body(carry: tuple[Any, Any, Any, Any], distance: Any) -> tuple[tuple[Any, Any, Any, Any], None]:
            z, alive, low, far = carry
            xy = position[:2] + direction * distance
            ok, support = hullfield._fits(grid, z, xy, height, hullfield.STEP_HEIGHT)
            moved = alive & ok
            z = jnp.where(moved, support, z)
            low = jnp.where(moved, jnp.minimum(low, support), low)
            far = jnp.where(moved, distance, far)
            return (z, moved, low, far), None

        start = position[2]
        init = (start, jnp.bool_(True), start, jnp.float32(0.0))
        (_, _, low, far), _ = jax.lax.scan(body, init, reach)
        return far, low - start

    stand, floor = jax.vmap(lambda d: one(d, heights[0]))(directions)
    if heights.shape[0] > 1:
        crouch, _ = jax.vmap(lambda d: one(d, heights[1]))(directions)
        low_run = jnp.maximum(crouch - stand, 0.0) / RANGE
    else:
        low_run = jnp.zeros_like(stand)
    return stand / RANGE, jnp.clip(floor / FLOOR_SCALE, -1.0, 1.0), low_run
