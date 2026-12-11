"""The level-0 policy's local perception: a ring of rays marched through the hull field.

The ring holds `N` rays. Layout (kept stable for the networks that read it): yaw-relative, slot 0 straight
ahead, slots going counter-clockwise (slot `i` points `i * 360 / N` degrees left of the view). Per ray there
are three numbers, each laid out as its own run of `N` values in `ray_features`:

- `dist`: how far a standing hull walks along the ray before the field blocks it, over `RANGE` (0 to 1);
- `floor`: the lowest floor under the hull along the ray, relative to the bot's feet, over `FLOOR_SCALE` and
  clipped to -1 .. 1 (a drop reads negative, a step up positive);
- `low`: how much farther a crouched hull gets than a standing one, over `RANGE` (a low ceiling or vent).

The two hulls are the heights the mover uses (`hullfield.STANCE_HEIGHTS`), not point rays, so the rays agree
with collision. They come from the bot's own place only: nothing is known through a wall.

Budget in the game. Each ray is an engine trace there, and the game logic runs on one thread. The traces per
second are `rays x TRACES_PER_RAY x refreshes per second x bots`, where a ray costs one trace per hull height
plus one for its floor sample. The target is under `TRACE_BUDGET` for `BOTS` bots. Level 0 decides at 10 Hz;
`ray_refresh` = k refreshes 1/k of the ring on each decision (slots `j` with `j % k == step % k`), and the other
slots keep their last values. Training uses the same pattern. 16 rays at k = 2 is 16 x 3 x 5 x 32 = 7,680.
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


def traces_per_second(rays: int, refresh: int, bots: int = BOTS) -> float:
    """Engine traces per second for `bots` bots with a ring of `rays` refreshed in `refresh` parts."""
    return rays * TRACES_PER_RAY * DECISIONS_PER_SECOND / refresh * bots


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

    # Where a sample stands does not depend on the feet before it. With both stances, read every sample's
    # window of the field in one batched gather, samples first, before the march, so the stances share it.
    # With one stance, that would only add a copy of the windows: the march reads the field in place.
    points = position[:2] + reach[:, None, None] * directions[None, :, :]

    def window_at(xy: Any) -> Any:
        return hullfield._window(grid, xy)

    def fits_one(window: Any, z: Any, height: Any) -> Any:
        return hullfield._fits_window(grid, window, z, height, hullfield.STEP_HEIGHT)

    read: Any = jax.vmap(window_at)
    shared = heights.shape[0] > 1
    windows = jax.vmap(read)(points) if shared else points
    fits: Any = jax.vmap(jax.vmap(fits_one), in_axes=(None, 0, 0))  # stances outside, rays inside

    def body(carry: tuple[Any, Any, Any, Any], sample: tuple[Any, Any]) -> tuple[tuple[Any, Any, Any, Any], None]:
        z, alive, low, far = carry
        distance, window = sample
        window = window if shared else read(window)
        ok, support = fits(window, z, jnp.broadcast_to(heights[:, None], z.shape))
        moved = alive & ok
        z = jnp.where(moved, support, z)
        low = jnp.where(moved, jnp.minimum(low, support), low)
        far = jnp.where(moved, distance, far)
        return (z, moved, low, far), None

    lanes = (heights.shape[0], directions.shape[0])
    start = jnp.broadcast_to(position[2], lanes)
    init = (start, jnp.ones(lanes, jnp.bool_), start, jnp.zeros(lanes, jnp.float32))
    (_, _, low, far), _ = jax.lax.scan(body, init, (reach, windows))
    stand, floor = far[0], low[0] - position[2]
    low_run = jnp.maximum(far[1] - stand, 0.0) / RANGE if shared else jnp.zeros_like(stand)
    return stand / RANGE, jnp.clip(floor / FLOOR_SCALE, -1.0, 1.0), low_run
