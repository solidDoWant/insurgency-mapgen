"""The jump: when a player leaves the ground, how high they fly and what is in their way in the air.

The rules are static reads of the game's server library, and the height is measured as well.

* `CINSGameMovement::CheckJumpButton` and `CINSPlayer::CanJump`: a jump starts on the ground, from standing, outside a
  change of stance, `JUMP_WAIT` seconds or more after the last take-off, and with a new press of the key.
* The take-off gives the speed that lifts a player 52 units, less half a server tick of gravity. The feet rise 49.77
  units (measured: 49.75). Neither the weight nor the stamina changes it.
* A player in the air takes no step up: a floor counts only when the feet are above it. So a jump reaches a ledge of 48
  units and not one of 52, both measured.
* `CINSPlayer::Jumped`: a jump takes `STAMINA_TAKE` off the stamina bar and moves the view by `TAKE_OFF_PUNCH`.
* The landing after a jump turns the view farther to a side than one after a fall (`mapgen.sim.viewpunch.landing_kick`).

A fall and a jump have one height state, the speed downward (`fall_speed`): it is negative while the player rises."""

from __future__ import annotations

import math
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim import guns, settings
from mapgen.sim.constants import TICK
from mapgen.sim.hullfield import CELL, CLEARANCE, GRAVITY, HULL_HALF_WIDTH, STEP_HEIGHT, _extent, _heights
from mapgen.sim.stamina import JUMP_TAKE as STAMINA_TAKE

# The height (units) from which the game computes the take-off speed (`CheckJumpButton`: the root of 104 x gravity).
_DESIGN_HEIGHT: Final = 52.0
# Units a second. The game takes half a tick of gravity off in the tick of the take-off (`FinishGravity`).
TAKE_OFF_SPEED: Final = math.sqrt(2.0 * GRAVITY * _DESIGN_HEIGHT) - GRAVITY / guns.TICK_RATE / 2.0
# How high the feet rise.
APEX: Final = TAKE_OFF_SPEED**2 / (2.0 * GRAVITY)
# Seconds from one take-off to the next that the game allows.
JUMP_WAIT: Final = 1.0
# The view punch of a take-off in degrees: yaw, then pitch (positive up).
TAKE_OFF_PUNCH: Final = (-1.0, 1.0)
# The parts of a step in the air. Each moves the hull up or down, then sideways at that height.
AIR_PARTS: Final = 4
# Float error of a time in seconds, and of a height in units.
_SLACK: Final = 1e-4
_TOUCH: Final = 1e-3


class Flight(NamedTuple):
    """Where a hull is after a step in the air: its feet (3), its speed downward, the speed it landed at (0: it did not
    land) and the floor under it."""

    position: Any
    speed: Any
    landed: Any
    floor: Any


# The health of a player, all of which a landing at the fatal speed costs.
FALL_FULL_HEALTH: Final = 100.0


def fall_damage(speed: Any, values: settings.PlayValues = settings.GAME_VALUES) -> jax.Array:
    """The health a player loses landing at downward `speed` (units a second), by the engine's rule with the server's
    speeds (`settings.PlayValues`)."""
    safe, fatal = values.fall_speed_safe, values.fall_speed_fatal
    lost = jnp.maximum(speed - safe, 0.0) * (FALL_FULL_HEALTH / (fatal - safe))
    return jnp.where(lost < values.fall_damage_threshold, 0.0, lost)


def drop_damage(drop: Any, values: settings.PlayValues = settings.GAME_VALUES) -> jax.Array:
    """The health a player loses falling `drop` units from rest and landing at once: none for a drop of a stair step or
    less, else `fall_damage` at the speed of contact, `sqrt(2 * GRAVITY * drop)`."""
    height = jnp.maximum(drop, 0.0)
    return jnp.where(height > STEP_HEIGHT, fall_damage(jnp.sqrt(2.0 * GRAVITY * height), values), 0.0)


def take_off(  # noqa: PLR0917 - one argument for each condition of the game
    asked: Any, held: Any, now: Any, ready_at: Any, standing: Any, stance_held: Any, grounded: Any, blocked: Any
) -> Any:
    """Whether a jump starts. `held`: the key was down in the last step. `blocked`: whatever else keeps the bot down (a
    ladder, a slide, a bipod)."""
    ready = jnp.asarray(now) >= jnp.asarray(ready_at) - _SLACK
    return asked & ~held & ready & standing & ~stance_held & grounded & ~blocked


def air_step(  # noqa: PLR0917
    z: Any, speed: Any, floor: Any, ceiling: Any, takes_off: Any, dt: Any
) -> tuple[Any, Any, Any]:
    """The height of the feet, the speed downward and the speed of a landing (0: none) after `dt` seconds.

    `floor` is the highest floor under the hull that is not above its feet, and `ceiling` the highest that the feet can
    be under the roof (infinity: no roof). A hull that hits the roof stops there and falls. Without a take-off and
    without a roof this is `hullfield.fall_step`."""
    speed = jnp.where(takes_off, -TAKE_OFF_SPEED, speed)
    gap = z - floor
    flies = (speed != 0.0) | (gap > STEP_HEIGHT)
    # Up to the roof: the time to it at the first of the two crossings of the arc, then a fall from rest.
    room = jnp.maximum(ceiling - z, 0.0)
    rising = jnp.maximum(-speed, 0.0)
    hits = (speed < 0.0) & (rising**2 > 2.0 * GRAVITY * room)
    left = jnp.sqrt(jnp.maximum(rising**2 - 2.0 * GRAVITY * jnp.where(hits, room, 0.0), 0.0))
    until = jnp.where(hits, (rising - left) / GRAVITY, jnp.inf)
    struck = until < dt
    rest = jnp.where(struck, dt - until, dt)
    z0, v0 = jnp.where(struck, z + room, z), jnp.where(struck, 0.0, speed)
    after = v0 + GRAVITY * rest
    drop = (v0 + after) / 2.0 * rest
    lands = flies & (after > 0.0) & (drop >= z0 - floor)
    height = jnp.where(flies & ~lands, z0 - drop, floor)
    contact = jnp.sqrt(v0 * v0 + 2.0 * GRAVITY * jnp.maximum(z0 - floor, 0.0))
    return height, jnp.where(flies & ~lands, after, 0.0), jnp.where(lands, contact, 0.0)


def air_seconds(rise: Any) -> Any:
    """Seconds from a take-off to the landing on a floor `rise` units higher (negative: lower); NaN when a jump does not
    reach it."""
    left = TAKE_OFF_SPEED**2 - 2.0 * GRAVITY * jnp.asarray(rise)
    return jnp.where(left >= 0.0, (TAKE_OFF_SPEED + jnp.sqrt(jnp.maximum(left, 0.0))) / GRAVITY, jnp.nan)


def rise_seconds(rise: Any) -> Any:
    """Seconds from a take-off until the feet are `rise` units up; NaN when they never are, 0 for a floor below."""
    left = TAKE_OFF_SPEED**2 - 2.0 * GRAVITY * jnp.maximum(jnp.asarray(rise), 0.0)
    return jnp.where(left >= 0.0, (TAKE_OFF_SPEED - jnp.sqrt(jnp.maximum(left, 0.0))) / GRAVITY, jnp.nan)


def reach(rise: Any, speed: Any) -> Any:
    """The way (units) that the feet cover at `speed` in a jump to a floor `rise` units higher. The hull is wider than a
    point, so a gap can be up to a hull (two half widths) wider."""
    return air_seconds(rise) * speed


def should_jump(gap_to_edge: Any, rise: Any, speed: Any, dt: Any = TICK) -> Any:
    """Whether a scripted bot jumps now: the front of its hull is `gap_to_edge` units from the edge that only a jump
    passes, which is `rise` units up, and it walks at `speed`. It takes off where its feet are as high as the edge when
    it gets there. An edge at its own height or lower (a gap) is one to take off from: it waits for the edge itself."""
    seconds = rise_seconds(rise)
    # The last step from which the hull is at the edge while the feet are above it. The field may have the edge up to a
    # cell farther than it is.
    near = gap_to_edge <= speed * (seconds + dt) - CELL
    return jnp.where(jnp.isnan(seconds), False, near)


def flown(motors: Any, airborne: Any, now: Any) -> Any:
    """The bots' motor states at `now`, the end of a step: a bot that is not `airborne` any more has landed."""
    lands = motors.airborne_jump & ~airborne
    return motors._replace(
        airborne_jump=motors.airborne_jump & airborne,
        landed_at=jnp.where(lands, now, motors.landed_at).astype(jnp.float32),
    )


def fits_in_air(grid: tuple[Any, ...], z: Any, xy: Any, height: Any) -> tuple[Any, Any, Any]:
    """Whether a hull of `height` with its feet at `z` is free of every wall with its centre at `xy`, the highest floor
    under it that is not above its feet, and the highest that its feet can be there under the roof. `grid` as in
    `hullfield._fits`. Unlike a hull on the ground, this one takes no step, and it may be far over the floor."""
    floors, free, origin = grid[:3]
    nx, ny = _extent(floors)
    span = round(2 * HULL_HALF_WIDTH / CELL) + 1
    base = jnp.floor((xy - HULL_HALF_WIDTH - origin[:2]) / CELL).astype(jnp.int32) + 1
    ii, jj = base[0] + jnp.arange(span), base[1] + jnp.arange(span)
    inside = ((ii >= 0) & (ii < nx))[:, None] & ((jj >= 0) & (jj < ny))[None, :]
    near = (origin[0] + ii * CELL <= xy[0] + HULL_HALF_WIDTH)[:, None] & (
        origin[1] + jj * CELL <= xy[1] + HULL_HALF_WIDTH
    )[None, :]
    cells = (jnp.clip(ii, 0, nx - 1)[:, None], jnp.clip(jj, 0, ny - 1)[None, :])
    f, room = _heights(floors, free, cells if len(grid) == 3 else (grid[3], *cells), origin)
    f = jnp.where(inside[..., None], f, -jnp.inf)
    under = jnp.where(f <= z + _TOUCH, f, -jnp.inf)
    layer = jnp.argmax(under, axis=-1)
    floor = jnp.max(under, axis=-1)
    roof = floor + jnp.take_along_axis(room, layer[..., None], axis=-1)[..., 0]
    known = jnp.isfinite(floor)
    # A cell with no floor below the feet is solid up to its lowest floor, or nothing is known of it.
    clear = jnp.all(~near | (inside & known & (roof >= z + height + CLEARANCE)))
    support = jnp.max(jnp.where(near, floor, -jnp.inf))
    top = jnp.min(jnp.where(near & known, roof, jnp.inf)) - height - CLEARANCE
    return clear, support, top


def fly(  # noqa: PLR0917
    grid: tuple[Any, ...],
    start: Any,
    end: Any,
    speed: Any,
    takes_off: Any,
    height: Any,
    dt: Any,
    *,
    head: Any = -jnp.inf,
) -> Flight:
    """One step of a hull of `height` in the air, from its feet at `start` (3) toward `end` (x and y used), at `speed`
    downward. In each of `AIR_PARTS` parts it goes up or down, then sideways as far as nothing stands in its way: the
    whole part, else along x, else along y, else not at all. A hull that lands goes on along the floor. `head` is one
    more floor under it: the head of another player."""
    part, h = (end[:2] - start[:2]) / AIR_PARTS, dt / AIR_PARTS
    turns = jnp.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]], jnp.float32)
    xy, z = start[:2], start[2]
    _, floor, top = fits_in_air(grid, z, xy, height)
    floor = jnp.maximum(jnp.where(jnp.isfinite(floor), floor, z), head)
    landed = jnp.zeros((), jnp.float32)
    for k in range(AIR_PARTS):
        z, speed, hit = air_step(z, speed, floor, top, takes_off & (k == 0), h)
        landed = jnp.maximum(landed, hit)
        tries = xy + part * turns
        at = z
        ok, floors, tops = jax.vmap(lambda p, at=at: fits_in_air(grid, at, p, height))(tries)
        # A slide with nothing along its axis goes nowhere: it must not win over staying. A hull that is stuck where it
        # is may leave, as on the ground.
        stuck = ~ok[-1]
        ok = (ok & jnp.any(tries != xy, axis=-1)).at[-1].set(True)
        ok = ok.at[0].set(ok[0] | stuck)
        pick = jnp.argmax(ok)
        xy, top = tries[pick], tops[pick]
        floor = jnp.maximum(jnp.where(jnp.isfinite(floors[pick]), floors[pick], z), head)
    place = jnp.concatenate([xy, z[None]]).astype(jnp.float32)
    return Flight(place, speed.astype(jnp.float32), landed.astype(jnp.float32), floor.astype(jnp.float32))


__all__ = [
    "AIR_PARTS",
    "APEX",
    "JUMP_WAIT",
    "STAMINA_TAKE",
    "TAKE_OFF_PUNCH",
    "TAKE_OFF_SPEED",
    "Flight",
    "air_seconds",
    "air_step",
    "fits_in_air",
    "flown",
    "fly",
    "reach",
    "rise_seconds",
    "should_jump",
    "take_off",
]
