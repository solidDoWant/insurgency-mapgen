"""How a player's velocity follows its orders and the weight it carries, as the game's movement code does it.

The theater's player block gives curves of the carried weight. `CINSPlayer::GetAcceleration` and `GetFriction` read
`AccelerationByWeight` and `FrictionByWeight` at the kit weight, and `CINSGameMovement` hands them to the Source
`Accelerate` and `Friction` (`docs/design/game-mechanics.md`, weight row). The values below are the ones of the TUG
3.9 base player (`theater_tug_39_base_player.theater`, `player_settings/speed/<curve>`), two points each (weight 60 and
640), linear between them and held past them.

The state is a velocity vector on the ground. Each tick of `h` seconds, with acceleration `A` and friction `F`:

1. A velocity over the present top speed is cut to it (`PlayerMove`). So a slower gait or stance acts at once.
2. Friction takes `max(speed, STOP) * F * h` off the speed. `STOP` is `STOP_SPEED` for a bot that stands and
   `sv_stopspeed_prone` for one that crouches or lies.
3. The wished velocity is the ordered direction, with the side and back fractions, times the ordered speed `s`. While
   the part of the velocity along it is below `s`, the bot gains up to `A * max(s, ACCELERATE_FLOOR) * h` along it.
4. The bot moves by the velocity times `h`.

So a strafe ramps toward the side speed, a bot that turns around must first lose its speed, every kit reaches the walk
and run speeds, and a heavy kit's sprint stays below the sprint speed, because `A * s < F * s`.

The top speed itself changes over time in two cases. After a sprint the run limit falls from the sprint speed at the
`DecelerationByWeight` rate (`Walk.run_limit`). In a change into or out of prone the limit goes in a straight line from
the speed of the old stance to the speed of the new one (`TopSpeed`).

In the air (`air_step`) there is no friction, and the game's `AirAccelerate` takes the place of `Accelerate`.

These rules are a static read of the server library. An engine run measured the stops and the strafe that turns around.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

# (weight, value) points of each curve, from the TUG 3.9 base player theater.
ACCELERATION: Final = ((60.0, 4.2), (640.0, 4.1))
DECELERATION: Final = ((60.0, 300.0), (640.0, 450.0))
FRICTION: Final = ((60.0, 4.2), (640.0, 5.0))
# The slide (`player_settings/slide`). The game reads `DistanceByWeight` as the seconds that a slide lasts
# (`CINSPlayer::SlidePostThink` compares it with the time since the start), so a heavy kit slides slower and shorter.
SLIDE_SPEED: Final = ((60.0, 240.0), (640.0, 180.0))
SLIDE_SECONDS: Final = ((60.0, 0.6), (640.0, 0.5))
# `sv_stopspeed`, for a player who stands: friction takes at least this speed times the friction each second. The
# engine's default is 100, but the game sets 75 from the player settings with each theater it loads
# (`CTheaterPlayerSettings::UpdateMovementConVars`).
STOP_SPEED: Final = 75.0
# `sv_stopspeed_prone`, for a player who crouches or lies prone.
STOP_SPEED_LOW: Final = 45.0
# The wish speed that the engine's `Accelerate` uses at least.
ACCELERATE_FLOOR: Final = 250.0
# In the air: the speed along the ordered direction up to which a bot gains speed (the constant of
# `CGameMovement::AirAccelerate`), and the acceleration as a multiple of the ordered speed (`sv_airaccelerate`, read
# from the console of a running server). The game changes neither for its players.
AIR_GAIN_SPEED: Final = 30.0
AIR_ACCELERATION: Final = 10.0
# The theater's maximum weight: the weight input is the carried weight over this.
MAX_WEIGHT: Final = 640.0
# The ticks a step is played in: a step of 0.1 s gives ticks of 1/60 s, close to the engine's 1/64 s.
SUBSTEPS: Final = 6

# A bot this near the point it walks to, in units, stands on it.
ON_GOAL: Final = 1e-3
# A step that ends this far, in units, from where the bot asked to go was blocked.
BLOCKED: Final = 0.05


class Walk(NamedTuple):
    """What a bot's walk carries from one step to the next."""

    velocity: Any  # 2: on the ground, units a second
    run_limit: Any  # the top speed of a run: over the run speed for a while after a sprint


class TopSpeed(NamedTuple):
    """The top speed over a step: it starts at `start` and goes to `end` by `rate` units a second a second."""

    start: Any
    end: Any
    rate: Any


def at_rest(run_speed: float, *shape: int) -> Walk:
    """The walk of bots that stand still and have not sprinted."""
    return Walk(jnp.zeros((*shape, 2), jnp.float32), jnp.full(shape, run_speed, jnp.float32))


def _at(points: tuple[tuple[float, float], ...], weight: float) -> float:
    return float(np.interp(weight, [p[0] for p in points], [p[1] for p in points]))


def curves_at(weight: float) -> tuple[float, float, float, float, float]:
    """(acceleration, friction, deceleration of the run limit after a sprint, slide speed, slide seconds) at the
    carried `weight`."""
    curves = (ACCELERATION, FRICTION, DECELERATION, SLIDE_SPEED, SLIDE_SECONDS)
    a, f, d, speed, seconds = (_at(curve, weight) for curve in curves)
    return a, f, d, speed, seconds


def weight_input(weight: float) -> Any:
    """The policy's input for a carried weight: the weight over `MAX_WEIGHT`."""
    return jnp.float32(weight / MAX_WEIGHT)


def _top_at(top: TopSpeed, seconds: Any) -> Any:
    moved = top.start + top.rate * seconds
    return jnp.where(top.rate < 0.0, jnp.maximum(moved, top.end), jnp.minimum(moved, top.end))


def step(  # noqa: PLR0917
    velocity: Any,
    way: Any,
    ordered: Any,
    top: TopSpeed,
    motion: Any,
    dt: Any,
    fractions: Callable[[Any], Any] = lambda direction: direction,
    stop: Any = STOP_SPEED,
) -> tuple[Any, Any]:
    """(new velocity, move), both 2, after `dt` seconds.

    `way` (2) leads to the point the bot walks to, 0 for a bot with no order. The bot steers to the point in each tick
    and does not pass it. It keeps its velocity when it gets there, for the next point of its route, and a bot that
    starts the step on its point stands still. `ordered` is the speed it orders, cut to the top speed in each tick
    (infinity asks for the top speed itself). `motion` is (acceleration, friction, ...) of the weight (`curves_at`).
    `fractions` scales a direction by the side and back fractions of the bot's view. `stop` is the stop speed of the
    bot's stance."""
    accel, friction = motion[0], motion[1]
    h = dt / SUBSTEPS
    heads = (way**2).sum() > 0.0
    move = jnp.zeros(2, jnp.float32)
    for i in range(SUBSTEPS):
        limit = _top_at(top, i * h)
        rest = way - move
        left = jnp.sqrt((rest**2).sum())
        there = heads & (left < ON_GOAL)
        ahead = rest / jnp.maximum(left, ON_GOAL)
        wish = fractions(ahead)
        share = jnp.sqrt((wish**2).sum())
        along = wish / jnp.maximum(share, 1e-9)

        speed = jnp.sqrt((velocity**2).sum())
        cut = jnp.minimum(speed, limit)
        kept = jnp.maximum(cut - jnp.maximum(cut, stop) * friction * h, 0.0)
        slowed = velocity * (kept / jnp.maximum(speed, 1e-9))
        # A bot this near its point asks for no more speed than takes it there in the tick.
        wished = jnp.minimum(share * jnp.minimum(ordered, limit), left / h)
        missing = jnp.maximum(wished - (slowed * along).sum(), 0.0)
        gain = jnp.where(wished > 0.0, accel * jnp.maximum(wished, ACCELERATE_FLOOR) * h, 0.0)
        velocity = jnp.where(there, velocity, slowed + along * jnp.minimum(gain, missing))
        gone = (velocity * ahead).sum() * h
        passed = jnp.where(heads & (gone > left), left / jnp.maximum(gone, 1e-9), 1.0)
        move = move + jnp.where(there, 0.0, velocity * h * passed)
    return velocity.astype(jnp.float32), move.astype(jnp.float32)


def air_step(  # noqa: PLR0917
    velocity: Any,
    way: Any,
    ordered: Any,
    top: TopSpeed,
    dt: Any,
    fractions: Callable[[Any], Any] = lambda direction: direction,
) -> tuple[Any, Any]:
    """`step` for a bot in the air: no ground slows it, and it steers only a little.

    The bot keeps its velocity, cut to the top speed. While the part of the velocity along the ordered direction is
    below `AIR_GAIN_SPEED`, it gains `AIR_ACCELERATION` times its ordered speed a second along it. So a bot with no
    order flies on, a turn to the side adds at most `AIR_GAIN_SPEED`, and an order to go back stops it fast but takes
    it back no faster than that. It flies past the point it walks to."""
    h = dt / SUBSTEPS
    heads = (way**2).sum() > 0.0
    move = jnp.zeros(2, jnp.float32)
    for i in range(SUBSTEPS):
        limit = _top_at(top, i * h)
        rest = way - move
        wish = fractions(rest / jnp.maximum(jnp.sqrt((rest**2).sum()), ON_GOAL))
        share = jnp.where(heads, jnp.sqrt((wish**2).sum()), 0.0)
        along = wish / jnp.maximum(share, 1e-9)
        speed = jnp.sqrt((velocity**2).sum())
        kept = velocity * (jnp.minimum(speed, limit) / jnp.maximum(speed, 1e-9))
        wished = share * jnp.minimum(ordered, limit)
        missing = jnp.maximum(jnp.minimum(wished, AIR_GAIN_SPEED) - (kept * along).sum(), 0.0)
        velocity = kept + along * jnp.minimum(AIR_ACCELERATION * wished * h, missing)
        move = move + velocity * h
    return velocity.astype(jnp.float32), move.astype(jnp.float32)


def held_back(walk: Walk, start: Any, wanted: Any, reached: Any, dt: Any) -> Walk:
    """The walk of bots (... x 3 points) that asked to go from `start` to `wanted` and got to `reached`: where the
    world stopped or turned the step, the velocity is the one of the step that was made."""
    made = (reached - start)[..., :2] / dt
    blocked = jnp.linalg.norm((reached - wanted)[..., :2], axis=-1) > BLOCKED
    return walk._replace(velocity=jnp.where(blocked[..., None], made, walk.velocity).astype(jnp.float32))


__all__ = [
    "ACCELERATE_FLOOR",
    "ACCELERATION",
    "AIR_ACCELERATION",
    "AIR_GAIN_SPEED",
    "DECELERATION",
    "FRICTION",
    "MAX_WEIGHT",
    "ON_GOAL",
    "SLIDE_SECONDS",
    "SLIDE_SPEED",
    "STOP_SPEED",
    "SUBSTEPS",
    "TopSpeed",
    "Walk",
    "air_step",
    "at_rest",
    "curves_at",
    "held_back",
    "step",
    "weight_input",
]
