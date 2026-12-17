"""How the carried weight changes a player's acceleration, deceleration and friction.

The theater's player block gives three curves of the carried weight, read by the game's
`CINSPlayer::GetAcceleration` and `GetFriction` and by `GetStanceMaxSpeed` (`docs/design/game-mechanics.md`, weight
row): `AccelerationByWeight`, `DecelerationByWeight` and `FrictionByWeight`. The values below are the ones of the TUG
3.9 base player (`theater_tug_39_base_player.theater`, `player_settings/speed/<curve>`), two points each (weight 60 and
640), linear between them and held past them. The stock theater holds the same numbers in the cases read.

The engine's use of the curves is not measured. The model is the Source movement rule, integrated over the step:

* With a wish speed `s` (the speed the bot orders) and a speed `v` below `s`: `dv/dt = A * s - F * v`.
  So the speed tends to `A * s / F`, which is `s` for a light kit and less for a heavy one.
* A bot over its wish speed, or with no wish, loses `D` per second (`DecelerationByWeight` is "loss in velocity per
  second") down to the wish. With no wish the bot coasts the distance it covers while it stops.

The closed form does not depend on the step length. `docs/design/game-mechanics.md` lists the rule as not measured.
"""

from __future__ import annotations

from typing import Any, Final

import jax.numpy as jnp
import numpy as np

# (weight, value) points of each curve, from the TUG 3.9 base player theater.
ACCELERATION: Final = ((60.0, 4.2), (640.0, 4.1))
DECELERATION: Final = ((60.0, 300.0), (640.0, 450.0))
FRICTION: Final = ((60.0, 4.2), (640.0, 5.0))
# The heaviest stock kit: the weight input is the carried weight over this.
MAX_WEIGHT: Final = 640.0


def _at(points: tuple[tuple[float, float], ...], weight: float) -> float:
    return float(np.interp(weight, [p[0] for p in points], [p[1] for p in points]))


def curves_at(weight: float) -> tuple[float, float, float]:
    """(acceleration, deceleration, friction) at the carried `weight`."""
    return _at(ACCELERATION, weight), _at(DECELERATION, weight), _at(FRICTION, weight)


def weight_input(weight: float) -> Any:
    """The policy's input for a carried weight: the weight over `MAX_WEIGHT`."""
    return jnp.float32(weight / MAX_WEIGHT)


def step(speed: Any, wish: Any, motion: Any, dt: Any) -> tuple[Any, Any]:
    """(new speed, distance covered) after `dt` seconds for a bot at `speed` that orders `wish` (0 to stop).
    `motion` is (acceleration, deceleration, friction)."""
    accel, decel, friction = motion[0], motion[1], motion[2]
    # Speeding up toward the wish: the exponential of dv/dt = A*s - F*v. Its limit A*s/F never passes the wish
    # on these curves (A is at most F), so the speed stays under the wish.
    top = accel * wish / friction
    decay = jnp.exp(-friction * dt)
    up_speed = jnp.minimum(top + (speed - top) * decay, wish)
    up_dist = top * dt + (speed - top) * (1.0 - decay) / friction
    below = speed < wish
    # Slowing at D per second, down to the wish.
    t_s = jnp.minimum(dt, jnp.maximum(speed - wish, 0.0) / decel)
    down_speed = speed - decel * t_s
    down_dist = speed * t_s - decel * t_s**2 / 2 + wish * (dt - t_s)
    return (
        jnp.where(below, up_speed, down_speed).astype(jnp.float32),
        jnp.where(below, up_dist, down_dist).astype(jnp.float32),
    )


__all__ = ["ACCELERATION", "DECELERATION", "FRICTION", "MAX_WEIGHT", "curves_at", "step", "weight_input"]
