"""Level 0's input under an order, and the decode of its output: one definition for the level-0 trainer (with
`TrainConfig.orders` on) and for `mapgen.sim.level0hook`, so a network trains on what it reads under level 1.

`Level0Input` is what one bot knows of itself. `level0_features` is the one builder of the network input from it
and the order: the bot's own numbers, then the ray ring as three runs of one value per ray (distance, floor, crouch
gain; the layout `mapgen.sim.rays.ray_features` counts), then the order (`mapgen.sim.level0orderinput`).
`decode_action` is the one decode of the network's output into the move point, the view change and the fire.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.episode_record import VIEW_SCALE
from mapgen.sim.level0order import Order
from mapgen.sim.level0orderinput import ORDER_FEATURES, order_features
from mapgen.sim.limits import MAX_SPEED
from mapgen.sim.micromaps import SPACING

# The network's outputs: the move as an offset of the bot (`MOVE_SCALE` units per output), the view change in yaw and
# pitch (`VIEW_SCALE` degrees per output) and the fire (above `FIRE_THRESHOLD` fires).
MOVE: Final = 3
VIEW: Final = 2
FIRE: Final = MOVE + VIEW
MOVE_SCALE: Final = SPACING
FIRE_THRESHOLD: Final = 0.5
# The rounds of a full magazine of the commonest rifle, the scale of the ammunition estimate.
AMMO_SCALE: Final = 30.0
# The own numbers before the rays: velocity (3), view (2), crouched, reloading, weapon ready, ammunition.
OWN_FEATURES: Final = 3 + 2 + 3 + 1
# The width of `level0_features` without the rays.
INPUT_FEATURES: Final = OWN_FEATURES + ORDER_FEATURES


class Level0Input(NamedTuple):
    """What one bot knows of itself for level 0: all of it the bot's own, nothing of an enemy."""

    position: Any  # 3
    view: Any  # 2: yaw and pitch, degrees
    velocity: Any  # 3: units per second
    crouched: Any
    ammo_estimate: Any  # the bot's own estimate of the rounds in its gun
    reloading: Any
    weapon_ready: Any  # the weapon is raised and can fire
    rays: Any  # the ray ring (`mapgen.sim.rays`), one row per ray
    now: Any  # seconds since the round began
    sprint_time: Any  # seconds sprinted without a break
    round_by_round: Any  # the held weapon loads one round at a time
    throw_point: Any  # 3: the point of the area the order throws at (the bot's position with no throw)


def level0_features(own: Level0Input, order: Order) -> jax.Array:
    """The flat input of a level 0 for one bot: its own state, scaled to about 1, the ray ring as three runs, then
    the order in level 0's one order encoding (`order_features`)."""
    rays = jnp.asarray(own.rays, jnp.float32)
    parts = [
        jnp.asarray(own.velocity, jnp.float32) / MAX_SPEED,
        jnp.asarray(own.view, jnp.float32) / 180.0,
        jnp.stack([own.crouched, own.reloading, own.weapon_ready]).astype(jnp.float32),
        jnp.asarray(own.ammo_estimate, jnp.float32)[None] / AMMO_SCALE,
        jnp.ravel(rays.T),
        jnp.asarray(order_features(order, own.position), jnp.float32),
    ]
    return jnp.concatenate(parts)


def decode_action(position: Any, action: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
    """The move point, the view change (degrees) and the fire of network outputs `action` (`..., FIRE + 1` or more
    columns) for bots at `position`."""
    move_point = position + action[..., :MOVE] * MOVE_SCALE
    view_change = (action[..., MOVE:FIRE] * VIEW_SCALE).astype(jnp.float32)
    return move_point, view_change, action[..., FIRE] > FIRE_THRESHOLD


__all__ = [
    "AMMO_SCALE",
    "FIRE",
    "FIRE_THRESHOLD",
    "INPUT_FEATURES",
    "MOVE",
    "MOVE_SCALE",
    "OWN_FEATURES",
    "VIEW",
    "Level0Input",
    "decode_action",
    "level0_features",
]
