"""The scripted bots that a level-0 run with orders is judged against.

An exam compares the learner with a scripted **reference**. The two must know the same: a reference that reads the
target through a wall, or the route behind the order, sets a bar that no learner can reach, and nobody can see why. So
a reference is a function of level 0's own inputs, `Level0Input` and `Order`, and it answers in the learner's own
actions: a point to walk to, a turn of the view, the trigger and the primitive. It never names a target for the motor
to aim at by itself, because the motor would follow the true target, in sight or not.

`Level0Input` also holds a few fields that the network is not given (the time, the bot's place on the map).
`tests/sim/test_reference_inputs.py` checks each reference against `level0io.level0_features`, which is what the network
reads: where those numbers are the same, the reference does the same.

`REFERENCES` holds them by name. `walks`, `walks_and_shoots` and `stops_and_shoots` are the same bots as policies of
the environment's observation, which is what an exam plays."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim import level0env
from mapgen.sim.jaxmotor import NO_PRIMITIVE, PIE_CORNER, IntentArrays, clamp_view, hit_box_offset, idle_intents
from mapgen.sim.level0env import TARGET, Observation
from mapgen.sim.level0io import Level0Input
from mapgen.sim.level0order import Order, may_walk

Reference = Callable[[Level0Input, Order], IntentArrays]


def _off_view(own: Level0Input, point: Any) -> tuple[Any, Any, Any]:
    """How far the view is from `point` (yaw and pitch, degrees) and how far away the point is. Of a bot whose gun
    points beside its view it is how far the gun is from it: its rounds leave along that."""
    offset = point - own.position
    flat = jnp.hypot(offset[..., 0], offset[..., 1])
    yaw = jnp.degrees(jnp.arctan2(offset[..., 1], offset[..., 0])) - own.view[..., 0]
    pitch = jnp.degrees(jnp.arctan2(offset[..., 2], flat)) - own.view[..., 1]
    if own.gun_off is not None:
        yaw, pitch = yaw - own.gun_off[..., 0], pitch - own.gun_off[..., 1]
    return clamp_view(yaw, 0.0)[0], pitch, jnp.maximum(jnp.hypot(flat, offset[..., 2]), 1.0)


def _sees_target(own: Level0Input, order: Order) -> Any:
    """Whether the bot sees the target that its order names."""
    return jnp.asarray(own.target_in_sight, jnp.bool_) & (jnp.asarray(order.aim_at) >= 0)


def _carried_out(own: Level0Input, order: Order, look_at: Any, looks: Any) -> IntentArrays:
    """The order's move and primitive, with the view turned to `look_at` where `looks`. The gait, the stance, the
    reload and the fire mode are the order's: the motor applies them, for the learner too."""
    batch = own.position.shape[0]
    yaw, pitch, _ = _off_view(own, look_at)
    turn = jnp.where(jnp.asarray(looks)[:, None], jnp.stack([yaw, pitch], axis=-1), 0.0)
    going = jnp.asarray(order.has_move_point, jnp.bool_)[:, None]
    # The order's point is what the bot wants to see. A corner goes round the order's move point.
    corner = (jnp.asarray(order.primitive) == PIE_CORNER)[:, None]
    under_way = (jnp.asarray(order.primitive) != NO_PRIMITIVE)[:, None]
    return idle_intents(batch)._replace(
        has_move_point=may_walk(order),
        move_point=jnp.where(going, order.move_point, own.position),
        # Every learner names the target: the motor needs it to hold the view for the reaction time.
        aim_at=jnp.full(batch, TARGET, jnp.int32),
        view_change=turn.astype(jnp.float32),
        primitive=order.primitive,
        primitive_point=jnp.where(
            corner & going, order.move_point, jnp.where(under_way, order.primitive_point, own.position)
        ),
        primitive_side=order.primitive_side,
        use=jnp.asarray(order.has_pickup, jnp.bool_),
    )


def walk(own: Level0Input, order: Order) -> IntentArrays:
    """Walks to the order's move point, looks where it walks and holds its fire."""
    level = order.move_point.at[..., 2].set(own.position[..., 2])
    ahead = jnp.asarray(order.has_move_point, jnp.bool_) & (jnp.linalg.norm(level - own.position, axis=-1) > 1.0)
    return _carried_out(own, order, level, ahead)


def walk_and_shoot(own: Level0Input, order: Order) -> IntentArrays:
    """Carries out the order's move and primitive with the view on the target it sees, else on the order's aim point.
    It fires, when the order lets it, at a target it sees once the view is on the target's hit box."""
    seen = _sees_target(own, order)
    point = jnp.where(seen[:, None], own.target_seen, order.aim_point)
    on_target = seen & (hit_box_offset(*_off_view(own, point)) <= 1.0)
    intents = _carried_out(own, order, point, seen | jnp.asarray(order.has_aim_point, jnp.bool_))
    return intents._replace(fire=on_target & jnp.asarray(order.fire, jnp.bool_))


def stop_and_shoot(own: Level0Input, order: Order) -> IntentArrays:
    """`walk_and_shoot`, but it stands still while it brings the view onto a target it sees, and walks on once the view
    is there. A turn takes well under a second, so it still arrives in time. A primitive goes on: it moves the bot by
    itself."""
    turning = _sees_target(own, order) & (hit_box_offset(*_off_view(own, own.target_seen)) > 1.0)
    stands = turning & (jnp.asarray(order.primitive) == NO_PRIMITIVE)
    intents = walk_and_shoot(own, order)
    return intents._replace(move_point=jnp.where(stands[:, None], own.position, intents.move_point))


REFERENCES: Final[dict[str, Reference]] = {
    "walk": walk,
    "walk_and_shoot": walk_and_shoot,
    "stop_and_shoot": stop_and_shoot,
}


def _known(obs: Observation) -> tuple[Level0Input, Order]:
    if obs.order is None:
        raise ValueError("a reference carries out an order: the run needs `orders`")
    return level0env.level0_input(obs), obs.order


@level0env.scannable
def walks(obs: Observation, key: jax.Array) -> IntentArrays:
    """`walk` as a policy."""
    return walk(*_known(obs))


@level0env.scannable
def walks_and_shoots(obs: Observation, key: jax.Array) -> IntentArrays:
    """`walk_and_shoot` as a policy."""
    return walk_and_shoot(*_known(obs))


@level0env.scannable
def stops_and_shoots(obs: Observation, key: jax.Array) -> IntentArrays:
    """`stop_and_shoot` as a policy."""
    return stop_and_shoot(*_known(obs))


__all__ = [
    "REFERENCES",
    "Reference",
    "stop_and_shoot",
    "stops_and_shoots",
    "walk",
    "walk_and_shoot",
    "walks",
    "walks_and_shoots",
]
