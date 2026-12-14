"""The order as the level-0 network reads it, and the order each level-0 stage gives its episodes.

`order_features` turns an `Order` (`mapgen.sim.level0order`) and the bot's position into the `ORDER_FEATURES`
numbers that join the observation when a run has `orders` on: points as offsets from the bot, the speed as a one-hot
of walk, run or sprint, and each head's choice. `sample_orders` draws each episode's order for one stage. A stage
orders only what it teaches, so an order never asks for a thing the stage does not examine. Every draw comes from the
episode's key, so the same key gives the same orders.

The observation and the sampler are the only parts here; the conflict rows (`level0order.resolve`) run before the
network sees an order, and the stages' sampled orders hold no conflict.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.explosive_use import KINDS as THROW_KINDS
from mapgen.sim.jaxmotor import NO_PRIMITIVE, PEEK, PIE_CORNER
from mapgen.sim.level0order import PICKUP_NONE, Order
from mapgen.sim.micromaps import SPACING
from mapgen.sim.movement import RUN_SPEED, WALK_SPEED

# The stages that sample orders, in the curriculum's order.
STAGES: Final = ("movement", "aim", "move-and-shoot", "positional", "grenades")
# The seconds a primitive may hold its spot (the hold head's choices).
PRIMITIVE_HOLDS: Final = (0.4, 1.0, 2.0, 4.0)
HOLD_SCALE: Final = max(PRIMITIVE_HOLDS)
# The speed head: walk, run, sprint. Sprint is reserved: no stage orders it yet.
SPEEDS: Final = ("walk", "run", "sprint")
# Offsets reach the network in units of one micro-map spacing, as the move offset does.
POINT_SCALE: Final = SPACING
PICKUP_STATES: Final = 4
PRIMITIVES: Final = 4  # none, pie corner, peek, strafe shoot
# The columns: has a move point and its offset (4), the speed one-hot with none first (4), crouch and slide (2), has an
# aim point and its offset (4), fire, the primitive one-hot (4), its side and hold (2), reload, the throw kind one-hot
# with none first, has a pickup and its offset (4) and its state one-hot (4).
ORDER_FEATURES: Final = (
    4 + (1 + len(SPEEDS)) + 2 + 4 + 1 + PRIMITIVES + 2 + 1 + (1 + len(THROW_KINDS)) + 4 + PICKUP_STATES
)


def _offset(has: Any, point: Any, position: Any) -> Any:
    """`has` and the offset of `point` from `position`, zero when there is no point."""
    flag = jnp.asarray(has, jnp.float32)
    return jnp.concatenate([flag[..., None], flag[..., None] * (point - position) / POINT_SCALE], axis=-1)


def _one_hot(index: Any, width: int) -> Any:
    return (jnp.asarray(index)[..., None] == jnp.arange(width)).astype(jnp.float32)


def speed_class(speed: Any) -> Any:
    """0 for no speed asked, 1 for a walk, 2 for a run, 3 for a sprint."""
    asked = jnp.isfinite(speed)
    # A walk is at most the walk speed, a run at most the run speed; anything above is a sprint.
    return jnp.where(~asked, 0, jnp.where(speed <= WALK_SPEED, 1, jnp.where(speed <= RUN_SPEED, 2, 3)))


def order_features(order: Order, position: Any) -> Any:
    """The `ORDER_FEATURES` numbers of `order` for a bot at `position` (leading axes allowed)."""
    parts = [
        _offset(order.has_move_point, order.move_point, position),
        _one_hot(speed_class(order.speed), 1 + len(SPEEDS)),
        jnp.asarray(order.crouch, jnp.float32)[..., None],
        jnp.asarray(order.slide, jnp.float32)[..., None],
        _offset(order.has_aim_point, order.aim_point, position),
        jnp.asarray(order.fire, jnp.float32)[..., None],
        _one_hot(order.primitive, PRIMITIVES),
        jnp.asarray(order.primitive_side, jnp.float32)[..., None],
        (jnp.asarray(order.primitive_hold, jnp.float32) / HOLD_SCALE)[..., None],
        jnp.asarray(order.reload, jnp.float32)[..., None],
        _one_hot(order.throw_kind + 1, 1 + len(THROW_KINDS)),
        _offset(order.has_pickup, order.pickup_point, position),
        _one_hot(order.pickup_status, PICKUP_STATES),
    ]
    return jnp.concatenate(parts, axis=-1).astype(jnp.float32)


def _blank(position: Any, key: Any) -> Order:
    """An order that asks for nothing: no move, no aim, no fire, no primitive, no throw and no pickup."""
    zero = jnp.zeros(3, jnp.float32)
    del key
    return Order(
        move_to=jnp.int32(-1),
        crouch=jnp.bool_(False),
        aim_at=jnp.int32(-1),
        fire=jnp.bool_(False),
        has_move_point=jnp.bool_(False),
        move_point=zero,
        has_aim_point=jnp.bool_(False),
        aim_point=zero,
        speed=jnp.float32(jnp.nan),
        primitive=jnp.int32(NO_PRIMITIVE),
        primitive_point=position,
        primitive_side=jnp.int32(1),
        reload=jnp.bool_(False),
        throw_kind=jnp.int32(-1),
        throw_area=jnp.int32(-1),
        slide=jnp.bool_(False),
        primitive_hold=jnp.float32(0.0),
        has_pickup=jnp.bool_(False),
        pickup_point=zero,
        pickup_status=jnp.int32(PICKUP_NONE),
    )


def _gait(key: Any, order: Order) -> Order:
    """A walk or a run, and a crouch or a stand, each by a fair draw."""
    k_speed, k_crouch = jax.random.split(key)
    speed = jnp.where(jax.random.bernoulli(k_speed), jnp.float32(RUN_SPEED), jnp.float32(WALK_SPEED))
    return order._replace(speed=speed, crouch=jax.random.bernoulli(k_crouch))


def _movement(key: Any, position: Any, goal: Any, target: Any, throw_area: Any) -> Order:
    """Go to the goal at a drawn gait; no aim and no fire."""
    del target, throw_area
    order = _blank(position, key)
    return _gait(key, order._replace(has_move_point=jnp.bool_(True), move_point=goal))


def _aim(key: Any, position: Any, goal: Any, target: Any, throw_area: Any) -> Order:
    """Go to the goal at a drawn gait, aiming at the target and firing."""
    del throw_area
    order = _movement(key, position, goal, target, -1)
    return order._replace(aim_at=jnp.int32(1), has_aim_point=jnp.bool_(True), aim_point=target, fire=jnp.bool_(True))


def _move_and_shoot(key: Any, position: Any, goal: Any, target: Any, throw_area: Any) -> Order:
    """As the aim stage, and a reload asked on a fair draw."""
    order = _aim(key, position, goal, target, throw_area)
    return order._replace(reload=jax.random.bernoulli(jax.random.fold_in(key, 1)))


def _positional(key: Any, position: Any, goal: Any, target: Any, throw_area: Any) -> Order:
    """A peek or a pie corner on a drawn side with a drawn hold, aimed at the target; fire on a fair draw."""
    del throw_area, goal
    k_kind, k_side, k_hold, k_fire = jax.random.split(jax.random.fold_in(key, 2), 4)
    order = _blank(position, key)
    holds = jnp.asarray(PRIMITIVE_HOLDS, jnp.float32)
    return _gait(key, order)._replace(
        primitive=jnp.where(jax.random.bernoulli(k_kind), PEEK, PIE_CORNER).astype(jnp.int32),
        primitive_point=target,
        primitive_side=jnp.where(jax.random.bernoulli(k_side), 1, -1).astype(jnp.int32),
        primitive_hold=holds[jax.random.randint(k_hold, (), 0, len(PRIMITIVE_HOLDS))],
        aim_at=jnp.int32(1),
        has_aim_point=jnp.bool_(True),
        aim_point=target,
        fire=jax.random.bernoulli(k_fire),
    )


def _grenades(key: Any, position: Any, goal: Any, target: Any, throw_area: Any) -> Order:
    """A throw of a drawn kind into the area of the target, standing still."""
    del goal
    order = _blank(position, key)
    kind = jax.random.randint(jax.random.fold_in(key, 3), (), 0, len(THROW_KINDS)).astype(jnp.int32)
    return order._replace(
        throw_kind=kind,
        throw_area=jnp.asarray(throw_area, jnp.int32),
        has_aim_point=jnp.bool_(True),
        aim_point=target,
    )


_SAMPLERS: Final[dict[str, Callable[[Any, Any, Any, Any, Any], Order]]] = {
    "movement": _movement,
    "aim": _aim,
    "move-and-shoot": _move_and_shoot,
    "positional": _positional,
    "grenades": _grenades,
}


def sample_orders(stage: str, keys: Any, *, position: Any, goal: Any, target: Any, throw_area: Any) -> Order:
    """One order for each episode of a stage: `keys`, `position`, `goal`, `target` (the target's point) and
    `throw_area` (the nav area of the target) have a leading episode axis. Raises `ValueError` for a stage
    that is not one of `STAGES`."""
    if stage not in _SAMPLERS:
        raise ValueError(f"no order sampler for the stage {stage!r}; the stages are {', '.join(STAGES)}")
    return jax.vmap(_SAMPLERS[stage])(keys, position, goal, target, throw_area)


__all__ = [
    "HOLD_SCALE",
    "ORDER_FEATURES",
    "PRIMITIVE_HOLDS",
    "SPEEDS",
    "STAGES",
    "order_features",
    "sample_orders",
    "speed_class",
]
