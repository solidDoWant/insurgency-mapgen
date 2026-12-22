"""The order as the level-0 network reads it, and the order each level-0 stage gives its episodes.

`order_features` turns an `Order` (`mapgen.sim.level0order`) and the bot's position into the `ORDER_FEATURES`
numbers that join the observation when a run has `orders` on: points as offsets from the bot, the speed as a one-hot
of none, walk, run or sprint, and each head's choice. `sample_orders` draws each episode's order for one stage. A stage
orders only what it teaches, so an order never asks for a thing the stage does not examine. Every draw comes from the
episode's key, so the same key gives the same orders.

The sampler runs each drawn order through the conflict rows (`level0order.resolve`), so the order the network sees is
the order level 0 would carry out: a fire asked together with a magazine reload, for one, is dropped. The grenade
stage builds its order from the throw it plays (`grenade_order`), not from a sampler.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.explosive_use import FIRE_KINDS
from mapgen.sim.explosive_use import KINDS as THROW_KINDS
from mapgen.sim.jaxmotor import FIRE_MODES, FIRE_WEAPON, NO_PRIMITIVE, PEEK, PIE_CORNER
from mapgen.sim.level0order import PICKUP_NONE, Order, OrderContext, resolve
from mapgen.sim.micromaps import SPACING
from mapgen.sim.movement import RUN_SPEED, WALK_SPEED

# The stages that sample orders, in the curriculum's order.
STAGES: Final = ("movement", "aim", "move-and-shoot", "positional")
# The seconds a primitive may hold its spot (the hold head's choices).
PRIMITIVE_HOLDS: Final = (0.4, 1.0, 2.0, 4.0)
HOLD_SCALE: Final = max(PRIMITIVE_HOLDS)
# The speed head: walk, run, sprint. Sprint is reserved: no stage orders it yet.
SPEEDS: Final = ("walk", "run", "sprint")
# Offsets reach the network in units of one micro-map spacing, as the move offset does.
POINT_SCALE: Final = SPACING
PICKUP_STATES: Final = 4
PRIMITIVES: Final = 4  # none, pie corner, peek, strafe shoot
# The throw kinds the order may name: the explosives and the fire kinds.
THROW_CHOICES: Final = len(THROW_KINDS) + len(FIRE_KINDS)
# The columns: has a move point and its offset (4), the speed one-hot with none first (4), crouch and slide (2), has an
# aim point and its offset (4), fire, the primitive one-hot (4), has a primitive point and its offset (4), its side and
# hold (2), reload, the throw kind one-hot with none first, has a throw point and its offset (4), has a pickup and its
# offset (4) and its state one-hot (4), and the fire mode one-hot with the weapon's own first (`FIRE_MODES`).
ORDER_FEATURES: Final = (
    4
    + (1 + len(SPEEDS))
    + 2
    + 4
    + 1
    + PRIMITIVES
    + 4
    + 2
    + 1
    + (1 + THROW_CHOICES)
    + 4
    + 4
    + PICKUP_STATES
    + FIRE_MODES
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


def _fire_mode_of(order: Order) -> Any:
    """The order's fire mode; the weapon's own when it names none."""
    if order.fire_mode is None:
        return jnp.full_like(jnp.asarray(order.fire), FIRE_WEAPON, jnp.int32)
    return jnp.asarray(order.fire_mode)


def order_features(order: Order, position: Any, throw_point: Any = None) -> Any:
    """The `ORDER_FEATURES` numbers of `order` for a bot at `position` (leading axes allowed). `throw_point` is the
    centre of the order's `throw_area`, which the throw goes to where the order names an area; an order with no area
    throws at its aim point."""
    aim = jnp.asarray(order.aim_point)
    if throw_point is not None:
        named = (jnp.asarray(order.throw_area) >= 0)[..., None]
        aim = jnp.where(named, jnp.asarray(throw_point, aim.dtype), aim)
    parts = [
        _offset(order.has_move_point, order.move_point, position),
        _one_hot(speed_class(order.speed), 1 + len(SPEEDS)),
        jnp.asarray(order.crouch, jnp.float32)[..., None],
        jnp.asarray(order.slide, jnp.float32)[..., None],
        _offset(order.has_aim_point, order.aim_point, position),
        jnp.asarray(order.fire, jnp.float32)[..., None],
        _one_hot(order.primitive, PRIMITIVES),
        _offset(jnp.asarray(order.primitive) != NO_PRIMITIVE, order.primitive_point, position),
        jnp.asarray(order.primitive_side, jnp.float32)[..., None],
        (jnp.asarray(order.primitive_hold, jnp.float32) / HOLD_SCALE)[..., None],
        jnp.asarray(order.reload, jnp.float32)[..., None],
        _one_hot(jnp.asarray(order.throw_kind) + 1, 1 + THROW_CHOICES),
        # The throw goes to the centre of the order's throw area, else to its aim point.
        _offset(jnp.asarray(order.throw_kind) >= 0, aim, position),
        _offset(order.has_pickup, order.pickup_point, position),
        _one_hot(order.pickup_status, PICKUP_STATES),
        _one_hot(
            _fire_mode_of(order) + 1,
            FIRE_MODES,
        ),
    ]
    return jnp.concatenate(parts, axis=-1).astype(jnp.float32)


def with_area_move_point(order: Order, center: Any, found: Any) -> Order:
    """`order` with the move point level 0 is trained on, for an order that names an area (`move_to`) and gives no
    point: the area's centre (`center`, valid where `found`), which is the route point level 0's own episodes give
    their orders. An order that already has a move point, or names no known area, is unchanged."""
    has = jnp.asarray(order.has_move_point, jnp.bool_)
    fill = ~has & (jnp.asarray(order.move_to) >= 0) & jnp.asarray(found)
    return order._replace(
        has_move_point=fill | has,
        move_point=jnp.where(fill[..., None], center, order.move_point),
    )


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
        fire_mode=jnp.int32(FIRE_WEAPON),
    )


class Placed(NamedTuple):
    """What a sampler reads of one episode once its scenario is placed (leading axis for a batch). `aim_point` is the
    centre of the target's nav area: level 1 knows the area, never the exact spot of a target it has not seen."""

    position: Any  # 3: the bot
    goal: Any  # 3
    waypoint: Any  # 3: the route's next point (the opening of a positional scenario)
    aim_point: Any  # 3
    throw_area: Any
    line_point: Any  # 3: the point that gives a peek its direction
    corner: Any  # the scenario is a pie corner (else a peek)
    side: Any  # +1 or -1: the side the exam placed the pie corner or peek on
    can_load: Any  # the gun has room for a round and a spare to load
    round_by_round: Any


def _gait(key: Any, order: Order) -> Order:
    """A walk or a run by a fair draw, and a crouch or a stand by a fair draw."""
    k_speed, k_crouch = jax.random.split(key)
    speed = jnp.where(jax.random.bernoulli(k_speed), jnp.float32(RUN_SPEED), jnp.float32(WALK_SPEED))
    return order._replace(speed=speed, crouch=jax.random.bernoulli(k_crouch))


def _firing(key: Any, order: Order) -> Order:
    """`order` with a fire mode drawn fairly among the weapon's own and the three modes: the motor fires in the
    weapon's own mode when the weapon lacks the one asked."""
    mode = jax.random.randint(jax.random.fold_in(key, 3), (), FIRE_WEAPON, FIRE_MODES - 1)
    return order._replace(fire_mode=mode.astype(jnp.int32))


def _movement(key: Any, p: Placed) -> Order:
    """Go to the goal at a drawn gait; no aim and no fire."""
    order = _blank(p.position, key)
    return _gait(key, order._replace(has_move_point=jnp.bool_(True), move_point=p.goal))


def _aim(key: Any, p: Placed) -> Order:
    """Go to the goal at a drawn gait, aiming at the target's area and firing."""
    order = _firing(key, _movement(key, p))
    return order._replace(
        aim_at=jnp.int32(1), has_aim_point=jnp.bool_(True), aim_point=p.aim_point, fire=jnp.bool_(True)
    )


def _move_and_shoot(key: Any, p: Placed) -> Order:
    """As the aim stage. No sampler draws a reload: the environment adds it to the order step by step, when the gun is
    dry and now and then a tactical one (`mapgen.sim.level0env.practice_reload`)."""
    return _aim(key, p)


def _positional(key: Any, p: Placed) -> Order:
    """The scenario's primitive: a pie corner around the opening or a peek along its line, on the scenario's side with a
    drawn hold, a move to the opening, aimed at the target's area; fire on a fair draw."""
    k_hold, k_fire = jax.random.split(jax.random.fold_in(key, 2))
    holds = jnp.asarray(PRIMITIVE_HOLDS, jnp.float32)
    order = _firing(key, _gait(key, _blank(p.position, key)))
    return order._replace(
        has_move_point=jnp.bool_(True),
        move_point=p.waypoint,
        primitive=jnp.where(p.corner, PIE_CORNER, PEEK).astype(jnp.int32),
        primitive_point=jnp.where(p.corner, p.waypoint, p.line_point),
        primitive_side=jnp.where(p.side >= 0, 1, -1).astype(jnp.int32),
        primitive_hold=holds[jax.random.randint(k_hold, (), 0, len(PRIMITIVE_HOLDS))],
        aim_at=jnp.int32(1),
        has_aim_point=jnp.bool_(True),
        aim_point=p.aim_point,
        fire=jax.random.bernoulli(k_fire),
    )


_SAMPLERS: Final[dict[str, Callable[[Any, Placed], Order]]] = {
    "movement": _movement,
    "aim": _aim,
    "move-and-shoot": _move_and_shoot,
    "positional": _positional,
}


def _resolved(order: Order, p: Placed) -> Order:
    """`order` after the conflict rows, for a bot at the start of an episode with nothing under way."""
    context = OrderContext(
        now=jnp.float32(0.0),
        position=p.position,
        round_by_round=p.round_by_round,
        weapon_lowered=jnp.bool_(False),
        draw_ready_at=jnp.float32(0.0),
        throw_point=p.aim_point,
        sprint_time=jnp.float32(0.0),
        throwing=jnp.bool_(False),
        throw_kind=jnp.int32(-1),
        throw_area=jnp.int32(-1),
        reloading=jnp.bool_(False),
        allow_reload_sprint=jnp.bool_(False),
        sprint_released=jnp.bool_(False),
    )
    return resolve(order, context)[0]


def sample_orders(stage: str, keys: Any, placed: Placed) -> Order:
    """One resolved order for each episode of a stage: `keys` and the fields of `placed` have a leading episode
    axis. Raises `ValueError` for a stage that is not one of
    `STAGES`."""
    if stage not in _SAMPLERS:
        raise ValueError(f"no order sampler for the stage {stage!r}; the stages are {', '.join(STAGES)}")
    sampler = _SAMPLERS[stage]
    return jax.vmap(lambda k, p: _resolved(sampler(k, p), p))(keys, placed)


def grenade_order(kind: Any, origin: Any, target: Any, speed: Any = WALK_SPEED) -> Order:
    """The order of one throw of the grenade stage: standing at `origin`, a throw of `kind` (an index into
    `explosive_use.KINDS`) to `target`. The stage does not read the area, so it is left unset. `speed` is the speed
    level 1 asks besides: its orders always name one, also for a bot that only throws."""
    order = _blank(origin, None)
    return order._replace(
        throw_kind=jnp.asarray(kind, jnp.int32),
        has_aim_point=jnp.bool_(True),
        aim_point=jnp.asarray(target),
        speed=jnp.asarray(speed, jnp.float32),
    )


__all__ = [
    "HOLD_SCALE",
    "ORDER_FEATURES",
    "PRIMITIVE_HOLDS",
    "SPEEDS",
    "STAGES",
    "THROW_CHOICES",
    "Placed",
    "grenade_order",
    "order_features",
    "sample_orders",
    "speed_class",
    "with_area_move_point",
]
