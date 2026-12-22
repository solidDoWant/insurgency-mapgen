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
from mapgen.sim.jaxmotor import FIRE_MODES, FIRE_WEAPON, NO_PRIMITIVE, ORDERED_FIRE_MODES, PEEK, PIE_CORNER
from mapgen.sim.level0order import PICKUP_NONE, RELOAD_IN_SPRINT, Order, OrderContext, resolve
from mapgen.sim.micromaps import SPACING
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED, WALK_SPEED

# The stages that sample orders, in the curriculum's order.
STAGES: Final = ("movement", "turn", "static-fire", "track", "aim", "move-and-shoot", "positional")
# The points a turn is ordered onto: how far from the bot (units, evenly by ratio), how high or low from its feet and
# how far to the side of its view (degrees), for an episode and for an easy one (`Placed.easy`).
TURN_DISTANCES: Final = ((150.0, 1500.0), (150.0, 400.0))
TURN_SLOPE: Final = (30.0, 5.0)
TURN_SIDE: Final = (180.0, 20.0)
# The share of the static-target episodes whose order says not to fire.
HOLD_FIRE_SHARE: Final = 0.25
# The share of the episodes of a stage that fires whose order also sets off a charge. The network only learns that the
# rest of the order stands: level 0 passes the trigger on.
TRIGGER_SHARE: Final = 0.1
# The seconds a primitive may hold its spot (the hold head's choices).
PRIMITIVE_HOLDS: Final = (0.4, 1.0, 2.0, 4.0)
HOLD_SCALE: Final = max(PRIMITIVE_HOLDS)
# The speed head: walk, run, sprint.
SPEEDS: Final = ("walk", "run", "sprint")
# Offsets reach the network in units of one micro-map spacing, as the move offset does.
POINT_SCALE: Final = SPACING
PICKUP_STATES: Final = 4
PRIMITIVES: Final = 4  # none, pie corner, peek, strafe shoot
# The throw kinds the order may name: the explosives and the fire kinds.
THROW_CHOICES: Final = len(THROW_KINDS) + len(FIRE_KINDS)
# The columns: has a move point and its offset (4), the speed one-hot with none first (4), crouch, slide and prone (3),
# has an aim point and its offset (4), fire, the primitive one-hot (4), has a primitive point and its offset (4), its
# side and hold (2), reload, the throw kind one-hot with none first, has a throw point and its offset (4), has a pickup
# and its offset (4) and its state one-hot (4), the fire mode one-hot with the weapon's own first (`FIRE_MODES`), the
# bipod, the sights and the trigger of a charge.
ORDER_FEATURES: Final = (
    4
    + (1 + len(SPEEDS))
    + 3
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
    + 3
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


def _prone_of(order: Order) -> Any:
    """Whether the order asks for prone, as a number; an order that does not say asks for none."""
    if order.prone is None:
        return jnp.zeros_like(jnp.asarray(order.crouch), jnp.float32)
    return jnp.asarray(order.prone, jnp.float32)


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
        _prone_of(order)[..., None],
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
        *(
            jnp.asarray(jnp.zeros_like(order.fire) if asked is None else asked, jnp.float32)[..., None]
            for asked in (order.bipod, order.sights, order.detonate)
        ),
    ]
    return jnp.concatenate(parts, axis=-1).astype(jnp.float32)


def with_area_move_point(order: Order, center: Any, found: Any, stays: Any) -> Order:
    """`order` with the move point level 0 is trained on, for an order that names an area (`move_to`) and gives no
    point: the area's centre (`center`, valid where `found`), which is the route point level 0's own episodes give
    their orders. An order that already has a move point, or names no known area, is unchanged.

    `stays`: the bot stood in the area when the order for it began. With no area after it, that is an order to stay: it
    names no area and has no move point, so the bot holds where it stands and keeps its cover. A pie corner still gets
    the point: it goes round it. A bot that arrives in its area walks on to the point, out of the doorway."""
    has = jnp.asarray(order.has_move_point, jnp.bool_)
    named = ~has & (jnp.asarray(order.move_to) >= 0) & jnp.asarray(found)
    goes_on = jnp.bool_(False) if order.move_next is None else jnp.asarray(order.move_next) >= 0
    corner = jnp.asarray(order.primitive) == PIE_CORNER
    stays = named & jnp.asarray(stays) & ~goes_on & ~corner
    fill = named & ~stays
    return order._replace(
        move_to=jnp.where(stays, -1, order.move_to).astype(jnp.int32),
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
        prone=jnp.bool_(False),
        detonate=jnp.bool_(False),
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
    corner: Any  # the scenario is a pie corner (else a peek)
    side: Any  # +1 or -1: the side the exam placed the pie corner or peek on
    can_load: Any  # the gun has room for a round and a spare to load
    round_by_round: Any
    # The bot's yaw (degrees), and whether the episode is an easy one (`Level0Config.easy_share`); None: neither known.
    yaw: Any = None
    easy: Any = None


def _gait(key: Any, order: Order) -> Order:
    """A walk or a run by a fair draw, and a crouch or a stand by a fair draw."""
    k_speed, k_crouch = jax.random.split(key)
    speed = jnp.where(jax.random.bernoulli(k_speed), jnp.float32(RUN_SPEED), jnp.float32(WALK_SPEED))
    return order._replace(speed=speed, crouch=jax.random.bernoulli(k_crouch))


def _any_gait(key: Any, order: Order) -> Order:
    """A walk, a run or a sprint by a fair draw. A sprint is standing; the others stand, crouch or crawl by a fair
    draw."""
    k_speed, k_stance = jax.random.split(key)
    speed = jnp.asarray([WALK_SPEED, RUN_SPEED, SPRINT_SPEED], jnp.float32)[jax.random.randint(k_speed, (), 0, 3)]
    stance = jnp.where(speed == SPRINT_SPEED, 0, jax.random.randint(k_stance, (), 0, 3))
    return order._replace(speed=speed, crouch=stance == 1, prone=stance == 2)


def _any_stance(key: Any, order: Order) -> Order:
    """A walk or a run, and a stand, a crouch or a crawl, each by a fair draw: a sprint fires no round."""
    k_prone = jax.random.fold_in(key, 1)
    prone = jax.random.bernoulli(k_prone, 1.0 / 3.0)
    order = _gait(key, order)
    return order._replace(prone=prone, crouch=order.crouch & ~prone)


def _firing(key: Any, order: Order) -> Order:
    """`order` with a fire mode drawn fairly among those that level 1 orders: a gun fires in the
    mode it starts in when it lacks the one asked."""
    drawn = jax.random.randint(jax.random.fold_in(key, 3), (), 0, len(ORDERED_FIRE_MODES))
    trigger = jax.random.bernoulli(jax.random.fold_in(key, 7), TRIGGER_SHARE)
    return order._replace(fire_mode=jnp.asarray(ORDERED_FIRE_MODES, jnp.int32)[drawn], detonate=trigger)


def _to_goal(key: Any, p: Placed) -> Order:
    return _blank(p.position, key)._replace(has_move_point=jnp.bool_(True), move_point=p.goal)


def _movement(key: Any, p: Placed) -> Order:
    """Go to the goal at a drawn gait; no aim and no fire."""
    return _any_gait(key, _to_goal(key, p))


def _turn(key: Any, p: Placed) -> Order:
    """Stay and look at a point anywhere around the bot, level with it, above or below; no target and no fire."""
    u = jax.random.uniform(jax.random.fold_in(key, 4), (3,))
    easy = jnp.int32(0) if p.easy is None else jnp.asarray(p.easy).astype(jnp.int32)
    yaw = jnp.float32(0.0) if p.yaw is None else p.yaw
    low, high = jnp.asarray(TURN_DISTANCES, jnp.float32)[easy]
    away = low * (high / low) ** u[0]
    around = jnp.radians(yaw + jnp.asarray(TURN_SIDE, jnp.float32)[easy] * (2.0 * u[1] - 1.0))
    up = away * jnp.tan(jnp.radians(jnp.asarray(TURN_SLOPE, jnp.float32)[easy] * (2.0 * u[2] - 1.0)))
    point = p.position + jnp.stack([away * jnp.cos(around), away * jnp.sin(around), up])
    # Level 1 names a gait and a stance with each order, also for a bot that only turns.
    order = _gait(key, _blank(p.position, key))
    return order._replace(has_aim_point=jnp.bool_(True), aim_point=point.astype(jnp.float32))


def _track(key: Any, p: Placed) -> Order:
    """Stay and fire on the target, wherever it goes."""
    return _firing(key, _gait(key, _blank(p.position, key)))._replace(
        aim_at=jnp.int32(1), has_aim_point=jnp.bool_(True), aim_point=p.aim_point, fire=jnp.bool_(True)
    )


def _static_fire(key: Any, p: Placed) -> Order:
    """Stay, aim at the target and fire; in `HOLD_FIRE_SHARE` of the episodes, aim and hold the fire."""
    hold = jax.random.bernoulli(jax.random.fold_in(key, 5), HOLD_FIRE_SHARE)
    return _track(key, p)._replace(fire=~hold)


def _aim(key: Any, p: Placed) -> Order:
    """Go to the goal at a drawn gait and stance, aiming at the target's area and firing."""
    order = _firing(key, _any_stance(key, _to_goal(key, p)))
    return order._replace(
        aim_at=jnp.int32(1), has_aim_point=jnp.bool_(True), aim_point=p.aim_point, fire=jnp.bool_(True)
    )


def _move_and_shoot(key: Any, p: Placed) -> Order:
    """As the aim stage. No sampler draws a reload: the environment adds it to the order step by step, when the gun is
    dry and now and then a tactical one (`mapgen.sim.level0env.practice_reload`)."""
    return _aim(key, p)


def _positional(key: Any, p: Placed) -> Order:
    """The scenario's primitive at the target's area, on the scenario's side (as seen facing that area) with a drawn
    hold, and a move to the opening; fire on a fair draw. As level 1 gives it: its primitive is at its aim point, and it
    names no opening. A peek steps sideways to the line to that point and loses its move point (`level0order.row_6`); a
    pie corner goes round the move point."""
    k_hold, k_fire = jax.random.split(jax.random.fold_in(key, 2))
    holds = jnp.asarray(PRIMITIVE_HOLDS, jnp.float32)
    order = _firing(key, _gait(key, _blank(p.position, key)))
    return order._replace(
        has_move_point=jnp.bool_(True),
        move_point=p.waypoint,
        primitive=jnp.where(p.corner, PIE_CORNER, PEEK).astype(jnp.int32),
        primitive_point=p.aim_point,
        primitive_side=jnp.where(p.side >= 0, 1, -1).astype(jnp.int32),
        primitive_hold=holds[jax.random.randint(k_hold, (), 0, len(PRIMITIVE_HOLDS))],
        aim_at=jnp.int32(1),
        has_aim_point=jnp.bool_(True),
        aim_point=p.aim_point,
        fire=jax.random.bernoulli(k_fire),
    )


_SAMPLERS: Final[dict[str, Callable[[Any, Placed], Order]]] = {
    "movement": _movement,
    "turn": _turn,
    "static-fire": _static_fire,
    "track": _track,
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
        allow_reload_sprint=jnp.bool_(RELOAD_IN_SPRINT),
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
