"""The order level 1 gives level 0, and the conflict rules level 0 applies to it before its net sees it.

An `Order` holds the fields of `mapgen.sim.jaxmotor.IntentArrays` (without the urgency, which stops at level 1),
plus the primitive's hold and the pickup: `pickup_point`, `has_pickup` and `pickup_status`.

Some heads of an order can ask for things the game cannot do together (fire in a sprint, a throw during a reload). The
level-0 conflict table decides each pair (`docs/design/phase-4.md`, "Measured conflict rules"). Rows 1 to 27 and the
launcher-switch row (a switch in the step of a fire or a reload: the switch wins) are pure functions of the order and
the bot's state (`OrderContext`), and rows 28 and 29 keep actions already under way (a pressed throw, a reload), which
the level-0 carry records. Rows 31 to 35 are held for the launcher pairs of level 1 and change nothing yet. Row 36
stands the bot up for a ladder or a jump. Each row gives a flag: `KEPT` (the row did not change the order), `CHANGED` or
`DROPPED` (a part of the order was thrown away). A row whose table flag is "-" never sets a flag, but it keeps its
index, so the row vector keeps its width when a rule changes.

`resolve` applies every row and returns the order level 0 carries out, the flag (the most severe of the rows'
flags) and a vector of `ROW_WIDTH` booleans: index 0 is "no row", index ``n`` is row ``n``. When one row sets a
flag the vector is the row's one-hot; when several do, it marks each of them.

Every function works on one bot's arrays (no leading axis); use `jax.vmap` to play it over bots.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Final, NamedTuple

import jax.numpy as jnp

from mapgen.model.spawnsafety import EYE_HEIGHT
from mapgen.sim._jaxmotor_kinematics import (
    FIRE_BURST,
    FIRE_SEMI,
    NO_PRIMITIVE,
    PIE_CORNER,
    SLACK,
    SLIDE_MIN_SPRINT,
    IntentArrays,
    sighted_speed,
)
from mapgen.sim.guns import DRAW_SECONDS
from mapgen.sim.jaxdrops import ITEM_CENTRE_HEIGHT, PICKUP_RANGE
from mapgen.sim.limits import SPRINT_ABOVE
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, PRONE_SPEED, RUN_SPEED, WALK_SPEED

KEPT, CHANGED, DROPPED = 0, 1, 2
# The conflict table's rows, and "no row" at index 0. The table is sized for the rows the launcher work will
# need, so a network that reads the row vector keeps its width: the first 29 are the order's heads, the next is a
# launcher switch with a fire or a reload, and the next five are held (a flag-less "-" row each) for the pairs a
# launcher adds at level 1: a switch with a throw, a sprint, a pickup, a primitive, and a launcher shot with a
# reload under way. Row 36 is a crouch or a crawl with a ladder or a jump ahead, or a walk with a jump ahead.
ROWS: Final = 36
ROW_WIDTH: Final = ROWS + 1
# The mean seconds an order of level 1 takes to reach level 0: the delay of a benchmark with level 1 on a second thread.
ORDER_LATENCY: Final = 0.0625
# The pickup's state, as level 0 reports it.
PICKUP_NONE, PICKUP_UNDER_WAY, PICKUP_DONE, PICKUP_NOT_FOUND = 0, 1, 2, 3
# A throw is refused until this long after the sprint key is released (the engine refused a press after 0.109 s and
# took one after 0.203 s).
SPRINT_THROW_SECONDS: Final = 0.2
# The theater's `allow_reload_sprint` for the weapons of the TUG 3.9 theater, which the simulator plays (measured: the
# reload ran in its standing time). The stock theater does not set the key, and the engine's default is off.
RELOAD_IN_SPRINT: Final = True


# How near its eye a bot goes to its lying charge before it presses use: within the reach of the use key (96 units),
# with room for the way it stops. A charge on the floor is 69 units under a standing eye.
TAKE_BACK_REACH: Final = 88.0


class Order(NamedTuple):
    """One bot's order (no leading axis; use `jax.vmap` for several). The fields named as in `IntentArrays`
    mean what they mean there."""

    move_to: Any
    crouch: Any
    aim_at: Any
    fire: Any
    has_move_point: Any
    move_point: Any
    has_aim_point: Any
    aim_point: Any
    speed: Any  # NaN for none; above `RUN_SPEED` is a sprint
    primitive: Any
    primitive_point: Any
    primitive_side: Any
    reload: Any
    throw_kind: Any
    throw_area: Any
    slide: Any
    primitive_hold: Any  # seconds the primitive holds its spot
    has_pickup: Any
    pickup_point: Any  # 3: where the item lies
    pickup_status: Any  # PICKUP_NONE, PICKUP_UNDER_WAY, PICKUP_DONE or PICKUP_NOT_FOUND
    view_change: Any = None
    lean: Any = None
    aim_group: Any = None
    # The bot wants its launcher out (True) or put away (False); None (no leaves): no launcher in play.
    switch: Any = None
    # The kind of the ordered item (`mapgen.sim.jaxdrops` FIREARM or GRENADE); None (no leaves): an item of any kind
    # carries the pickup out. Level 0's order features do not read it: the point names the item.
    pickup_kind: Any = None
    # The nav area the route goes to after `move_to` (-1: none); None (no leaves): none. Level 0 reads it as its
    # lookahead (`mapgen.sim.level0io.lookahead_input`), not in the order features.
    move_next: Any = None
    # The place in the gun list of the gun that level 1 asks for (`mapgen.sim.jaxbatch.JaxEngagement`), -1 to keep the
    # gun in hand; None (no leaves): no switch. Level 0 passes it on as it is: its order features do not read it.
    switch_to: Any = None
    # The fire mode asked (`mapgen.sim.jaxmotor.FIRE_AUTO`, `FIRE_SEMI`, `FIRE_BURST`; `FIRE_WEAPON` for the weapon's
    # own); None (no leaves): the weapon's own. The motor applies it to the gun; level 0's network has no output for it.
    fire_mode: Any = None
    # The bot lies prone (it overrides `crouch`); None (no leaves): no prone asked. The motor applies it (speed, eye,
    # turn limit, the time of the change); level 0's network has no output for it.
    prone: Any = None
    # The bot's bipod is ordered down (`mapgen.sim.bipod`); None (no leaf): no bipod weapon is in play.
    bipod: Any = None
    # The bot raises its sights (`mapgen.sim.sights`); None (no leaf): no sights in play. The motor applies it; level
    # 0's network has no output for it.
    sights: Any = None
    # The bot sets off its lying charge; None (no leaf): no. Level 0 passes it on: it has no output for it.
    detonate: Any = None
    # The bot plants its charge, or takes its lying charge back; None (no leaf): no. `with_charge` turns both into an
    # aim and a move point, so level 0's network reads them there and has no input or output of its own for them.
    plant: Any = None
    take_back: Any = None


class ChargePlaces(NamedTuple):
    """One bot's charge as `with_charge` reads it."""

    eye: Any  # 3
    feet: Any  # 3
    can_plant: Any  # it can plant a charge where it stands, on the surface at `plant_point`
    plant_point: Any  # 3
    lies: Any  # its charge lies and is not set off, at `charge_point`
    charge_point: Any  # 3


class OrderContext(NamedTuple):
    """What the rows read of one bot's state. `throwing`, `throw_kind`, `throw_area` and `reloading` are the
    actions under way that the level-0 carry records.

    A field has no default unless it is None (no leaf): a caller that maps the rows over many bots needs an axis on
    each leaf, so a scalar default would fail there, far from the caller that did not set it."""

    now: Any
    position: Any  # 3
    round_by_round: Any  # the held weapon loads one round at a time
    weapon_lowered: Any  # lowered for a short cause (wall, slide, sprint ending), or in its fade-in after it
    draw_ready_at: Any  # the time the gun is drawn again after the last throw
    # 3: the throw left after rows 28 and 5 (the pressed throw if any, else the order's): where it goes, for the view
    throw_point: Any
    sprint_time: Any  # seconds sprinted without a break
    throwing: Any  # a pressed throw not yet released
    throw_kind: Any  # the pressed throw's kind
    throw_area: Any  # the pressed throw's area
    reloading: Any  # a reload under way
    # The theater's `allow_reload_sprint` (`RELOAD_IN_SPRINT`). False: a reload pressed in a sprint is dropped. True: it
    # runs, and the motor lowers the speed as in any reload (`mapgen.sim.speedfactors`).
    allow_reload_sprint: Any
    # The sprint was released less than `SPRINT_THROW_SECONDS` ago, so the engine refuses a throw.
    sprint_released: Any
    # The launcher is out now (None: out); only read by `row_30`, and only for an order with a `switch`.
    launcher_out: Any = None
    # The next link of the order's route is a ladder (None: no ladder is known, as in a round without them).
    ladder_ahead: Any = None
    # Only a jump passes the next link of the order's route (None: the bot cannot jump).
    jump_ahead: Any = None


def sprint_just_released(now: Any, sprinted_at: Any) -> Any:
    """Whether the engine still refuses a throw at `now` for a sprint that lasted until `sprinted_at` (-1: none yet)."""
    return (sprinted_at >= 0) & (now - sprinted_at < SPRINT_THROW_SECONDS - SLACK)


def ordered_speed(order: Order) -> Any:
    """The ground speed the order asks for, in the ordered stance: the order's speed (a standing run when it names
    none), when crouched a crouch walk at or under the walk speed, else a crouch run, and when prone the crawl. A
    sprint stays above `RUN_SPEED`. It is the speed `time` is graded against, so it is the same for a resolved order
    (row 2 gives the crouch gaits) as for the raw one."""
    named = jnp.isfinite(order.speed)
    speed = jnp.where(named, order.speed, RUN_SPEED)
    crouch_gait = jnp.where(named & (order.speed <= WALK_SPEED), CROUCH_WALK_SPEED, CROUCH_RUN_SPEED)
    upright = jnp.where(order.crouch, crouch_gait, speed)
    if order.prone is not None:
        upright = jnp.where(order.prone, PRONE_SPEED, upright)
    if order.sights is None:
        return upright
    prone = False if order.prone is None else order.prone
    # A sprint keeps the sights down.
    aims = order.sights & (order.crouch | prone | (upright <= RUN_SPEED))
    return jnp.where(aims, sighted_speed(upright, order.crouch, prone), upright)


def order_context(
    *,
    now: Any,
    position: Any,
    round_by_round: Any,
    weapon_ready: Any,
    sprint_time: Any,
    reloading: Any,
    throw_point: Any,
    draw_ready_at: Any,
    throwing: Any,
    throw_kind: Any,
    throw_area: Any,
    carried_throw_point: Any,
    allow_reload_sprint: Any,
    sprint_released: Any,
    ladder_ahead: Any = None,
    jump_ahead: Any = None,
) -> OrderContext:
    """The context the rows read, from what the bot knows (`throw_point`: the point of the area the order throws at,
    the bot's position with no throw) and the carry (`throwing`, its kind and area, where it goes, and when the gun
    is drawn again). The one place that builds it, for the hook and the level-0 environment."""
    return OrderContext(
        now=now,
        position=position,
        round_by_round=round_by_round,
        weapon_lowered=~jnp.asarray(weapon_ready),
        draw_ready_at=draw_ready_at,
        throw_point=jnp.where(throwing, carried_throw_point, throw_point),
        sprint_time=sprint_time,
        throwing=throwing,
        throw_kind=throw_kind,
        throw_area=throw_area,
        reloading=reloading,
        allow_reload_sprint=allow_reload_sprint,
        sprint_released=sprint_released,
        ladder_ahead=ladder_ahead,
        jump_ahead=jump_ahead,
    )


def order_from_intents(
    intents: IntentArrays, *, primitive_hold: Any, has_pickup: Any, pickup_point: Any, pickup_status: Any
) -> Order:
    """The order with the fields of `intents` and the given hold and pickup."""
    return Order(
        move_to=intents.move_to,
        crouch=intents.crouch,
        aim_at=intents.aim_at,
        fire=intents.fire,
        has_move_point=intents.has_move_point,
        move_point=intents.move_point,
        has_aim_point=intents.has_aim_point,
        aim_point=intents.aim_point,
        speed=intents.speed,
        primitive=intents.primitive,
        primitive_point=intents.primitive_point,
        primitive_side=intents.primitive_side,
        reload=intents.reload,
        throw_kind=intents.throw_kind,
        throw_area=intents.throw_area,
        slide=intents.slide,
        primitive_hold=primitive_hold,
        has_pickup=has_pickup,
        pickup_point=pickup_point,
        pickup_status=pickup_status,
        view_change=intents.view_change,
        lean=intents.lean,
        aim_group=intents.aim_group,
        switch=intents.switch,
        move_next=intents.move_next,
        switch_to=intents.switch_to,
        fire_mode=intents.fire_mode,
        prone=intents.prone,
        bipod=intents.bipod,
        sights=intents.sights,
        detonate=intents.detonate,
        plant=intents.plant,
        take_back=intents.take_back,
    )


def gait_fields(order: Order) -> dict[str, Any]:
    """The intent fields the motor applies from the order and no network decides: the speed cap (NaN: the stance's
    default), the stance, the fire mode and, where the order has them, the bipod and the sights. The one function
    level 0's own environment and the level-1 hook both read, so a speed or a stance reaches the motor the same way in
    training and under level 1."""
    asked = {name: value for name in ("bipod", "sights") if (value := getattr(order, name)) is not None}
    return {"speed": order.speed, "crouch": order.crouch, "fire_mode": order.fire_mode, "prone": order.prone, **asked}


def sights_wanted(order: Order | IntentArrays) -> Any:
    """Whether a bot that nobody tells about its sights raises them: it fires, or it holds an angle, with a view to
    keep (a target, a point or a primitive) and no more than a walk under way. A sprint keeps them down. The one rule
    for the scripted bots and for a level 1 that does not choose."""
    low = order.crouch if order.prone is None else order.crouch | order.prone
    sprints = ~low & (order.speed > SPRINT_ABOVE)
    stands = ~order.has_move_point & (order.move_to < 0)
    looks = (order.aim_at >= 0) | order.has_aim_point | (order.primitive != NO_PRIMITIVE)
    holds = looks & (stands | low | (order.speed <= WALK_SPEED))
    return (order.fire | holds) & ~sprints


def may_walk(order: Order) -> Any:
    """Whether the order gives the bot somewhere to go: a move point, a primitive or an item to pick up. A bot whose
    order has none of them holds its position; its network's move output is not played."""
    return (
        jnp.asarray(order.has_move_point, jnp.bool_)
        | (jnp.asarray(order.primitive) != NO_PRIMITIVE)
        | jnp.asarray(order.has_pickup, jnp.bool_)
    )


def held_by_bipod(intents: IntentArrays, bipod_stance: Any, surface: Any) -> IntentArrays:
    """The intents of bots whose order wants the bipod down (`IntentArrays.bipod`): where it is down (`bipod_stance`,
    the motor's), or can go down (`surface`), the bot stays, because a step folds it. A network whose order gives it
    somewhere to go moves with each output, however small. A prone bot crawls on with its bipod down. The one rule for
    level 0's own environment and the level-1 hook."""
    if intents.bipod is None or bipod_stance is None:
        return intents
    prone = jnp.bool_(False) if intents.prone is None else jnp.asarray(intents.prone, jnp.bool_)
    stays = jnp.asarray(intents.bipod, jnp.bool_) & ~prone & ((jnp.asarray(bipod_stance) >= 0) | surface)
    return intents._replace(
        has_move_point=intents.has_move_point & ~stays,
        move_to=jnp.where(stays, -1, intents.move_to),
        primitive=jnp.where(stays, NO_PRIMITIVE, intents.primitive),
    )


def fire_flags(fire_mode: Any) -> tuple[Any, Any]:
    """The burst and semi asks of the gun for an intent's `fire_mode` (None: neither)."""
    if fire_mode is None:
        return jnp.bool_(False), jnp.bool_(False)
    mode = jnp.asarray(fire_mode)
    return mode == FIRE_BURST, mode == FIRE_SEMI


def to_intents(order: Order) -> IntentArrays:
    """The order's `IntentArrays` fields. An order for a pickup presses use."""
    return IntentArrays(
        move_to=order.move_to,
        crouch=order.crouch,
        aim_at=order.aim_at,
        fire=order.fire,
        has_move_point=order.has_move_point,
        move_point=order.move_point,
        has_aim_point=order.has_aim_point,
        aim_point=order.aim_point,
        speed=order.speed,
        primitive=order.primitive,
        primitive_point=order.primitive_point,
        primitive_side=order.primitive_side,
        primitive_hold=order.primitive_hold,
        reload=order.reload,
        throw_kind=order.throw_kind,
        throw_area=order.throw_area,
        slide=order.slide,
        view_change=order.view_change,
        lean=order.lean,
        aim_group=order.aim_group,
        switch=order.switch,
        move_next=order.move_next,
        switch_to=order.switch_to,
        fire_mode=order.fire_mode,
        prone=order.prone,
        bipod=order.bipod,
        sights=order.sights,
        use=jnp.asarray(order.has_pickup, jnp.bool_),
        detonate=order.detonate,
        plant=order.plant,
        take_back=order.take_back,
    )


def same_primitive(order: Order, last: Order) -> Any:
    """Whether `order` asks for the primitive `last` asked for, for one bot: the same kind, side, point and hold, or no
    primitive in both. A primitive that is not the same restarts; a repeated one keeps its hold."""
    same = (
        (order.primitive == last.primitive)
        & (order.primitive_side == last.primitive_side)
        & jnp.all(order.primitive_point == last.primitive_point)
        & (order.primitive_hold == last.primitive_hold)
    )
    return same | ((order.primitive == NO_PRIMITIVE) & (last.primitive == NO_PRIMITIVE))


Row = Callable[[Order, OrderContext], tuple[Order, Any]]


def _flag(applies: Any, flag: Any) -> Any:
    return jnp.where(applies, flag, KEPT)


def _pick(applies: Any, new: Any, old: Any) -> Any:
    return jnp.where(applies, new, old)


def _sprint(order: Order) -> Any:
    return jnp.isfinite(order.speed) & (order.speed > SPRINT_ABOVE)


def _throws(order: Order) -> Any:
    return order.throw_kind >= 0


def _primitive(order: Order) -> Any:
    return order.primitive != NO_PRIMITIVE


def _moves(order: Order) -> Any:
    return order.has_move_point | (order.move_to >= 0)


def _aims(order: Order) -> Any:
    return (order.aim_at >= 0) | order.has_aim_point


def item_aim_point(item: Any) -> Any:
    """The point a bot aims at to look at an item that lies at `item`. The motor turns the view as seen from the feet,
    as it does for another player's place, so the point lies the eye height below the middle of the item."""
    return jnp.asarray(item, jnp.float32) + jnp.asarray([0.0, 0.0, ITEM_CENTRE_HEIGHT - EYE_HEIGHT], jnp.float32)


def _in_pickup_range(order: Order, ctx: OrderContext) -> Any:
    near = jnp.linalg.norm(jnp.asarray(order.pickup_point) - jnp.asarray(ctx.position)) <= PICKUP_RANGE
    return order.has_pickup & near


def _no_throw(order: Order, applies: Any) -> Order:
    return order._replace(
        throw_kind=_pick(applies, -1, order.throw_kind), throw_area=_pick(applies, -1, order.throw_area)
    )


def _unchanged(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """A row with no conflict ("-"): the order goes on as given."""
    return order, jnp.asarray(KEPT)


# Row 1, fire + walk or run: fire at the ordered speed; the game's spread by speed applies.
row_1 = _unchanged


def row_2(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """Stance + speed: crouched, a walk is a crouch walk and a run a crouch run. Never flagged."""
    crouched = order.crouch & jnp.isfinite(order.speed)
    gait = jnp.where(order.speed <= WALK_SPEED, CROUCH_WALK_SPEED, CROUCH_RUN_SPEED)
    return order._replace(speed=_pick(crouched, gait, order.speed)), jnp.asarray(KEPT)


def row_3(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Fire + reload pressed together: a magazine reload wins and no round leaves; fire interrupts a round-by-round
    reload. Fire pressed during a magazine reload that is already under way does not interrupt it: the reload
    ends and the gun's first shot follows `Gun.reload_fire_gap` later (`mapgen.sim.jaxguns`)."""
    both = order.fire & order.reload
    return order._replace(
        fire=_pick(both & ~ctx.round_by_round, False, order.fire),
        reload=_pick(both & ctx.round_by_round, False, order.reload),
    ), _flag(both, CHANGED)


def row_4(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Fire + throw: the throw wins, and fire comes back only once the gun is drawn after the throw."""
    drawing = ctx.now < ctx.draw_ready_at - SLACK
    applies = order.fire & (_throws(order) | drawing)
    return order._replace(fire=_pick(applies, False, order.fire)), _flag(applies, CHANGED)


def row_5(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Reload + throw: the switch to the grenade cancels the reload at once and no rounds load; the throw goes ahead
    with the grenade's own draw, pin and throw time, whatever point the reload had reached. The hook tells the gun
    to cancel (`Level0Hook`)."""
    applies = _throws(order) & (order.reload | ctx.reloading)
    return order._replace(reload=_pick(applies, False, order.reload)), _flag(applies, CHANGED)


def row_6(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """Primitive + move point: the primitive replaces the move. A pie corner keeps its move point: that is the point it
    goes round, and nothing else in the order says which corner is meant."""
    around = (order.primitive == PIE_CORNER) & order.has_move_point
    applies = _primitive(order) & _moves(order) & ~around
    return order._replace(
        has_move_point=_pick(applies, False, order.has_move_point), move_to=_pick(applies, -1, order.move_to)
    ), _flag(applies, CHANGED)


# Row 7, primitive + speed: the primitive runs at the ordered speed (a sprint: `row_19`).
row_7 = _unchanged
# Row 8, primitive + stance: the primitive runs in the ordered stance.
row_8 = _unchanged
# Row 9, primitive + fire = no: the primitive is a look, with no round.
row_9 = _unchanged
# Row 10, primitive + reload: both run; staying in cover to reload is level 1's choice.
row_10 = _unchanged


def row_11(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Primitive + throw: the throw takes the view (an aim point at `OrderContext.throw_point`, which the motor
    prefers to a peek's own point) and the trigger; the primitive's movement goes on."""
    applies = _primitive(order) & _throws(order)
    return order._replace(
        fire=_pick(applies, False, order.fire),
        aim_at=_pick(applies, -1, order.aim_at),
        has_aim_point=_pick(applies, True, order.has_aim_point),
        aim_point=_pick(applies, jnp.asarray(ctx.throw_point, jnp.float32), order.aim_point),
    ), _flag(applies, CHANGED)


# Row 12, aim + move direction: the view and the move are independent under the turn limits.
row_12 = _unchanged
# Row 13, aim none + fire = yes: fire along the current view.
row_13 = _unchanged
# Row 14, throw + move or speed: keep moving at the ordered speed while throwing.
row_14 = _unchanged


def row_15(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """A weapon lowered for a short cause: the game wins, no round until the fade-in after the cause ends. A prone bot
    keeps the fire: the trigger stops its crawl, which raises the weapon."""
    applies = order.fire & ctx.weapon_lowered
    if order.prone is not None:
        applies = applies & ~jnp.asarray(order.prone, jnp.bool_)
    return order._replace(fire=_pick(applies, False, order.fire)), _flag(applies, CHANGED)


def row_16(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """Sprint + fire: the attack button ends the sprint, so the bot runs, and it fires once its weapon is up (`row_15`).
    Level 1 masks the pair; this covers an order that has both."""
    return _run_instead(order, _sprint(order) & order.fire)


def _run_instead(order: Order, applies: Any) -> tuple[Order, Any]:
    return order._replace(speed=_pick(applies, RUN_SPEED, order.speed)), _flag(applies, CHANGED)


def row_17(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Sprint + reload. Without `allow_reload_sprint` (the stock theaters) a reload pressed in a sprint starts and is
    dropped, no rounds load, and the sprint goes on; the bot has to press reload again after the sprint. With it
    (TUG) both orders stay: the reload runs in its standing time, and the motor slows the sprint for it."""
    dropped = _sprint(order) & order.reload & ~ctx.reloading & ~jnp.asarray(ctx.allow_reload_sprint)
    return order._replace(reload=_pick(dropped, False, order.reload)), _flag(dropped, DROPPED)


def row_18(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Sprint + crouch: after `SLIDE_MIN_SPRINT` seconds of sprint, the slide; before, the crouch wins at the
    crouch run speed."""
    applies = _sprint(order) & order.crouch
    slides = applies & (ctx.sprint_time >= SLIDE_MIN_SPRINT - SLACK)
    return order._replace(
        slide=_pick(slides, True, order.slide), speed=_pick(applies & ~slides, CROUCH_RUN_SPEED, order.speed)
    ), _flag(applies, CHANGED)


def row_19(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """Sprint + primitive: the primitive runs at the run speed, as a sprint lowers the weapon a peek needs."""
    return _run_instead(order, _sprint(order) & _primitive(order))


def row_20(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Sprint + throw: a throw in a sprint, or within `SPRINT_THROW_SECONDS` of its release, is refused and the
    speed stays the order's. A throw already pressed stays (`row_28`)."""
    applies = (_sprint(order) | ctx.sprint_released) & _throws(order) & ~ctx.throwing
    return _no_throw(order, applies), _flag(applies, DROPPED)


def row_21(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Pickup + fire: within reach of the item the pickup wins; no round leaves."""
    applies = _in_pickup_range(order, ctx) & order.fire
    return order._replace(fire=_pick(applies, False, order.fire)), _flag(applies, CHANGED)


def with_use(intents: IntentArrays, order: Order, position: Any) -> IntentArrays:
    """One bot's `intents` with its use press as the applied `order` allows it: a press counts only while the order
    asks for a pickup, so a throw or a primitive, which put the pickup off, also stops the press. Within reach of the
    item the press wins over a shot. Whether it takes the item is the game's use search (`jaxdrops.use_pick`)."""
    if intents.use is None:
        return intents
    asked = jnp.asarray(order.has_pickup, jnp.bool_)
    use = jnp.asarray(intents.use, jnp.bool_) & asked
    near = jnp.linalg.norm(jnp.asarray(order.pickup_point) - jnp.asarray(position)) <= PICKUP_RANGE
    return intents._replace(use=use, fire=intents.fire & ~(use & near))


def with_charge(order: Any, at: ChargePlaces) -> Any:
    """One bot's `order` (or the intents of a scripted bot) with what its `plant` and its `take_back` mean for the
    body. To plant, the bot stands still and looks at the surface. To take its charge back it goes to the charge, and
    stands still and looks at it once the hand reaches it. Both win over the fire, the sights, the reload, the throw,
    the primitive and the pickup of the order: they need the hands. An order that cannot be carried out here (no
    charge in the kit, no surface near, no charge lying) is dropped, and the rest of the order stands."""
    if order.plant is None or order.take_back is None:
        return order
    plant = jnp.asarray(order.plant, jnp.bool_) & at.can_plant
    take = jnp.asarray(order.take_back, jnp.bool_) & at.lies & ~plant
    near = plant | (take & (jnp.linalg.norm(at.charge_point - at.eye) <= TAKE_BACK_REACH))
    either = plant | take
    point = jnp.where(plant, at.plant_point, at.charge_point)
    return order._replace(
        plant=plant,
        take_back=take,
        aim_at=_pick(near, -1, order.aim_at),
        has_aim_point=_pick(near, True, order.has_aim_point),
        # The motor turns the view as seen from the feet (`item_aim_point`).
        aim_point=_pick(near, point - (at.eye - at.feet), order.aim_point),
        move_to=_pick(either, -1, order.move_to),
        has_move_point=_pick(either, ~near, order.has_move_point),
        move_point=_pick(either, point, order.move_point),
        fire=_pick(either, False, order.fire),
        reload=_pick(either, False, order.reload),
        primitive=_pick(either, NO_PRIMITIVE, order.primitive),
        throw_kind=_pick(either, -1, order.throw_kind),
        throw_area=_pick(either, -1, order.throw_area),
        **({"has_pickup": _pick(either, False, order.has_pickup)} if isinstance(order, Order) else {}),
        **({} if order.sights is None else {"sights": _pick(either, False, order.sights)}),
    )


def row_22(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Pickup + reload: the pickup stops the reload, as the game does."""
    applies = _in_pickup_range(order, ctx) & order.reload
    return order._replace(reload=_pick(applies, False, order.reload)), _flag(applies, CHANGED)


def row_23(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """Pickup + primitive: the primitive wins; the pickup waits until it ends."""
    applies = order.has_pickup & _primitive(order)
    return order._replace(has_pickup=_pick(applies, False, order.has_pickup)), _flag(applies, CHANGED)


def row_24(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Pickup + aim: within reach of the item the view goes to it (`item_aim_point`). Flagged when the order aimed
    elsewhere."""
    near = _in_pickup_range(order, ctx)
    return order._replace(
        aim_at=_pick(near, -1, order.aim_at),
        has_aim_point=_pick(near, True, order.has_aim_point),
        aim_point=_pick(near, item_aim_point(order.pickup_point), order.aim_point),
    ), _flag(near & _aims(order), CHANGED)


def row_25(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """Pickup + throw: the throw wins; the pickup waits until the grenade is released."""
    applies = order.has_pickup & _throws(order)
    return order._replace(has_pickup=_pick(applies, False, order.has_pickup)), _flag(applies, CHANGED)


def row_26(order: Order, _ctx: OrderContext) -> tuple[Order, Any]:
    """Pickup + move point: the bot goes to the item. Flagged when the order moved elsewhere."""
    go = order.has_pickup
    return order._replace(
        move_to=_pick(go, -1, order.move_to),
        has_move_point=_pick(go, True, order.has_move_point),
        move_point=_pick(go, order.pickup_point, order.move_point),
    ), _flag(go & _moves(order), CHANGED)


# Row 27, pickup + speed or stance: approach at the ordered speed and stance.
row_27 = _unchanged


def row_28(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """A pressed throw is committed: an order without it keeps it (changed), and a new throw is dropped."""
    other = (order.throw_kind != ctx.throw_kind) | (order.throw_area != ctx.throw_area)
    applies = ctx.throwing & other
    kept = order._replace(
        throw_kind=_pick(applies, ctx.throw_kind, order.throw_kind),
        throw_area=_pick(applies, ctx.throw_area, order.throw_area),
    )
    return kept, _flag(applies, jnp.where(_throws(order), DROPPED, CHANGED))


def row_29(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """A reload goes on under an order without one, unless fire interrupts a round-by-round reload (`row_3`)."""
    applies = ctx.reloading & ~order.reload & ~(order.fire & ctx.round_by_round) & ~_throws(order)
    return order._replace(reload=_pick(applies, True, order.reload)), _flag(applies, CHANGED)


def row_30(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Launcher switch + fire or reload: the switch wins. The gun cannot fire or reload in the step that puts the
    launcher away or takes it out (`level0guns.tick`), so the fire and the reload are dropped."""
    if order.switch is None:
        return order, jnp.asarray(KEPT)
    out = True if ctx.launcher_out is None else ctx.launcher_out
    applies = (jnp.asarray(order.switch) != jnp.asarray(out)) & (order.fire | order.reload)
    return order._replace(fire=_pick(applies, False, order.fire), reload=_pick(applies, False, order.reload)), _flag(
        applies, CHANGED
    )


# Rows 31 to 35 are held for the launcher pairs of level 1 (see `ROWS`); until they are decided they change nothing.
row_31 = row_32 = row_33 = row_34 = row_35 = _unchanged


def row_36(order: Order, ctx: OrderContext) -> tuple[Order, Any]:
    """Crouch or prone + a ladder or a jump as the route's next link: the bot stands. Only a standing player gets on a
    ladder (`level0env.climb_ladders`) or jumps, so a bot that kept low would wait in front of it for ever. In front of
    a jump a walk becomes a run: whether a jump passes a link is judged at the run speed."""
    if ctx.ladder_ahead is None and ctx.jump_ahead is None:
        return order, jnp.asarray(KEPT)
    jump = jnp.bool_(False) if ctx.jump_ahead is None else jnp.asarray(ctx.jump_ahead)
    ahead = jump if ctx.ladder_ahead is None else jump | jnp.asarray(ctx.ladder_ahead)
    prone = jnp.bool_(False) if order.prone is None else jnp.asarray(order.prone, jnp.bool_)
    applies = ahead & (order.crouch | prone)
    if ctx.jump_ahead is not None:
        # A speed that the order leaves open (NaN) is a run.
        slow = jump & (order.speed < RUN_SPEED)
        order = order._replace(speed=_pick(slow, RUN_SPEED, order.speed))
        applies = applies | slow
    order = order._replace(
        crouch=_pick(applies, False, order.crouch), prone=None if order.prone is None else prone & ~applies
    )
    return order, _flag(applies, CHANGED)


# The rows by number; index 0 ("no row") has none.
ROW_RULES: Final[tuple[Row, ...]] = (
    row_1, row_2, row_3, row_4, row_5, row_6, row_7, row_8, row_9, row_10,
    row_11, row_12, row_13, row_14, row_15, row_16, row_17, row_18, row_19, row_20,
    row_21, row_22, row_23, row_24, row_25, row_26, row_27, row_28, row_29, row_30,
    row_31, row_32, row_33, row_34, row_35, row_36,
)  # fmt: skip
# The order `resolve` applies them in: the actions under way first, as the rows after them read what they keep;
# a refused throw (`row_20`) goes before the rows that read a throw; the sprint that a shot
# ends (16) before the row that holds the shot of a lowered weapon (15); the rows that put a pickup off (23, 25) before
# the rows that act on the pickup; the crouch gait (`row_2`) last, as it reads the speed the sprint rows leave.
APPLY_ORDER: Final = (30, 28, 20, 29, 3, 4, 5, 6, 11, 16, 15, 17, 18, 19, 23, 25, 21, 22, 24, 26, 36, 2)


def row_one_hot(row: Any) -> Any:
    """The `ROW_WIDTH` one-hot of `row` (0 for no row, else the row's number)."""
    return jnp.arange(ROW_WIDTH) == row


def resolve(order: Order, ctx: OrderContext) -> tuple[Order, Any, Any]:
    """The order level 0 carries out, its flag (the most severe the rows set) and the `ROW_WIDTH` row vector, for
    one bot; `jax.vmap` plays it over bots."""
    flags = [jnp.asarray(KEPT)] * (ROWS + 1)
    for number in APPLY_ORDER:
        order, flags[number] = ROW_RULES[number - 1](order, ctx)
    set_rows = jnp.stack([flags[n] != KEPT for n in range(1, ROWS + 1)])
    rows = jnp.concatenate([~jnp.any(set_rows, keepdims=True), set_rows])
    flag = jnp.max(jnp.stack(flags))
    return order, flag, rows


__all__ = [
    "APPLY_ORDER",
    "CHANGED",
    "DRAW_SECONDS",
    "DROPPED",
    "KEPT",
    "PICKUP_DONE",
    "PICKUP_NONE",
    "PICKUP_NOT_FOUND",
    "PICKUP_UNDER_WAY",
    "RELOAD_IN_SPRINT",
    "ROWS",
    "ROW_RULES",
    "ROW_WIDTH",
    "TAKE_BACK_REACH",
    "ChargePlaces",
    "Order",
    "OrderContext",
    "fire_flags",
    "gait_fields",
    "item_aim_point",
    "order_context",
    "order_from_intents",
    "resolve",
    "row_one_hot",
    "same_primitive",
    "sprint_just_released",
    "to_intents",
    "with_charge",
    "with_use",
]
