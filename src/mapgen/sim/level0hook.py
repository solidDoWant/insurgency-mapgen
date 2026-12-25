"""Level 0 under level 1: the stateful level-0 interface and the order latency.

Level 1 gives each of its bots an `mapgen.sim.level0order.Order` every decision step. Level 0 carries it out: a
`Level0` is a function `(params, carry, Level0Input, Order) -> (IntentArrays, carry)`. The output is the motor-level
`mapgen.sim.jaxmotor.IntentArrays` (move point, view change, fire, primitive, side, lean, crouch, reload, throw).
The carry is level 0's own memory between steps; a level 0 with no memory keeps `()`. `under_order_rules` puts a
level 0 behind the conflict rules of `mapgen.sim.level0order`: it resolves each order before level 0 sees it, and
its carry (`Level0Carry`) adds the last applied order, the primitive's start, the actions under way and the
conflict flag and row to level 0's own.

`scripted_level0` passes the order through. `frozen_level0` holds a level 0's parameters fixed, so no gradient
reaches them, and keeps the carry.

Orders reach level 0 late, as they do live: `latency_steps` turns `Level1Config.order_latency` into level-0 steps
(each bot waits the whole steps below or above, `waits_less`, so the mean delay is right), and `delayed_order` keeps the
orders still on their way in a queue the caller holds.

`Level0Hook` moves the bots of a `mapgen.sim.jaxbatch.JaxBatch` through the motor. It wraps the batch's policy
hook. After the policies decide, it reads each learner's order from its team state (the `order` field the team
keeps) and calls level 0 on it. The bots of the scripted teams get the scripted level 0's order instead: go to the
next area of the walk their policy chose, look at the enemy they see and fire. Every bot is then moved and turned
with `mapgen.sim.jaxmotor.motor_step`, against the hull field and its enemies (`hullfield.players_move`), and its
position is written into the batch state. The batch never walks these bots (``motor_driven`` in the core state), and
their rounds leave only when their level 0 fires (``fire_hold``).

`learned_level0` is a level 0 with parameters: a network `apply(params, own, order)` reads `level0_features` and
gives the outputs of the level-0 trainer's network, decoded as the trainer decodes them (both from
`mapgen.sim.level0io`, so the network reads and writes here what it trained on). The move, the view change and the
choices come from it; the order's speed, aim, throw and pickup pass through.

The functions of a level 0 work on one bot's arrays (no leading axis); `jax.vmap` plays them over bots.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from mapgen.model.navgraph import JUMP_HEIGHT, STEP_HEIGHT
from mapgen.sim import (
    bipod,
    breakage,
    gunaim,
    habits,
    jumping,
    kit_values,
    leaning,
    level0io,
    level0launcher,
    level0recoil,
    speedfactors,
    stamina,
    viewpunch,
    wallslide,
    water,
    weightmotion,
)
from mapgen.sim import rays as ray_ring
from mapgen.sim.armour import group_factor
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.constants import TICK
from mapgen.sim.doors import walk_through
from mapgen.sim.explosive_use import VIEW_MEMORY, positions_to, remembered_view_point
from mapgen.sim.guns import BOT_DRAW_RATE, GUNS, MELEE_CLASS, bot_team
from mapgen.sim.hullfield import (
    STANCE_HEIGHTS,
    HullField,
    body_fits,
    fall_step,
    players_fall,
    players_move,
)
from mapgen.sim.jaxbatch import JaxBatch, JaxPolicies, State, as_held, peek
from mapgen.sim.jaxbullets import once
from mapgen.sim.jaxdrops import PICKUP_RANGE
from mapgen.sim.jaxmotor import (
    AIM_AGENT,
    AIM_NONE,
    FIRE_WEAPON,
    HEAD_TICKS,
    NO_PRIMITIVE,
    PEEK_HOLD,
    PIE_CORNER,
    RAISE_SECONDS,
    SLACK,
    STAND_EYE_HEIGHT,
    IntentArrays,
    MotorState,
    body_stance,
    body_yaw,
    clamp_view,
    command,
    has_reacted,
    idle_intents,
    lagged_point,
    look_at,
    low_stance,
    motor_state,
    motor_step,
    slide_met,
    stamina_spent,
    standing_on_ladder,
    still_slides,
    view_owned,
    with_jump,
    with_stamina,
)
from mapgen.sim.jaxstock import SUPPRESS_WIDE
from mapgen.sim.joined import whole
from mapgen.sim.jumplinks import RUN_BACK, TAKE_OFF_ROOM, JumpEdge
from mapgen.sim.keepapart import push_of, pushed
from mapgen.sim.launcher_flight import KIT_LAUNCHERS, acts_as, launcher_in_use
from mapgen.sim.launchers import load_table
from mapgen.sim.level0env import (
    DEFAULT_RAY_STEP,
    WEAPON_HALF_WIDTH,
    EpisodeLadders,
    _with_bipod,
    _with_crouch,
    _with_lean,
    _with_sights,
    _with_weapon_lowering,
    climb_on_ladders,
    eye_height,
    is_crouched,
    is_prone,
    ladder_face_directions,
    leaned_points,
    on_the_ladder,
)
from mapgen.sim.level0guns import ROUNDS_PER_STEP
from mapgen.sim.level0io import (
    ACTION,
    OWN_ARMOUR_FEATURES,
    SIGHTINGS,
    Level0Input,
    action_intents,
    level0_features,
    lookahead_input,
    next_link_input,
    see,
    server_input,
    skill_input,
)
from mapgen.sim.level0order import (
    DRAW_SECONDS,
    KEPT,
    PICKUP_DONE,
    PICKUP_NONE,
    PICKUP_NOT_FOUND,
    PICKUP_UNDER_WAY,
    RELOAD_IN_SPRINT,
    ChargePlaces,
    Order,
    fire_flags,
    held_by_bipod,
    may_walk,
    order_context,
    order_from_intents,
    resolve,
    row_21,
    row_23,
    row_24,
    row_25,
    row_26,
    row_one_hot,
    same_primitive,
    sights_wanted,
    sprint_just_released,
    to_intents,
    with_charge,
    with_use,
)
from mapgen.sim.level0orderinput import with_area_move_point
from mapgen.sim.map import LADDER_REACH, SimMap
from mapgen.sim.mapshare import by_map, fields_with, gates_of_one_size, hull_grid_of, map_arrays, room
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.policy import STANCES, TeamOrders
from mapgen.sim.settings import DEFAULT_KNOBS, GAME_VALUES, Level0Knobs, PlayValues
from mapgen.sim.sightfield import SightFieldError, grid_of, line_clear
from mapgen.sim.stuckguard import guard_state, guard_step, recovery_direction

if TYPE_CHECKING:
    from mapgen.sim.kit_draw import DrawnGun

# The outputs of a learned level 0: the level-0 trainer's action without the lean and crouch choices
# (`mapgen.sim.level0io.ACTION`; a network trained with them gives those columns too).
LEARNED_ACTION: Final = ACTION

# The pickup search: once the bot is within `SEARCH_RADIUS` of the ordered point, it has `SEARCH_SECONDS` to pick the
# item up before the order ends `not found`. Level 0 learns how to look for the item; nothing here turns its view.
# The radius is `PICKUP_RANGE` until the settle distance of dropped items is measured; the seconds are a first value.
SEARCH_SECONDS: Final = 2.0
SEARCH_RADIUS: Final = PICKUP_RANGE

# How far ahead of a recovering scripted bot its move point is: past a step of the fastest walk.
RECOVERY_REACH: Final = 100.0


class Level0Carry(NamedTuple):
    """One bot's level-0 memory under the order rules (`under_order_rules`).

    `net` is the level 0's own memory (a learned level 0's last output, its intent history). The rest is what the
    conflict rules of `mapgen.sim.level0order` read between steps: the last applied order (for the "same order" and
    "same primitive" tests), when its primitive began (the primitive holds until `primitive_since` plus the order's
    `primitive_hold`), the throw under way (pressed and not yet released, its kind, area and point), when the gun is
    drawn again after the last throw, the pickup's state, its point and when its search began (`pickup_progress`),
    and the flag and `ROW_WIDTH` row vector of the last resolve. The observation lags (the aim target's tracking
    buffer) are the motor's (`MotorState.track_times`)."""

    net: Any
    last_order: Order
    primitive_since: Any
    throwing: Any
    throw_kind: Any
    throw_area: Any
    throw_point: Any
    draw_ready_at: Any
    sprinted_at: Any  # the last step the bot had sprinted up to (the sprint's release), -1 before any
    pickup_status: Any
    pickup_point: Any
    pickup_since: Any
    flag: Any
    row: Any


Level0 = Callable[[Any, Any, Level0Input, Order], tuple[IntentArrays, Any]]


def _idle_order(*, pickups: bool, sights: bool) -> Order:
    """The order of a bot that has none yet, with the leaves that the hook's `pickups` and `sights` give an order."""
    order = _order_of(
        jax.tree.map(lambda leaf: leaf[0], idle_intents(1)),
        (jnp.bool_(False), jnp.zeros(3, jnp.float32), jnp.int32(-1)) if pickups else None,
    )
    return order._replace(sights=jnp.bool_(False) if sights else None)


def level0_carry(net: Any = (), *, pickups: bool = False, sights: bool = False) -> Level0Carry:
    """One bot's carry before its first step under the order rules: `net` the level 0's own carry, the idle order
    as the last one, no primitive, no throw under way, the gun drawn and no row set.
    With `pickups` (the hook's `pickups`), the orders carry a `pickup_kind` leaf, with `sights` a `sights` leaf."""
    idle = _idle_order(pickups=pickups, sights=sights)
    return Level0Carry(
        net=net,
        last_order=idle,
        primitive_since=jnp.float32(0.0),
        throwing=jnp.bool_(False),
        throw_kind=jnp.int32(-1),
        throw_area=jnp.int32(-1),
        throw_point=jnp.zeros(3, jnp.float32),
        draw_ready_at=jnp.float32(-1.0),
        sprinted_at=jnp.float32(-1.0),
        pickup_status=jnp.int32(PICKUP_NONE),
        pickup_point=jnp.zeros(3, jnp.float32),
        pickup_since=jnp.float32(-1.0),
        flag=jnp.int32(KEPT),
        row=row_one_hot(jnp.int32(0)),
    )


def under_order_rules(level0: Level0, *, allow_reload_sprint: bool = RELOAD_IN_SPRINT) -> Level0:
    """`level0` behind the conflict rules (`mapgen.sim.level0order.resolve`): the order is resolved against the
    bot's state and the actions under way before `level0` sees it, and the carry (`Level0Carry`) records the
    applied order, the primitive's start, the throw under way and the flag and row.

    A throw is pressed at the step whose applied order throws while none is under way, and released one level-0
    step later (the batch throws it on its request); fire comes back `Level0Input.draw_seconds` after the release.
    The pickup's state (`pickup_progress`) is level 0's report to level 1: the carry keeps it. The order level 0 sees
    holds the same status, as in its own trainer (`mapgen.sim.level0env.resolved_order`).
    `allow_reload_sprint` is the theater's key of that name (`mapgen.sim.level0order.OrderContext`).

    Two results for the same `level0` and `allow_reload_sprint` are equal, so their batches share compiled steps
    (`Level0Hook.trace_key`). `level0` must be a pure function: what it reads besides its arguments must not change."""
    return _Ruled(level0, allow_reload_sprint)


@dataclass(frozen=True)
class _Ruled:
    """`under_order_rules`'s result. Every setting it reads is a field, so that two with other settings differ."""

    level0: Level0
    allow_reload_sprint: bool

    def __call__(self, params: Any, carry: Level0Carry, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
        now = jnp.asarray(own.now, jnp.float32)
        sprinted_at = jnp.where(jnp.asarray(own.sprint_time) > 0, now, carry.sprinted_at)
        ctx = order_context(
            now=now,
            position=own.position,
            round_by_round=own.round_by_round,
            weapon_ready=own.weapon_ready,
            sprint_time=own.sprint_time,
            reloading=own.reloading,
            throw_point=own.throw_point,
            draw_ready_at=carry.draw_ready_at,
            throwing=carry.throwing,
            throw_kind=carry.throw_kind,
            throw_area=carry.throw_area,
            carried_throw_point=carry.throw_point,
            allow_reload_sprint=self.allow_reload_sprint,
            sprint_released=sprint_just_released(now, sprinted_at),
            ladder_ahead=own.ladder_ahead,
            jump_ahead=own.jump_ahead,
        )
        status, since = pickup_progress(carry, order, own)
        # A pickup that is over asks for nothing more: the bot's old gun lies at its feet, and a further press would
        # take it back.
        asks = jnp.asarray(order.has_pickup, jnp.bool_) & (status == PICKUP_UNDER_WAY)
        applied, flag, row = resolve(order._replace(has_pickup=asks), ctx)
        intents, net = self.level0(params, carry.net, own, applied._replace(pickup_status=status))
        intents = with_use(intents, applied, own.position)
        released = carry.throwing
        pressed = ~carry.throwing & (applied.throw_kind >= 0)
        restart = ~same_primitive(applied, carry.last_order)
        return intents, Level0Carry(
            net=net,
            last_order=applied,
            primitive_since=jnp.where(restart, now, carry.primitive_since),
            throwing=pressed,
            throw_kind=jnp.where(pressed, applied.throw_kind, -1).astype(jnp.int32),
            throw_area=jnp.where(pressed, applied.throw_area, -1).astype(jnp.int32),
            throw_point=jnp.where(pressed, own.throw_point, carry.throw_point).astype(jnp.float32),
            draw_ready_at=jnp.where(released, now + jnp.asarray(own.draw_seconds, jnp.float32), carry.draw_ready_at),
            pickup_status=status,
            pickup_point=jnp.asarray(order.pickup_point, jnp.float32),
            pickup_since=since,
            sprinted_at=sprinted_at.astype(jnp.float32),
            flag=jnp.asarray(flag, jnp.int32),
            row=row,
        )


def pickup_progress(carry: Level0Carry | _Search, order: Order, own: Level0Input | _Hand) -> tuple[Any, Any]:
    """The pickup's state and the start of its search after this step, from the carry's and the order as level 1
    gave it (before the conflict rows, which only put a pickup off while a primitive or a throw runs).

    No pickup order: none. A new pickup order (none before, or a pickup point other than the last one's): under
    way, with no search begun. Under way, it is done when the item the bot's use took at the last step
    (`Level0Input.picked_kind`) is of the ordered kind (`Order.pickup_kind`; any kind when it is None). Taking an
    item of another kind leaves it under way, with no penalty. The search begins the first step the bot is within
    `SEARCH_RADIUS` of the point; once more than `SEARCH_SECONDS` have passed since, it ends `not found`. Nothing
    here turns the view: level 0 learns to find the item. Done and not found hold while the order stays the same."""
    now = jnp.asarray(own.now, jnp.float32)
    has = jnp.asarray(order.has_pickup, jnp.bool_)
    point = jnp.asarray(order.pickup_point, jnp.float32)
    fresh = (carry.pickup_status == PICKUP_NONE) | jnp.any(jnp.asarray(carry.pickup_point, jnp.float32) != point)
    status = jnp.where(fresh, PICKUP_UNDER_WAY, carry.pickup_status)
    since = jnp.where(fresh, jnp.float32(-1.0), carry.pickup_since)
    under_way = status == PICKUP_UNDER_WAY
    if own.picked_kind is not None:
        picked = jnp.asarray(own.picked_kind, jnp.int32)
        right = picked >= 0 if order.pickup_kind is None else picked == jnp.asarray(order.pickup_kind, jnp.int32)
        status = jnp.where(under_way & right, PICKUP_DONE, status)
        under_way = status == PICKUP_UNDER_WAY
    near = jnp.linalg.norm(point - jnp.asarray(own.position, jnp.float32)) <= SEARCH_RADIUS
    since = jnp.where(under_way & (since < 0) & near, now, since)
    over = under_way & (since >= 0) & (now - since > SEARCH_SECONDS + 1e-4)
    status = jnp.where(over, PICKUP_NOT_FOUND, status)
    status = jnp.where(has, status, PICKUP_NONE).astype(jnp.int32)
    return status, jnp.where(has, since, -1.0).astype(jnp.float32)


class _Search(NamedTuple):
    """What `pickup_progress` reads of a carry."""

    pickup_status: Any
    pickup_point: Any
    pickup_since: Any


class _Hand(NamedTuple):
    """What `pickup_progress` and the pickup rows of the conflict table read of a bot."""

    now: Any
    position: Any
    picked_kind: Any


def scripted_pickup(
    search: _Search, intents: IntentArrays, pickup: tuple[Any, Any, Any], hand: _Hand
) -> tuple[_Search, IntentArrays]:
    """One scripted bot's intents with a pickup order (`has`, `point` and `kind`) carried out, and the state of its
    search: the state, the conflict rows and the press of a bot that a level 0 plays."""
    order = _order_of(intents, pickup)
    status, since = pickup_progress(search, order, hand)
    order = order._replace(has_pickup=order.has_pickup & (status == PICKUP_UNDER_WAY))
    context: Any = hand  # these rows read only the position
    for row in (row_23, row_25, row_21, row_24, row_26):
        order = row(order, context)[0]
    intents = intents._replace(
        **{name: getattr(order, name) for name in ("move_to", "has_move_point", "move_point", "fire")},
        **{name: getattr(order, name) for name in ("aim_at", "has_aim_point", "aim_point")},
        use=order.has_pickup,
    )
    return _Search(status, order.pickup_point, since), with_use(intents, order, hand.position)


def scripted_level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
    """The scripted level 0: the order passes through, and it keeps no memory. The point of level 1's primitive is its
    aim point, and a corner goes round the order's move point, not round what the bot wants to see."""
    del params, own
    intents = to_intents(order)
    corner = (order.primitive == PIE_CORNER) & order.has_aim_point & order.has_move_point
    return intents._replace(primitive_point=jnp.where(corner, order.move_point, order.primitive_point)), carry


def frozen_level0(level0: Level0, params: Any) -> Callable[[Any, Level0Input, Order], tuple[IntentArrays, Any]]:
    """`level0` with its `params` held fixed: the gradient of anything with respect to them is zero. The carry
    passes through as `level0` returns it.

    Two results for an equal `level0` and params with the same bytes are equal (see `under_order_rules`)."""
    return _Frozen(level0, params)


class _Frozen:
    """`frozen_level0`'s result. The params are constants of a trace, so params that differ in one bit, in a type or in
    the tree make it unequal."""

    def __init__(self, level0: Level0, params: Any) -> None:
        # A NumPy array is copied: its owner may write to it later, and a kept program has the values of today.
        params = jax.tree.map(lambda leaf: leaf.copy() if isinstance(leaf, np.ndarray) else leaf, params)
        self._level0 = level0
        self._fixed = jax.tree.map(jax.lax.stop_gradient, params)
        leaves, tree = jax.tree.flatten(params)
        self._key = (level0, tree, tuple(_leaf_key(leaf) for leaf in leaves))

    def __call__(self, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
        return self._level0(self._fixed, carry, own, order)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Frozen) and other._key == self._key

    def __hash__(self) -> int:
        return hash(self._key)


def _leaf_key(leaf: Any) -> Hashable:
    """What a trace reads of a constant: its type and its bytes. A leaf that is no array, or whose bytes cannot be read
    here (a tracer, a typed random key), equals only itself."""
    if not isinstance(leaf, jax.Array | np.ndarray | np.generic) or isinstance(leaf, Tracer):
        return _Same(leaf)
    if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        return _Same(leaf)
    value = np.asarray(leaf)
    digest = hashlib.sha256(value.tobytes()).digest()
    return type(leaf), getattr(leaf, "weak_type", False), value.dtype, value.shape, digest


# The random stream a learner's recoil draws from, apart from the motor's.
RECOIL_STREAM: Final = 0x5EC0
# The stream of the motors. The policies split the key of the tick itself.
MOTOR_STREAM: Final = 0x5EC8
# The random stream of the sideways part of a landing's view punch.
PUNCH_STREAM: Final = 0x5EC1
# The random stream that decides which bots wait one step less for their orders (`waits_less`).
LATENCY_STREAM: Final = 0x1A7E


def latency_steps(latency: float, step: float) -> float:
    """How many level-0 steps of `step` seconds an order waits on average for a delay of `latency` seconds. A bot
    plays whole steps, so `waits_less` gives each bot the steps below or above. A share within a millionth of a whole
    step counts as whole."""
    if latency < 0 or step <= 0:
        raise ValueError("the latency must be at least 0 and the step above 0")
    steps = latency / step
    return float(round(steps)) if abs(steps - round(steps)) <= 1e-6 * max(steps, 1.0) else steps


def waits_less(keys: np.ndarray[Any, np.dtype[np.uint32]], players: int, steps: float) -> np.ndarray[Any, Any]:
    """Which bots wait one step less than `steps` rounded up (R x `players`), so that the mean over the bots is `steps`.
    Drawn once for each bot and round: with one delay for all its orders, no order overtakes or skips another. The draw
    of a round reads only its own key (`keys`, R x 2, `mapgen.sim.jaxbatch.round_keys`), so a round plays the same in
    every batch."""
    share = math.ceil(steps) - steps
    streams = [np.random.SeedSequence([*(int(k) for k in key), LATENCY_STREAM]) for key in keys]
    return np.stack([np.random.default_rng(stream).random(players) < share for stream in streams])


def order_queue(order: Order, steps: int) -> Any:
    """A queue of `steps` orders on their way, each `order` (the order in force before level 1 decides)."""
    return jax.tree.map(lambda leaf: jnp.stack([jnp.asarray(leaf)] * steps), order) if steps else ()


def delayed_order[Queued](queue: Any, order: Queued, early: Any = False) -> tuple[Queued, Any]:
    """The order that takes effect this step and the queue after it: `order` goes in at the back, and the oldest
    comes out, or with `early` the one after it. With an empty queue (no latency) `order` takes effect at once."""
    if not jax.tree.leaves(queue):
        return order, ()
    line = jax.tree.map(lambda leaf, new: jnp.concatenate([leaf, jnp.asarray(new)[None]]), queue, order)
    out = jax.tree.map(lambda leaf: jnp.where(early, leaf[1], leaf[0]), line)
    return out, jax.tree.map(lambda leaf: leaf[1:], line)


class _Walls(NamedTuple):
    """The arrays of a hull field that a tick reads, on the device: inputs of the compiled step, so that it holds no
    copy of the map and maps of one shape share it."""

    floors: Any
    free: Any
    origin: Any
    # The grid that a hull moves against (`HullField.passage`): floors, free, origin.
    passage: tuple[Any, Any, Any]
    gates: Any
    # `sightfield.grid_of`, None for a field that comes without one.
    sight: tuple[Any, Any] | None

    def sight_grid(self) -> tuple[Any, Any]:
        if self.sight is None:
            raise SightFieldError("this hull field has no sight field: build it with hullfield.build_field")
        return self.sight


def _walls_of(field: HullField) -> _Walls:
    """The arrays that `mapgen.sim.jaxbatch` holds too, so a map has one copy of each."""
    own = map_arrays(field, "hull", hull_grid_of)
    return _Walls(
        *own,
        passage=map_arrays(field, "passage", _passage_of)
        if any(f.passage is not None for f in fields_with(field))
        else own,
        gates=map_arrays(field, "gates", lambda field: jax.tree.map(jnp.asarray, field.gates), _gates_of_all),
        sight=None if field.sight is None else map_arrays(field, "sight", grid_of),
    )


def _passage_of(field: HullField) -> tuple[Any, Any, Any]:
    return hull_grid_of(field if field.passage is None else field.passage)


def _gates_of_all(fields: Sequence[HullField]) -> list[Any]:
    return [jax.tree.map(jnp.asarray, gates) for gates in gates_of_one_size([f.gates for f in fields])]


def own_rays(
    field: HullField | _Walls | None,
    kept: Any,
    age: Any,
    position: Any,
    *,
    refresh: int = ray_ring.REFRESH,
    step: float = DEFAULT_RAY_STEP,
    crouch: bool = False,
) -> jax.Array:
    """The ray rings (`mapgen.sim.rays`: distance, floor and crouch gain of each ray, by world direction) of bots at
    `position` (P x 3) on `field` after this decision, from the rings `kept` (P x N x 3) of the last one. As in level
    0's own environment, a decision casts one of the `refresh` parts of the ring, and the first one of a life (`age`,
    P: the decisions since its start) the whole ring. Without a field the ring reads open space (full distance, level
    floor), as level 0 does on a map with no hull field. The ring samples every `step` units and walks the crouched
    hull too with `crouch`, as level 0's `ray_step` and `ray_crouch`. `mapgen.sim.rays.turned` gives the input."""
    kept = jnp.asarray(kept, jnp.float32)
    count = kept.shape[-2]
    if field is None or count == 0:
        return jnp.zeros_like(kept).at[..., 0].set(1.0)
    grid = field[:3] if isinstance(field, _Walls) else hull_grid_of(field)
    reach, heights = ray_ring.reach_samples(step), ray_ring.stance_heights(crouch)
    offsets = ray_ring.stride(count, refresh)

    def cast(slots_of: Callable[[Any], Any], rings: Any) -> Any:
        def one(ring: Any, at: Any, decision: Any) -> Any:
            runs = (ring[:, 0], ring[:, 1], ring[:, 2])
            new = ray_ring.recast(runs, grid, at, slots_of(decision), reach=reach, heights=heights)
            return jnp.stack(new, axis=-1)

        return jax.vmap(one)(rings, position, age)

    rings = cast(lambda decision: ray_ring.due(offsets, refresh, decision), kept)
    # A loop of at most one pass, not a choice: `vmap`ped over the rounds, a choice would cast the whole ring in every
    # tick, and the loop does it only in a tick in which a life starts.
    new = age == 0

    def whole(state: tuple[Any, Any]) -> tuple[Any, Any]:
        full = cast(lambda decision: jnp.arange(count), state[1])
        return jnp.bool_(False), jnp.where(new[:, None, None], full, state[1])

    _, rings = jax.lax.while_loop(lambda state: state[0], whole, (new.any(), rings))
    return rings


def learned_intents(action: Any, own: Level0Input, order: Order) -> IntentArrays:
    """One bot's intents from a network output `action` under `order`: the move, the view change, fire, use, the
    primitive (a peek about the order's primitive point), its side and, when the action has their columns, slide,
    lean and the launcher switch, decoded as the level-0 trainer decodes them
    (`mapgen.sim.level0io.action_intents`). The order's speed, stance, fire mode, aim target, primitive hold, reload,
    throw and pickup pass through (`level0order.gait_fields`): level 0 has no output for them."""
    decoded = jax.tree.map(
        lambda leaf: leaf[0],
        action_intents(
            jnp.asarray(own.position)[None],
            jnp.asarray(action)[None],
            lambda: jnp.asarray(order.primitive_point)[None],
            walks=may_walk(order)[None],
        ),
    )
    taken = {
        name: getattr(decoded, name)
        for name in (
            "has_move_point",
            "move_point",
            "view_change",
            "fire",
            "use",
            "primitive",
            "primitive_point",
            "primitive_side",
            "slide",
            "lean",
            "switch",
            "breath",
        )
        # An action without the switch column decodes it as None, and the order's stays.
        if getattr(decoded, name) is not None
    }
    return to_intents(order)._replace(move_to=jnp.int32(-1), **taken)


def learned_level0(apply: Callable[[Any, Level0Input, Order], jax.Array]) -> Level0:
    """A level 0 whose network `apply(params, own, order)` gives the level-0 trainer's action (a network builds its
    input with `level0_features`), decoded by `learned_intents`. Its carry is the last output, so a network may read
    what it chose before."""

    def level0(params: Any, carry: Any, own: Level0Input, order: Order) -> tuple[IntentArrays, Any]:
        del carry
        action = apply(params, own, order)
        return learned_intents(action, own, order), action

    return level0


def learned_carry(width: int) -> jax.Array:
    """The carry of a learned level 0 with `width` outputs before its first step: no output yet."""
    return jnp.zeros(width, jnp.float32)


def learner_input(
    motors: MotorState,
    velocity: Any,
    rays: Any,
    now: Any,
    *,
    ammo_estimate: Any,
    reloading: Any,
    round_by_round: Any,
    throw_point: Any,
    draw_seconds: Any,
    picked_kind: Any = None,
    own_weapon: Any = None,
    own_armour: Any = None,
    own_weight: Any = None,
    fire_mode: Any = None,
    habit: Mapping[str, Any] | None = None,
) -> Level0Input:
    """The `Level0Input` of a batch of learners from their motors (place, view, stance, sprint time and weapon
    raise), their velocity, their ray rings, the time `now` and their gun. The stance is `level0env.is_crouched`, the
    rule level 0's own environment reads. A draw time of 0 (not measured) reads `DRAW_SECONDS`. `picked_kind` is the
    kind of the item each bot's use took at the last tick (None with no drops). `habit` holds each bot's habits by name
    (None: all 1), which its input gives with its motor's knobs. The lookahead says the order has no
    further point; the hook sets it from the order (`Level0Hook._lookaheads`)."""
    batch = motors.position.shape[:-1]
    now = jnp.broadcast_to(jnp.asarray(now, jnp.float32), batch)
    ready = jnp.ones(batch, jnp.bool_) if motors.weapon_ready_at is None else motors.weapon_ready_at <= now
    draw = jnp.asarray(draw_seconds, jnp.float32)
    return Level0Input(
        position=motors.position,
        view=jnp.stack([motors.yaw, motors.pitch], axis=-1),
        velocity=velocity,
        crouched=jnp.broadcast_to(is_crouched(motors), batch),
        prone=jnp.broadcast_to(is_prone(motors), batch),
        ammo_estimate=ammo_estimate,
        reloading=reloading,
        weapon_ready=ready,
        rays=rays,
        now=now,
        sprint_time=motors.sprint_time,
        round_by_round=round_by_round,
        throw_point=jnp.asarray(throw_point, jnp.float32),
        draw_seconds=jnp.where(draw > 0, draw, jnp.float32(DRAW_SECONDS)),
        picked_kind=picked_kind,
        own_weapon=own_weapon,
        own_armour=own_armour,
        own_weight=own_weight,
        bipod_down=None if motors.bipod_stance is None else motors.bipod_stance >= 0,
        sights=motors.sights,
        gun_off=None if motors.gun is None else motors.gun.off,
        breath=None if motors.gun is None else gunaim.breath_seen(motors.gun),
        fire_mode=fire_mode,
        skill=skill_input(motors, habit or {}),
        lookahead=lookahead_input(motors.position, motors.position, jnp.zeros(batch, jnp.bool_)),
    )


def _order_of(intents: IntentArrays, pickup: tuple[Any, Any, Any] | None = None) -> Order:
    """The order of one bot from the intents level 1 gave it: a hold of 0 without a primitive, and no pickup unless
    `pickup` (the bot's `has_pickup`, `pickup_point` and `pickup_kind` leaves) gives one. With `pickup` given the
    order carries a `pickup_kind` leaf (-1 with no pickup); without, it has none. The order always carries a
    `move_next` leaf (-1 when level 1 names no area after `move_to`), a `switch_to` leaf (-1 when level 1 asks
    for no other gun), a `bipod`, a `detonate`, a `plant`, a `take_back` and a `prone` leaf (false when level 1
    asks none), and a `fire_mode` leaf (the weapon's own when level 1 names none)."""
    has, point, kind = pickup if pickup is not None else (jnp.bool_(False), jnp.zeros(3, jnp.float32), None)
    after = jnp.int32(-1) if intents.move_next is None else jnp.asarray(intents.move_next, jnp.int32)
    switch = (
        jnp.full(jnp.shape(intents.fire), -1, jnp.int32)
        if intents.switch_to is None
        else jnp.asarray(intents.switch_to, jnp.int32)
    )
    bipod_down = (
        jnp.zeros(jnp.shape(intents.fire), jnp.bool_)
        if intents.bipod is None
        else jnp.asarray(intents.bipod, jnp.bool_)
    )
    none = jnp.zeros(jnp.shape(intents.fire), jnp.bool_)
    charge = {
        name: none if getattr(intents, name) is None else jnp.asarray(getattr(intents, name), jnp.bool_)
        for name in ("detonate", "plant", "take_back")
    }
    lies = (
        jnp.zeros(jnp.shape(intents.fire), jnp.bool_)
        if intents.prone is None
        else jnp.asarray(intents.prone, jnp.bool_)
    )
    mode = jnp.int32(FIRE_WEAPON) if intents.fire_mode is None else jnp.asarray(intents.fire_mode, jnp.int32)
    order = order_from_intents(
        intents._replace(
            urgency=None,
            move_next=after,
            switch_to=switch,
            bipod=bipod_down,
            fire_mode=mode,
            prone=lies,
            **charge,
        ),
        primitive_hold=jnp.where(
            intents.primitive == NO_PRIMITIVE,
            jnp.float32(0.0),
            jnp.float32(PEEK_HOLD if intents.primitive_hold is None else intents.primitive_hold),
        ),
        has_pickup=jnp.asarray(has, jnp.bool_),
        pickup_point=jnp.asarray(point, jnp.float32),
        pickup_status=jnp.int32(PICKUP_NONE),
    )
    return order if kind is None else order._replace(pickup_kind=jnp.asarray(kind, jnp.int32))


# How near (units) to an area a bot in the air is over it, on a map without a hull field.
ON_AREA: Final = 0.05
# How far (units) beside the line of a jump link a bot may run at it.
LINED_UP: Final = 8.0
# From how near (units) to the take-off it runs upright: a sprint ends and a crouched bot stands up on the way.
RUN_UP: Final = 128.0
# Over a link that needs the speed (`JumpEdge.run_up`) a bot takes off at this speed or faster along the line (units a
# second). It runs at the edge only from where it still reaches that speed: `RUN_GAIN` is what it gains at the least
# (units a second a second; the ground motion gives 380 near the run speed and more below it). It starts that run
# with no more than `RUN_ASIDE` across the line.
TAKE_OFF_PACE: Final = 160.0
RUN_GAIN: Final = 320.0
RUN_ASIDE: Final = 40.0
# The leaves of the hook's state that hold level 1's pickup orders (`Level0Hook(pickups=True)`): R x L has, R x L x 3
# point and R x L kind (a `mapgen.sim.jaxdrops` item kind).
PICKUP_HAS: Final = "pickup.has"
PICKUP_POINT: Final = "pickup.point"
PICKUP_KIND: Final = "pickup.kind"
# The weapon whose kit weight a bot with no named weapon carries: the one level 0 trains with.
DEFAULT_WEAPON: Final = "weapon_m4a1"
PICKUP_LEAVES: Final = (PICKUP_HAS, PICKUP_POINT, PICKUP_KIND)


class Level0Switches(NamedTuple):
    """The switches of level 0's own environment (`mapgen.sim.level0env.Level0Config`) a level 0 was trained with,
    which its motor keeps under level 1: `lean` (the Q and E keys; a leaning bot's rounds start from its leaned shot
    start), `crouch` (the eye follows the stance, and the bot has the stance rules of the motor: the room to stand up,
    the waits and the speeds of prone; on unless a test takes it away) and `weapon_lowering` (a sprint, a slide or a
    wall within `weapon_reach` of the eye lowers the weapon, which then fires no round) and `ladders`
    (`ladder_training`: the network reads the next link of the order's route, `level0io.next_link_input`).
    `launcher` (`launcher_mix`): the network reads whether its launcher is out and whether a switch is under way.
    `loadout_guns` is the gun mode (`off`, `aim`, `full`) of a network trained with `episode_loadout`, which reads its
    own weapon's stat vector (`level0loadout.weapon_vectors`, with the bursts columns when `loadout_bursts`); None when
    it reads none. `loadout_drawn`: it was trained with drawn guns (`weapon_draw`), so it reads the vector of a drawn
    gun (`level0weapons.own_vector`), which also has the rack time and the pellets.
    `own_armour` and `own_weight`: the network reads the armour class it wears and the weight it carries.
    `gun_aim`: its gun points beside its view (`mapgen.sim.gunaim`)."""

    lean: bool = False
    crouch: bool = True
    weapon_lowering: bool = False
    weapon_reach: float = 0.0
    ladders: bool = False
    loadout_guns: str | None = None
    loadout_bursts: bool = False
    own_armour: bool = False
    own_weight: bool = False
    loadout_drawn: bool = False
    launcher: bool = False
    gun_aim: bool = False


def _with_weight(weights: Sequence[float], motors: MotorState) -> MotorState:
    """One round's motors, at rest, for bots that carry `weights`: their motion curves
    (`mapgen.sim.weightmotion.curves_at`) and full stamina bars."""
    curves = jnp.asarray([weightmotion.curves_at(w) for w in weights], jnp.float32)
    motors = with_stamina(motors, np.asarray(weights))
    return motors._replace(walk=weightmotion.at_rest(RUN_SPEED, curves.shape[0]), motion=curves)


def _of_kit(core: State, players: Any, motors: MotorState, new_life: Any) -> MotorState:
    """The motors of `players` with what the weight of their drawn kit gives them (`mapgen.sim.jaxkits`): how they speed
    up and stop, and the stamina bar, which is full at the start of a life. Without drawn kits, `motors`."""
    if "kit_motion" not in core:
        return motors
    full = stamina.stamina_max(core["kit_weight"][players])
    left = jnp.where(new_life, full, motors.stamina)
    return motors._replace(motion=core["kit_motion"][players], stamina=left, stamina_max=full)


def gun_vectors(catalogue: Sequence[str | DrawnGun], guns: str, bursts: bool, drawn: bool = False) -> np.ndarray:
    """The stat vector that a learner reads of each gun of `catalogue` while it holds it (a weapon of the class kits, or
    a drawn gun with its upgrades): the row that level 0's training draws for the weapon's ammunition
    (`level0loadout.weapon_vectors`), else the gun's own row of the stat table, with the same columns played. With
    `drawn` it is the vector of the same gun drawn by an episode with every factor 1 (`level0weapons.own_vector`).
    A knife shows what it is, how far it reaches and what a swing takes besides."""
    from mapgen.sim import level0draw, level0loadout, level0weapons, weapon_stats  # noqa: PLC0415

    ammo = level0loadout.ammo_types()
    columns = level0loadout.played_columns(guns, drawn=drawn, bursts=bursts)
    forms = zip(level0weapons.catalogue_weapons(), level0weapons.catalogue_upgrades(), strict=True) if drawn else ()
    pool = {form: row for row, form in enumerate(forms)}
    ones = jnp.ones(len(level0draw.FACTOR_NAMES), jnp.float32)
    played = np.isin(np.asarray(list(weapon_stats.LAYOUT)), columns)
    knife = np.isin(np.asarray(list(weapon_stats.LAYOUT)), weapon_stats.MELEE_COLUMNS)
    rows: dict[str | DrawnGun, np.ndarray] = {}
    for gun in dict.fromkeys(catalogue):
        form = (gun, ()) if isinstance(gun, str) else (gun.weapon, tuple(gun.upgrades))
        if form in pool:
            own = level0weapons.own_vector(jnp.int32(pool[form]), ones, columns, level0loadout.ARMOUR_ITEMS)
            rows[gun] = np.asarray(own, np.float32)
        elif isinstance(gun, str) and gun in ammo and not drawn:
            rows[gun] = level0loadout.weapon_vectors(gun, None, guns, bursts)[ammo.index(gun)]
        else:
            vector = _stat_vector(gun)
            swings = vector[list(weapon_stats.LAYOUT).index("class_melee")] > 0.0
            rows[gun] = np.where(played | (knife & swings), vector, 0.0).astype(np.float32)
    return np.stack([rows[gun] for gun in catalogue])


def _aim_of_launcher(row: str) -> gunaim.GunAimTable:
    """Where the launcher of table `row` points beside the view: one under the barrel is a weapon of its own too."""
    weapon, *upgrades = row.split("+")
    # As device arrays: an input of the loop. Its values come from the server's settings.
    table: gunaim.GunAimTable = jax.tree.map(jnp.asarray, gunaim.table_of(weapon, upgrades))
    return table


def _launcher_vector(row: str, guns: str, bursts: bool) -> jax.Array:
    """The stat vector that a learner reads with the launcher of table `row` in its hands, as in its training."""
    from mapgen.sim import level0guns, level0loadout, level0weapons  # noqa: PLC0415

    played = level0loadout.played_columns(guns, drawn=True, bursts=bursts)
    # A smoke round takes no health.
    damage = 0.0 if acts_as(load_table()[row]) == "smoke" else level0guns.blast_damage(row)
    return jnp.asarray(level0weapons.launcher_vector(damage, played))


@cache
def _stat_vector(gun: str | DrawnGun) -> np.ndarray:
    """The whole stat vector of a gun, all 0 for an empty hand. Every batch deals the same guns, so it is kept."""
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    doc = weapon_stats.load()
    name, upgrades = (gun, ()) if isinstance(gun, str) else (gun.weapon, gun.upgrades)
    return weapon_stats.vector(doc, name, upgrades) if name in doc["weapons"] else np.zeros(len(weapon_stats.LAYOUT))


@cache
def _recoil_of(gun: str | DrawnGun) -> level0recoil.RecoilTable:
    """The recoil of one gun, on the host. An empty hand gets that of a gun, which never plays."""
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    if isinstance(gun, str) and gun in GUNS and gun in cast("dict[str, Any]", kit_values.load()["weapons"]):
        return jax.device_get(level0recoil.table_of(gun, cycle=GUNS[gun].cycle))
    doc = weapon_stats.load()
    name, upgrades = (gun, ()) if isinstance(gun, str) else (gun.weapon, gun.upgrades)
    if name not in doc["weapons"]:
        name, upgrades = min(doc["weapons"]), ()
    if doc["weapons"][name]["class"] == MELEE_CLASS:
        # A swing has no kick, no punch and no cone.
        return jax.tree.map(np.zeros_like, _recoil_of(min(GUNS)))
    configured = weapon_stats.configure(doc, name, upgrades)
    values = {k: {"value": v} for k, v in weapon_stats.fitted_values(doc, configured).items()}
    cycle = weapon_stats.gun(doc, configured).cycle
    return jax.device_get(level0recoil.table_of(name, {"weapons": {name: values}}, cycle=cycle, upgrades=upgrades))


def gun_recoils(catalogue: Sequence[str | DrawnGun], gun_aim: bool = False) -> level0recoil.RecoilTable:
    """The recoil of each gun of `catalogue`, one row each, and with `gun_aim` where it points beside the view. An empty
    hand fires nothing, so its row never plays."""

    def rows(tables: list[Any]) -> Any:
        return jax.tree.map(lambda *leaves: jnp.asarray(np.stack(leaves)), *tables)

    recoils: level0recoil.RecoilTable = rows([_recoil_of(gun) for gun in catalogue])
    if not gun_aim:
        return recoils
    names = [(gun, ()) if isinstance(gun, str) else (gun.weapon, gun.upgrades) for gun in catalogue]
    return recoils._replace(aim=rows([gunaim.table_of(*name) for name in names]))


def armour_class_of(factors: Any) -> jax.Array:
    """The one-hot (bots x `level0loadout.ARMOUR_CLASSES`) of the armour each bot wears, from its damage factor for each
    hit group (bots x `bullet_damage.HIT_GROUPS`): the class with the nearest factors."""
    from mapgen.sim import level0loadout  # noqa: PLC0415

    classes = jnp.asarray(
        [[group_factor(item, g) for g in HIT_GROUPS] for item in level0loadout.ARMOUR_ITEMS], jnp.float32
    )
    nearest = jnp.abs(factors[:, None] - classes[None]).sum(axis=-1).argmin(axis=-1)
    return jax.nn.one_hot(nearest, len(classes), dtype=jnp.float32)


@cache
def _switch_of(gun: str | DrawnGun) -> tuple[float, float]:
    """The seconds that putting one gun of a catalogue away takes, and those of its draw. The first is the draw time
    where it is not measured, as in `mapgen.sim.jaxguns.switch_seconds`. An empty hand takes none."""
    from mapgen.sim import weapon_stats  # noqa: PLC0415

    doc = weapon_stats.load()
    name, upgrades = (gun, ()) if isinstance(gun, str) else (gun.weapon, gun.upgrades)
    if name not in doc["weapons"]:
        return 0.0, 0.0
    played = weapon_stats.gun(doc, weapon_stats.configure(doc, name, upgrades))
    holster = played.draw if played.holster is None else played.holster
    return float(holster or 0.0), float(played.draw or DRAW_SECONDS)


def gun_down(moved: MotorState, now: Any) -> tuple[Any, Any]:
    """Whether the gun is down before a wall, and whether it is in a sprint or a slide: the two ways that others hear.
    A crawl and a change of stance lower it without a sound (`CINSWeapon::ItemPostFrame`)."""
    # Down now, and not on its way up.
    down = moved.weapon_ready_at > now + jnp.float32(TICK + RAISE_SECONDS) - SLACK
    runs = (moved.sprint_time > 0.0) | still_slides(moved, now)
    return moved.wall_blocked, down & ~moved.wall_blocked & runs


class Level0Hook:
    """A JAX hook that wraps `policies` and plays `level0` (a frozen level 0: `(carry, input, order) -> (intents,
    carry)`) for the players of `team` (one team, or several that share the level 0) through the motor, and the
    scripted level 0 for the players of `scripted_teams`: each goes to the next area of the walk its policy chose
    (`route_intents`). With `level0` None no team is learned. Enemies block each other as the engine's players do
    (`hullfield.players_move`).

    `carry` is one bot's carry before the first step; `latency` the level-0 steps a learner's order waits on average
    (`latency_steps`, `waits_less`); `knobs` the level-0 knobs of each agent of the batch, by agent index (reaction,
    aim spread, tracking lag and turn rate of its motor); `rays` the slots of the ray ring in the input, cast on
    `field` (the hull field of the map; without one the ring reads open space, see `own_rays`). `switches` are the
    switches of level 0's own environment it was trained with (`Level0Switches`): its motor leans, has an eye that
    follows its stance and lowers its weapon as there; `slides` lets its slide intent through (the stage's `slide`
    feature); `ray_refresh`, `ray_step` and `ray_crouch` are the ring settings of level 0's environment.
    `gun_catalogue` names the gun of each row of the engagement's catalogue (`mapgen.sim.jaxbatch.JaxEngagement`),
    the agents' own guns first: the recoil and the weapon input of a learner are those of the gun in its hand
    (``gun_row`` of the core state), also after a switch or a pickup."""

    def __init__(
        self,
        policies: JaxPolicies,
        team: int | Sequence[int],
        level0: Callable[[Any, Level0Input, Order], tuple[IntentArrays, Any]] | None,
        carry: Any,
        *,
        scripted_teams: Sequence[int] = (),
        latency: float,
        knobs: Sequence[Level0Knobs] = (),
        rays: int = 0,
        field: HullField | None = None,
        switches: Level0Switches | None = None,
        slides: bool = False,
        jumps: bool = False,
        jump_orders: bool = False,
        ray_step: float = DEFAULT_RAY_STEP,
        ray_crouch: bool = False,
        ray_refresh: int = ray_ring.REFRESH,
        pickups: bool = False,
        gun_catalogue: Sequence[str | DrawnGun] = (),
        sights: bool = False,
        launcher: str | None = None,
    ) -> None:
        # The launcher that the learners play themselves (`mapgen.sim.level0launcher`), a row of the launcher table.
        self.launcher: level0launcher.Times | None = None
        self.launcher_vector: Any = None
        if launcher is not None and level0 is not None and switches is not None and switches.launcher:
            self.launcher = level0launcher.times_of(launcher)
            self._kit_times = level0launcher.kit_times()
            self._holsters, self._draws = once(
                gun_catalogue,
                "holsters",
                lambda: tuple(
                    jnp.asarray(column, jnp.float32)
                    for column in zip(*([_switch_of(gun) for gun in gun_catalogue] or [(0.0, 0.0)]), strict=True)
                ),
            )
            if switches.loadout_guns is not None:
                columns = switches.loadout_guns, switches.loadout_bursts
                self.launcher_vector = _launcher_vector(launcher, *columns)
                self._kit_vectors = jnp.stack([_launcher_vector(row, *columns) for row in KIT_LAUNCHERS])
        self._launcher_row = launcher
        self.pickups = pickups
        self.sights = sights
        self.gun_catalogue = tuple(gun_catalogue)
        self.gun_vectors: Any = None
        # What a bot with the kit of each gun carries (`weightmotion.weight_input`), when level 0 reads its own weight.
        self.gun_weights: Any = None
        if switches is not None and switches.own_weight:
            if not gun_catalogue:
                raise ValueError("level 0 reads its own weight, so it needs the gun catalogue")

            def weights() -> Any:
                kit = kit_values.load()
                carried = [kit_values.carried_weight(kit, w if isinstance(w, str) else w.weapon) for w in gun_catalogue]
                return jnp.asarray(carried, jnp.float32) / weightmotion.MAX_WEIGHT

            self.gun_weights = once(gun_catalogue, "carried", weights)
        # The recoil of each gun (`mapgen.sim.level0recoil`): a learner fires the rounds of the gun in its hand, and the
        # engagement's count of them kicks its view, as in level 0's own environment. A learner stands for a puppet, so
        # its aim punch turns no bullet and the engagement's `aim_punch` stays 0.
        self.recoil_tables: Any = None
        # Whether the guns of the learners point beside their views.
        self._gun_aim = level0 is not None and bool(gun_catalogue) and switches is not None and switches.gun_aim
        self._launcher_aim = None if launcher is None or not self._gun_aim else _aim_of_launcher(launcher)
        if self._launcher_aim is not None:
            of_kits = map(_aim_of_launcher, KIT_LAUNCHERS)
            self._kit_launcher_aim = jax.tree.map(lambda *rows: jnp.stack(rows), *of_kits)
        self._stock_mates: Any = None
        if level0 is not None and gun_catalogue:
            self.recoil_tables = once(
                gun_catalogue, f"recoils {self._gun_aim}", lambda: gun_recoils(gun_catalogue, self._gun_aim)
            )
        if switches is not None and switches.loadout_guns is not None:
            if not gun_catalogue:
                raise ValueError("level 0 reads the stat vector of its own weapon, so it needs the gun catalogue")
            read = (switches.loadout_guns, switches.loadout_bursts, switches.loadout_drawn)
            self.gun_vectors = once(
                gun_catalogue, f"vectors {read}", lambda: jnp.asarray(gun_vectors(gun_catalogue, *read))
            )
        self.policies, self.level0 = policies, level0
        # The teams a learned level 0 plays, in the order of the learners' rows (each team's by agent index).
        teams = (team,) if isinstance(team, int) else tuple(team)
        self.learned_teams: tuple[int, ...] = teams if level0 is not None else ()
        self.carry, self.latency, self.knobs, self.rays = carry, latency, tuple(knobs), rays
        self._field: HullField | None = None
        self._walls: _Walls | None = None
        self.field = field
        self.switches, self.slides = switches or Level0Switches(), slides
        # Whether every bot can jump, and whether the learners' jumps are ordered as the scripted bots' are: the
        # scripted level 0 presses no key by its own choice, a learned one does.
        self.jumping, self.jump_orders = jumps, jump_orders
        self.ray_step, self.ray_crouch, self.ray_refresh = ray_step, ray_crouch, ray_refresh
        if rays % ray_refresh:
            raise ValueError(f"a ring of {rays} rays does not divide into {ray_refresh} parts")
        self.scripted_teams = tuple(sorted(set(scripted_teams) - set(self.learned_teams)))

    def _weights(self, players: int) -> list[float]:
        """The weight each bot carries, as in level 0's own environment. The catalogue starts with the weapon of each
        agent. A drawn kit brings its own weight (`_of_kit`)."""
        kit = kit_values.load()
        named = [self.gun_catalogue[int(i)] for i in self._players[: self._learners]] if self.gun_catalogue else []
        carried = [w if isinstance(w, str) else w.weapon for w in named]
        carried += [DEFAULT_WEAPON] * (players - len(carried))
        return [kit_values.carried_weight(kit, w) for w in carried]

    def _own_armour(self, core: State) -> Any:
        """The one-hot of the armour class each learner wears in this life (`armour_class_of`), read off the factors
        that scale the rounds it takes: those of its drawn kit, else of its class. The first class (none) where no
        bot wears armour. None when level 0 does not read it."""
        if not self.switches.own_armour:
            return None
        worn = core.get("kit_armour", core.get("worn_armour"))
        if worn is None:
            return jnp.zeros((self._learners, OWN_ARMOUR_FEATURES), jnp.float32).at[:, 0].set(1.0)
        return armour_class_of(worn[self._players[: self._learners]])

    def _own_weight(self, core: State) -> Any:
        """The weight each learner carries over the heaviest: that of its drawn kit in this life, else of the kit of its
        own gun. None when level 0 does not read it."""
        if self.gun_weights is None:
            return None
        learners = self._players[: self._learners]
        held = core["kit_weight"] / weightmotion.MAX_WEIGHT if "kit_weight" in core else self.gun_weights
        return held[learners][:, None]

    def _learner_agents(self, batch: JaxBatch) -> np.ndarray[Any, Any]:
        """The agents a learned level 0 plays, one team after the other, and each team's rows (`team_rows`)."""
        agents = [np.flatnonzero(batch.team == team) for team in self.learned_teams]
        ends = np.cumsum([0, *(len(team) for team in agents)])
        self.team_rows = {t: slice(int(a), int(b)) for t, a, b in zip(self.learned_teams, ends, ends[1:], strict=False)}
        return np.concatenate([np.zeros(0, np.int64), *agents])

    def setup(self, batch: JaxBatch) -> State:  # noqa: PLR0915
        own = self.policies.setup(batch)
        learners = self._learner_agents(batch)
        scripted = np.flatnonzero(np.isin(batch.team, self.scripted_teams))
        players = np.concatenate([learners, scripted])
        # The learners come first: `_learners` of them, then the scripted bots.
        self._players = jnp.asarray(players, jnp.int32)
        self._learners = len(learners)
        self._teams = jnp.asarray(np.asarray(batch.team)[players], jnp.int32)
        # How many times as fast each learner takes its launcher out (`mapgen.sim.guns.BOT_DRAW_RATE`).
        bots = bot_team(batch.team, batch.sim_map.attacking_team)[learners]
        self._learner_deploy = jnp.asarray(np.where(bots, BOT_DRAW_RATE, 1.0), jnp.float32)
        rounds = batch.alive.shape[0]
        # The bots stand where the batch placed them; from now on the motor moves them.
        batch.state["positions"] = batch.start_positions()
        driven = np.zeros(batch.alive.shape, bool)
        driven[:, players] = True
        batch.state["motor_driven"] = driven
        batch.state["fire_hold"] = np.zeros(batch.alive.shape, bool)
        # The bots that pull the trigger themselves: a learner's gun fires when its level 0 says so, whatever the bot
        # sees. A scripted bot fires at an enemy it has seen for its reaction time, or at a place it was told.
        # The entry is there in every world: the ticks are a compiled loop, which adds no entry.
        triggers = np.zeros(batch.alive.shape, bool)
        triggers[:, learners] = True
        batch.state["own_trigger"] = triggers
        # The aim error (yaw and pitch, degrees) of a bot that turns its own view: it is on its bullets, not on its
        # view.
        batch.state["shot_error"] = np.zeros((*batch.alive.shape, 2), np.float32)
        # A throw cancels the reload under way (`mapgen.sim.jaxguns.gun_tick`).
        batch.state["reload_cancel"] = np.zeros(batch.alive.shape, bool)
        if self.recoil_tables is not None and bool(np.any(np.asarray(self.recoil_tables.has_bipod))):
            # Whose bipod is down, and whose changes in this tick: the gun reads both.
            batch.state.update({name: np.zeros(batch.alive.shape, bool) for name in ("bipod_down", "bipod_changed")})
            # The seconds until the bipod is at rest: a reload asked before that waits.
            batch.state["bipod_left"] = np.zeros(batch.alive.shape, np.float32)
        # The order's fire mode, which the engagement's gun reads (`mapgen.sim.jaxguns.gun_tick`).
        batch.state.update({name: np.zeros(batch.alive.shape, bool) for name in ("fire_burst", "fire_semi")})
        if self.sights:
            # Who holds the aim button, as the engagement's gun reads it: a press ends a round-by-round load.
            batch.state["aim_held"] = np.zeros(batch.alive.shape, bool)
        batch.state["view"] = np.full((*batch.alive.shape, 2), np.nan, np.float32)
        # Where a bot turns that sees no enemy (`JaxBatch._turns`).
        batch.state["turn_point"] = np.zeros((*batch.alive.shape, 3), np.float32)
        batch.state["turn_from"] = np.zeros((*batch.alive.shape, 3), np.float32)
        batch.state["turn_steps"] = np.zeros(batch.alive.shape, bool)
        batch.state.update({name: np.full(batch.alive.shape, -1, np.int32) for name in ("turn_until", "turn_enemy")})
        # The pitch this tick's bullets and blasts set each agent's view punch to (`mapgen.sim.viewpunch`; NaN: none),
        # which the engagement and the explosives write and the learners' next step takes.
        batch.state.update({k: np.full(batch.alive.shape, np.nan, np.float32) for k in ("bullet_punch", "blast_punch")})
        # The way each bot's body faces (degrees), which picks the shape a bullet meets; NaN for a bot no motor drives.
        batch.state["body_yaw"] = np.full(batch.alive.shape, np.nan, np.float32)
        # The stance level 0 carries out, which the bullets read for the learners, and what a bullet hit left of each
        # bot's top speed (`mapgen.sim.speedfactors`), which the engagement sets.
        batch.state.update(
            {name: np.zeros(batch.alive.shape, bool) for name in ("crouched", "prone")},
            slowed=np.ones(batch.alive.shape, np.float32),
        )
        knobs = [self.knobs[i] if i < len(self.knobs) else DEFAULT_KNOBS for i in players]
        positions = np.asarray(batch.state["positions"])[:, players]
        self._stock_mates = self._mates_of_stock_bots(batch, players)
        switches = self.switches
        # A bot carries a bipod state when a learner's own weapon has a bipod.
        bipods = self.recoil_tables is not None and bool(np.any(np.asarray(self.recoil_tables.has_bipod)))
        # One round's motors are built bot by bot; every other round has the same ones at its own places.
        one_round = _with_weight(
            self._weights(len(players)),
            _with_crouch(
                _with_lean(
                    _with_weapon_lowering(
                        jax.tree.map(
                            lambda *xs: jnp.stack(xs),
                            *(motor_state(positions[0, i], knobs=k) for i, k in enumerate(knobs)),
                        ),
                        switches.weapon_lowering,
                    ),
                    switches.lean,
                ),
                switches.crouch,
            ),
        )
        one_round = _with_sights(_with_bipod(one_round, bipods), self.sights)
        if self._gun_aim:
            one_round = one_round._replace(gun=gunaim.initial(one_round.yaw.shape))
        if self.jumping:
            one_round = with_jump(one_round)
        batch.state.update(self._sights_state(batch.alive.shape))
        # What others hear of the motor (`mapgen.sim.soundevents`): how far each leans, and when its slide began.
        batch.state["slid_at"] = np.full(batch.alive.shape, -1.0, np.float32)
        # Whether its gun is down before a wall, or in a sprint or a slide.
        batch.state["gun_walled"] = np.zeros(batch.alive.shape, bool)
        batch.state["gun_sprint"] = np.zeros(batch.alive.shape, bool)
        # Whether it holds its breath.
        batch.state["breath"] = np.zeros(batch.alive.shape, bool)
        if self.switches.lean:
            batch.state["lean"] = np.zeros(batch.alive.shape, np.float32)
        placed_at = jnp.asarray(positions, jnp.float32)
        motors = jax.tree.map(lambda leaf: jnp.broadcast_to(leaf, (rounds, *leaf.shape)), one_round)
        motors = motors._replace(position=placed_at, origin=placed_at, slide_origin=placed_at)
        # Where each agent's rounds start: its position, or a learner's leaned shot start.
        batch.state["shot_from"] = np.asarray(batch.state["positions"]).copy()
        # Where each agent's eye is from where it stands, which the batch's sight looks from (`mapgen.sim.sight`):
        # a bot the motor drives looks from its head, leaned and at its stance's height; any other from a standing
        # eye.
        batch.state["eye_offset"] = np.broadcast_to(
            np.array([0.0, 0.0, STAND_EYE_HEIGHT], np.float32), np.shape(batch.state["positions"])
        ).copy()
        one_queue = order_queue(_idle_order(pickups=self.pickups, sights=self.sights), math.ceil(self.latency))
        if self.jumping:
            # Who is in the air: nobody makes a step there.
            batch.state["airborne"] = np.zeros(batch.alive.shape, bool)
        self._ladders, self._ladder_aims = _ladder_tables(batch)
        self._jumps = _jump_tables(batch) if self.jumping else None
        # On the device, so it is an input of the tick like the ladder tables.
        self._water = jnp.asarray(water.batch_table(batch.sim_map.water))
        # What a respawned bot starts from again: a fresh motor (at its new place), carry and order queue.
        # On the device, so they are inputs of the tick and not constants of its trace.
        learned = self._learners
        self._fresh = jax.tree.map(
            jnp.asarray, (one_round, _stack(self.carry, 1, learned), _stack(one_queue, 1, learned))
        )
        self._fresh_script = jax.tree.map(jnp.asarray, _stack(self._script_queue(), 1, len(players) - learned))
        orders, search = self._pickup_state(rounds, learned, len(players))
        tree = {
            "motor": motors,
            "carry": _stack(self.carry, rounds, learned),
            "queue": _stack(one_queue, rounds, learned),
            # The scripted bots' intents on their way: they wait the learners' order latency too.
            "script_queue": _stack(self._script_queue(), rounds, len(players) - learned),
            "early": waits_less(batch.keys, len(players), self.latency),
            "velocity": np.zeros((rounds, len(players), 3), np.float32),
            # The scripted bots' stuck guards (`mapgen.sim.stuckguard`).
            "guard": jax.tree.map(np.asarray, guard_state(rounds, len(players) - learned)),
            # The ladder each bot is on (an index into the ladder tables' slots, -1 for none) and its steps on it.
            "climb_link": np.full((rounds, len(players)), -1, np.int32),
            "climb_time": np.zeros((rounds, len(players)), np.int32),
            # The downward speed of each bot in the air (units a second, 0 on the ground): level 0's fall.
            "fall_speed": np.zeros((rounds, len(players)), np.float32),
            "view_punch": np.zeros((rounds, learned, 2), np.float32),
            # Each learner's sightings of the target its order names (`level0io.see`), and which agent that is.
            "sighted": np.full((rounds, learned), -1, np.int32),
            "seen_times": np.full((rounds, learned, SIGHTINGS), np.nan, np.float32),
            "seen_points": np.zeros((rounds, learned, SIGHTINGS, 3), np.float32),
            **search,
            **self._drawn_state((rounds, len(players))),
            # The area each learner's last order named (-1: none), and whether the bot stood in it when that began.
            "ordered_to": np.full((rounds, learned), -1, np.int32),
            "stays": np.zeros((rounds, learned), np.bool_),
            **self._launcher_state(batch, rounds, learned),
            # Each learner's ray ring by world direction, and the decisions since its life began (`own_rays`).
            "rays": np.zeros((rounds, learned, self.rays, 3), np.float32),
            "ray_age": np.zeros((rounds, learned), np.int32),
        }
        if self._walls is not None and self._walls.gates is not None:
            # The time from which each door stands open (`mapgen.sim.doors.walk_through`).
            tree["doors"] = np.full((rounds, len(self._walls.gates.opens)), -np.inf, np.float32)
        if self.recoil_tables is not None:
            tree["recoil"] = jax.tree.map(np.asarray, _stack(_one_recoil(), rounds, learned))
            # The key data of the kicks of the rounds that leave in a tick: the view takes them in the next one.
            tree["recoil_key"] = np.zeros((rounds, learned, 2), np.uint32)
        leaves, self._tree = jax.tree_util.tree_flatten(tree)
        self._names = [f"level0.{k}" for k in range(len(leaves))]
        own.update({f"level0.{k}": np.asarray(leaf) for k, leaf in enumerate(leaves)} | orders)
        return own

    def _first_view(self, batch: JaxBatch, positions: Any, alive: Any, spawn_yaw: Any) -> Any:
        """P: the yaw (degrees) each bot starts a life with: the one that its spawn point faces. Where that is not known
        (a training region, a map cut for a test), a scripted bot looks to the side of its living enemies. A learner
        gets no such hint: it looks along x."""
        enemies = batch._enemies[self._players] & alive
        count = enemies.sum(axis=-1)
        middle = (enemies[..., None] * positions[None]).sum(axis=1) / jnp.maximum(count, 1)[:, None]
        yaw = jnp.degrees(positions_to(jnp, positions[self._players], middle))
        yaw = jnp.where((jnp.arange(count.shape[0]) >= self._learners) & (count > 0), yaw, 0.0)
        return jnp.where(jnp.isfinite(spawn_yaw), spawn_yaw, yaw).astype(jnp.float32)

    def _pickup_state(self, rounds: int, learned: int, bots: int) -> tuple[State, dict[str, Any]]:
        """The leaves of level 1's pickup orders (set by the host, only read here), and the state of the scripted bots'
        search. The learners have the orders, and with none (level 2) the scripted bots."""
        if not self.pickups:
            return {}, {}
        ordered = learned or bots
        orders = {
            PICKUP_HAS: np.zeros((rounds, ordered), bool),
            PICKUP_POINT: np.zeros((rounds, ordered, 3), np.float32),
            PICKUP_KIND: np.full((rounds, ordered), -1, np.int32),
        }
        search = _Search(
            np.full((rounds, ordered), PICKUP_NONE, np.int32),
            np.zeros((rounds, ordered, 3), np.float32),
            np.full((rounds, ordered), -1.0, np.float32),
        )
        return orders, {} if learned else {"search": search}

    def _launcher_state(self, batch: JaxBatch, rounds: int, learners: int) -> dict[str, Any]:
        """The learners' launchers at the start (none in play: nothing), and in the batch's state the line of each
        agent's launcher round where the agent aims it itself (else not finite)."""
        if self.launcher is None:
            return {}
        batch.state["launch_direction"] = np.full(np.shape(batch.state["positions"]), np.nan, np.float32)
        return {"hands": level0launcher.fresh((rounds, learners))}

    def _script_queue(self) -> Any:
        """One scripted bot's queue of intents on their way before the first step: idle ones."""
        idle = idle_intents(1)._replace(aim_error=jnp.zeros((1, 3), jnp.float32), prone=jnp.zeros(1, jnp.bool_))
        idle = idle._replace(turn_rate=jnp.zeros(1, jnp.float32), aim_path=jnp.zeros((1, HEAD_TICKS, 2), jnp.float32))
        idle = idle._replace(hip=jnp.zeros(1, jnp.bool_))
        return order_queue(jax.tree.map(lambda leaf: leaf[0], idle), math.ceil(self.latency))

    def learners_held(self, own: State, team: int) -> tuple[dict[str, Any], np.ndarray[Any, Any]]:
        """What the hook's state `own` holds of the bodies and level 0 of the learners, for a compiled function: their
        `motor`, the `carry` under the order rules and the `velocity` of the last step, as they are held (every agent),
        and the rows of `team`'s learners in them."""
        # The learners come first among the players, so their rows are the same in all three.
        held = jax.tree.map(lambda name: as_held(own, name), self._learner_tree())
        return held, np.arange(held["velocity"].shape[1])[self.team_rows[team]]

    def bipod_stance(self, own: State, team: int) -> np.ndarray[Any, Any] | None:
        """R x L: the motor's `bipod_stance` of `team`'s learners, on the host; None without bipods."""
        name = self._learner_tree()["motor"].bipod_stance
        return None if name is None else peek(own, name)[:, self.team_rows[team]]

    def _learner_tree(self) -> dict[str, Any]:
        """The names in the hook's state of what `learners_held` gives, in its structure."""
        names = jax.tree_util.tree_unflatten(self._tree, self._names)
        return {k: names[k] for k in ("motor", "velocity", "carry")}

    def read_names(self, team: int) -> list[str]:
        """The entries of the hook's state that the host reads of `team`'s learners after each tick."""
        if self.team_rows.get(team) is None:
            return []
        name = self._learner_tree()["motor"].bipod_stance
        return [] if name is None else [name]

    def pickup_status(self, own: State) -> Any:
        """R x L `pickup_status` (`mapgen.sim.level0order` PICKUP_*) that level 0 keeps in its carry, in the hook's
        state `own`; only for a hook with a carry under the order rules. With no learner, of every scripted bot."""
        names = jax.tree_util.tree_unflatten(self._tree, self._names)
        return as_held(own, names["search" if "search" in names else "carry"].pickup_status)

    @property
    def field(self) -> HullField | None:
        """The hull field of the map; the tick reads its arrays in `_walls`."""
        return self._field

    @field.setter
    def field(self, field: HullField | None) -> None:
        self._field = field
        self._walls = None if field is None else _walls_of(field)

    def inner_owners(self) -> tuple[object, ...]:
        """The policies this hook plays through, whose device arrays are inputs of its tick too."""
        return (self.policies,)

    def trace_key(self) -> Hashable:
        """What the tick reads as Python values. The level 0's params are constants of the trace: only a level 0 with
        the same params (`frozen_level0`) shares a program. The hull field's grids are inputs (`_walls`)."""
        return (
            self.policies.trace_key(),
            self.learned_teams,
            self.scripted_teams,
            self.level0,
            self.field is None,
            self.latency,
            self.rays,
            self.switches,
            self._gun_aim,
            self.slides,
            self.jumping,
            self.jump_orders,
            self.ray_step,
            self.ray_crouch,
            self.ray_refresh,
            self._tree,
            tuple(self._names),
            self.pickups,
            self.recoil_tables is not None,
            self.sights,
            None if self.launcher is None else self._launcher_row,
        )

    def tick(self, batch: JaxBatch, core: State, own: State, *, sight: Any, key: Any, tick: Any) -> tuple[State, State]:  # noqa: PLR0912, PLR0915 - one tick of the bots: each step of their motor and world
        names = self._names
        mine = jax.tree_util.tree_unflatten(self._tree, [own[n] for n in names])
        rest = {k: v for k, v in own.items() if k not in names and k not in PICKUP_LEAVES}
        core, rest = self.policies.tick(batch, core, rest, sight=sight, key=key, tick=tick)
        p, count = self._players, self._learners
        learners = p[:count]
        positions = core["positions"]
        facing = self._first_view(batch, positions, core["alive"], core["spawn_yaw"][p])
        mine = self._renew(mine, core["respawned"][p], positions[p], facing)
        # The first tick of the round: no motor has set a view yet.
        starts = ~jnp.isfinite(core["view"][p, 0])
        mine["motor"] = mine["motor"]._replace(yaw=jnp.where(starts, facing, mine["motor"].yaw))
        present = core["alive"] & ~core["round_over"]
        ahead = core["kick_ahead"]
        if "recoil" in mine:
            mine, ahead = self._recoil(core, mine, present[p], key)
        motors: MotorState = _of_kit(core, p, mine["motor"], starts | core["respawned"][p])
        motors = motors._replace(position=positions[p])
        gone = batch.broken(core)
        now = jnp.asarray(tick, jnp.float32) * jnp.float32(TICK)
        centers = batch._centers
        ids = whole(self.policies._ids, -1)
        intents, carry, queue, move_to = (
            self._route_intents(batch, core, rest, sight, tick),
            mine["carry"],
            mine["queue"],
            None,
        )
        rings = mine["rays"]
        sightings = (mine["sighted"], mine["seen_times"], mine["seen_points"])
        ordered = (mine["ordered_to"], mine["stays"])
        script_queue, hands, launches = mine["script_queue"], mine.get("hands"), None
        if jax.tree.leaves(script_queue):
            asked = intents
            intents, script_queue = jax.vmap(delayed_order)(script_queue, asked, mine["early"][count:])
            # The delay is one of our own runtime. A bot of the game turns, looks and fires in the update that decides
            # it.
            waits = ~jnp.isin(self._teams[count:], jnp.asarray(self.policies._stock_teams, jnp.int32))
            intents = jax.tree.map(
                lambda late, new: jnp.where(waits.reshape(-1, *(1,) * (new.ndim - 1)), late, new), intents, asked
            )
        if count:
            orders, ordered = self._with_move_points(batch, self._orders(rest, own), positions[learners], ordered)
            orders, queue = jax.vmap(delayed_order)(mine["queue"], orders, mine["early"][:count])
            hands, orders, launches = self._hands(core, hands, orders, present[learners], now)
            orders = self._with_charges(batch, core, orders)
            mine_motors = jax.tree.map(lambda leaf: leaf[:count], motors)
            ammo = core["ammo_estimate"][learners] if "ammo_estimate" in core else jnp.zeros(count, jnp.float32)
            measured = core["draw_seconds"][learners] if "draw_seconds" in core else jnp.zeros(count, jnp.float32)
            thrown = (ids[None, :] == orders.throw_area[:, None]) & (orders.throw_area[:, None] >= 0)
            throw_point = jnp.where(
                thrown.any(axis=-1)[:, None], centers[jnp.argmax(thrown, axis=-1)], positions[learners]
            )
            # A hit, a blast, a landing and the aim punch of its own rounds throw the view the bot sees off, not the
            # line of its bullets.
            punch = mine["view_punch"]
            lift = level0recoil.screen_punch(mine["recoil"]) if "recoil" in mine else 0.0
            seen_yaw, seen_pitch = clamp_view(mine_motors.yaw + punch[:, 0], mine_motors.pitch + punch[:, 1] + lift)
            rings = own_rays(
                self._walls,
                rings,
                mine["ray_age"],
                positions[learners],
                refresh=self.ray_refresh,
                step=self.ray_step,
                crouch=self.ray_crouch,
            )
            inputs = learner_input(
                mine_motors,
                mine["velocity"][:count],
                jax.vmap(lambda ring, yaw: ray_ring.turned(ring, yaw, axis=0))(rings, mine_motors.yaw),
                now,
                ammo_estimate=ammo,
                reloading=core["reloading"][learners],
                round_by_round=core["round_by_round"][learners],
                throw_point=throw_point,
                draw_seconds=measured,
                picked_kind=core["picked_kind"][learners] if "picked_kind" in core else None,
                own_weapon=None if self.gun_vectors is None else self.gun_vectors[self._guns_in_hand(core)],
                own_armour=self._own_armour(core),
                own_weight=self._own_weight(core),
                fire_mode=core["mode_seen"][learners] if "mode_seen" in core else None,
                habit=self._habits_of(core, learners),
            )
            inputs = inputs._replace(
                view=jnp.stack([seen_yaw, seen_pitch], axis=-1),
                server=server_input(batch.play_values, jnp.shape(seen_yaw)),
            )
            inputs = self._launcher_inputs(inputs, hands, now, core)
            inputs = self._route_inputs(inputs, batch, positions[learners], orders)
            inputs, sightings = self._sightings(inputs, sightings, core, sight, orders.aim_at, mine_motors.tracking_lag)
            assert self.level0 is not None
            learned, carry = jax.vmap(self.level0)(mine["carry"], inputs, orders)
            learned = self._taught(learned)
            move_to = orders.move_to
            intents = _joined(learned, self._taught(intents))
            if orders.plant is not None and orders.take_back is not None and intents.aim_error is not None:
                errors = _steady_aim(orders, intents.aim_error[:count])
                intents = intents._replace(aim_error=intents.aim_error.at[:count].set(errors))
        else:
            intents = self._taught(intents)
        intents = self._sights_asked(intents)
        core, searched, intents = self._scripted_pickups(core, mine, own, intents, now)
        # The area each bot's route goes to: the learner's order's, the scripted bot's next area.
        scripted_to = intents.move_to[count:]
        move_to = scripted_to if move_to is None else jnp.concatenate([move_to, scripted_to])
        match = (ids[None, :] == intents.move_to[:, None]) & (intents.move_to[:, None] >= 0)
        where = jnp.argmax(match, axis=-1)
        has_walk = match.any(axis=-1)
        walk_to = centers[where]
        intents = self._jump_orders(batch, positions[p], intents, motors)
        guard, intents = self._unstuck(mine, intents, positions[p], walk_to, has_walk, tick)
        if self.jumping and "hands_free_at" in core:
            intents = intents._replace(jump=intents.jump & self._no_throw_runs(core, hands, now))
        intents, walk_to = self._kept_apart(intents, positions, walk_to, has_walk, present, mine["climb_link"] >= 0)
        keys = jax.random.split(jax.random.fold_in(key, MOTOR_STREAM), p.shape[0])
        wall = self._wall_ahead(motors, core["gun_length"][p], batch.breaking, core)
        intents = standing_on_ladder(self._bipod_in_hand(core, intents, hands, now), mine["climb_link"] >= 0)
        surface, over = self._bipod_surface(core, motors, intents)
        motors, drawn, sights_ready = self._sights_ready(core, mine, motors, now)
        intents = held_by_bipod(intents, motors.bipod_stance, surface)
        has_walk = has_walk & (intents.move_to >= 0)
        climbs = mine["climb_link"] >= 0
        slowed = jnp.where(core["respawned"][p], 1.0, core["slowed"][p])
        slows = {
            "reloading": self._reloads(core, hands),
            "slowed": slowed,
            "grounded": climbs | (mine["fall_speed"] == 0.0),
        }
        step = jax.vmap(
            lambda m, i, w, h, k, a, c, s, e, f, b, n, d, t, r, q, slow: motor_step(
                m,
                i,
                now,
                TICK,
                positions,
                present,
                w,
                h,
                k,
                a,
                climbing=c,
                bipod_surface=s,
                bipod_eye=e,
                body_fits=f,
                bipod_seconds=b,
                lean_blocked=n,
                water=d,
                sights_seconds=t,
                sights_ready=r,
                gun_queued=q,
                values=batch.play_values,
                **slow,
            )
        )
        bots = (
            motors,
            intents,
            walk_to,
            has_walk,
            keys,
            wall,
            climbs,
            surface,
            over,
            self._body_fits(batch, motors, gone),
            self._bipod_seconds(core),
            self._lean_blocked(motors, intents),
            water.depth(jnp, self._water, positions[p]),
            core["sights_seconds"][p] if self.sights else None,
            sights_ready,
            core["gun_queue"][p] > 0 if "gun_queue" in core else jnp.zeros(p.shape[0], jnp.bool_),
            slows,
        )
        # The guns of the learners, which turn their own views, point beside them.
        aims = self._aims_in_hand(core, hands, slows)
        if count == p.shape[0]:
            moved = step(*bots[:-1], aims)
        elif intents.view_change is None:
            moved = step(*bots)
        else:
            # The learners turn their own views; the motor turns the scripted bots' views to their targets.
            first, second = (
                jax.tree.map(lambda leaf, at=at: leaf[at], bots) for at in (slice(count), slice(count, None))
            )
            scripted = (second[0], second[1]._replace(view_change=None), *second[2:])
            moved = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), step(*first[:-1], aims), step(*scripted))
        live = present[p]
        target = jnp.where(live[:, None], moved.position, positions[p])
        crouched = _crouched(moved, intents)
        body = jax.vmap(body_stance)(moved, intents.crouch)
        toward = jnp.where(has_walk, where, -1)
        falls = live & (mine["climb_link"] < 0)
        doors = mine.get("doors")
        if doors is not None:
            assert self._walls is not None
            target, doors = walk_through(self._walls.gates, doors, positions[p], target, live, now)
        # The bots that jump in this tick, and those in the air (after a jump or over a ledge).
        up, flies = jnp.zeros_like(falls), jnp.zeros_like(falls)
        if self.jumping:
            up = moved.airborne_jump & ~motors.airborne_jump
            flies = falls & (moved.airborne_jump | (mine["fall_speed"] != 0.0))
        new_position, floors = self._players_move(
            batch, positions[p], target, body, live, toward, mine["fall_speed"], falls, up, flies, gone
        )
        # Level 0's own ladder rules (`climb_on_ladders`): the bot mounts, climbs and leaves a ladder as there.
        climbed, climb_link, climb_time = self._climb(
            batch,
            new_position,
            intents,
            walk_to,
            has_walk,
            move_to,
            body > 0,
            jnp.where(self._views_owned(intents, present), moved.yaw, jnp.nan),
            live,
            mine["climb_link"],
            mine["climb_time"],
        )
        # A bot that walked off a ledge falls over time and pays for the landing, as in level 0's own environment.
        air = None
        if self.jumping:
            head = floors if self._walls is not None else jnp.full(floors.shape, -jnp.inf, jnp.float32)
            air = (flies, self._flight(batch, positions[p], climbed, body, mine["fall_speed"], up, head, gone))
        climbed, fall_speed, landed = self._fall(
            positions[p, 2], floors, climbed, mine, climb_link=climb_link, live=live, air=air
        )
        jumped = moved.airborne_jump
        if self.jumping:
            moved = jumping.flown(moved, fall_speed != 0.0, now + jnp.float32(TICK))
        # A bot that the walls or another bot held back keeps only the speed it made.
        walk = weightmotion.held_back(moved.walk, positions[p], target, climbed, TICK)
        moved = moved._replace(position=climbed, walk=walk)
        slid_at = moved.slide_since
        if self.slides:
            off = (fall_speed != 0.0) | (climb_link >= 0)
            moved, broke = self._slides_met(batch, core, moved, (positions[p], target, climbed), now, off, live)
            core = {**core, **broke}
        # A lowered weapon fires no round, as in level 0's own environment.
        lowered = walled = running = jnp.zeros(p.shape[0], jnp.bool_)
        if moved.weapon_ready_at is not None:
            walled, running = gun_down(moved, now)
            lowered = moved.weapon_ready_at > now + jnp.float32(TICK)
        if moved.bipod_ready_at is not None:
            lowered = lowered | (moved.bipod_ready_at > now + jnp.float32(TICK))
        held = ~intents.fire | lowered | (climb_link >= 0) | self._still_reacts(moved, intents, now, count)
        hold = jnp.zeros(core["alive"].shape, jnp.bool_).at[p].set(held)
        # A scripted bot that fires at a place has no enemy there: it pulls the trigger itself, once it points there.
        told = ~jnp.isnan(self._fire_places(rest, core["alive"].shape[0])[p, 0])
        at_place = live & told & intents.fire & self._points_there(moved, intents)
        shot, head = jax.vmap(leaned_points)(moved)
        head_from = positions.at[p].set(head)
        view = core["view"].at[p].set(jnp.stack([moved.yaw, moved.pitch], axis=-1))
        core = {
            **self._land(core, landed, live, batch.play_values),
            "positions": positions.at[p].set(climbed),
            "climbing": core["climbing"].at[p].set(climb_link >= 0),
            "on_ladder": core["on_ladder"].at[p].set(self._on_ladder(climb_link, climb_time)),
            "shot_from": positions.at[p].set(shot),
            "fire_hold": hold,
            "own_trigger": core["own_trigger"].at[p[count:]].set(at_place[count:]),
            "view": view,
            "kick_ahead": ahead,
            "body_yaw": core["body_yaw"].at[p].set(body_yaw(moved)),
            "shot_error": core["shot_error"].at[p].set(self._shot_error(moved, intents, count)),
            "crouched": core["crouched"].at[p].set(crouched & live),
            "prone": core["prone"].at[p].set((body == STANCES.index("prone")) & live),
            "gun_walled": core["gun_walled"].at[p].set(walled & live),
            "gun_sprint": core["gun_sprint"].at[p].set(running & live),
            "slid_at": core["slid_at"].at[p].set(jnp.where(live, jnp.nan_to_num(slid_at, nan=-1.0), -1.0)),
            **({"lean": core["lean"].at[p].set(jnp.where(live, moved.lean, 0.0))} if self.switches.lean else {}),
            **({"airborne": core["airborne"].at[p].set(fall_speed != 0.0)} if self.jumping else {}),
            "eye_offset": self._eye_offset(positions.at[p].set(climbed), head_from, moved),
            "slowed": core["slowed"]
            .at[p]
            .set(speedfactors.recovered(slowed, live & (climb_link < 0) & (fall_speed == 0.0), TICK)),
        }
        if "bipod_down" in core and moved.bipod_stance is not None:
            down = core["bipod_down"].at[p].set((moved.bipod_stance >= 0) & live)
            core |= {"bipod_down": down, "bipod_changed": down != core["bipod_down"]}
            still = jnp.where(live, moved.bipod_ready_at - (now + jnp.float32(TICK)), 0.0)
            core["bipod_left"] = core["bipod_left"].at[p].set(jnp.maximum(still, 0.0))
        core |= {"sights": core["sights"].at[p].set(jnp.where(live, moved.sights, 0.0))} if self.sights else {}
        if self._gun_aim:
            core |= {"breath": core["breath"].at[p].set(moved.gun.held & live)}
        if "recoil" in mine:
            punch = jnp.where(live[:count], level0recoil.screen_punch(mine["recoil"]), 0.0)
            core |= {"screen_punch": core["screen_punch"].at[learners].set(punch)}
        if count:
            learned_part = jax.tree.map(lambda leaf: leaf[:count], intents)
            core, rest = self._requests(core, rest, learned_part, live[:count], tick)
            pressed = live[:count] & learned_part.fire & ~lowered[:count] & (climb_link[:count] < 0)
            core = self._launch(
                core, hands, launches, pressed, now, None if moved.gun is None else moved.gun.off[:count]
            )
        velocity = jnp.where(live[:, None], (climbed - positions[p]) / TICK, 0.0)
        tree = {
            "motor": moved,
            "carry": carry,
            "queue": queue,
            "script_queue": script_queue,
            "early": mine["early"],
            "velocity": velocity,
            "guard": guard,
            "climb_link": climb_link,
            "climb_time": climb_time,
            "fall_speed": fall_speed,
            "view_punch": self._punched(core, mine, landed[:count], live[:count], key, jumped, up, batch.play_values),
            "sighted": sightings[0],
            "seen_times": sightings[1],
            "seen_points": sightings[2],
            **searched,
            "ordered_to": ordered[0],
            "stays": ordered[1],
            **drawn,
            "rays": rings,
            "ray_age": mine["ray_age"] + 1,
        }
        if "recoil" in mine:
            tree["recoil"] = mine["recoil"]
            core, tree["recoil_key"] = self._kicks(core, moved, velocity, key)
        tree |= {} if hands is None else {"hands": hands}
        if doors is not None:
            tree["doors"] = doors
        leaves = jax.tree_util.tree_leaves(tree)
        out = {**rest, **dict(zip(names, leaves, strict=True))}
        return core, {**out, **{k: own[k] for k in PICKUP_LEAVES if k in own}}

    def _guns_in_hand(self, core: State) -> Any:
        """The catalogue row of the gun in each learner's hand; before an engagement publishes one, its own gun."""
        learners = self._players[: self._learners]
        return core["gun_row"][learners] if "gun_row" in core else learners

    def _recoil_in_hand(self, core: State) -> level0recoil.RecoilTable:
        rows = self._guns_in_hand(core)
        return jax.tree.map(lambda leaf: leaf[rows], self.recoil_tables)

    def _aims_in_hand(self, core: State, hands: Any, slows: dict[str, Any]) -> dict[str, Any]:
        """The learners' rows of `slows`, and with guns that point beside the view what turns them (`motor_step`): the
        table of the gun, or launcher, in each hand and the suppression of its bot."""
        count = self._learners
        mine = jax.tree.map(lambda leaf: leaf[:count], slows)
        if not self._gun_aim:
            return mine
        table = self._recoil_in_hand(core).aim
        if hands is not None and self._launcher_aim is not None:
            held = self._launcher_aim
            if "kit_launcher" in core:
                held = jax.tree.map(lambda rows: rows[hands.launcher], self._kit_launcher_aim)
            table = jax.tree.map(
                lambda own, gun: jnp.where(jnp.reshape(hands.out, (-1,) + (1,) * (gun.ndim - 1)), own, gun),
                held,
                table,
            )
        level = core["suppression"][self._players[:count]] if "suppression" in core else jnp.zeros(count, jnp.float32)
        return {**mine, "gun_table": table, "suppression": level}

    def _beside_view(self, motor: MotorState) -> tuple[Any, Any, Any]:
        """What `gunaim.kicked` and `gunaim.rounds` read of each learner: its gun, its sights and its bipod."""
        count, none = self._learners, jnp.zeros(self._learners, jnp.float32)
        return (
            jax.tree.map(lambda leaf: leaf[:count], motor.gun),
            none if motor.sights is None else motor.sights[:count],
            none > 0.0 if motor.bipod_stance is None else motor.bipod_stance[:count] >= 0,
        )

    def _recoil(self, core: State, mine: dict[str, Any], live: Any, key: Any) -> tuple[dict[str, Any], Any]:
        """The bots' state with the recoil of the rounds the engagement counted last tick, and the turn (A x 2: yaw
        and pitch) that the kick still gives the view before the next rounds leave. As in level 0's own environment,
        the kick turns the view before the learner reads it, and the stance and speed are those of the tick the rounds
        left in. A bot that is not alive fires nothing."""
        count, learners = self._learners, self._players[: self._learners]
        motor: MotorState = mine["motor"]
        back = core["respawned"][learners]
        tables = self._recoil_in_hand(core)
        shots = jnp.where(live[:count] & ~back, core["shots_fired"][learners], 0)
        recoil, kick = jax.vmap(
            lambda table, state, n, k, at, how: level0recoil.after_shots(table, state, n, k, TICK, first=at, **how)
        )(
            tables,
            mine["recoil"],
            shots,
            jax.random.wrap_key_data(mine["recoil_key"]),
            core["shot_offset"][learners],
            self._footing(core, motor, mine["velocity"]),
        )
        yaw, pitch = clamp_view(motor.yaw[:count] + kick[:, 0], motor.pitch[:count] + kick[:, 1])
        motor = motor._replace(yaw=motor.yaw.at[:count].set(yaw), pitch=motor.pitch.at[:count].set(pitch))
        if self._gun_aim:
            gun, up, down = self._beside_view(motor)
            gun = jax.vmap(gunaim.kicked)(tables.aim, gun, kick, up, down)
            motor = motor._replace(gun=jax.tree.map(lambda old, new: old.at[:count].set(new), motor.gun, gun))
        ahead = jax.vmap(level0recoil.kick_before_shot)(tables, recoil)
        return {**mine, "motor": motor, "recoil": recoil}, core["kick_ahead"].at[learners].set(ahead)

    def _footing(self, core: State, motor: MotorState, velocity: Any) -> dict[str, Any]:
        """How each learner stands and moves in the tick in which its rounds leave: what scales their kicks."""
        count, learners = self._learners, self._players[: self._learners]
        how = {
            "crouched": core["crouched"][learners],
            "prone": core["prone"][learners],
            "speed": jnp.linalg.norm(velocity[:count], axis=-1),
        }
        if motor.lean is not None:
            how["lean"] = motor.lean[:count]
        if motor.bipod_stance is not None:
            how["deployed"] = motor.bipod_stance[:count] >= 0
        if motor.sights is not None:
            how["aimed"] = motor.sights[:count]
        if motor.stamina is not None:
            how["spent"] = stamina_spent(motor)[:count]
        if motor.gun is not None:
            how["holds"] = motor.gun.held[:count]
        return how

    def _kicks(self, core: State, motor: MotorState, velocity: Any, key: Any) -> tuple[State, Any]:
        """The core with the turn of each round of this tick by the rounds before it, and the key data of those kicks:
        the bot cannot answer a kick before the next round leaves, as at level 0."""
        count = self._learners
        keys = jax.random.split(jax.random.fold_in(key, RECOIL_STREAM), count)
        kicks = jax.vmap(lambda table, k, how: level0recoil.kick_between(table, k, ROUNDS_PER_STEP, **how))(
            self._recoil_in_hand(core), keys, self._footing(core, motor, velocity)
        )
        if self._gun_aim:
            # The kicks turn the gun more than the view: the first round by what is left of the last one's.
            learners = self._players[:count]
            gun, up, down = self._beside_view(motor)
            turns = kicks + core["kick_ahead"][learners][:, None]
            beside = jax.vmap(gunaim.rounds)(self._recoil_in_hand(core).aim, gun, turns, up, down)
            core = {**core, "shot_error": core["shot_error"].at[learners].add(beside[:, 0] - gun.off)}
            kicks = kicks + beside - beside[:, :1]
        core = {**core, "kick_between": core["kick_between"].at[self._players[:count]].set(kicks)}
        return core, jax.random.key_data(keys)

    def _unstuck(  # noqa: PLR0917 - the pieces of one bot's step
        self, mine: dict[str, Any], intents: IntentArrays, positions: Any, walk_to: Any, has_walk: Any, tick: Any
    ) -> tuple[Any, IntentArrays]:
        """The scripted bots' stuck recovery (`mapgen.sim.stuckguard`), as the plugin's scripted level 0 has it: a bot
        whose wished move reads under the stuck speed for the stuck time walks half ahead and half aside for the
        recovery time, and with `jumping` on it jumps once as that starts. Learners get none. Returns the guards and the
        intents with the recovery's move point."""
        count = self._learners
        goal = jnp.where(intents.has_move_point[:, None], intents.move_point, walk_to)
        has_goal = intents.has_move_point | ((intents.move_to >= 0) & has_walk)
        ahead = (goal - positions)[count:, :2]
        wished = jnp.where(has_goal[count:] & (jnp.hypot(ahead[:, 0], ahead[:, 1]) > 1.0), 1.0, 0.0)
        speed = jnp.hypot(mine["velocity"][count:, 0], mine["velocity"][count:, 1])
        guard, hop, side = guard_step(mine["guard"], tick, wished, speed)
        length = jnp.maximum(jnp.hypot(ahead[:, 0], ahead[:, 1]), 1e-6)
        way = recovery_direction(ahead[:, 0] / length, ahead[:, 1] / length, side)
        point = positions[count:] + jnp.concatenate([way, jnp.zeros((way.shape[0], 1))], axis=-1) * RECOVERY_REACH
        recovering = side != 0
        scripted = intents.move_point[count:]
        script_has = intents.has_move_point[count:]
        if self.jumping:
            intents = intents._replace(jump=intents.jump.at[count:].set(intents.jump[count:] | hop))
        return guard, intents._replace(
            move_point=intents.move_point.at[count:].set(jnp.where(recovering[:, None], point, scripted)),
            has_move_point=intents.has_move_point.at[count:].set(script_has | recovering),
        )

    def _views_owned(self, intents: IntentArrays, present: Any) -> Any:
        """Which of the bots own their views (`view_owned`): a view change is the learners' alone."""
        aimed = jax.vmap(view_owned, in_axes=(0, None))(intents._replace(view_change=None), present)
        if intents.view_change is None:
            return aimed
        return aimed | (jnp.arange(aimed.shape[0]) < self._learners)

    def _climb(  # noqa: PLR0917 - the pieces of one bot's step
        self,
        batch: JaxBatch,
        positions: Any,
        intents: IntentArrays,
        walk_to: Any,
        has_walk: Any,
        move_to: Any,
        crouched: Any,
        view: Any,
        live: Any,
        link: Any,
        time: Any,
    ) -> tuple[Any, Any, Any]:
        """The bots' positions with the ladders applied, and their `climb_link` and `climb_time`: level 0's
        `climb_on_ladders`, fed the point each bot heads for and the area its route takes it to (`move_to`)."""
        if self._ladders is None:
            return positions, link, time
        heading = jnp.where(intents.has_move_point[:, None], intents.move_point, walk_to)
        going = intents.has_move_point | has_walk
        ids = whole(self.policies._ids, -1)
        hit = (ids[None, :] == move_to[:, None]) & (move_to[:, None] >= 0)
        ahead = jnp.where(hit.any(axis=-1)[:, None], batch._centers[jnp.argmax(hit, axis=-1)], positions)
        new, new_link, new_time = climb_on_ladders(
            self._ladders, positions, heading, going, ahead, crouched, view, jnp.where(live, link, -1), time
        )
        return jnp.where(live[:, None], new, positions), new_link, new_time

    def _on_ladder(self, link: Any, time: Any) -> Any:
        """`on_the_ladder` for the hook's bots (none on a map with no ladder)."""
        if self._ladders is None:
            return jnp.zeros(link.shape, jnp.bool_)
        return on_the_ladder(self._ladders.ends.reshape(-1, 2, 3), link, time, self._ladders.dt)

    def _jump_orders(self, batch: JaxBatch, positions: Any, intents: IntentArrays, motors: MotorState) -> IntentArrays:
        """The intents with the scripted level 0's jumps: a bot whose next area lies behind a jump link walks to the
        line of the jump, runs along it and presses the jump key at the last place on the ground before the
        foot of the link that a tick of its run may reach. Near the link it stands up for it and does not
        sprint: the links are tried at run speed. Over a link that needs the speed (`JumpLinks.run_up`) it first goes
        back to where the run-up starts, unless it is fast enough already, and presses the key only at run speed. A
        learned level 0 gets no order (`jump_orders` off): it reads the link and presses the key by its own choice."""
        count = 0 if self.jump_orders else self._learners
        if self._jumps is None or count == intents.move_to.shape[0]:
            return intents
        table, ids = self._jumps, whole(self.policies._ids, -1)
        at, to = positions[count:], intents.move_to[count:]
        here = batch.area_at(at)
        there = jnp.argmax((ids[None, :] == to[:, None]) & (to[:, None] >= 0), axis=-1)
        gap = at[:, None, :] - table.foot[None]
        along = (gap[..., :2] * table.way[None]).sum(axis=-1)
        aside = jnp.linalg.norm(gap[..., :2] - along[..., None] * table.way[None], axis=-1)
        level = jnp.abs(gap[..., 2]) <= STEP_HEIGHT
        # Close to the edge the nearest area may be the far one already.
        beside = level & (aside <= LINED_UP) & (along >= -TAKE_OFF_ROOM) & (along <= TAKE_OFF_ROOM)
        rows = (table.target[None] == there[:, None]) & (to >= 0)[:, None]
        rows = rows & ((table.source[None] == here[:, None]) | beside)
        k = jnp.argmin(jnp.where(rows, jnp.linalg.norm(gap, axis=-1), jnp.inf), axis=-1)
        takes = rows.any(axis=-1)
        bots = jnp.arange(at.shape[0])
        lined, before, run_up = aside[bots, k] <= LINED_UP, -along[bots, k], table.run_up[k]
        velocity = motors.walk.velocity[count:]
        pace = (velocity * table.way[k]).sum(axis=-1)
        across = jnp.linalg.norm(velocity - pace[:, None] * table.way[k], axis=-1)
        reaches = jnp.maximum(pace, 0.0) ** 2 + 2.0 * RUN_GAIN * jnp.maximum(before, 0.0) >= TAKE_OFF_PACE**2
        # A bot in the air flies on.
        lined &= ~run_up | (reaches & (across <= RUN_ASIDE)) | motors.airborne_jump[count:]
        back = jnp.where(run_up, RUN_BACK, TAKE_OFF_ROOM)[:, None]
        way = jnp.concatenate([table.way[k], jnp.zeros((at.shape[0], 1), jnp.float32)], axis=-1)
        point = jnp.where(lined[:, None], table.top[k] + TAKE_OFF_ROOM * way, table.foot[k] - back * way)
        # The next tick would take it past the last place.
        due = jnp.where(run_up, (before <= pace * TICK) & (pace >= TAKE_OFF_PACE), before <= RUN_SPEED * TICK)
        jumps = takes & lined & due & ~motors.jump_held[count:]
        mine = jnp.arange(intents.move_to.shape[0]) >= count
        takes_all = jnp.zeros_like(mine).at[count:].set(takes)
        near = takes_all.at[count:].set(takes & (jnp.linalg.norm(gap[bots, k], axis=-1) <= RUN_UP))
        runs = jnp.zeros_like(mine).at[count:].set(run_up)
        slow = jnp.where((intents.speed > RUN_SPEED) | runs, jnp.float32(RUN_SPEED), intents.speed)
        return intents._replace(
            jump=intents.jump.at[count:].set(jumps),
            has_move_point=intents.has_move_point | takes_all,
            move_point=intents.move_point.at[count:].set(jnp.where(takes[:, None], point, intents.move_point[count:])),
            speed=jnp.where(near, slow, intents.speed),
            crouch=intents.crouch & ~near,
            prone=None if intents.prone is None else intents.prone & ~near,
        )

    def _route_intents(self, batch: JaxBatch, core: State, own: State, sight: Any, tick: Any) -> IntentArrays:
        """The scripted bots' intents this tick (the scripted level 0's order): go to the next area of the walk
        their policy chose (or of the route the host set, `JaxBatch.set_route`), read from the area they stand in,
        and to the goal once there. The stance and the aimed agent are the policy's orders (`TeamOrders`, in the
        policies' state `own`); with no aimed agent a bot looks at the first enemy it sees, and with none in sight to
        an enemy it lost, that hit it or that fires (`JaxBatch._turns`), else to where it last saw one or heard fire
        (`remembered_view_point`), when level 1 keeps those. A scripted bot fires
        when its policy says so (a passive opponent never does); the engagement's own rule (an enemy in sight past the
        reaction time) then decides each round."""
        s = self._players[self._learners :]
        here = batch.area_at(core["positions"][s])
        walk = core["walk"][s]
        hop = batch.walk_edge(core, s, here)
        # On a route: the last edge of it that leaves the area the bot stands in, or an area at whose centre the bot
        # counts as in this one (`mapgen.sim.countedareas`).
        edges = core["route_edges"][s]
        on_route = jnp.arange(edges.shape[-1])[None, :] < core["route_length"][s][:, None]
        leaves = ((batch._source[edges] == here[:, None]) | (batch._leaves[edges] == here[:, None])) & on_route
        last = jnp.max(jnp.where(leaves, jnp.arange(edges.shape[-1]), 0), axis=-1)
        route_hop = jnp.where(leaves.any(axis=-1), jnp.take_along_axis(edges, last[:, None], 1)[:, 0], -1)
        hop = jnp.where(walk >= 0, hop, route_hop)
        area = jnp.where(hop >= 0, batch._target[jnp.maximum(hop, 0)], core["goal"][s])
        # A bot with no walk and no route has nowhere to go: it stays where it stands, not at the centre of its area.
        idle = (walk < 0) & (core["route_length"][s] == 0)
        area = jnp.where(idle, -1, area)
        seen = sight[s] & batch._enemies[s]
        agents = core["alive"].shape[0]
        stance, aimed = jnp.zeros(agents, jnp.int32), jnp.full(agents, -1, jnp.int32)
        fires = jnp.zeros(agents, jnp.bool_)
        errors, turn_rates = jnp.zeros((agents, 3), jnp.float32), jnp.zeros(agents, jnp.float32)
        paths, hips = jnp.zeros((agents, HEAD_TICKS, 2), jnp.float32), jnp.zeros(agents, jnp.bool_)
        for team in self.scripted_teams:
            players = jnp.asarray(self.policies._players[team])
            stance = stance.at[players].set(own[f"stance.{team}"].astype(jnp.int32))
            aimed = aimed.at[players].set(own[f"aim_agent.{team}"].astype(jnp.int32))
            fires = fires.at[players].set(own[f"fire.{team}"].astype(jnp.bool_))
            if f"aim_error.{team}" in own:
                given = jnp.concatenate([jnp.ones((players.shape[0], 1)), own[f"aim_error.{team}"]], axis=1)
                errors = errors.at[players].set(given)
                turn_rates = turn_rates.at[players].set(own[f"turn_rate.{team}"])
                paths = paths.at[players].set(own[f"aim_path.{team}"])
                hips = hips.at[players].set(own[f"hip.{team}"])
        # A stock bot that aims at nobody has not recognised the enemy it sees yet, and leaves its head where it is.
        own_aim = turn_rates[s] > 0.0
        first_seen = jnp.where(seen.any(axis=-1) & ~own_aim, jnp.argmax(seen, axis=-1), -1)
        fast = batch.hurries(core)[s] if "hurry_over" in core else jnp.bool_(False)
        idles = idle_intents(s.shape[0])
        if "view_memory_tick" in core:
            point, remembered = remembered_view_point(
                jnp,
                tick,
                VIEW_MEMORY,
                seen_tick=core["view_memory_tick"],
                seen_point=core["view_memory_point"],
                heard_tick=core.get("view_heard_tick"),
                heard_point=core.get("view_heard_point"),
            )
            idles = idles._replace(has_aim_point=remembered[s], aim_point=point[s])
        if self._ladders is not None:
            # A straight walk to the area at the other end of a ladder may pass the ladder by: it walks to the foot.
            rows = (self._ladders.areas == here[:, None]) & (self._ladders.links[:, 0] == area[:, None])
            # At the other end it walks on to the area.
            rise = core["positions"][s][:, None, 2] - self._ladders.ends[:, 0, 0, 2]
            rows = rows & (area >= 0)[:, None] & (jnp.abs(rise) <= STEP_HEIGHT)
            foot = self._ladder_aims[jnp.argmax(rows, axis=-1)]
            takes = rows.any(axis=-1)
            idles = idles._replace(has_move_point=takes, move_point=jnp.where(takes[:, None], foot, 0.0))
        idles, looks_there, placed = self._places_to_look(core, own, idles, tick)
        intents = idles._replace(
            speed=jnp.where(fast, SPRINT_SPEED, idles.speed),
            # No area is -1, which as an index would read the last row.
            move_to=jnp.where(area >= 0, self.policies._ids[jnp.maximum(area, 0)], -1).astype(jnp.int32),
            crouch=stance[s] == STANCES.index("crouch"),
            prone=stance[s] == STANCES.index("prone"),
            aim_at=jnp.where(placed, -1, jnp.where(aimed[s] >= 0, aimed[s], first_seen)).astype(jnp.int32),
            fire=fires[s] | placed,
            # A look at a place has no error.
            aim_error=errors[s].at[:, 1:].set(jnp.where(looks_there[:, None], 0.0, errors[s, 1:])),
            aim_path=paths[s],
            hip=hips[s],
            turn_rate=turn_rates[s],
        )
        if "plant_request" not in core:
            return intents
        # The policies have put what these bots ask of their charge into the core already.
        asks = {"plant": core["plant_request"][s], "take_back": core["take_back_request"][s]}
        intents = jax.vmap(with_charge)(intents._replace(**asks), self._charge_places(batch, core, s))
        return intents._replace(plant=None, take_back=None, aim_error=_steady_aim(intents, intents.aim_error))

    def _fire_places(self, own: State, agents: int) -> Any:
        """A x 3: the place each bot fires at with no enemy there, by the order of its policy, NaN for none."""
        places = jnp.full((agents, 3), jnp.nan, jnp.float32)
        for team in self.scripted_teams:
            if f"suppress_at.{team}" in own:
                places = places.at[jnp.asarray(self.policies._players[team])].set(own[f"suppress_at.{team}"])
        return places

    def _places_to_look(self, core: State, own: State, idles: IntentArrays, tick: Any) -> tuple[IntentArrays, Any, Any]:
        """The scripted bots' `idles` with the place each one turns to while it aims at nobody, which bots turn there by
        the order of their policy, and which ones fire at a place. A bot of the game follows its own rule, which its
        policy orders; `core` holds the place of any other (`turn_point`)."""
        s, agents = self._players[self._learners :], core["alive"].shape[0]
        looks, places = jnp.zeros((agents, 4), jnp.float32), self._fire_places(own, agents)
        own_rule = jnp.zeros(agents, jnp.bool_)
        for team in self.scripted_teams:
            players = jnp.asarray(self.policies._players[team])
            if f"look.{team}" in own:
                looks = looks.at[players].set(own[f"look.{team}"])
                own_rule = own_rule.at[players].set(True)
        turned = ((core["turn_until"] >= tick) & ~own_rule)[s]
        turns, placed = looks[s, 0] > 0.0, ~jnp.isnan(places[s, 0])
        # The motor turns the view along the line from the bot's feet to the point, so a place is where feet stand.
        point = jnp.select(
            [placed[:, None], turns[:, None], turned[:, None]],
            [places[s], looks[s, 1:], core["turn_point"][s]],
            idles.aim_point,
        )
        return (
            idles._replace(has_aim_point=idles.has_aim_point | turned | turns | placed, aim_point=point),
            turns,
            placed,
        )

    @staticmethod
    def _charge_places(batch: JaxBatch, core: State, players: Any) -> ChargePlaces:
        """Where each of `players` can plant a charge and where its own lies (`mapgen.sim.jaxexplosives`)."""
        names = ("can_plant", "plant_point", "charge_lies", "charge_point")
        return ChargePlaces(
            batch._eyes(core)[players], core["positions"][players], *(core[name][players] for name in names)
        )

    def _orders(self, policies: State, own: State) -> Order:
        """The learners' orders this tick: level 1's intents (in the state of the `policies`), and with `pickups` its
        pickup orders."""
        given = []
        for team in self.learned_teams:
            tree = self.policies._tree[team]
            leaves = [policies[f"state.{team}.{k}"] for k in range(tree.num_leaves)]
            given.append(jax.tree_util.tree_unflatten(tree, leaves).order)
        order = jax.tree.map(lambda *teams: jnp.concatenate(teams), *given)
        pickup = (own[PICKUP_HAS], own[PICKUP_POINT], own[PICKUP_KIND]) if self.pickups else None
        orders: Order = jax.vmap(_order_of)(order, pickup)
        if not self.sights:
            return orders._replace(sights=None)
        return orders if orders.sights is not None else orders._replace(sights=sights_wanted(orders))

    def _with_charges(self, batch: JaxBatch, core: State, orders: Order) -> Order:
        """`orders` with the aim and the move of an order to plant a charge or to take one back (`with_charge`). Where
        that is comes from the explosives (`mapgen.sim.jaxexplosives`), as each bot itself sees it."""
        if "plant_point" not in core:
            return orders
        return jax.vmap(with_charge)(orders, self._charge_places(batch, core, self._players[: self._learners]))

    def _scripted_pickups(
        self, core: State, mine: dict[str, Any], own: State, intents: IntentArrays, now: Any
    ) -> tuple[State, dict[str, Any], IntentArrays]:
        """The scripted bots' pickup orders carried out (`scripted_pickup`), when they have any: the core with their
        presses, the state of their search and their intents."""
        if "search" not in mine:
            return core, {}, intents
        p = self._players
        taken = core["picked_kind"][p] if "picked_kind" in core else jnp.full(p.shape[0], -1, jnp.int32)
        hands = _Hand(jnp.broadcast_to(now, p.shape), core["positions"][p], taken)
        pickup = own[PICKUP_HAS], own[PICKUP_POINT], own[PICKUP_KIND]
        search, intents = jax.vmap(scripted_pickup)(mine["search"], intents, pickup, hands)
        live = core["alive"][p] & ~core["round_over"]
        core = {**core, "use_press": core["use_press"].at[p].set(intents.use & live)}
        return core, {"search": search}, intents

    def _fall(
        self,
        before: Any,
        floor: Any,
        placed: Any,
        mine: dict[str, Any],
        *,
        climb_link: Any,
        live: Any,
        air: tuple[Any, jumping.Flight] | None = None,
    ) -> tuple[Any, Any, Any]:
        """The learners' places `placed` (the hull move and the ladders) with the height of level 0's fall
        (`hullfield.fall_step`) for a bot that started at height `before` over the ground `floor`, and the new
        fall speed and the landing speed of each bot (0 when it did not land). With `air` (who flies, and the
        flight of each bot to its place, `_flight`) a bot that flies has the height of its flight. A dead bot
        and a bot on a ladder is not in the air, and with no hull field only a bot that jumped is."""
        height, speed, landed = fall_step(before, mine["fall_speed"], floor, jnp.float32(TICK))
        grounded = (mine["climb_link"] >= 0) | (climb_link >= 0) | ~live
        if self._walls is None:
            grounded = jnp.ones_like(grounded) if air is None else grounded | ~air[0]
        if air is not None:
            flies, flight = air
            height = jnp.where(flies, flight.position[:, 2], height)
            speed, landed = jnp.where(flies, flight.speed, speed), jnp.where(flies, flight.landed, landed)
        held = jnp.where(grounded, placed[:, 2], height)
        return (
            placed.at[:, 2].set(held),
            jnp.where(grounded, 0.0, speed),
            jnp.where(grounded, 0.0, landed),
        )

    def _flight(  # noqa: PLR0917
        self, batch: JaxBatch, start: Any, end: Any, stance: Any, speed: Any, up: Any, head: Any, gone: Any = None
    ) -> jumping.Flight:
        """The tick in the air of every bot, whether it is in the air or not, from `start` toward `end`: level 0's
        flight (`mapgen.sim.jumping.fly`). `up`: the bots that jump in this tick. `head`: the floor each bot has besides
        the map's. `gone`: the breakables that are broken, which stop nobody. On a map without a hull field the nav
        areas are the floors: there a bot rises, and goes on to its end only when its feet are over the area there."""
        height = jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]
        if self._walls is not None:
            grid = self._walls.passage
            result: jumping.Flight = jax.vmap(
                lambda a, b, v, u, h, on: jumping.fly(grid, a, b, v, u, h, TICK, head=on)
            )(start, end, speed, up, height, head)
            if gone is None:
                return result
            table, walked = batch._breaking, (grid[:2], grid[2])
            ways = (start, end, speed, up, height, jnp.full(speed.shape, TICK, jnp.float32), head)
            opened: jumping.Flight = jax.vmap(lambda way, whole: breakage.fly(table, 0, gone, walked, way, whole))(
                ways, result
            )
            return opened
        before = jnp.maximum(self._nav_floor(batch, start[:, :2], start[:, 2]), head)
        z, fall, landed = jumping.air_step(start[:, 2], speed, before, jnp.inf, up, jnp.float32(TICK))
        after = self._nav_floor(batch, end[:, :2], z)
        # The place over the end is free when an area lies under it and none lies between the feet and the start.
        passes = jnp.isfinite(after) & ~self._nav_wall(batch, end[:, :2], start[:, 2], z)
        xy = jnp.where(passes[:, None], end[:, :2], start[:, :2])
        floor = jnp.where(passes, after, before)
        return jumping.Flight(jnp.concatenate([xy, z[:, None]], axis=-1), fall, landed, floor)

    @staticmethod
    def _nav_over(batch: JaxBatch, xy: Any, z: Any) -> tuple[Any, Any]:
        """P x A: whether each point lies in each area (between two areas: in the nearest one), and the area's height
        there."""
        rects = batch._rects[None]
        inside = ((xy[:, None] >= rects[..., :2] - ON_AREA) & (xy[:, None] <= rects[..., 2:] + ON_AREA)).all(axis=-1)
        every = jnp.arange(batch._rects.shape[0])
        inside = inside & (every < batch._real_areas)
        nearest = every[None] == batch.area_at(jnp.concatenate([xy, z[:, None]], axis=-1))[:, None]
        return jnp.where(inside.any(axis=-1, keepdims=True), inside, nearest), batch._height_at(
            every[None], xy[:, None]
        )

    def _nav_floor(self, batch: JaxBatch, xy: Any, z: Any) -> Any:
        """The highest area under feet at `z` (P), -infinity with none."""
        inside, heights = self._nav_over(batch, xy, z)
        return jnp.max(jnp.where(inside & (heights <= z[:, None] + ON_AREA), heights, -jnp.inf), axis=-1)

    def _nav_wall(self, batch: JaxBatch, xy: Any, low: Any, z: Any) -> Any:
        """Whether an area at `xy` lies higher than the feet (`z`) and up to a jump over where they were (`low`): the
        side of a ledge the bot is not over yet."""
        inside, heights = self._nav_over(batch, xy, z)
        side = (heights > z[:, None] + ON_AREA) & (heights <= low[:, None] + JUMP_HEIGHT)
        return (inside & side).any(axis=-1)

    def _land(self, core: State, landed: Any, live: Any, values: PlayValues = GAME_VALUES) -> State:
        """`core` with each live learner's landing (at speed `landed`, 0: none) paid for: the health it costs like
        any other damage (`jumping.fall_damage`), and a death when none is left."""
        lost = jnp.where(live, jumping.fall_damage(landed, values), 0.0)
        health = jnp.maximum(core["health"].at[self._players].add(-lost), 0.0)
        pain = core["pain_fall"].at[self._players].set(lost > 0.0)
        return {**core, "health": health, "alive": core["alive"] & (health > 0.0), "pain_fall": pain}

    def _punched(  # noqa: PLR0917 - the pieces of one bot's step
        self,
        core: State,
        mine: dict[str, Any],
        landed: Any,
        live: Any,
        key: Any,
        jumped: Any,
        up: Any,
        values: PlayValues = GAME_VALUES,
    ) -> Any:
        """The learners' view punch after this step (`mapgen.sim.viewpunch`): the landing of this step (steeper after a
        jump, `jumped`), its take-off (`up`) and the hits that the engagement and the explosives wrote since the last
        one. A bot that is not alive has none."""
        count, learners = self._learners, self._players[: self._learners]
        struck = viewpunch.strongest(core["bullet_punch"][learners], core["blast_punch"][learners])
        side = jax.random.uniform(jax.random.fold_in(key, PUNCH_STREAM), (count,), minval=-1.0, maxval=1.0)
        struck = jnp.where(core["respawned"][learners], jnp.nan, struck)
        if self.jumping:
            added = jnp.where(up[:count, None], jnp.asarray(jumping.TAKE_OFF_PUNCH, jnp.float32), 0.0)
            punch = jax.vmap(
                lambda p, fall, s, hit, jump, add: viewpunch.step(
                    p, TICK, landed=fall, side=s, struck=hit, jumped=jump, added=add, values=values
                )
            )(mine["view_punch"], landed, side, struck, jumped[:count], added)
        else:
            punch = jax.vmap(
                lambda p, fall, s, hit: viewpunch.step(p, TICK, landed=fall, side=s, struck=hit, values=values)
            )(mine["view_punch"], landed, side, struck)
        return jnp.where(live[:, None], punch, 0.0)

    def _next_links(self, batch: JaxBatch, positions: Any, move_to: Any) -> Any:
        """P x `NEXT_LINK_FEATURES`: the next link of each learner's route, from the area it stands in to the area
        its order walks to next (`move_to`, an area id; -1: none), by `level0io.next_link_input`. The link is a
        ladder when a ladder edge joins the two areas; its foot and top are the edge's climb points. Those of a jump
        link are the last place on the ground before the jump and the first after it."""
        ids = whole(self.policies._ids, -1)
        there_hit = (ids[None, :] == move_to[:, None]) & (move_to[:, None] >= 0)
        there = jnp.argmax(there_hit, axis=-1)
        here = batch.area_at(positions)
        centers = batch._centers
        source, target = whole(batch._source, -1), whole(batch._target, -1)
        joins = (source[None, :] == here[:, None]) & (target[None, :] == there[:, None])
        joins = joins & whole(batch._ladder, False)[None, :]
        edge = jnp.argmax(joins, axis=-1)
        ends = jnp.where(joins.any(axis=-1)[:, None, None], batch._points[edge][:, 1:3], jnp.nan)
        has_next = there_hit.any(axis=-1) & (here != there)
        jumps = jnp.zeros(here.shape, jnp.bool_)
        if self._jumps is not None:
            table = self._jumps
            rows = (table.source[None] == here[:, None]) & (table.target[None] == there[:, None])
            jumps, k = rows.any(axis=-1), jnp.argmax(rows, axis=-1)
            ends = jnp.where(jumps[:, None, None], jnp.stack([table.foot[k], table.top[k]], axis=1), ends)
        return jax.vmap(next_link_input)(positions, centers[here], centers[there], ends, has_next, jumps)

    def _with_move_points(
        self, batch: JaxBatch, orders: Order, positions: Any, kept: tuple[Any, Any]
    ) -> tuple[Order, tuple[Any, Any]]:
        """`orders` as level 0 reads them: level 0 trained on orders with a move point, so an area order gets the
        point of that area's centre. An order for the area that the bot stood in when the order began is one to stay.
        `kept`: the area of each bot's last order and whether it stayed; returned as it is after this tick."""
        last, stayed = kept
        here = self.policies._ids[batch.area_at(positions)]
        stays = jnp.where(orders.move_to == last, stayed, orders.move_to == here)
        at = (whole(self.policies._ids, -1)[None, :] == orders.move_to[:, None]) & (orders.move_to[:, None] >= 0)
        read = with_area_move_point(orders, batch._centers[jnp.argmax(at, axis=-1)], at.any(axis=-1), stays)
        return read, (orders.move_to.astype(jnp.int32), stays)

    def _sightings(  # noqa: PLR0917 - the pieces of the learners' step
        self, inputs: Level0Input, kept: tuple[Any, Any, Any], core: State, sight: Any, aim_at: Any, lag: Any
    ) -> tuple[Level0Input, tuple[Any, Any, Any]]:
        """`inputs` with the target each learner's order names (`aim_at`, an agent; -1: none) as the learner itself
        sees it, and its sightings after this tick (`kept`: which agent they are of, their times and places), by level
        0's own rule (`level0io.see`): in sight now, and where it was the learner's tracking lag ago. A learner sent to
        another target has no sighting of it yet."""
        agent, times, points = kept
        named = jnp.maximum(aim_at, 0)
        learners = self._players[: self._learners]
        seen = (aim_at >= 0) & sight[learners, named] & core["alive"][named]
        times = jnp.where((agent == aim_at)[:, None], times, jnp.nan)
        times, points = jax.vmap(see)(times, points, seen, inputs.now, core["positions"][named])
        place = jax.vmap(lagged_point)(times, points, inputs.now - lag)
        place = jnp.where(seen[:, None], place, inputs.position)
        return inputs._replace(target_in_sight=seen, target_seen=place), (aim_at.astype(jnp.int32), times, points)

    def _reloads(self, core: State, hands: Any) -> Any:
        """Which bots reload: the gun of the engagement, or a learner its launcher (`mapgen.sim.level0launcher`)."""
        reloading = core["reloading"][self._players]
        if hands is None:
            return reloading
        return reloading.at[: self._learners].set(reloading[: self._learners] | hands.reloading)

    def _hands(self, core: State, hands: Any, orders: Order, live: Any, now: Any) -> tuple[Any, Order, Any]:
        """The learners' launchers at this step, their orders as level 0 reads them, and the area of each launcher
        order (-1: none). With no launcher in play the orders stay as they are."""
        if self.launcher is None:
            return hands, orders, None
        p = self._players[: self._learners]
        asked = live & (orders.throw_kind == level0launcher.LAUNCHER) & (orders.throw_area >= 0)
        area = jnp.where(asked, orders.throw_area, -1)
        held = core["explosive_count"][p, level0launcher.LAUNCHER]
        free = core["hands_free_at"][p] <= now
        gun = self._guns_in_hand(core)
        away = self._holsters[gun] if self.gun_catalogue else jnp.float32(0.0)
        times, launcher = self.launcher, None
        if "kit_launcher" in core:
            # Each bot has the times of the launcher in its kit.
            launcher, under = launcher_in_use(core, p, held)
            row = level0launcher.hands_on(hands, launcher)
            times = level0launcher.Times(*(cell[row] for cell in self._kit_times))
            # One under a gun comes out only with that gun in the hands.
            host = jnp.take_along_axis(core["kit_guns"][p], core["kit_under"][p, 2:], axis=1)[:, 0]
            asked = asked & (~under | (gun == host))
        # Putting a weapon away takes the bot team as long as anyone; taking one out does not.
        times = times._replace(take_out=times.take_out / self._learner_deploy)
        hands = level0launcher.step(
            hands, times, wants=asked, held=held, free=free, now=now, holster=away, launcher=launcher
        )
        return hands, level0launcher.carried_out(orders, hands, now), area

    def _draw_included(self, core: State, hands: Any) -> Any:
        """The seconds of each learner's gun draw that the put-away time of its launcher already holds."""
        if "kit_launcher" not in core or not self.gun_catalogue:
            return jnp.float32(0.0)
        return jnp.where(self._kit_times.separate[hands.launcher], 0.0, self._draws[self._guns_in_hand(core)])

    def _launch(  # noqa: PLR0917 - what a shot of the launcher needs
        self, core: State, hands: Any, area: Any, pressed: Any, now: Any, beside: Any = None
    ) -> State:
        """`core` with the learners' launcher shots: a press of fire with the launcher ready sends the round along the
        view, turned by `beside` (yaw and pitch: where the launcher points), in this tick. Until the launcher
        is away the gun is not in the hands."""
        if hands is None:
            return core
        p = self._players[: self._learners]
        fires = pressed & level0launcher.ready(hands, now) & (area >= 0)
        kind, target = core["throw_request_kind"], core["throw_request_area"]
        aim = core["view"][p] if beside is None else core["view"][p] + beside
        line = jnp.where(hands.out[:, None], level0launcher.view_direction(aim), jnp.nan)
        busy = level0launcher.busy(hands, now)
        return {
            **core,
            "throw_request_kind": kind.at[p].set(jnp.where(fires, level0launcher.LAUNCHER, kind[p])),
            "throw_request_area": target.at[p].set(jnp.where(fires, area, target[p])),
            "launch_direction": core["launch_direction"].at[p].set(line.astype(jnp.float32)),
            "hands_free_at": core["hands_free_at"]
            .at[p]
            .set(level0launcher.hands_free_at(hands, core["hands_free_at"][p], now, self._draw_included(core, hands))),
            "fire_hold": core["fire_hold"].at[p].set(core["fire_hold"][p] | busy),
        }

    @staticmethod
    def _habits_of(core: State, learners: Any) -> dict[str, Any]:
        """The habits of the learners that their level 0 reads (`mapgen.sim.level0io.SKILLS`), 1 in a batch without."""
        names = [name for name in level0io.SKILLS if name in habits.HABITS]
        return {name: jnp.broadcast_to(habits.of(core, name), core["alive"].shape)[learners] for name in names}

    def _launcher_inputs(self, inputs: Level0Input, hands: Any, now: Any, core: State) -> Level0Input:
        """`inputs` with what the bot knows of its launcher, for a network that reads it: whether it is out and whether
        a switch is under way, and with it out its round, its reload and its stat vector in place of the gun's. A bot
        with no launcher in play reads the zeros of a gun episode of level 0's launcher mix."""
        if not self.switches.launcher:
            return inputs
        if hands is None:
            away = jnp.zeros(jnp.shape(inputs.reloading), jnp.bool_)
            return inputs._replace(launcher_out=away, launcher_switching=away)
        loaded = jnp.where(hands.reloading | hands.empty, 0.0, 1.0)
        vector = inputs.own_weapon
        if vector is not None and self.launcher_vector is not None:
            held = self.launcher_vector
            if "kit_launcher" in core:
                held = self._kit_vectors[hands.launcher]
            vector = jnp.where(hands.out[:, None], held, vector)
        return inputs._replace(
            launcher_out=hands.out,
            launcher_switching=(hands.until > now) & ~hands.reloading,
            ammo_estimate=jnp.where(hands.out, loaded, inputs.ammo_estimate),
            reloading=jnp.where(hands.out, hands.reloading, inputs.reloading),
            own_weapon=vector,
        )

    def _route_inputs(self, inputs: Level0Input, batch: JaxBatch, positions: Any, orders: Any) -> Level0Input:
        """`inputs` with what the learners' routes give: the next link of each order's move area (with ladders on),
        whether it is a ladder (on every map with one, as `_climb` plays them whatever the network reads), whether
        only a jump passes it, and the lookahead."""
        if self.switches.ladders or self._ladders is not None or self._jumps is not None:
            links = self._next_links(batch, positions, orders.move_to)
            if self.switches.ladders or self._ladders is not None:
                inputs = inputs._replace(ladder_ahead=links[:, 0] > 0)
            if self._jumps is not None:
                inputs = inputs._replace(jump_ahead=links[:, -1] > 0)
            if self.switches.ladders:
                inputs = inputs._replace(next_link=links)
        return inputs._replace(lookahead=self._lookaheads(batch, positions, orders.move_next))

    def _lookaheads(self, batch: JaxBatch, positions: Any, move_next: Any) -> Any:
        """P x `LOOKAHEAD_FEATURES`: the area each learner's route goes to after its move area (`move_next`, an area
        id; -1: none) as the offset to its centre, by `level0io.lookahead_input`. Level 0's own environment gives the
        route point there, which is the same area centre."""
        ids = whole(self.policies._ids, -1)
        hit = (ids[None, :] == move_next[:, None]) & (move_next[:, None] >= 0)
        return jax.vmap(lookahead_input)(positions, batch._centers[jnp.argmax(hit, axis=-1)], hit.any(axis=-1))

    def _players_move(  # noqa: PLR0917 - the pieces of one bot's step
        self,
        batch: JaxBatch,
        start: Any,
        target: Any,
        stance: Any,
        live: Any,
        toward: Any,
        fall_speed: Any,
        falls: Any,
        up: Any,
        flies: Any,
        gone: Any = None,
    ) -> tuple[Any, Any]:
        """Where each bot ends up moving from `start` toward `target`, against the map (`_hull_move`) and its enemies: a
        living bot blocks the living bots of the other teams. Also the floor each bot falls against. With a hull
        field a bot that `falls` (falling at `fall_speed`) is tested at the height of its fall, as in level 0's
        own environment (`hullfield.players_fall`); without one nobody falls (`hullfield.players_move`). A bot
        that `flies` goes where its flight takes it; `up` are the bots that jump in this tick. `gone` are the
        breakables that are broken (`JaxBatch.broken`)."""
        height = jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]
        players = (start[None], target[None], height[None], self._teams[None], live[None])

        def world(a: Any, b: Any) -> Any:
            places = self._hull_move(batch, a[0], b[0], stance, toward, gone)
            if self.jumping:
                no_head = jnp.full(flies.shape, -jnp.inf, jnp.float32)
                end = b[0]
                if self._walls is None:
                    end = jnp.concatenate([self._nav_way(batch, a[0], end, toward)[0], end[:, 2:]], axis=-1)
                air = self._flight(batch, a[0], end, stance, fall_speed, up, no_head, gone)
                height = air.position[:, 2] if self._walls is None else air.floor
                flown = jnp.concatenate([air.position[:, :2], height[:, None]], axis=-1)
                places = jnp.where(flies[:, None], flown, places)
            return places[None]

        if self._walls is None:
            moved: Any = players_move(*players, world=world)
            return moved[0], moved[0][:, 2]

        rise = jnp.where(up, -jnp.float32(jumping.TAKE_OFF_SPEED), fall_speed)

        def air_height(i: int, z: Any, floor: Any) -> Any:
            if self.jumping:
                return jumping.air_step(z, rise[None, i, None], floor, jnp.inf, False, jnp.float32(TICK))[0]
            return fall_step(z, fall_speed[None, i, None], floor, jnp.float32(TICK))[0]

        places, floors = players_fall(*players, world=world, air_height=air_height, falls=falls[None])
        return places[0], floors[0]

    @staticmethod
    def _nav_way(batch: JaxBatch, start: Any, target: Any, toward: Any) -> tuple[Any, Any, Any]:
        """Where on the nav areas (`on_nav`) each bot goes from `start` toward `target`, and the rectangles of the area
        it is in and of the area its route goes to."""
        under = batch._rects[jnp.where(toward >= 0, batch.area_at(start), batch.area_at(target))]
        ahead = jnp.where((toward >= 0)[:, None], batch._rects[jnp.maximum(toward, 0)], under)
        return on_nav(target[:, :2], under, ahead), under, ahead

    def _hull_move(  # noqa: PLR0917
        self, batch: JaxBatch, start: Any, target: Any, stance: Any, toward: Any, gone: Any = None
    ) -> Any:
        """Where each bot ends up moving from `start` toward `target` against the map; `toward` is the index of
        the area its route goes to (-1: none)."""
        if self._walls is None:
            # No collision mesh: the bot stays on the nav areas (`on_nav`).
            xy, under, ahead = self._nav_way(batch, start, target, toward)
            area = batch.area_at(jnp.concatenate([xy, target[:, 2:]], axis=-1))
            # A bot that reaches the edge of a higher area on its route stands on it, up to the height a player jumps.
            # The nav has no edge up to a higher one but a ladder. With `jumping` on the bot stays below: only its jump
            # takes it up.
            inside = ((xy >= ahead[:, :2]) & (xy <= ahead[:, 2:])).all(axis=-1) & (toward >= 0)
            rise = batch._height_at(jnp.maximum(toward, 0), xy) - start[:, 2]
            ledge = inside & (rise > STEP_HEIGHT)
            if not self.jumping:
                area = jnp.where(ledge & (rise <= JUMP_HEIGHT), toward, area)
            else:
                xy = jnp.where(ledge[:, None], jnp.clip(xy, under[:, :2], under[:, 2:]), xy)
                area = jnp.where(ledge, batch.area_at(start), area)
            return jnp.concatenate([xy, batch._height_at(area, xy)[:, None]], axis=-1)
        # The hull moves against the collision mesh, as in level 0's own environment: it stops at a wall, climbs at
        # most a stair step and falls down a drop.
        grid = self._walls.passage
        height = jnp.asarray(STANCE_HEIGHTS, jnp.float32)[stance]
        moved = jax.vmap(lambda a, b, h: wallslide.move(grid, a, b, h))(start, target, height)
        if gone is None:
            return moved
        table, walked = batch._breaking, (grid[:2], grid[2])
        return jax.vmap(lambda a, b, h, whole: breakage.move(table, 0, gone, walked, a, b, h, whole))(
            start, target, height, moved
        )

    @staticmethod
    def _slides_met(  # noqa: PLR0917
        batch: JaxBatch, core: State, moved: MotorState, way: tuple[Any, Any, Any], now: Any, off: Any, live: Any
    ) -> tuple[MotorState, State]:
        """`moved` with the slides ended that the world ended on their `way` (the start, the wanted and the reached
        place of each bot), as in level 0's own environment, and the state of what they ran into and broke."""
        dt = jnp.float32(TICK)
        struck, state = jnp.zeros_like(off), {}
        table = batch.breaking
        if table is not None:
            taken, height = core["breaking_taken"], jnp.float32(STANCE_HEIGHTS[STANCES.index("crouch")])
            slides = live & jax.vmap(lambda motor: still_slides(motor, now))(moved)
            lost = jax.vmap(lambda a, b, c: breakage.slid_into(table, 0, taken, a, b, c, height, dt))(*way)
            lost = jnp.where(slides[:, None], lost, 0.0)
            struck = (lost > 0.0).any(axis=-1)
            state = {"breaking_taken": breakage.hurt(table, 0, taken, lost.max(axis=0), "slide")}
        met = jax.vmap(
            lambda motor, a, b, c, falls, hit: slide_met(motor, a, b, c, now, dt, falls, hit, batch.play_values)
        )(moved, *way, off, struck)
        return met, state

    def _eye_offset(self, positions: Any, head_from: Any, moved: MotorState) -> Any:
        """A x 3: each agent's eye from where it stands (`positions`). A bot the motor drives looks from its head,
        leaned as it is and at the height of its stance; any other bot from a standing eye."""
        p = self._players
        up = jnp.array([0.0, 0.0, 1.0], jnp.float32)
        heads = head_from[p] + up * jax.vmap(eye_height)(moved)[:, None]
        return (up * jnp.float32(STAND_EYE_HEIGHT) + jnp.zeros_like(positions)).at[p].set(heads - positions[p])

    @staticmethod
    def _shot_error(moved: MotorState, intents: IntentArrays, learners: int) -> Any:
        """P x 2: how far (yaw and pitch, degrees) the bullets of each bot leave off its view. A learner that
        turns its own view has its aim error there, as in level 0's motor, and how far its gun points beside its view
        (the rounds of a step differ by their kicks: `_kicks`). The motor puts any other bot's error on
        its view."""
        if intents.view_change is None:
            return jnp.zeros_like(moved.error)
        turns = (jnp.arange(moved.yaw.shape[0]) < learners) & (moved.aim_kind != AIM_NONE)
        error = jnp.where(turns[:, None], moved.error, 0.0)
        return error if moved.gun is None else error + moved.gun.off

    def _mates_of_stock_bots(self, batch: JaxBatch, players: Any) -> Any:
        """Which agents push the move of each player (`mapgen.sim.keepapart`): the teammates of the game's own bots.
        None without such a bot."""
        stock = [t for t, moves in getattr(self.policies, "movements", {}).items() if moves == "stock_bot"]
        team, players = np.asarray(batch.team), np.asarray(players)
        mates = (team[players][:, None] == team[None]) & (players[:, None] != np.arange(team.size))
        return jnp.asarray(mates & np.isin(team[players], stock)[:, None]) if stock else None

    def _kept_apart(  # noqa: PLR0917 - the walk of each player
        self, intents: IntentArrays, positions: Any, walk_to: Any, has_walk: Any, present: Any, climbs: Any
    ) -> tuple[IntentArrays, Any]:
        """The intents and walk points with the stock bots pushed away from their teammates."""
        if self._stock_mates is None:
            return intents, walk_to
        at, live = positions[self._players], present[self._players]
        pushes = push_of(at, positions, self._stock_mates & present)
        speed = jnp.where(jnp.isnan(intents.speed), RUN_SPEED, intents.speed)
        return pushed(intents, at, walk_to, has_walk, jnp.where((live & ~climbs)[:, None], pushes, 0.0), speed, TICK)

    @staticmethod
    def _still_reacts(moved: MotorState, intents: IntentArrays, now: Any, learners: int) -> Any:
        """P: whether each bot aims at a player that it has not had its reaction time on. The motor has not turned its
        view yet, nor put the aim error of this target on it, so a round would leave by a view that it never aimed.
        As in level 0's motor, no such round is meant for the target. A learner pulls its own trigger, and its aim error
        is on its rounds. A stock bot waited before it chose its target."""
        waits = (moved.aim_kind == AIM_AGENT) & ~has_reacted(now, moved.aim_since, moved.reaction_time)
        waits = waits & (jnp.arange(waits.shape[0]) >= learners)
        return waits if intents.turn_rate is None else waits & (intents.turn_rate <= 0.0)

    @staticmethod
    def _points_there(moved: MotorState, intents: IntentArrays) -> Any:
        """P: whether each bot was told a place to aim at (and no player) and its view is within `SUPPRESS_WIDE` units
        of the line it should aim along there, its given error (yaw and pitch, degrees) included."""
        yaw, pitch = jax.vmap(look_at)(moved.position, intents.aim_point)
        line = jnp.stack([yaw, pitch], axis=-1)
        if intents.aim_error is not None:
            line = line + jnp.where(intents.aim_error[:, :1] > 0, intents.aim_error[:, 1:], 0.0)
        off = (jnp.stack([moved.yaw, moved.pitch], axis=-1) - line + 180.0) % 360.0 - 180.0
        wide = jnp.radians(jnp.linalg.norm(off, axis=-1)) * jnp.linalg.norm(intents.aim_point - moved.position, axis=-1)
        return intents.has_aim_point & (intents.aim_at < 0) & (wide <= SUPPRESS_WIDE)

    def _taught(self, intents: IntentArrays) -> IntentArrays:
        """Level 0's intents with what its switches leave out taken out, as its own environment does: no lean
        without the lean switch (an intent with no lean asks for none with it), no jump without `jumping`, and no slide
        without `slides`."""
        if not self.switches.lean:
            intents = intents._replace(lean=None)
        elif intents.lean is None:
            intents = intents._replace(lean=jnp.zeros(intents.fire.shape, jnp.int32))
        if not self.jumping:
            intents = intents._replace(jump=None)
        elif intents.jump is None:
            intents = intents._replace(jump=jnp.zeros(intents.fire.shape, jnp.bool_))
        if not self._gun_aim:
            intents = intents._replace(breath=None)
        elif intents.breath is None:
            intents = intents._replace(breath=jnp.zeros(intents.fire.shape, jnp.bool_))
        slides = jnp.bool_(self.slides)
        return intents._replace(
            slide=intents.slide & slides, slide_off=jnp.broadcast_to(~slides, jnp.shape(intents.slide))
        )

    def _no_throw_runs(self, core: State, hands: Any, now: Any) -> Any:
        """Which bots may jump: nobody jumps while a throw runs. A launcher in a learner's hands is no throw, as in
        level 0's own launcher episodes."""
        free = core["hands_free_at"][self._players] <= now
        if hands is None:
            return free
        return free.at[: self._learners].set(free[: self._learners] | level0launcher.busy(hands, now))

    def _bipod_in_hand(self, core: State, intents: IntentArrays, hands: Any, now: Any) -> IntentArrays:
        """The intents with the bipod order only for a bot that holds a weapon with one: a learner whose gun in hand
        has a bipod, with no launcher in its hands. A deployed bipod whose order this drops folds."""
        if intents.bipod is None or self.recoil_tables is None:
            return intents
        has = jnp.asarray(self._recoil_in_hand(core).has_bipod, jnp.bool_)
        has = has if hands is None else has & ~level0launcher.busy(hands, now)
        held = jnp.zeros(intents.fire.shape, jnp.bool_).at[: self._learners].set(has)
        return intents._replace(bipod=jnp.asarray(intents.bipod, jnp.bool_) & held)

    def _body_fits(self, batch: JaxBatch, motors: MotorState, gone: Any) -> Any:
        """The stances each bot's body fits in where it is (`hullfield.body_fits`), with the breakables `gone` out of
        the way; None with no hull field or no stance state, where nothing is checked."""
        if motors.stance is None or self._walls is None:
            return None
        grid = self._walls.passage
        fits = jax.vmap(lambda at: body_fits(grid, at))(motors.position)
        if gone is None:
            return fits
        table, walked = batch._breaking, (grid[:2], grid[2])
        return jax.vmap(lambda at, whole: breakage.stances(table, 0, gone, walked, at, whole))(motors.position, fits)

    def _sights_asked(self, intents: IntentArrays) -> IntentArrays:
        """The intents of all bots with who raises its sights: a learner by its order, a scripted bot by the rule."""
        if not self.sights:
            return intents._replace(sights=None)
        rule = sights_wanted(intents)
        rule = rule if intents.hip is None else rule & ~intents.hip
        if intents.sights is None:
            return intents._replace(sights=rule)
        return intents._replace(sights=jnp.where(jnp.arange(rule.shape[0]) < self._learners, intents.sights, rule))

    def _sights_state(self, shape: tuple[int, ...]) -> dict[str, Any]:
        """The batch's state of the sights. The engagement writes how long those of the gun in each agent's hands take
        to go up and to come down (0: it has none), and the motor how far they are up."""
        if not self.sights:
            return {}
        return {"sights_seconds": np.zeros((*shape, 2), np.float32), "sights": np.zeros(shape, np.float32)}

    def _drawn_state(self, shape: tuple[int, int]) -> dict[str, Any]:
        """The gun in each bot's hands at the last step (-1: none yet) and the time from which it is drawn."""
        return {"drawn": (np.full(shape, -1, np.int32), np.zeros(shape, np.float32))} if self.sights else {}

    def _sights_ready(
        self, core: State, mine: dict[str, Any], motors: MotorState, now: Any
    ) -> tuple[MotorState, dict[str, Any], Any]:
        """The motors, the new `drawn` leaves (by name) and whether the gun in each bot's hands can have its
        sights up: it has some, and is not reloaded, racked or drawn, and no hand throws. A bot that takes another gun
        starts with its sights down. The motors as they are without the switch."""
        if not self.sights:
            return motors, {}, None
        p, (row, ready_at) = self._players, mine["drawn"]
        held = core["gun_row"][p] if "gun_row" in core else row
        changes = held != row
        ready_at = jnp.where(changes & (row >= 0), now + core["draw_seconds"][p], ready_at).astype(jnp.float32)
        ready = (core["sights_seconds"][p, 0] > 0.0) & ~core["reloading"][p] & ~core["racking"][p]
        ready = ready & (now >= ready_at - SLACK)
        if "hands_free_at" in core:
            ready = ready & (now >= core["hands_free_at"][p] - SLACK)
        motors = motors._replace(sights=jnp.where(changes, 0.0, motors.sights))
        return motors, {"drawn": (held.astype(jnp.int32), ready_at)}, ready

    def _bipod_seconds(self, core: State) -> Any:
        """P x 2: how long the bipod of the gun in each bot's hands takes to go down and to come up. A learner that
        takes a gun without one puts the first gun away with the bipod as it is, so that change takes no time."""
        seconds = jnp.zeros((len(self._players), 2), jnp.float32)
        if self.recoil_tables is None:
            return seconds
        return seconds.at[: self._learners].set(self._recoil_in_hand(core).bipod_seconds)

    def _bipod_surface(self, core: State, motors: MotorState, intents: IntentArrays) -> Any:
        """Whether each bot can deploy a bipod where it stands, and its eye height then (`mapgen.sim.bipod.deploy`):
        only a learner with a bipod weapon, on a hull field."""
        players = motors.yaw.shape[0]
        if motors.bipod_stance is None or self._walls is None:
            return jnp.zeros(players, jnp.bool_), jnp.full(players, STAND_EYE_HEIGHT, jnp.float32)
        grid = self._walls.sight_grid()
        prone = jnp.zeros(players, jnp.bool_) if intents.prone is None else intents.prone
        can, eye = jax.vmap(lambda at, yaw, down: bipod.deploy(grid, at, yaw, down))(motors.position, motors.yaw, prone)
        has = jnp.zeros(players, jnp.bool_).at[: self._learners].set(self._recoil_in_hand(core).has_bipod)
        return can & has, eye

    def _lean_blocked(self, motors: MotorState, intents: IntentArrays) -> Any:
        """Whether a wall beside each bot stops the lean it asks for (False without a lean switch or a hull field)."""
        if motors.lean is None or intents.lean is None or self._walls is None:
            return jnp.zeros(motors.yaw.shape[0], jnp.bool_)
        grid = (self._walls.floors, self._walls.free, self._walls.origin)
        return jax.vmap(lambda m, lean, low: leaning.blocked(grid, m, eye_height(m), lean, low))(
            motors, intents.lean, intents.crouch
        )

    def _wall_ahead(self, motors: MotorState, length: Any, table: Any = None, core: State | None = None) -> Any:
        """Whether a wall of the sight field is within the weapon's reach of each learner's eye along its view
        (False without the weapon-lowering switch or a hull field). `length` is what the upgrades of each held gun
        add to that reach. Where something of `table` (what breaks on the map) broke in `core`, there is no wall."""
        count = motors.yaw.shape[0]
        if motors.weapon_ready_at is None or self._walls is None:
            return jnp.zeros(count, jnp.bool_)
        grid = self._walls.sight_grid()
        reaches = jnp.float32(self.switches.weapon_reach + WEAPON_HALF_WIDTH) + length

        def ahead(motor: MotorState, reach: Any) -> Any:
            yaw, pitch = jnp.radians(motor.yaw), jnp.radians(motor.pitch)
            direction = jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)])
            eye = motor.position + jnp.array([0.0, 0.0, 1.0]) * eye_height(motor)
            end = eye + direction * reach
            past = core is not None and breakage.past_boards(table, 0, core.get("breaking_taken"), eye, end, grid)
            return ~line_clear(grid, eye, end) & ~jnp.asarray(past)

        return jax.vmap(ahead)(motors, reaches)

    @staticmethod
    def _renewed_hands(mine: dict[str, Any], back: Any) -> dict[str, Any]:
        """The learners' launchers (none in play: nothing), away for a bot that came back to life."""
        if "hands" not in mine:
            return {}
        hands = jax.tree.map(lambda leaf: jnp.where(back, jnp.zeros_like(leaf), leaf), mine["hands"])
        return {"hands": hands}

    def _renew(self, mine: dict[str, Any], back: Any, positions: Any, facing: Any = 0.0) -> dict[str, Any]:
        """A bot that came back to life starts over: a fresh motor where it stands, with its first view
        `facing`, no memory, no order on its way.
        `back`: the batch's mark of the new lives (``respawned``), also for a bot that died and came back within
        one tick."""
        motor0, carry0, queue0 = self._fresh
        motor0 = motor0._replace(position=positions, yaw=motor0.yaw * 0.0 + facing)

        def renew_of(came_back: Any) -> Callable[[Any, Any], Any]:
            def renew(fresh: Any, old: Any) -> Any:
                fresh = jnp.reshape(jnp.asarray(fresh), old.shape)
                return jnp.where(jnp.reshape(came_back, (-1,) + (1,) * (old.ndim - 1)), fresh, old)

            return renew

        renew, renew_learner = renew_of(back), renew_of(back[: self._learners])

        return {
            **mine,
            "climb_link": jnp.where(back, -1, mine["climb_link"]),
            "climb_time": jnp.where(back, 0, mine["climb_time"]),
            "fall_speed": jnp.where(back, 0.0, mine["fall_speed"]),
            "sighted": jnp.where(back[: self._learners], -1, mine["sighted"]),
            "ordered_to": jnp.where(back[: self._learners], -1, mine["ordered_to"]),
            **self._renewed_hands(mine, back[: self._learners]),
            "ray_age": jnp.where(back[: self._learners], 0, mine["ray_age"]),
            "view_punch": jnp.where(back[: self._learners, None], 0.0, mine["view_punch"]),
            "guard": jax.tree.map(
                lambda fresh, old: jnp.where(back[self._learners :], fresh, old),
                guard_state(back.shape[0] - self._learners),
                mine["guard"],
            ),
            "motor": jax.tree.map(renew, motor0, mine["motor"]),
            "carry": jax.tree.map(renew_learner, carry0, mine["carry"]),
            **(
                {}
                if "recoil" not in mine
                else {"recoil": jax.tree.map(renew_learner, _stack(_one_recoil(), 1, self._learners), mine["recoil"])}
            ),
            "queue": jax.tree.map(renew_learner, queue0, mine["queue"]),
            "script_queue": jax.tree.map(renew_of(back[self._learners :]), self._fresh_script, mine["script_queue"]),
            **(
                {}
                if "search" not in mine
                else {"search": mine["search"]._replace(pickup_status=jnp.where(back, PICKUP_NONE, mine["search"][0]))}
            ),
        }

    def _requests(self, core: State, own: State, intents: IntentArrays, live: Any, tick: Any) -> tuple[State, State]:
        """The learners' reload, throw, use and aim requests and their team orders, from what level 0 carries out
        (after the latency and the conflict rules), never from level 1's order itself. A request is made at a
        decision step, as the policies make theirs."""
        p = self._players[: self._learners]
        orders = command(intents._replace(move_to=jnp.full_like(intents.move_to, -1)), requests=True)
        decide = tick % self.policies._every == 0
        reload = orders.reload & live
        kind = jnp.where(live, orders.throw_kind, -1).astype(jnp.int32)
        area = jnp.where(live, orders.throw_area, -1).astype(jnp.int32)
        burst, semi = fire_flags(intents.fire_mode)
        plants = jnp.zeros_like(live) if orders.plant is None else orders.plant & live
        core = {
            **core,
            "fire_burst": core["fire_burst"].at[p].set(burst & live),
            "fire_semi": core["fire_semi"].at[p].set(semi & live),
            "reload_request": core["reload_request"].at[p].set(decide & reload),
            "reload_cancel": core["reload_cancel"].at[p].set(decide & ((kind >= 0) | plants)),
            "throw_request_kind": core["throw_request_kind"].at[p].set(jnp.where(decide, kind, -1)),
            "throw_request_area": core["throw_request_area"].at[p].set(jnp.where(decide, area, -1)),
        }
        if intents.sights is not None and "aim_held" in core:
            core["aim_held"] = core["aim_held"].at[p].set(intents.sights & live)
        if intents.use is not None and "use_press" in core:
            # The engagement takes the item in the tick of the press (`mapgen.sim.jaxdrops.play_tick`).
            core["use_press"] = core["use_press"].at[p].set(intents.use & live)
        if "detonate_request" in core and orders.detonate is not None:
            core["detonate_request"] = core["detonate_request"].at[p].set(decide & orders.detonate & live)
        if "plant_request" in core and orders.plant is not None and orders.take_back is not None:
            # Both are buttons that stay down while the order stands, so they are not bound to a decision.
            core["plant_request"] = core["plant_request"].at[p].set(plants)
            core["take_back_request"] = core["take_back_request"].at[p].set(orders.take_back & live)
        if orders.switch_to is not None:
            core["switch_to"] = core["switch_to"].at[p].set(jnp.where(decide & live, orders.switch_to, -1))
        if "aim_request" in core and orders.aim_group is not None:
            aim = jnp.where(decide, orders.aim_group.astype(jnp.int32), core["aim_request"][p])
            core["aim_request"] = core["aim_request"].at[p].set(aim)
        own = dict(own)
        for field in TeamOrders._fields:
            value = getattr(orders, field)
            for team, rows in self.team_rows.items():
                if value is not None and f"{field}.{team}" in own:
                    own[f"{field}.{team}"] = value[rows].astype(own[f"{field}.{team}"].dtype)
        return core, own


class _Same:
    """A key part equal only to another holding the same object; it keeps the object alive while the key is."""

    __slots__ = ("held",)

    def __init__(self, held: object) -> None:
        self.held = held

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _Same) and other.held is self.held

    def __hash__(self) -> int:
        return id(self.held)


def _ladder_tables(batch: JaxBatch) -> tuple[EpisodeLadders | None, Any]:
    """The batch's ladder edges as level 0 reads them (`EpisodeLadders`): one row for each, with the edge's foot and
    top, the area it starts in and the area at its other end; and the `_ladder_aims` of the rows. `None` for both on a
    map with no ladder."""
    ladder = np.asarray(batch._ladder)
    count = int(ladder.sum())
    most = room(batch.hull_field, "ladders", count)
    if not most:
        return None, None
    size = batch.size(most)
    ends = np.full((size, 1, 2, 3), np.nan, np.float32)
    links, areas = np.full(ends.shape[:2], -1, np.int32), np.zeros(len(ends), np.int32)
    ends[:count, 0] = np.asarray(batch._points)[ladder][:, 1:3]
    links[:count, 0], areas[:count] = np.asarray(batch._target)[ladder], np.asarray(batch._source)[ladder]
    ladders = EpisodeLadders(
        jnp.asarray(ends),
        jnp.asarray(links),
        jnp.asarray(areas),
        jnp.asarray(batch._rects),
        jnp.asarray(batch._centers),
        jnp.int32(np.asarray(batch._centers).shape[0]),
        jnp.float32(TICK),
    )
    return ladders, _ladder_aims(ladders)


class JumpLinks(NamedTuple):
    """The jump links of a map (J rows): the areas they join (indices), the last place on the ground before the jump
    (`foot`, J x 3), the first after it (`top`, J x 3), the way over the ground between them (J x 2, unit), and which of
    them only a jump at run speed passes (`run_up`, J)."""

    source: Any
    target: Any
    foot: Any
    top: Any
    way: Any
    run_up: Any


def rooms_of(sims: Sequence[SimMap]) -> dict[str, int]:
    """The most areas, ladder edges, open jump links and edges `closed` to stock bots of one of `sims`, for
    `mapgen.sim.mapshare.join_maps`."""
    links = [[e for _, e in sim.usable_edges("human")] for sim in sims]
    return {
        "areas": max(len(sim.areas) for sim in sims),
        "ladders": max(sum(e.kind == "ladder" for e in sim.edges) for sim in sims),
        "closed": max(sum(not e.stock_bots for e in sim.edges) for sim in sims),
        "jumps": max(sum(isinstance(e, JumpEdge) for e in edges) for edges in links),
    }


def _jump_tables(batch: JaxBatch) -> JumpLinks | None:
    """The batch's open jump links (`mapgen.sim.jumplinks`), or None on a map with none."""
    sim = batch.sim_map
    rows = by_map(sim, "jump links", lambda: [e for _, e in sim.usable_edges("human") if isinstance(e, JumpEdge)])
    most = room(batch.hull_field, "jumps", len(rows))
    if not most:
        return None
    index = {area.id: i for i, area in enumerate(sim.areas)}
    size = batch.size(most)
    source, target = np.full(size, -1, np.int32), np.full(size, -1, np.int32)
    foot, top, way = (np.zeros((size, n), np.float32) for n in (3, 3, 2))
    run_up = np.zeros(size, np.bool_)
    for k, e in enumerate(rows):
        source[k], target[k] = index[e.source], index[e.target]
        foot[k], top[k], run_up[k] = e.foot, e.top, e.run_up
        over = top[k, :2] - foot[k, :2]
        if not np.linalg.norm(over) > 1.0:
            # On a map without a mesh both ends are one point of the border.
            over = np.subtract(sim.areas[target[k]].center, sim.areas[source[k]].center)[:2].astype(np.float32)
        way[k] = over / max(float(np.linalg.norm(over)), 1e-6)
    return JumpLinks(*(jnp.asarray(leaf) for leaf in (source, target, foot, top, way, run_up)))


def _ladder_aims(ladders: EpisodeLadders) -> Any:
    """R x 3: where a scripted bot walks to take each ladder of `ladders`, `LADDER_REACH` past its foot into its face.
    A bot that comes from any side then moves into the face when it reaches the foot."""
    rows = jnp.arange(ladders.areas.shape[0])
    faces = jax.vmap(
        lambda k: ladder_face_directions(ladders.bounds, ladders.areas[k], ladders.links[k], ladders.centers)[0]
    )(rows)
    return ladders.ends[:, 0, 0].at[:, :2].add(LADDER_REACH * faces)


def on_nav(xy: Any, here: Any, ahead: Any) -> Any:
    """The point nearest to `xy` (... x 2) that a bot with no collision mesh can stand on: in the area it is in
    (`here`, a rectangle ... x 4), in the area its route goes to (`ahead`), or in the strip between the two, which
    joins areas that do not touch. A bot that heads for the middle of `ahead` slides along its area's border to the
    strip and never stops short of it."""
    low, high = jnp.maximum(here[..., :2], ahead[..., :2]), jnp.minimum(here[..., 2:], ahead[..., 2:])
    strip = jnp.concatenate([jnp.minimum(low, high), jnp.maximum(low, high)], axis=-1)
    rects = jnp.stack([here, strip, ahead], axis=-2)
    points = jnp.clip(xy[..., None, :], rects[..., :2], rects[..., 2:])
    best = jnp.argmin(((points - xy[..., None, :]) ** 2).sum(axis=-1), axis=-1)
    return jnp.take_along_axis(points, best[..., None, None], axis=-2)[..., 0, :]


def _steady_aim(orders: Any, errors: Any) -> Any:
    """The `aim_error` of the intents (B x 3) of bots whose `orders` went through `with_charge`. Who plants a charge or
    takes one back, within reach of the spot, looks at it with no aim error. That is a choice of this model: the error
    is that of a person who shoots, and at arm's length it turns the view by up to 30 degrees, off the surface that has
    to stay in view. On the way to a charge and for everything else the motor draws the error."""
    steady = (orders.plant | orders.take_back) & ~orders.has_move_point
    return jnp.where(steady[:, None], jnp.asarray([1.0, 0.0, 0.0], errors.dtype), errors)


def _joined(first: IntentArrays, second: IntentArrays) -> IntentArrays:
    """The intents of two groups of bots, one after the other. A field one group leaves out (None) is the other's
    value for "none": no lean, no aim group, no switch."""
    fields: dict[str, Any] = {}
    for name in IntentArrays._fields:
        a, b = getattr(first, name), getattr(second, name)
        if a is None and b is None:
            fields[name] = None
            continue
        # Place 0 of the gun list is a gun.
        none = -1 if name == "switch_to" else 0
        if a is None:
            a = jnp.zeros((jnp.shape(first.fire)[0], *jnp.shape(b)[1:]), jnp.asarray(b).dtype) + none
        if b is None:
            b = jnp.zeros((jnp.shape(second.fire)[0], *jnp.shape(a)[1:]), jnp.asarray(a).dtype) + none
        fields[name] = jnp.concatenate([jnp.asarray(a), jnp.asarray(b).astype(jnp.asarray(a).dtype)])
    return IntentArrays(**fields)


def _crouched(moved: MotorState, intents: IntentArrays) -> Any:
    """Whether each bot is crouched: the motor's stance, so a crouch takes its seconds and a slide counts (the eye
    is low); without an eye state (the crouch switch off) the intent's."""
    if moved.eye is None:
        return intents.crouch
    return low_stance(moved)


def _one_recoil() -> Any:
    """The recoil of one learner that has not fired (`level0recoil.initial` for one episode, as NumPy scalars so it
    can be built inside a traced step)."""
    long_ago = np.float32(level0recoil.LONG_AGO)
    return level0recoil.RecoilState(np.float32(0.0), np.int32(0), long_ago, np.zeros(2, np.float32), long_ago)


def _stack(tree: Any, rounds: int, players: int) -> Any:
    """`tree` (one bot's) repeated for every player of every round, as NumPy arrays."""
    return jax.tree.map(lambda leaf: np.broadcast_to(np.asarray(leaf), (rounds, players, *np.shape(leaf))).copy(), tree)


__all__ = [
    "LEARNED_ACTION",
    "SEARCH_RADIUS",
    "SEARCH_SECONDS",
    "Level0",
    "Level0Carry",
    "Level0Hook",
    "Level0Input",
    "Level0Switches",
    "delayed_order",
    "frozen_level0",
    "latency_steps",
    "learned_carry",
    "learned_intents",
    "learned_level0",
    "learner_input",
    "level0_carry",
    "level0_features",
    "order_queue",
    "own_rays",
    "pickup_progress",
    "scripted_level0",
    "under_order_rules",
    "waits_less",
]
