"""Data types, constants, weapon/recoil tables, and pure helpers for `mapgen.sim.level0hook`."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import Tracer

from mapgen.sim import (
    gunaim,
    kit_values,
    level0recoil,
    stamina,
    weightmotion,
)
from mapgen.sim import rays as ray_ring
from mapgen.sim.armour import group_factor
from mapgen.sim.bullet_damage import HIT_GROUPS
from mapgen.sim.constants import TICK
from mapgen.sim.guns import GUNS, MELEE_CLASS
from mapgen.sim.hullfield import (
    HullField,
)
from mapgen.sim.jaxbatch import JaxBatch, State
from mapgen.sim.jaxdrops import PICKUP_RANGE
from mapgen.sim.jaxmotor import (
    FIRE_WEAPON,
    NO_PRIMITIVE,
    PEEK_HOLD,
    PIE_CORNER,
    RAISE_SECONDS,
    SLACK,
    IntentArrays,
    MotorState,
    idle_intents,
    low_stance,
    still_slides,
    with_stamina,
)
from mapgen.sim.jumplinks import JumpEdge
from mapgen.sim.launcher_flight import acts_as
from mapgen.sim.launchers import load_table
from mapgen.sim.level0env import (
    DEFAULT_RAY_STEP,
    EpisodeLadders,
    ladder_face_directions,
)
from mapgen.sim.level0io import (
    ACTION,
    Level0Input,
    action_intents,
)
from mapgen.sim.level0order import (
    DRAW_SECONDS,
    KEPT,
    PICKUP_DONE,
    PICKUP_NONE,
    PICKUP_NOT_FOUND,
    PICKUP_UNDER_WAY,
    RELOAD_IN_SPRINT,
    Order,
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
    sprint_just_released,
    to_intents,
    with_use,
)
from mapgen.sim.map import LADDER_REACH, SimMap
from mapgen.sim.mapshare import by_map, fields_with, gates_of_one_size, hull_grid_of, map_arrays, room
from mapgen.sim.movement import RUN_SPEED
from mapgen.sim.sightfield import SightFieldError, grid_of

if TYPE_CHECKING:
    from mapgen.sim.kit_draw import DrawnGun

# The outputs of a learned level 0: the level-0 trainer's action without the lean and crouch choices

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
