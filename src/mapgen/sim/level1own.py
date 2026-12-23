"""Level 0's state of the learner's own bot, as level 1 sees it (`Level1Config.level0_state`).

Everything here is something the bot itself knows: its speed, its stance and whether the stance is changing, whether
its weapon is raised, its reload, its primitive and the hold left, its throw, its pickup and what level 0 did to its
last order (the conflict flag and the row one-hot of `mapgen.sim.level0order`). Nothing reads an enemy or the true
ammunition. With a level 0 plugged in, `read_level0` takes it from that level 0 and its motor. Without one the
learners move through the batch, not the motor, so the track (`setup`, `advance`, `read`: compiled functions of a
flat dict `track.TEAM.*`) plays the motor's timers from the orders
(stance change over `CROUCH_SECONDS` / `STAND_UP_SECONDS`, a lowered weapon for `RAISE_SECONDS` after a sprint, a
primitive from its start for its hold) and reads the reload off the gun hook.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0order
from mapgen.sim.jaxmotor import (
    CROUCH_SECONDS,
    NO_PRIMITIVE,
    PEEK,
    RAISE_SECONDS,
    STAND_UP_SECONDS,
    idle_intents,
    primitive_seconds,
)
from mapgen.sim.limits import SPRINT_ABOVE
from mapgen.sim.movement import RUN_SPEED

# `own_primitive_state`
PRIMITIVE_NONE, PRIMITIVE_UNDER_WAY, PRIMITIVE_DONE = 0, 1, 2


class OwnLevel0(NamedTuple):
    """R x L arrays (`conflict_rows` R x L x `level0order.ROW_WIDTH`); each field is an `Observation` field."""

    own_speed: Any
    own_crouch: Any
    own_prone: Any
    stance_changing: Any
    weapon_lowered: Any
    raise_in: Any
    reloading: Any
    reload_left: Any
    primitive_kind: Any
    primitive_state: Any
    hold_left: Any
    throwing: Any
    pickup_status: Any
    conflict_flag: Any
    conflict_rows: Any
    round_in_play: Any
    in_weapon_lower_zone: Any


# The fields of `OwnLevel0` that are the bot's own state (the last two are map knowledge).
LEVEL0_OWN_FIELDS: Final = OwnLevel0._fields[:-2]


def _reload_of(guns: Any, players: Any, shape: tuple[int, ...]) -> tuple[Any, Any]:
    """R x L: the seconds left of each bot's reload, and whether its gun reloads a round at a time. `guns` is the gun
    hook's (`gun_kind`, `gun_reload`, `gun_kit`, the table `by_round` of the kits), None without combat."""
    if guns is None:
        return jnp.zeros(shape, jnp.float32), jnp.zeros(shape, jnp.bool_)
    kind, reload, kit, by_round = guns
    left = jnp.where(kind[:, players] != 0, jnp.maximum(reload[:, players], 0.0), 0.0)
    return left.astype(jnp.float32), by_round[kit[:, players]]


@jax.jit
def read_level0(
    learners: dict[str, Any], *, rows: Any, players: Any, core: dict[str, Any], guns: Any, now: Any
) -> OwnLevel0:
    """What the bots know of their own level-0 state at `now` from the level 0 that plays them: `learners` is
    `mapgen.sim.level0hook.Level0Hook.learners_held` (`rows` the learners' rows in it), `core` the batch's
    `round_over`, `crouched`, `prone`, `respawns` and `lives`, `guns` as `_reload_of` takes it. A bot that has come
    back to life since the last tick has a fresh body: nothing under way."""
    motor, carry, velocity = jax.tree.map(
        lambda x: x[:, rows], (learners["motor"], learners["carry"], learners["velocity"])
    )
    # The next tick marks these lives as new (`JaxBatch._mark_new_lives`).
    fresh = (core["respawns"] != core["lives"])[:, players]
    zero = jnp.zeros(fresh.shape, jnp.float32)
    reload_left, _ = _reload_of(guns, players, fresh.shape)

    def left_until(when: Any) -> Any:
        return zero if when is None else jnp.where(fresh, 0.0, jnp.maximum(when - now, 0.0)).astype(jnp.float32)

    raise_in, changing = left_until(motor.weapon_ready_at), left_until(motor.stance_until)
    kind = jnp.where(fresh, NO_PRIMITIVE, motor.primitive).astype(jnp.int32)
    on, hold = kind != NO_PRIMITIVE, motor.primitive_hold
    speed = jnp.minimum(level0order.ordered_speed(carry.last_order), RUN_SPEED)
    left = primitive_seconds(kind, speed, hold) - (now - motor.primitive_since)
    done = left <= 1e-6
    # The hold starts when a peeking bot is out: until then all of it is left.
    left = jnp.where(kind == PEEK, jnp.minimum(left, hold), left)
    flag = jnp.where(fresh, level0order.KEPT, carry.flag).astype(jnp.int32)
    kept = jnp.arange(level0order.ROW_WIDTH) == 0
    prone = core["prone"][:, players].astype(jnp.bool_)
    return OwnLevel0(
        own_speed=jnp.where(fresh, 0.0, jnp.linalg.norm(velocity[..., :2], axis=-1) / RUN_SPEED).astype(jnp.float32),
        # The batch's mark is about the height of the eye, so it is set for a prone bot too.
        own_crouch=core["crouched"][:, players].astype(jnp.bool_) & ~prone,
        own_prone=prone,
        stance_changing=changing > 1e-6,
        weapon_lowered=raise_in > 1e-6,
        raise_in=raise_in,
        reloading=reload_left > 0,
        reload_left=reload_left,
        primitive_kind=kind,
        primitive_state=jnp.where(on, jnp.where(done, PRIMITIVE_DONE, PRIMITIVE_UNDER_WAY), PRIMITIVE_NONE).astype(
            jnp.int32
        ),
        hold_left=jnp.where(on & ~done, left, 0.0).astype(jnp.float32),
        throwing=~fresh & carry.throwing.astype(jnp.bool_),
        pickup_status=jnp.where(fresh, level0order.PICKUP_NONE, carry.pickup_status),
        conflict_flag=flag,
        conflict_rows=jnp.where(fresh[..., None], kept, carry.row.astype(jnp.bool_)),
        round_in_play=_in_play(core, fresh.shape),
        in_weapon_lower_zone=jnp.zeros(fresh.shape, jnp.bool_),
    )


def _in_play(core: dict[str, Any], shape: tuple[int, ...]) -> Any:
    return ~core["round_over"][:, None] & jnp.ones(shape, jnp.bool_)


# The timers of the track and their value in a fresh body, in 32 bits.
_TIMERS: Final = {
    "crouch": (np.bool_, False),
    "stance_until": (np.float32, 0.0),
    "lowered_until": (np.float32, 0.0),
    "speed": (np.float32, 0.0),
    "primitive": (np.int32, NO_PRIMITIVE),
    "primitive_side": (np.int32, 1),
    "primitive_since": (np.float32, 0.0),
    "primitive_hold": (np.float32, 0.0),
    # From the order to sprint on, also while the bot still speeds up, as the motor counts it.
    "sprint_time": (np.float32, 0.0),
    # The last time the bot had sprinted up to, as in `level0hook.Level0Carry`: -1 before any sprint of its life.
    "sprinted_at": (np.float32, -1.0),
    # The pickup state level 0 reported last (`report`).
    "pickup_status": (np.int32, level0order.PICKUP_NONE),
}
# What the rows of level 0 read of the last order, with its dtype and the size behind R x L.
_LAST: Final = {
    "crouch": (np.bool_, ()),
    "fire": (np.bool_, ()),
    "has_aim_point": (np.bool_, ()),
    "aim_point": (np.float32, (3,)),
    "speed": (np.float32, ()),
    "primitive": (np.int32, ()),
    "primitive_side": (np.int32, ()),
    "primitive_hold": (np.float32, ()),
    "reload": (np.bool_, ()),
    "throw_kind": (np.int32, ()),
    "throw_area": (np.int32, ()),
}


def setup(rounds: int, team: int, learners: int) -> dict[str, Any]:
    """The track of `team`'s learners before any step: `track.TEAM.*`, R x L each."""
    shape = (rounds, learners)
    state: dict[str, Any] = {f"track.{team}.{n}": np.full(shape, value, dtype) for n, (dtype, value) in _TIMERS.items()}
    state |= {f"track.{team}.last.{n}": np.zeros((*shape, *tail), dtype) for n, (dtype, tail) in _LAST.items()}
    state[f"track.{team}.has_last"] = np.zeros(shape, np.bool_)
    return jax.tree.map(jnp.asarray, state)


def last_orders(orders: Any) -> dict[str, Any]:
    """What `advance` keeps and reads of `orders` (a `HeadOrders` of R x L arrays)."""
    return {n: getattr(orders, n) for n in _LAST}


@jax.jit
def moved_since(position: Any, start: Any, respawns: Any, *, before: Any) -> Any:
    """R x A: how far each agent went since it stood at `start` (R x A x 3, of which the
    first two count). One whose count of `respawns` is not that
    of `before` came back to life: it did not run from where it died to its spawn."""
    moved = jnp.linalg.norm(position[:, :, :2] - start[:, :, :2], axis=-1)
    return jnp.where(respawns != before, 0.0, moved)


@functools.partial(jax.jit, static_argnames=("team",))
def advance(
    memory: Mapping[str, Any],
    *,
    team: int,
    orders: dict[str, Any],
    moved: Any,
    players: Any,
    died: Any,
    now: Any,
    dt: Any,
) -> dict[str, Any]:
    """Play one step of `dt` seconds that ended at `now`: `orders` (`last_orders`) and `moved` (R x A, of which
    `players` are the learners: how far each went, in units). A learner in `died` (R x A) respawned in the step: its
    jump is not movement, so its speed is zero and its timers start over. Returns `memory` with the new track."""
    old = {n: memory[f"track.{team}.{n}"] for n in _TIMERS}
    last = {
        n: jnp.broadcast_to(orders[n], memory[f"track.{team}.last.{n}"].shape).astype(t) for n, (t, _) in _LAST.items()
    }
    died, moved = died[:, players].astype(jnp.bool_), moved[:, players]
    moved = jnp.where(died, 0.0, moved)
    fresh = {
        n: jnp.where(died, _TIMERS[n][1], old[n]) for n in ("crouch", "stance_until", "lowered_until", "primitive")
    }
    crouch = last["crouch"]
    change = crouch != fresh["crouch"]
    seconds = jnp.where(crouch, CROUCH_SECONDS, STAND_UP_SECONDS)
    speed = (moved / dt).astype(jnp.float32)
    sprinting = speed > SPRINT_ABOVE
    ordered = (last["speed"] > SPRINT_ABOVE) & ~crouch & (speed > 0)
    sprint_time = jnp.where(ordered | sprinting, old["sprint_time"] + dt, 0.0)
    sprint_time = jnp.where(died, 0.0, sprint_time).astype(jnp.float32)
    sprinted_at = jnp.where(died, -1.0, old["sprinted_at"])
    prim, side, hold = last["primitive"], last["primitive_side"], last["primitive_hold"]
    same = (prim == fresh["primitive"]) & (side == old["primitive_side"]) & (hold == old["primitive_hold"])
    restart = (prim != NO_PRIMITIVE) & ~same
    new = {
        "crouch": crouch,
        "stance_until": jnp.where(change, now - dt + seconds, fresh["stance_until"]),
        "lowered_until": jnp.where(sprinting, now + RAISE_SECONDS, fresh["lowered_until"]),
        "speed": speed,
        "primitive": prim,
        "primitive_side": side,
        "primitive_since": jnp.where(restart, now - dt, old["primitive_since"]),
        "primitive_hold": hold,
        "sprint_time": sprint_time,
        "sprinted_at": jnp.where(sprint_time > 0, now, sprinted_at),
        "pickup_status": old["pickup_status"],
    }
    out = dict(memory)
    out |= {f"track.{team}.{n}": v.astype(_TIMERS[n][0]) for n, v in new.items()}
    out |= {f"track.{team}.last.{n}": v for n, v in last.items()}
    out[f"track.{team}.has_last"] = jnp.ones_like(memory[f"track.{team}.has_last"])
    return out


def report(memory: Mapping[str, Any], *, team: int, status: Any) -> dict[str, Any]:
    """Keep level 0's `pickup_status` (R x L, `mapgen.sim.level0order` PICKUP_*): the rows read it until the next
    report."""
    name = f"track.{team}.pickup_status"
    return {**memory, name: jnp.asarray(status, jnp.int32).reshape(memory[name].shape)}


@functools.partial(jax.jit, static_argnames=("team",))
def read(
    memory: Mapping[str, Any], *, team: int, now: Any, position: Any, players: Any, core: dict[str, Any], guns: Any
) -> OwnLevel0:
    """What the bots know of their own level-0 state at `now` from their track: `position` (R x A x 3, of which
    `players` are the learners), `core` the batch's `round_over`, `guns` as `_reload_of` takes it."""
    t = {n: memory[f"track.{team}.{n}"] for n in _TIMERS}
    shape = t["crouch"].shape
    zero = jnp.zeros(shape, jnp.float32)
    reload_left, by_round = _reload_of(guns, players, shape)
    changing = t["stance_until"] > now + 1e-6
    raise_in = jnp.maximum(t["lowered_until"] - now, 0.0).astype(jnp.float32)
    on = t["primitive"] != NO_PRIMITIVE
    elapsed = now - t["primitive_since"]
    done = on & (elapsed >= t["primitive_hold"])
    state = jnp.where(on, jnp.where(done, PRIMITIVE_DONE, PRIMITIVE_UNDER_WAY), PRIMITIVE_NONE).astype(jnp.int32)
    left = jnp.where(on & ~done, t["primitive_hold"] - elapsed, 0.0).astype(jnp.float32)
    flag, rows = _conflict(
        memory, team, now=now, position=position[:, players], reloading=reload_left > 0, by_round=by_round
    )
    return OwnLevel0(
        own_speed=t["speed"] / RUN_SPEED,
        own_crouch=t["crouch"],
        own_prone=zero > 0,  # only a level 0 carries out a prone order
        stance_changing=changing,
        weapon_lowered=raise_in > 0,
        raise_in=raise_in,
        reloading=reload_left > 0,
        reload_left=reload_left,
        primitive_kind=t["primitive"],
        primitive_state=state,
        hold_left=left,
        throwing=zero > 0,
        pickup_status=t["pickup_status"],
        conflict_flag=flag,
        conflict_rows=rows,
        round_in_play=_in_play(core, shape),
        in_weapon_lower_zone=zero > 0,
    )


def _conflict(
    memory: Mapping[str, Any], team: int, *, now: Any, position: Any, reloading: Any, by_round: Any
) -> tuple[Any, Any]:
    """The flag and the row one-hot level 0 gives the last order, for each learner; kept before the first order. The
    rows read the bot's sprint time and the end of its last sprint, its raised weapon and the reload under way; a bot
    has no throw or pickup under way here."""
    shape = reloading.shape
    n = shape[0] * shape[1]

    def flat(x: Any, *tail: int) -> Any:
        return x.reshape(n, *tail)

    def held(name: str, *tail: int) -> Any:
        return flat(memory[f"track.{team}.last.{name}"], *tail)

    point = held("aim_point", 3)
    intents = idle_intents(n)._replace(
        crouch=held("crouch"),
        fire=held("fire"),
        has_aim_point=held("has_aim_point"),
        aim_point=point,
        speed=held("speed"),
        primitive=held("primitive"),
        primitive_point=point,
        primitive_side=held("primitive_side"),
        reload=held("reload"),
        throw_kind=held("throw_kind"),
        throw_area=held("throw_area"),
    )
    order = level0order.order_from_intents(
        intents,
        primitive_hold=held("primitive_hold"),
        has_pickup=jnp.zeros(n, jnp.bool_),
        pickup_point=jnp.zeros((n, 3), jnp.float32),
        pickup_status=jnp.zeros(n, jnp.int32),
    )
    lowered_until = flat(memory[f"track.{team}.lowered_until"])
    ctx = level0order.OrderContext(
        now=jnp.full(n, now, jnp.float32),
        position=flat(position, 3),
        round_by_round=flat(by_round),
        weapon_lowered=lowered_until > now,
        draw_ready_at=jnp.zeros(n, jnp.float32),
        throw_point=jnp.zeros((n, 3), jnp.float32),
        sprint_time=flat(memory[f"track.{team}.sprint_time"]),
        throwing=jnp.zeros(n, jnp.bool_),
        throw_kind=jnp.full(n, -1, jnp.int32),
        throw_area=jnp.full(n, -1, jnp.int32),
        reloading=flat(reloading),
        allow_reload_sprint=jnp.full(n, level0order.RELOAD_IN_SPRINT),
        sprint_released=level0order.sprint_just_released(now, flat(memory[f"track.{team}.sprinted_at"])),
    )
    _, flag, rows = jax.vmap(level0order.resolve)(order, ctx)
    first = memory[f"track.{team}.has_last"]
    kept = jnp.arange(level0order.ROW_WIDTH) == 0
    return (
        jnp.where(first, flag.reshape(shape), level0order.KEPT).astype(jnp.int32),
        jnp.where(first[..., None], rows.reshape(*shape, level0order.ROW_WIDTH), kept),
    )


__all__ = [
    "LEVEL0_OWN_FIELDS",
    "PRIMITIVE_DONE",
    "PRIMITIVE_NONE",
    "PRIMITIVE_UNDER_WAY",
    "OwnLevel0",
    "advance",
    "last_orders",
    "moved_since",
    "read",
    "read_level0",
    "report",
    "setup",
]
