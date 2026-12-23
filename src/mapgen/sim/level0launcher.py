"""The launcher in the hands of a learned level 0 that plays under level 1 (`mapgen.sim.level0hook`).

Level 1's launcher order (a throw order of the launcher kind) says only that the bot wants its launcher out and what it
aims at. The bot then does what a player does, and what its level 0 learned in the launcher episodes of its training:
it takes the launcher out (the table's switch time), aims with its own view, fires when its network presses fire, and
puts the launcher away again. The round leaves along the view (`launch_direction` of the core state). It reloads when
the order stays and it holds another round. An order that ends before the shot puts the launcher away unfired.

One `Hands` per learner, all leaves with the learners as their axis. Times are seconds of the round."""

from __future__ import annotations

from typing import Any, Final, NamedTuple

import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.explosive_use import KINDS
from mapgen.sim.launcher_flight import KIT_LAUNCHERS
from mapgen.sim.level0guns import launcher_values
from mapgen.sim.level0order import Order

LAUNCHER: Final = KINDS.index("launcher")


class Hands(NamedTuple):
    """`out`: the launcher is in the hands (or on its way there). `until`: when the switch or the reload under way ends.
    `reloading`: what is under way is a reload. `held`: the rounds the bot held at the last step."""

    out: Any
    until: Any
    reloading: Any
    held: Any


class Times(NamedTuple):
    """The seconds of one launcher (`level0guns.launcher_values`). The put-away times end when the hands are free: the
    gun's own draw comes after them (`mapgen.sim.jaxguns.tick`). In the same way `take_out` starts when the gun is put
    away, which takes the gun's holster time. Numbers, or arrays with one value for each bot."""

    take_out: Any
    put_away: Any
    put_away_after_fire: Any
    reload: Any


# The LAW's times, the lengths of the sequences of its own view model (``v_law``): ``ACT_VM_DRAW``, ``ACT_VM_HOLSTER``
# and, right after it fired, ``ACT_VM_HOLSTER_EMPTY`` (41 frames at 31 a second, as the AT4's measured 1.29 s).
LAW_TIMES: Final = Times(take_out=1.0468, put_away=1.0, put_away_after_fire=1.2903, reload=0.0)


def times_of(row: str) -> Times:
    """The times of the launcher table's `row`. A row whose put-away time already holds the gun's draw is refused,
    because the draw would count twice."""
    if row == "weapon_law":
        return LAW_TIMES
    values = launcher_values(row)
    if not values["adds_draw"]:
        raise ValueError(f"the put-away time of {row} includes the draw of the gun, which the engagement adds itself")
    away = values["switch_out_time"]
    return Times(values["switch_time"], away, values.get("switch_out_time_after_fire", away), values["reload_time"])


def kit_times() -> Times:
    """The times of each of `launcher_flight.KIT_LAUNCHERS`, as arrays."""
    return Times(*(jnp.asarray(cell, jnp.float32) for cell in zip(*map(times_of, KIT_LAUNCHERS), strict=True)))


def fresh(shape: tuple[int, ...]) -> Hands:
    """The hands of learners that have taken no launcher out, on the host."""
    return Hands(np.zeros(shape, bool), np.zeros(shape, np.float32), np.zeros(shape, bool), np.zeros(shape, np.int32))


def step(hands: Hands, times: Times, *, wants: Any, held: Any, free: Any, now: Any, holster: Any) -> Hands:
    """The hands at `now`. `wants`: the order asks for the launcher; `held`: the rounds the bot holds now; `free`: no
    grenade is in its hands; `holster`: the seconds that putting its gun away takes. A round less than at the last step
    is the one it fired."""
    wants = wants & (held > 0)
    busy = hands.until > now
    fired = hands.out & (held < hands.held)
    reloads = fired & wants & (times.reload > 0)
    drops = hands.out & ((fired & ~reloads) | (~fired & ~busy & ~wants))
    takes = ~hands.out & ~busy & wants & free
    wait = jnp.where(
        reloads,
        times.reload,
        jnp.where(takes, holster + times.take_out, jnp.where(fired, times.put_away_after_fire, times.put_away)),
    )
    until = jnp.where(reloads | drops | takes, now + wait, hands.until).astype(jnp.float32)
    return Hands((hands.out | takes) & ~drops, until, reloads | (hands.reloading & (until > now)), held)


def ready(hands: Hands, now: Any) -> Any:
    """The launcher is up and loaded: a press of fire sends the round off."""
    return hands.out & (hands.until <= now) & (hands.held > 0)


def busy(hands: Hands, now: Any) -> Any:
    """The launcher is in the hands, or on its way to or from them: the gun is not."""
    return hands.out | (hands.until > now)


def carried_out(order: Order, hands: Hands, now: Any) -> Order:
    """`order` as level 0 reads it. The launcher is in no throw order there: the order aims and fires, as in the
    launcher episodes of its training, and the inputs say what is in its hands. With the launcher in the hands, or on
    its way to or from them, the bot throws no grenade, reloads no gun and takes no other gun."""
    held = busy(hands, now)
    no_throw = held | (jnp.asarray(order.throw_kind) == LAUNCHER)
    return order._replace(
        throw_kind=jnp.where(no_throw, -1, order.throw_kind),
        throw_area=jnp.where(no_throw, -1, order.throw_area),
        reload=order.reload & ~held,
        switch_to=None if order.switch_to is None else jnp.where(held, -1, order.switch_to),
    )


def hands_free_at(hands: Hands, before: Any, now: Any) -> Any:
    """When the hands are free for the gun (`before`: by the grenades alone). With the launcher out they are not."""
    until = jnp.where(hands.out, now + jnp.float32(2 * TICK), jnp.where(hands.until > now, hands.until, before))
    return jnp.maximum(before, until).astype(jnp.float32)


def view_direction(view: Any) -> Any:
    """The unit vectors (... x 3) of views (... x 2: yaw and pitch in degrees, up is positive)."""
    yaw, pitch = jnp.radians(view[..., 0]), jnp.radians(view[..., 1])
    return jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
