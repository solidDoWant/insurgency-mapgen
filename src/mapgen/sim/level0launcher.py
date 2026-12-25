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
from mapgen.sim.launcher_flight import KIT_LAUNCHERS, under_gun
from mapgen.sim.launchers import load_table
from mapgen.sim.level0guns import launcher_values
from mapgen.sim.level0order import Order

LAUNCHER: Final = KINDS.index("launcher")


class Hands(NamedTuple):
    """`out`: the launcher is in the hands (or on its way there). `until`: when the switch or the reload under way ends.
    `reloading`: what is under way is a reload. `held`: the rounds the bot held at the last step. `empty`: the launcher
    was fired and not reloaded; it stays so when it is put away. `launcher`: which launcher it is, for a bot whose kit
    has two (a row of `launcher_flight.KIT_LAUNCHERS`)."""

    out: Any
    until: Any
    reloading: Any
    held: Any
    empty: Any
    launcher: Any


class Times(NamedTuple):
    """The seconds of one launcher (`level0guns.launcher_values`). The put-away times end when the hands are free: the
    gun's own draw comes after them (`mapgen.sim.jaxguns.tick`). In the same way `take_out` starts when the gun is put
    away, which takes the gun's holster time. A launcher under the gun (`separate` false) leaves the gun in the hands:
    there is no holster, and its measured put-away times hold the gun's draw. Numbers, or arrays with one value for each
    bot."""

    take_out: Any
    put_away: Any
    put_away_after_fire: Any
    reload: Any
    separate: Any = True


def times_of(row: str) -> Times:
    """The times of the launcher table's `row`. A launcher of its own whose put-away time already holds the gun's draw
    is refused, because the draw would count twice."""
    values = launcher_values(row)
    separate = not under_gun(load_table()[row])
    if separate != bool(values["adds_draw"]):
        raise ValueError(f"the put-away time of {row} and its place, under the gun or not, do not fit together")
    away = values["switch_out_time"]
    after_fire = values.get("switch_out_time_after_fire", away)
    return Times(values["switch_time"], away, after_fire, values["reload_time"], separate)


def kit_times() -> Times:
    """The times of each of `launcher_flight.KIT_LAUNCHERS`, as arrays."""
    *seconds, separate = zip(*map(times_of, KIT_LAUNCHERS), strict=True)
    return Times(*(jnp.asarray(cell, jnp.float32) for cell in seconds), jnp.asarray(separate, jnp.bool_))


def fresh(shape: tuple[int, ...]) -> Hands:
    """The hands of learners that have taken no launcher out, on the host."""
    no = np.zeros(shape, bool)
    none = np.zeros(shape, np.int32)
    return Hands(no, np.zeros(shape, np.float32), no.copy(), none, no.copy(), none.copy())


def step(  # noqa: PLR0917
    hands: Hands,
    times: Times,
    *,
    wants: Any,
    held: Any,
    free: Any,
    now: Any,
    holster: Any,
    launcher: Any = None,
) -> Hands:
    """The hands at `now`. `wants`: the order asks for the launcher; `held`: the rounds the bot holds now; `free`: no
    grenade is in its hands; `holster`: the seconds that putting its gun away takes. A round less than at the last step
    is the one it fired. `launcher`: which launcher its next round is for; another one than that in its hands is put away
    first, and `times` are those of `hands_on`."""
    launcher = hands.launcher if launcher is None else launcher
    same = launcher == hands.launcher
    wants = wants & (held > 0)
    busy = hands.until > now
    fired = hands.out & (held < hands.held)
    # The first round of a bot that held none is loaded (a new launcher, or a resupply).
    empty = same & (fired | (hands.empty & (hands.held > 0)))
    reloads = hands.out & empty & (fired | ~busy) & wants & (times.reload > 0)
    drops = hands.out & ((fired & ~reloads) | (~fired & ~busy & ~(wants & same)))
    takes = ~hands.out & ~busy & wants & free
    wait = jnp.where(
        reloads,
        times.reload,
        jnp.where(
            takes,
            jnp.where(times.separate, holster, 0.0) + times.take_out,
            jnp.where(fired, times.put_away_after_fire, times.put_away),
        ),
    )
    until = jnp.where(reloads | drops | takes, now + wait, hands.until).astype(jnp.float32)
    reloading = reloads | (hands.reloading & (until > now))
    kept = jnp.where(takes, launcher, hands.launcher)
    return Hands((hands.out | takes) & ~drops, until, reloading, held, empty & ~reloads, kept)


def hands_on(hands: Hands, launcher: Any) -> Any:
    """The launcher that a switch or a reload is about: the one in the hands, else the next one (`launcher`)."""
    return jnp.where(hands.out, hands.launcher, launcher)


def ready(hands: Hands, now: Any) -> Any:
    """The launcher is up and loaded: a press of fire sends the round off."""
    return hands.out & (hands.until <= now) & (hands.held > 0) & ~hands.empty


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


def hands_free_at(hands: Hands, before: Any, now: Any, draw: Any = 0.0) -> Any:
    """When the hands are free for the gun (`before`: by the grenades alone). With the launcher out they are not. The
    gun's draw comes after this moment, so what of it is already in the put-away time (`draw`, seconds) goes off."""
    until = jnp.where(hands.out, now + jnp.float32(2 * TICK), jnp.where(hands.until > now, hands.until - draw, before))
    return jnp.maximum(before, until).astype(jnp.float32)


def view_direction(view: Any) -> Any:
    """The unit vectors (... x 3) of views (... x 2: yaw and pitch in degrees, up is positive)."""
    yaw, pitch = jnp.radians(view[..., 0]), jnp.radians(view[..., 1])
    return jnp.stack([jnp.cos(pitch) * jnp.cos(yaw), jnp.cos(pitch) * jnp.sin(yaw), jnp.sin(pitch)], axis=-1)
