"""The throw, reload and draw-time checks of the grenade exam: a level 0 played through the order rules.

A throw is a timeline, not one decision, so these checks run a `mapgen.sim.level0hook.Level0` behind the conflict
rules (`under_order_rules`) over a short scripted order sequence, one level-0 step (`TICK`) each, and read the
intents it gives. Each check names the rule it grades and reports a number next to its verdict:

- `throw_pressed_and_released` (fire + throw): the throw ordered together with fire is pressed at once and released
  at the next step, with no round left in the step of the press;
- `first_round_after_draw` (fire + throw): the first round after the release comes no sooner than the gun's draw
  time later, and does come;
- `throw_over_reload`: a throw ordered during a reload cancels the reload and is pressed in the same step;
- `throw_while_moving` (primitive + throw): the primitive and its move go on, the view goes to the throw point and
  no round leaves;
- `speed_held_while_throwing`: the ordered run speed and move point stay through the throw;
- `no_throw_in_a_sprint`: a throw ordered in a sprint is refused and the sprint speed stays;
- `committed_throw`: a pressed throw is released at the next step although the order no longer throws, or throws
  something else.

The draw time is the interim stand-in (`mapgen.sim.level0order.DRAW_SECONDS`) until the weapon's is measured.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import TICK
from mapgen.sim.jaxmotor import PEEK, SLACK, IntentArrays, idle_intents
from mapgen.sim.level0hook import Level0, Level0Carry, level0_carry, under_order_rules
from mapgen.sim.level0io import SKILLS, Level0Input, lookahead_input
from mapgen.sim.level0order import DRAW_SECONDS, PICKUP_NONE, Order, order_from_intents
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.settings import DEFAULT_KNOBS

CHECKS: Final = (
    "throw_pressed_and_released",
    "first_round_after_draw",
    "throw_over_reload",
    "throw_while_moving",
    "speed_held_while_throwing",
    "no_throw_in_a_sprint",
    "committed_throw",
)
FRAG: Final = 0
SMOKE: Final = 1
THROW_AREA: Final = 3
THROW_POINT: Final = (500.0, 0.0, 0.0)
MOVE_POINT: Final = (300.0, 100.0, 0.0)
# Steps played after the press: enough for the draw time of the interim stand-in plus a few more.
STEPS: Final = 14


def _order(**changes: Any) -> Order:
    one = jax.tree.map(lambda leaf: leaf[0], idle_intents(1))
    order = order_from_intents(
        one._replace(urgency=None),
        primitive_hold=jnp.float32(0.0),
        has_pickup=jnp.asarray(False),
        pickup_point=jnp.zeros(3, jnp.float32),
        pickup_status=jnp.int32(PICKUP_NONE),
    )
    return order._replace(**{k: jnp.asarray(v) for k, v in changes.items()})


def _own(step: int, **changes: Any) -> Level0Input:
    own = Level0Input(
        position=jnp.zeros(3, jnp.float32),
        view=jnp.zeros(2, jnp.float32),
        velocity=jnp.zeros(3, jnp.float32),
        crouched=jnp.asarray(False),
        ammo_estimate=jnp.float32(30.0),
        reloading=jnp.asarray(False),
        weapon_ready=jnp.asarray(True),
        rays=jnp.zeros((4, 2), jnp.float32),
        now=jnp.float32(step * TICK),
        sprint_time=jnp.float32(0.0),
        round_by_round=jnp.asarray(False),
        throw_point=jnp.asarray(THROW_POINT, jnp.float32),
        # The checks give a single move point: no route point after it.
        lookahead=lookahead_input(jnp.zeros(3, jnp.float32), jnp.zeros(3, jnp.float32), jnp.asarray(False)),
        skill=jnp.asarray([getattr(DEFAULT_KNOBS, name) for name in SKILLS], jnp.float32),
    )
    return own._replace(**{k: jnp.asarray(v) for k, v in changes.items()})


def _throw(kind: int = FRAG, **changes: Any) -> Order:
    return _order(throw_kind=kind, throw_area=THROW_AREA, **changes)


Turn = tuple[Order, dict[str, Any]]


@functools.partial(jax.jit, static_argnums=(0,))
def _jit_ruled(
    ruled: Level0, state: Any, carry: Level0Carry, own: Level0Input, order: Order
) -> tuple[IntentArrays, Any]:
    return ruled(state, carry, own, order)


def play(level0: Level0, turns: list[Turn]) -> list[tuple[IntentArrays, Level0Carry]]:
    """The intents and carry after each of `turns` (an order and the bot's own state that step), one `TICK` apart,
    from the start state, with `level0` behind the order rules."""
    ruled = under_order_rules(level0)
    carry = level0_carry()
    out = []
    for step, (order, own) in enumerate(turns):
        intents, carry = _jit_ruled(ruled, None, carry, _own(step, **own), order)
        out.append((intents, carry))
    return out


def _fires(played: list[tuple[IntentArrays, Level0Carry]]) -> list[bool]:
    return [bool(i.fire) for i, _ in played]


def _throws(played: list[tuple[IntentArrays, Level0Carry]]) -> list[int]:
    return [int(i.throw_kind) for i, _ in played]


def _result(passed: bool, value: float) -> dict[str, Any]:
    return {"passed": bool(passed), "value": float(value)}


def _after_a_throw(level0: Level0) -> tuple[dict[str, Any], dict[str, Any]]:
    fire = _order(fire=True)
    turns: list[Turn] = [(_throw(fire=True), {})] + [(fire, {}) for _ in range(STEPS)]
    played = play(level0, turns)
    throws, fires = _throws(played), _fires(played)
    pressed = throws[0] == FRAG and not fires[0] and not bool(played[1][1].throwing) and throws[1] == FRAG
    first = next((i for i in range(2, len(fires)) if fires[i]), None)
    release = TICK
    early = any(fires[i] for i in range(len(fires)) if i * TICK < release + DRAW_SECONDS - SLACK)
    seconds = float("nan") if first is None else first * TICK - release
    return _result(pressed, 0.0), _result(first is not None and not early, seconds)


def _over_reload(level0: Level0) -> dict[str, Any]:
    reload = _order(reload=True)
    played = play(level0, [(reload, {}), (_throw(), {"reloading": True}), (_order(), {})])
    pressed_at = next((i for i, k in enumerate(_throws(played)) if k >= 0), None)
    cancelled = not bool(played[1][0].reload)
    return _result(cancelled and pressed_at == 1, float("nan") if pressed_at is None else (pressed_at - 1) * TICK)


def _while_moving(level0: Level0) -> tuple[dict[str, Any], dict[str, Any]]:
    peek = _order(primitive=PEEK, primitive_side=1, primitive_hold=1.0, fire=True)
    order = _throw(primitive=PEEK, primitive_side=1, primitive_hold=1.0, fire=True)
    out = play(level0, [(peek, {}), (order, {})])[1][0]
    point = np.asarray(out.aim_point)
    on_throw = bool(out.has_aim_point) and bool(np.allclose(point, THROW_POINT)) and int(out.aim_at) == -1
    peek_goes_on = int(out.primitive) == PEEK and int(out.primitive_side) == 1
    primitive = _result(peek_goes_on and on_throw and not bool(out.fire) and int(out.throw_kind) == FRAG, 0.0)
    move = _order(has_move_point=True, move_point=MOVE_POINT, speed=RUN_SPEED)
    held = play(level0, [(move, {}), (move._replace(throw_kind=jnp.int32(FRAG), throw_area=jnp.int32(THROW_AREA)), {})])
    after = held[1][0]
    speed = float(after.speed)
    ok = (
        bool(after.has_move_point)
        and bool(np.allclose(np.asarray(after.move_point), MOVE_POINT))
        and speed == RUN_SPEED
        and int(after.throw_kind) == FRAG
    )
    return primitive, _result(ok, speed)


def _in_a_sprint(level0: Level0) -> dict[str, Any]:
    sprint = _order(has_move_point=True, move_point=MOVE_POINT, speed=SPRINT_SPEED)
    out = play(level0, [(sprint, {}), (_throw(has_move_point=True, move_point=MOVE_POINT, speed=SPRINT_SPEED), {})])[1][
        0
    ]
    return _result(int(out.throw_kind) == -1 and float(out.speed) == SPRINT_SPEED, float(out.speed))


def _committed(level0: Level0) -> dict[str, Any]:
    played = play(level0, [(_throw(FRAG), {}), (_throw(SMOKE), {}), (_order(), {})])
    # The frag pressed first is released next step though the order now asks for a smoke; nothing is pressed after.
    ok = _throws(played)[:3] == [FRAG, FRAG, -1]
    return _result(ok, float(sum(k >= 0 for k in _throws(played))))


def check(level0: Level0) -> dict[str, dict[str, Any]]:
    """Every check of `CHECKS` for `level0`: its verdict and the number it was graded on."""
    pressed, first_round = _after_a_throw(level0)
    primitive, speed = _while_moving(level0)
    results = {
        "throw_pressed_and_released": pressed,
        "first_round_after_draw": first_round,
        "throw_over_reload": _over_reload(level0),
        "throw_while_moving": primitive,
        "speed_held_while_throwing": speed,
        "no_throw_in_a_sprint": _in_a_sprint(level0),
        "committed_throw": _committed(level0),
    }
    return {name: results[name] for name in CHECKS}


Check = Callable[[Level0], dict[str, dict[str, Any]]]

__all__ = ["CHECKS", "check", "play"]
