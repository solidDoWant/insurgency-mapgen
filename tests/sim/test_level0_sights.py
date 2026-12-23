"""The raised sights in the motor and in level 0's own environment (`mapgen.sim.sights`)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0order, weightmotion
from mapgen.sim.jaxmotor import NEVER, STAND_EYE_HEIGHT, MotorState, idle_intents, motor_state, motor_step
from mapgen.sim.level0env import Level0Config, reset, step, with_order
from tests.sim.level0_shared import SMALL

GOLDEN = Path(__file__).parents[1] / "fixtures" / "engine_golden.json"
UP = jnp.bool_(True)
FAR = jnp.asarray([1e5, 0.0, 0.0])
SIDE = jnp.asarray([0.0, 1e5, 0.0])
AHEAD: Any = {"has_aim_point": UP, "aim_point": FAR}
_STEP: Any = jax.jit(motor_step, static_argnames=("dt",))


def _bot(**fields: Any) -> MotorState:
    return (
        motor_state([0.0, 0.0, 0.0], 0.0)
        ._replace(
            walk=weightmotion.at_rest(170.0),
            motion=jnp.asarray(weightmotion.curves_at(100.0), jnp.float32),
            eye=jnp.float32(STAND_EYE_HEIGHT),
            stance=jnp.int32(0),
            stance_until=jnp.float32(NEVER),
            stance_from=jnp.int32(0),
            prone_ready_at=jnp.float32(NEVER),
            crawl_time=jnp.float32(0.0),
            aim_spread=jnp.float32(0.0),
            sights=jnp.float32(0.0),
        )
        ._replace(**fields)
    )


def _play(state: MotorState, steps: int, *, start: int = 0, ready: bool = True, **fields: Any) -> list[MotorState]:
    intent = jax.tree.map(lambda a: a[0], idle_intents(1))._replace(**{"sights": UP, **fields})
    out = []
    for k in range(start, start + steps):
        state = _STEP(
            state, intent, jnp.float32(k * 0.1), 0.1, jnp.zeros((1, 3)), jnp.zeros(1, jnp.bool_), jnp.zeros(3),
            jnp.bool_(False), jax.random.key(0), sights_seconds=jnp.asarray([0.25, 0.2]), sights_ready=jnp.bool_(ready),
        )  # fmt: skip
        out.append(state)
    return out


def _walks(point: Any, speed: float, **fields: Any) -> dict[str, Any]:
    return {"has_move_point": UP, "move_point": point, "speed": jnp.float32(speed), **fields}


def _fractions(states: list[MotorState]) -> list[float]:
    return [float(s.sights) for s in states]


def test_the_sights_go_up_in_the_weapons_time_and_come_down_in_its_other_time() -> None:
    up = _play(_bot(), 3)
    assert _fractions(up) == pytest.approx([0.4, 0.8, 1.0])
    assert _fractions(_play(up[1], 2, start=2, sights=~UP)) == pytest.approx([0.3, 0.0])


def _golden(name: str) -> tuple[float, float]:
    rows = json.loads(GOLDEN.read_text(encoding="utf-8"))["values"]
    (row,) = [r for r in rows if r["name"] == name]
    return row["expected"], row["tolerance"]


@pytest.mark.parametrize(
    ("name", "point", "crouch", "order"),
    [
        ("movement.weapon_m4a1.sights.sights.end_speed", FAR, False, 170.0),
        ("sights_speed.side.run", SIDE, False, 170.0),
        ("sights_speed.side.crouch_run", SIDE, True, 170.0),
        ("sights_speed.side.walk", SIDE, False, 80.0),
        ("sights_speed.side.crouch_walk", SIDE, True, 40.0),
    ],
)
def test_the_sights_slow_every_gait_as_the_game_measured_it(name: str, point: Any, crouch: bool, order: float) -> None:
    a, b = _play(_bot(), 21, **AHEAD, **_walks(point, order), crouch=jnp.bool_(crouch))[-2:]
    speed, tolerance = _golden(name)
    assert float(jnp.linalg.norm(b.position - a.position)) / 0.1 == pytest.approx(speed, abs=tolerance)


def test_an_order_slower_than_the_limit_of_the_sights_keeps_its_speed() -> None:
    a, b = _play(_bot(), 21, **AHEAD, **_walks(FAR, 95.0))[-2:]
    assert float(b.position[0] - a.position[0]) / 0.1 == pytest.approx(95.0, abs=0.6)


def test_what_forces_the_sights_down_and_what_leaves_them_up() -> None:
    up = _play(_bot(), 3)[-1]
    assert _fractions(_play(up, 2, start=3, ready=False))[-1] == 0.0
    assert _fractions(_play(up, 2, start=3, **AHEAD, **_walks(FAR, 250.0)))[-1] == 0.0
    down = _play(up, 30, start=3, prone=UP)
    # The change into prone lowers them; a bot that lies still raises them again.
    assert min(_fractions(down)) == 0.0
    assert float(down[-1].sights) == 1.0
    crawl = _play(down[-1], 8, start=33, prone=UP, **AHEAD, **_walks(FAR, 170.0))
    assert float(crawl[1].sights) == 1.0
    assert float(crawl[-1].sights) == 0.0
    assert float(_play(up, 1, start=3, crouch=UP)[-1].sights) == 1.0


def test_a_sprint_starts_when_the_sights_are_down() -> None:
    sprint = {**AHEAD, **_walks(FAR, 250.0)}
    # Measured in the game: 0.2 s with the sights up before, the time they take to come down.
    from_sights = _play(_play(_bot(), 23, **AHEAD, **_walks(FAR, 170.0))[-1], 6, start=23, **sprint)
    from_hip = _play(_play(_bot(), 23, sights=~UP, **AHEAD, **_walks(FAR, 170.0))[-1], 6, start=23, **sprint)
    fast = [[float(s.walk.run_limit) > 171.0 for s in states] for states in (from_sights, from_hip)]
    assert fast == [[False, False, True, True, True, True], [True] * 6]


def test_a_crouched_eye_rises_with_the_sights() -> None:
    crouched = _play(_bot(), 15, sights=~UP, crouch=UP)[-1]
    assert float(crouched.eye) == pytest.approx(44.0)
    up = _play(crouched, 3, start=15, crouch=UP)
    assert [float(s.eye) for s in up] == pytest.approx([44.0 + 9.0 * i for i in (0.4, 0.8, 1.0)])
    assert float(_play(up[-1], 2, start=18, sights=~UP, crouch=UP)[-1].eye) == pytest.approx(44.0)
    assert float(_play(_bot(), 5)[-1].eye) == STAND_EYE_HEIGHT


CONFIG: Level0Config = replace(SMALL, orders=True, guns="full", sights=True)


def _orders(state: Any, **fields: Any) -> level0order.Order:
    return state.order._replace(**{k: jnp.broadcast_to(v, (CONFIG.batch, *jnp.shape(v))) for k, v in fields.items()})


def test_half_of_the_firing_orders_raise_the_sights_and_the_switch_leaves_the_rest_as_it_was() -> None:
    many = replace(CONFIG, batch=64)
    (on, seen), (off, plain) = reset(jax.random.key(2), many), reset(jax.random.key(2), replace(many, sights=False))
    share = float(np.mean(np.asarray(on.order.sights)))
    assert 0.3 < share < 0.7
    assert off.order.sights is None
    assert off.motors.sights is None
    assert np.asarray(seen.sights).tolist() == [0.0] * 64
    assert plain.sights is None
    # The slower gait with the sights up can put the goal within reach of the start: such an episode is drawn again, at
    # another place and with another order. The others are the same with and without the switch.
    same = np.all(np.asarray(on.motors.position) == np.asarray(off.motors.position), axis=(1, 2))
    assert same.mean() > 0.9
    np.testing.assert_array_equal(np.asarray(on.order.speed)[same], np.asarray(off.order.speed)[same])


def test_a_learner_with_its_sights_up_takes_the_weapons_share_of_the_kick() -> None:
    state, _ = reset(jax.random.key(4), CONFIG)
    still = {
        **dict.fromkeys(("has_move_point", "reload", "crouch", "prone"), ~UP),
        "move_to": jnp.int32(-1),
        "fire": UP,
        "speed": jnp.float32(jnp.nan),
    }

    def kicks(aims: bool) -> Any:
        now = with_order(state, _orders(state, **still, sights=jnp.bool_(aims)))
        # The sights are up when the bot starts to fire.
        now = now._replace(motors=now.motors._replace(sights=jnp.full_like(now.motors.sights, float(aims))))
        idle = idle_intents(CONFIG.batch)._replace(
            view_change=jnp.zeros((CONFIG.batch, 2)), fire=jnp.ones(CONFIG.batch, jnp.bool_)
        )
        now = step(now, idle)[0]
        return np.asarray(now.recoil.kick), np.asarray(now.motors.sights[:, 0])

    (hip, down), (sighted, up) = kicks(False), kicks(True)
    fired = np.abs(hip).sum(axis=1) > 0
    assert fired.any()
    assert down.max() == 0.0
    assert up.min() == 1.0
    np.testing.assert_allclose(sighted[fired], hip[fired] * np.asarray(state.recoil_table.sights), rtol=1e-4)


def test_the_rack_of_a_fresh_gun_keeps_the_sights_down() -> None:
    state, _ = reset(jax.random.key(4), CONFIG)
    still = {**dict.fromkeys(("has_move_point", "reload", "prone"), ~UP), "move_to": jnp.int32(-1)}
    order = _orders(state, sights=UP, speed=jnp.float32(jnp.nan), **still)
    fresh = {**state.gun, "racked": jnp.zeros_like(state.gun["racked"]), "wait": jnp.ones_like(state.gun["wait"])}
    up = [
        np.asarray(step(with_order(now, order), idle_intents(CONFIG.batch))[0].motors.sights[:, 0])
        for now in (state, state._replace(gun=fresh))
    ]
    assert up[0].min() > 0.0
    assert up[1].max() == 0.0


def test_the_time_is_graded_against_the_speed_with_the_sights_up() -> None:
    state, _ = reset(jax.random.key(4), CONFIG)
    for speed, crouch, want in ((170.0, False, 102.0), (80.0, False, 48.0), (250.0, False, 250.0)):
        order = _orders(state, speed=jnp.float32(speed), crouch=jnp.bool_(crouch), prone=~UP, sights=UP)
        assert np.asarray(level0order.ordered_speed(order)) == pytest.approx(want)
