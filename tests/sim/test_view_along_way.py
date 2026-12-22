"""A scripted bot with nothing to aim at looks along the way it walks."""

from __future__ import annotations

import json
from functools import partial
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import bullet_hits
from mapgen.sim.intent import Intent
from mapgen.sim.jaxmotor import body_yaw, idle_intents, motor_state, motor_step, view_limit
from mapgen.sim.kinematics import Motor, Pose

DT = 1 / 16
FAR = 10000.0
_GOLDEN = Path(__file__).parent.parent / "fixtures" / "engine_golden.json"


@partial(jax.jit)
def _step(state: Any, order: Any, now: Any) -> Any:
    nobody = jnp.zeros((1, 3), jnp.float32)
    return motor_step(
        state, order, now, DT, nobody, jnp.zeros(1, bool), jnp.zeros(3, jnp.float32), False, jax.random.key(0)
    )


def _views(ticks: int = 32, *, start: tuple[float, float] = (0.0, 20.0), **order: Any) -> np.ndarray:
    """The yaw and pitch after each tick of a bot at the origin that starts with the view `start`."""
    state = motor_state((0.0, 0.0, 0.0), yaw=start[0])._replace(pitch=jnp.float32(start[1]))
    one = jax.tree.map(lambda x: x[0], idle_intents(1))._replace(**order)
    views = []
    for tick in range(ticks):
        state = _step(state, one, jnp.float32(tick * DT))
        views.append((float(state.yaw), float(state.pitch)))
    return np.asarray(views)


def _to(x: float, y: float, z: float = 0.0) -> dict[str, Any]:
    return {"has_move_point": jnp.bool_(True), "move_point": jnp.asarray([x, y, z], jnp.float32)}


@pytest.mark.parametrize(("x", "y", "way"), [(0.0, FAR, 90.0), (0.0, -FAR, -90.0), (-FAR, -FAR, -135.0)])
def test_a_walking_bot_turns_its_view_along_its_way(x: float, y: float, way: float) -> None:
    yaw, pitch = _views(**_to(x, y))[-1]
    assert (yaw - way + 180.0) % 360.0 - 180.0 == pytest.approx(0.0, abs=0.1)
    assert pitch == pytest.approx(0.0, abs=0.01)


def test_the_view_along_the_way_follows_the_games_rule() -> None:
    reads = json.loads(_GOLDEN.read_text())["static_reads"]
    game = next(r for r in reads if r["name"] == "stock_bot.look_ahead")["expected"]
    # At the game's distance along a slope the view goes up or down with it.
    ahead = game["units_ahead"]
    assert game["follows_slopes"]
    for rise in (-ahead, ahead):
        yaw, pitch = _views(1, start=(90.0, np.degrees(np.arctan2(rise, ahead))), **_to(0.0, ahead, rise))[0]
        assert yaw == pytest.approx(90.0, abs=0.1)
        assert pitch == pytest.approx(np.sign(rise) * 45.0, abs=2.0)
    # From the game's nearest distance on, a bot keeps its direction and levels its view. A step is under 15 units.
    near = _views(1, **_to(0.0, game["nearest"]))[0]
    assert near[0] == pytest.approx(0.0, abs=1e-3)
    assert near[1] < 20.0
    assert _views(1, **_to(0.0, game["nearest"] + 15.0))[0, 0] > 0.0
    # The look has the lowest priority there is: any point to look at goes before it.
    assert game["priority"] == 0
    aim = {"has_aim_point": jnp.bool_(True), "aim_point": jnp.asarray([FAR, 0.0, 0.0], jnp.float32)}
    assert abs(_views(**_to(0.0, ahead), **aim)[-1, 0]) < 20.0


def test_the_view_turns_along_the_way_within_the_turn_limit() -> None:
    yaws = np.concatenate([[0.0], _views(**_to(-FAR, 1.0))[:, 0]])
    turns = np.abs((np.diff(yaws) + 180.0) % 360.0 - 180.0)
    limit = float(view_limit(0, True, False, motor_state((0.0, 0.0, 0.0)).turn_rate, DT)[0])
    assert turns.max() <= limit + 1e-3
    assert turns[0] == pytest.approx(limit, abs=1e-3)


def test_a_standing_bot_keeps_its_view() -> None:
    assert np.allclose(_views(), (0.0, 20.0))


def test_a_walking_bot_with_a_point_to_look_at_looks_there() -> None:
    aim = {"has_aim_point": jnp.bool_(True), "aim_point": jnp.asarray([FAR, 0.0, 0.0], jnp.float32)}
    yaw = _views(**_to(0.0, FAR), **aim)[-1, 0]
    assert abs(yaw) < 20.0


def test_a_view_that_an_order_turns_does_not_follow_the_way() -> None:
    views = _views(**_to(0.0, FAR), view_change=jnp.zeros(2, jnp.float32))
    assert np.allclose(views, (0.0, 20.0))


def test_both_motors_turn_the_view_of_a_walking_bot_alike() -> None:
    motor = Motor(Pose((0.0, 0.0, 0.0), 0.0, 20.0), np.random.default_rng(0))
    order = Intent(move_point=(-500.0, 800.0, 300.0))
    poses = [motor.step(order, tick * DT, DT, {}, {}) for tick in range(32)]
    assert np.allclose([(p.yaw, p.pitch) for p in poses], _views(**_to(-500.0, 800.0, 300.0)), atol=0.05)


@pytest.mark.parametrize(("prone", "faces"), [(False, 90.0), (True, 30.0)])
def test_a_body_faces_where_the_bot_looks_or_the_way_it_lies(prone: bool, faces: float) -> None:
    # The bot looks north, its last move went east, and when prone it lies at 30 degrees.
    state = motor_state([0.0, 0.0, 0.0])._replace(
        yaw=jnp.float32(90.0),
        stance=jnp.int32(bullet_hits.STANCES.index("prone" if prone else "stand")),
        prone_yaw=jnp.float32(30.0),
    )
    assert float(body_yaw(state)) == pytest.approx(faces)
