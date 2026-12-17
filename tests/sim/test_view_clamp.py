"""The learned view stays where the game keeps it: pitch within 89 degrees, yaw wrapped, and the input bounded."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxmotor import MotorState, idle_intents, motor_state, motor_step
from mapgen.sim.level0io import _bounded_view
from mapgen.sim.settings import Level0Knobs

DT = 1 / 16
_motor_step = jax.jit(motor_step, static_argnames="dt")
KNOBS = Level0Knobs(reaction_time=0.0, aim_spread=0.0, tracking_lag=0.0)


def _turn(state: MotorState, change: tuple[float, float], *, target_x: float = 400.0) -> MotorState:
    one = jax.tree.map(lambda x: x[0], idle_intents(1))
    one = one._replace(aim_at=jnp.int32(1), fire=jnp.bool_(True), view_change=jnp.asarray(change, jnp.float32))
    agents = np.array([[0.0, 0.0, 0.0], [target_x, 0.0, 0.0]], np.float32)
    out: MotorState = _motor_step(
        state, one, 0.0, DT, agents, np.ones(2, bool), jnp.zeros(3, jnp.float32), False, jax.random.key(1)
    )
    return out


def test_a_view_change_across_the_pitch_limit_stops_at_the_limit() -> None:
    state = motor_state((0.0, 0.0, 0.0), pitch=88.0, knobs=KNOBS)
    assert float(_turn(state, (0.0, 3.0)).pitch) == 89.0
    state = motor_state((0.0, 0.0, 0.0), pitch=-88.0, knobs=KNOBS)
    assert float(_turn(state, (0.0, -3.0)).pitch) == -89.0


def test_yaw_stays_in_range_after_many_turns() -> None:
    state = motor_state((0.0, 0.0, 0.0), knobs=KNOBS)
    for _ in range(200):
        state = _turn(state, (5.0, 0.0))
        assert -180.0 <= float(state.yaw) < 180.0


def test_a_view_a_full_turn_away_hits_like_the_canonical_one() -> None:
    plain = _turn(motor_state((0.0, 0.0, 0.0), yaw=0.0, knobs=KNOBS), (0.0, 0.0))
    turned = _turn(motor_state((0.0, 0.0, 0.0), yaw=360.0, knobs=KNOBS), (0.0, 0.0))
    assert bool(plain.fired)
    assert bool(turned.fired)
    assert abs(float(turned.yaw)) < 1e-3


def test_the_network_never_sees_a_view_outside_its_range() -> None:
    view = jnp.asarray([[725.0, -281.0], [-190.0, 120.0]], jnp.float32)
    got = np.asarray(_bounded_view(view))
    np.testing.assert_allclose(got, [[5.0, -89.0], [170.0, 89.0]], atol=1e-3)
