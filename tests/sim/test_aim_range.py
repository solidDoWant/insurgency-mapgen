"""The aim error by distance: the angle of the aim knob near the target, the same offset at the target
farther away, between an angular floor and the knob's angle, for the puppets and both simulator motors."""

from __future__ import annotations

import math
import statistics
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mapgen.build.puppet_level0 import AimErrors
from mapgen.sim import jaxmotor
from mapgen.sim.intent import Intent
from mapgen.sim.jaxmotor import motor_state, motor_step
from mapgen.sim.kinematics import Motor, Pose
from mapgen.sim.limits import aim_spread_at
from mapgen.sim.settings import Level0Knobs

# Today's spread, its offset at 500 units (500 * tan(1.5 degrees)), and the floor of the rule.
SPREAD = 1.5
OFFSET = 13.093
FLOOR = 0.25


@pytest.mark.parametrize("distance", [0.0, 1.0, 250.0, 499.0, 500.0])
def test_the_error_near_the_target_is_the_aim_spread(distance: float) -> None:
    assert aim_spread_at(SPREAD, distance) == SPREAD


@pytest.mark.parametrize("distance", [501.0, 1000.0, 2000.0, 2999.0])
def test_beyond_500_units_the_error_is_the_same_offset_at_the_target(distance: float) -> None:
    angle = aim_spread_at(SPREAD, distance)
    assert angle < SPREAD
    assert distance * math.tan(math.radians(angle)) == pytest.approx(OFFSET, rel=1e-4)


@pytest.mark.parametrize("distance", [3001.0, 4096.0, 20000.0])
def test_the_error_never_falls_below_the_floor(distance: float) -> None:
    assert aim_spread_at(SPREAD, distance) == pytest.approx(FLOOR)


@given(st.floats(0.0, 10.0), st.floats(0.0, 1e6))
def test_the_error_stays_between_the_floor_and_the_aim_spread(spread: float, distance: float) -> None:
    angle = aim_spread_at(spread, distance)
    assert min(spread, FLOOR) - 1e-9 <= angle <= spread


@pytest.mark.parametrize("distance", [0.0, 250.0, 500.0, 501.0, 1000.0, 2000.0, 3000.0, 4096.0])
def test_the_jax_motor_uses_the_same_error_by_distance(distance: float) -> None:
    jaxed = float(jaxmotor.aim_spread_at(jnp.float32(SPREAD), jnp.float32(distance)))
    assert jaxed == pytest.approx(aim_spread_at(SPREAD, distance), rel=1e-5)


DRAWS = 400


@pytest.mark.parametrize(("distance", "expected"), [(300.0, 1.5), (2000.0, 0.375)])
def test_the_puppets_draw_their_aim_error_by_distance(distance: float, expected: float) -> None:
    errors = AimErrors(11, SPREAD)
    yaws = [errors.error_for(1, ("agent", n), distance)[0] for n in range(4000)]
    assert statistics.pstdev(yaws) == pytest.approx(expected, rel=0.05)


def _python_error(distance: float, seed: int) -> float:
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=SPREAD, tracking_lag=0.0, turn_rate=1e5)
    motor = Motor(Pose((0.0, 0.0, 0.0), 0.0, 0.0), np.random.default_rng(seed), knobs)
    pose = motor.step(Intent(aim_at=7), 0.0, 1 / 16, {7: (distance, 0.0, 0.0)}, {})
    return float(pose.yaw)


_step = jax.jit(motor_step, static_argnames="dt")


def _jax_errors(distance: float) -> list[float]:
    knobs = Level0Knobs(reaction_time=0.0, aim_spread=SPREAD, tracking_lag=0.0, turn_rate=1e5)
    one = jax.tree_util.tree_map(lambda x: x[0], jaxmotor.idle_intents(1))
    intent = one._replace(aim_at=jnp.int32(7))
    table = np.zeros((10, 3), np.float32)
    table[7] = (distance, 0.0, 0.0)
    present = np.zeros(10, bool)
    present[7] = True
    state = motor_state((0.0, 0.0, 0.0), knobs=knobs)
    keys = jax.random.split(jax.random.key(5), DRAWS)

    def yaw(key: Any) -> Any:
        return _step(state, intent, 0.0, 1 / 16, table, present, jnp.zeros(3), False, key).yaw

    return [float(y) for y in jax.vmap(yaw)(keys)]


@pytest.mark.parametrize(("distance", "expected"), [(300.0, 1.5), (2000.0, 0.375)])
def test_both_simulator_motors_draw_the_aim_error_by_distance(distance: float, expected: float) -> None:
    python = [_python_error(distance, seed) for seed in range(DRAWS)]
    assert statistics.pstdev(python) == pytest.approx(expected, rel=0.15)
    assert statistics.pstdev(_jax_errors(distance)) == pytest.approx(expected, rel=0.15)
