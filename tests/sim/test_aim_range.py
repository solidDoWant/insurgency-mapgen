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
from mapgen.sim.limits import aim_pitch_at, aim_spread_at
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


# The measured sideways miss of all shots of people within 10 degrees of the bullet line (units): p50 and p90
# at the middle of each range band. The measured model is fitted to these; its half-normal quantiles of the
# sideways error in units must stay within the fit's tolerance of them.
MEASURED_SIDEWAYS = {250.0: (17.3, 44.0), 750.0: (28.7, 87.1), 1500.0: (50.1, 177.0)}
HALF_NORMAL_P50 = 0.67449
HALF_NORMAL_P90 = 1.64485


@pytest.fixture
def measured_aim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.settings.HUMAN_AIM", True)


@pytest.mark.parametrize("distance", sorted(MEASURED_SIDEWAYS))
def test_the_measured_aim_model_matches_the_sideways_miss_of_people(measured_aim: None, distance: float) -> None:
    sigma_units = distance * math.tan(math.radians(aim_spread_at(3.28, distance)))
    p50, p90 = MEASURED_SIDEWAYS[distance]
    assert HALF_NORMAL_P50 * sigma_units == pytest.approx(p50, rel=0.2)
    assert HALF_NORMAL_P90 * sigma_units == pytest.approx(p90, rel=0.2)


def test_the_measured_aim_model_is_an_angle_plus_an_offset_at_the_target(measured_aim: None) -> None:
    near, far = aim_spread_at(3.28, 100.0), aim_spread_at(3.28, 100000.0)
    assert near > far
    assert far == pytest.approx(3.28, abs=0.02)
    assert 100.0 * math.tan(math.radians(near)) == pytest.approx(
        math.hypot(100.0 * math.tan(math.radians(3.28)), 21.75)
    )


@pytest.mark.parametrize("distance", [100.0, 1500.0])
def test_the_measured_vertical_error_is_one_value_for_every_distance(measured_aim: None, distance: float) -> None:
    assert aim_pitch_at(3.28, distance) == pytest.approx(2.52, abs=0.01)


def test_without_the_measured_aim_the_vertical_error_is_the_same_as_the_sideways_one() -> None:
    assert aim_pitch_at(SPREAD, 1000.0) == aim_spread_at(SPREAD, 1000.0)


@pytest.mark.parametrize("distance", [100.0, 750.0, 3000.0])
def test_the_jax_motor_uses_the_measured_aim_model(measured_aim: None, distance: float) -> None:
    sideways = float(jaxmotor.aim_spread_at(jnp.float32(3.28), jnp.float32(distance)))
    vertical = float(jaxmotor.aim_pitch_at(jnp.float32(3.28), jnp.float32(distance)))
    assert sideways == pytest.approx(aim_spread_at(3.28, distance), rel=1e-5)
    assert vertical == pytest.approx(aim_pitch_at(3.28, distance), rel=1e-5)


def test_the_puppets_draw_the_measured_errors_on_each_axis(measured_aim: None) -> None:
    errors = AimErrors(5, 3.28)
    draws = [errors.error_for(i, ("agent", i), 750.0) for i in range(4000)]
    assert statistics.pstdev(d[0] for d in draws) == pytest.approx(aim_spread_at(3.28, 750.0), rel=0.05)
    assert statistics.pstdev(d[1] for d in draws) == pytest.approx(2.52, rel=0.05)
