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
from scipy import stats

from mapgen.build.puppet_level0 import AimErrors
from mapgen.sim import bullet_hits, jaxbullets, jaxmotor
from mapgen.sim.intent import Intent
from mapgen.sim.jaxmotor import motor_state, motor_step
from mapgen.sim.kinematics import Motor, Pose
from mapgen.sim.limits import (
    AIM_MAX_ERROR_DEG,
    AIM_OFFSET_UNITS,
    AIM_TAIL_DF,
    AIM_VERTICAL_OFFSET_UNITS,
    AIM_VERTICAL_RATIO,
    aim_pitch_at,
    aim_spread_at,
)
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


# The measured miss of all shots of people within 10 degrees of the bullet line (units), at the middle of each
# range band: the sideways p50 and p90 of the miss size, and the p90 of the signed vertical miss (its median is
# near 0). The measured model is fitted to these; its Student-t quantiles at the model's scale must stay within
# 10% of them.
MEASURED_SIDEWAYS = {250.0: (17.3, 44.0), 750.0: (28.7, 87.1), 1500.0: (50.1, 177.0)}
MEASURED_VERTICAL_P90 = {250.0: 21.3, 750.0: 34.2, 1500.0: 68.9}
KNOB = 2.63


@pytest.fixture
def measured_aim(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("mapgen.sim.settings.HUMAN_AIM", True)


def _units(angle: float, distance: float) -> float:
    return distance * math.tan(math.radians(angle))


@pytest.mark.parametrize("distance", sorted(MEASURED_SIDEWAYS))
def test_the_measured_aim_model_matches_the_sideways_miss_of_people(measured_aim: None, distance: float) -> None:
    scale = _units(aim_spread_at(KNOB, distance), distance)
    p50, p90 = MEASURED_SIDEWAYS[distance]
    # The size of a miss is |t|: its median is the 75th percentile of t and its 90th the 95th.
    assert scale * stats.t.ppf(0.75, AIM_TAIL_DF) == pytest.approx(p50, rel=0.10)
    assert scale * stats.t.ppf(0.95, AIM_TAIL_DF) == pytest.approx(p90, rel=0.10)


@pytest.mark.parametrize("distance", sorted(MEASURED_VERTICAL_P90))
def test_the_measured_aim_model_matches_the_vertical_miss_of_people(measured_aim: None, distance: float) -> None:
    scale = _units(aim_pitch_at(KNOB, distance), distance)
    assert scale * stats.t.ppf(0.90, AIM_TAIL_DF) == pytest.approx(MEASURED_VERTICAL_P90[distance], rel=0.10)


def test_the_measured_aim_model_is_an_angle_plus_an_offset_at_the_target(measured_aim: None) -> None:
    near, far = aim_spread_at(KNOB, 100.0), aim_spread_at(KNOB, 100000.0)
    assert near > far
    assert far == pytest.approx(KNOB, abs=0.02)
    assert _units(near, 100.0) == pytest.approx(math.hypot(_units(KNOB, 100.0), AIM_OFFSET_UNITS))


def test_the_measured_vertical_error_is_an_angle_plus_an_offset_at_the_target(measured_aim: None) -> None:
    angle = AIM_VERTICAL_RATIO * KNOB
    assert aim_pitch_at(KNOB, 100000.0) == pytest.approx(angle, abs=0.02)
    assert _units(aim_pitch_at(KNOB, 100.0), 100.0) == pytest.approx(
        math.hypot(_units(angle, 100.0), AIM_VERTICAL_OFFSET_UNITS)
    )


def test_without_the_measured_aim_the_vertical_error_is_the_same_as_the_sideways_one() -> None:
    assert aim_pitch_at(SPREAD, 1000.0) == aim_spread_at(SPREAD, 1000.0)


@pytest.mark.parametrize("distance", [100.0, 750.0, 3000.0])
def test_the_jax_motor_uses_the_measured_aim_model(measured_aim: None, distance: float) -> None:
    sideways = float(jaxmotor.aim_spread_at(jnp.float32(KNOB), jnp.float32(distance)))
    vertical = float(jaxmotor.aim_pitch_at(jnp.float32(KNOB), jnp.float32(distance)))
    assert sideways == pytest.approx(aim_spread_at(KNOB, distance), rel=1e-5)
    assert vertical == pytest.approx(aim_pitch_at(KNOB, distance), rel=1e-5)


def test_the_puppets_draw_heavy_tailed_errors_with_the_measured_scale(measured_aim: None) -> None:
    errors = AimErrors(5, KNOB)
    draws = [errors.error_for(i, ("agent", i), 750.0) for i in range(8000)]
    for axis, scale in ((0, aim_spread_at(KNOB, 750.0)), (1, aim_pitch_at(KNOB, 750.0))):
        sizes = np.abs([d[axis] for d in draws])
        assert float(np.median(sizes)) == pytest.approx(scale * stats.t.ppf(0.75, AIM_TAIL_DF), rel=0.08)
        assert float(np.percentile(sizes, 90)) == pytest.approx(scale * stats.t.ppf(0.95, AIM_TAIL_DF), rel=0.12)


def test_the_jax_motor_draws_the_same_heavy_tail(measured_aim: None) -> None:
    draws = np.asarray(jaxmotor.aim_noise(jax.random.key(3), (20000,)))
    assert float(np.median(np.abs(draws))) == pytest.approx(stats.t.ppf(0.75, AIM_TAIL_DF), rel=0.05)
    assert float(np.percentile(np.abs(draws), 90)) == pytest.approx(stats.t.ppf(0.95, AIM_TAIL_DF), rel=0.08)


@pytest.mark.parametrize("distance", [20.0, 100.0, 750.0])
def test_the_puppets_aim_error_is_cut_at_the_cap(measured_aim: None, distance: float) -> None:
    errors = AimErrors(5, KNOB)
    draws = np.abs([errors.error_for(i, ("agent", i), distance) for i in range(4000)])
    if distance == 20.0:
        assert float(draws.max()) == AIM_MAX_ERROR_DEG
    assert float(draws.max()) <= AIM_MAX_ERROR_DEG


def test_the_jax_aim_error_is_cut_at_the_cap_in_degrees_and_radians(measured_aim: None) -> None:
    draws = jaxmotor.aim_noise(jax.random.key(3), (20000,))
    scale = jaxmotor.aim_spread_at(jnp.float32(KNOB), jnp.float32(20.0))
    degrees = np.abs(np.asarray(jaxmotor.aim_error(draws, scale)))
    radians = np.abs(np.asarray(jaxmotor.aim_error(draws, jnp.radians(scale), radians=True)))
    assert degrees.max() == pytest.approx(AIM_MAX_ERROR_DEG, rel=1e-5)
    assert radians.max() == pytest.approx(math.radians(AIM_MAX_ERROR_DEG), rel=1e-5)


def test_the_jax_aim_error_is_not_cut_without_the_measured_aim() -> None:
    error = jaxmotor.aim_error(jnp.float32(100.0), jnp.float32(1.0))
    assert float(error) == 100.0


def test_the_jax_bullets_cut_the_aim_error_at_the_cap(measured_aim: None, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[np.ndarray] = []
    real = bullet_hits.jax_round_damage

    def spy(*args: Any, **kwargs: Any) -> Any:
        seen.extend([np.asarray(kwargs["yaw_error"]), np.asarray(kwargs["pitch_error"])])
        return real(*args, **kwargs)

    monkeypatch.setattr(bullet_hits, "jax_round_damage", spy)
    bullets = jaxbullets.BulletHits(["weapon_m4a1"] * 2, [0.05, 0.05], aim_spread=[KNOB, KNOB])
    for seed in range(300):
        bullets.tick(
            key=jax.random.key(seed),
            shots=jnp.ones(2, jnp.int32),
            target=jnp.array([1, 0]),
            distance=jnp.full(2, 20.0),
            stance=jnp.zeros(2, jnp.int32),
            aim_group=jnp.asarray(bullets.initial_aim(1, 2)[0]),
            spread_tan=jnp.zeros(2),
        )
    errors = np.abs(np.concatenate(seen))
    assert float(errors.max()) == pytest.approx(math.radians(AIM_MAX_ERROR_DEG), rel=1e-5)
