"""A hull that walks off a ledge falls over time and pays the engine's fall damage."""

from __future__ import annotations

import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.hullfield import FATAL_DROP, GRAVITY, STANCE_HEIGHTS, build_field, fall_damage, fall_step, hull_move
from tests.sim.test_hullfield import BOX, GROUND, _boxes
from tests.sim.test_level0_device_loops import CONFIG as REGION_CONFIG

DT = 1.0 / 32.0


def _fall_ticks(height: float) -> int:
    """Ticks a hull walking off a ledge `height` high spends falling: from the first tick its feet leave the ledge
    to the tick it lands on the floor below."""
    ledge = (-300.0, -300.0, 0.0, 0.0, 300.0, height)  # a block along x from -300 to 0, `height` tall, over GROUND
    field = build_field(_boxes(GROUND, ledge), BOX, (-100.0, 300.0))
    grid = (jnp.asarray(field.floors), jnp.asarray(field.free), jnp.asarray(field.origin))

    def tick(carry: tuple[jax.Array, jax.Array], _: None) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, ...]]:
        here, speed = carry
        moved = hull_move(grid, here, here + jnp.array([6.0, 0.0, 0.0]), jnp.float32(STANCE_HEIGHTS[0]))
        z, speed, landed = fall_step(here[2], speed, moved[2], DT)
        return (moved.at[2].set(z), speed), (z, landed)

    start = jnp.array([-40.0, 0.0, height], jnp.float32)
    _, (z, landed) = jax.lax.scan(tick, (start, jnp.float32(0.0)), None, length=200)
    z_np, landed_np = np.asarray(z), np.asarray(landed)
    left = int(np.argmax(z_np < height - 1e-3))
    down = int(np.argmax(landed_np > 0.0))
    assert z_np[left] < height - 1e-3
    assert landed_np[down] > 0.0
    assert z_np[down] == pytest.approx(0.0, abs=1e-3)
    return down - left + 1


@pytest.mark.parametrize("height", [60.0, 150.0, 300.0])
def test_a_hull_walking_off_a_ledge_lands_after_the_time_a_fall_of_its_height_takes(height: float) -> None:
    ticks = _fall_ticks(height)
    assert abs(ticks * DT - math.sqrt(2.0 * height / GRAVITY)) <= DT + 1e-6
    assert ticks > 1


@pytest.mark.parametrize("speed", [0.0, 559.0, 560.0, 640.0, 720.0, 800.0])
def test_fall_damage_is_the_engines_share_of_a_full_health_above_the_safe_speed(speed: float) -> None:
    expected = {0.0: 0.0, 559.0: 0.0, 560.0: 0.0, 640.0: 50.0, 720.0: 100.0, 800.0: 150.0}[speed]
    assert float(fall_damage(jnp.float32(speed))) == pytest.approx(expected, abs=1e-3)


def test_a_fall_of_the_fatal_drop_lands_at_the_fatal_speed() -> None:
    _, _, landed = fall_step(jnp.float32(FATAL_DROP), jnp.float32(0.0), jnp.float32(0.0), 10.0)
    assert float(landed) == pytest.approx(720.0, rel=1e-5)
    assert float(fall_damage(landed)) == pytest.approx(100.0, abs=1e-2)


def test_a_drop_of_a_step_is_walked_without_falling() -> None:
    z, speed, landed = fall_step(jnp.float32(18.0), jnp.float32(0.0), jnp.float32(0.0), DT)
    assert (float(z), float(speed), float(landed)) == (0.0, 0.0, 0.0)


def test_bots_that_stay_on_the_ground_keep_no_fall_speed_and_lose_no_health_to_falls() -> None:
    state, obs = level0env.reset(jax.random.key(3), replace(REGION_CONFIG, falling=True))
    assert state.fall_speed is not None
    assert state.fall_lost is not None
    for k in range(5):
        state, obs = level0env.step(state, level0env.scripted_policy(obs, jax.random.key(k)))[:2]
    np.testing.assert_array_equal(np.asarray(state.fall_speed), 0.0)
    np.testing.assert_array_equal(np.asarray(state.fall_lost), 0.0)


def test_with_falling_off_the_state_has_no_fall_fields() -> None:
    state, _ = level0env.reset(jax.random.key(3), level0env.Level0Config(batch=4, episode_seconds=2.0, map_seeds=2))
    assert state.fall_speed is None
    assert state.fall_lost is None
