"""A hull that walks off a ledge falls over time and pays the engine's fall damage."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env
from mapgen.sim.hullfield import FATAL_DROP, GRAVITY, STANCE_HEIGHTS, build_field, fall_damage, fall_step, hull_move
from mapgen.sim.map import SimArea, SimEdge, SimMap, visibility_matrix
from mapgen.sim.regions import RegionSource
from tests.sim.test_hull_clip import SIDE, SPACING, _box_mesh
from tests.sim.test_hullfield import BOX, GROUND, _boxes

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


PLATEAU = 250.0
# The plateau's edge in x: it holds the nav areas of the first two columns of the yard.
EDGE = 1.5 * SPACING


def _ledge_yard() -> RegionSource:
    """A yard of `SIDE` x `SIDE` nav areas whose first two columns stand on a plateau `PLATEAU` high, with a drop
    from the plateau to the ground beside it."""
    half = SPACING / 2
    areas, edges = [], []
    for i, (x, y) in enumerate(itertools.product(range(SIDE), range(SIDE))):
        cx, cy, z = x * SPACING, y * SPACING, PLATEAU if x < 2 else 0.0
        corners = (
            (cx - half, cy - half, z),
            (cx + half, cy - half, z),
            (cx + half, cy + half, z),
            (cx - half, cy + half, z),
        )
        areas.append(SimArea(i, (cx, cy, z), 0, corners, None))
    for x, y in itertools.product(range(SIDE), range(SIDE)):
        for dx, dy in ((1, 0), (0, 1)):
            if x + dx < SIDE and y + dy < SIDE:
                a, b = x * SIDE + y, (x + dx) * SIDE + y + dy
                edges += [SimEdge(a, b, SPACING, 1.0, "walk"), SimEdge(b, a, SPACING, 1.0, "walk")]
    everyone = {a.id: [b.id for b in areas] for a in areas}
    nav = SimMap("ledge_coop", None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ())
    ground = (-200.0, -200.0, -20.0, SIDE * SPACING + 100.0, SIDE * SPACING + 100.0, 0.0)
    plateau = (-200.0, -200.0, 0.0, EDGE, SIDE * SPACING + 100.0, PLATEAU)
    return RegionSource(nav, _box_mesh([ground, plateau]))


def _walk_off_the_ledge(falling: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The learner's height, fall speed and health lost at each tick of a walk from the plateau's middle in +x
    over its edge."""
    config = replace(
        level0env.Level0Config(batch=2, episode_seconds=12.0, falling=falling),
        region_sources={"ledge_coop": _ledge_yard()},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    start = jnp.array([SPACING, 0.0, PLATEAU], jnp.float32)
    state = state._replace(motors=state.motors._replace(position=state.motors.position.at[:, 0].set(start)))
    stepper = jax.jit(level0env.step)
    heights, speeds, lost = [], [], []
    for k in range(60):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(move_point=jnp.tile(jnp.array([400.0, 0.0, 0.0], jnp.float32), (2, 1)))
        result = stepper(state, action)
        state, obs = result.state, result.observation
        heights.append(np.asarray(state.motors.position)[0, 0, 2])
        if falling:
            speeds.append(np.asarray(state.fall_speed)[0, 0])
            lost.append(np.asarray(state.fall_lost)[0, 0])
    return np.array(heights), np.array(speeds), np.array(lost)


def test_a_learner_that_walks_off_a_ledge_falls_over_ticks_and_pays_the_engines_damage() -> None:
    dt = level0env.Level0Config().dt
    heights, speeds, lost = _walk_off_the_ledge(True)
    first = int(np.argmax(heights < PLATEAU - 1e-3))
    assert heights[first] < PLATEAU - 1e-3
    # From rest, a fall of PLATEAU units takes sqrt(2 * PLATEAU / GRAVITY) seconds: the tick after that is the landing.
    ticks = math.ceil(math.sqrt(2.0 * PLATEAU / GRAVITY) / dt - 1e-6)
    for j in range(ticks - 1):
        assert speeds[first + j] == pytest.approx(GRAVITY * dt * (j + 1), rel=1e-5)
        assert 0.0 < heights[first + j] < PLATEAU
    landed = first + ticks - 1
    assert heights[landed] == pytest.approx(0.0, abs=1e-3)
    assert speeds[landed] == 0.0
    assert lost[landed - 1] == 0.0
    # The speed at the last tick's start, and the distance left, give the landing speed of the engine's rule.
    before = GRAVITY * dt * (ticks - 1)
    gap = PLATEAU - 0.5 * GRAVITY * (dt * (ticks - 1)) ** 2
    landing = math.sqrt(before**2 + 2.0 * GRAVITY * gap)
    assert landing > 560.0
    assert lost[landed] == pytest.approx(100.0 * (landing - 560.0) / (720.0 - 560.0), rel=1e-4)
    assert lost[-1] == lost[landed]


def test_a_learner_that_walks_off_a_ledge_lands_in_one_tick_when_falling_is_off() -> None:
    heights, _, _ = _walk_off_the_ledge(False)
    assert set(np.round(heights, 3)) == {PLATEAU, 0.0}


def test_with_falling_off_the_state_has_no_fall_fields() -> None:
    state, _ = level0env.reset(jax.random.key(3), level0env.Level0Config(batch=4, episode_seconds=2.0, map_seeds=2))
    assert state.fall_speed is None
    assert state.fall_lost is None
