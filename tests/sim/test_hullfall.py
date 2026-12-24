"""A hull that walks off a ledge falls over time and pays the engine's fall damage."""

from __future__ import annotations

import itertools
import math
from dataclasses import replace
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, weightmotion
from mapgen.sim.hullfield import (
    FATAL_DROP,
    GRAVITY,
    HULL_HALF_WIDTH,
    STANCE_HEIGHTS,
    build_field,
    fall_step,
    hull_move,
)
from mapgen.sim.jaxmotor import RUN_SPEED
from mapgen.sim.jumping import fall_damage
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


@pytest.mark.parametrize("dt", [1.0 / 32.0, 0.1])
@pytest.mark.parametrize("height", [100.0, 256.0, 300.0, FATAL_DROP])
def test_a_fall_lands_at_the_speed_of_contact_whatever_the_step(dt: float, height: float) -> None:
    z, speed = jnp.float32(height), jnp.float32(0.0)
    landed = jnp.float32(0.0)
    for _ in range(100):
        z, speed, landed = fall_step(z, speed, jnp.float32(0.0), dt)
        if float(landed) > 0.0:
            break
    # 800: the default of `sv_gravity`, read in the server library.
    assert float(landed) == pytest.approx(math.sqrt(2.0 * 800.0 * height), abs=0.5)


def test_a_drop_just_under_the_fatal_drop_is_not_fatal_at_a_long_step() -> None:
    z, speed = jnp.float32(FATAL_DROP - 10.0), jnp.float32(0.0)
    landed = jnp.float32(0.0)
    for _ in range(100):
        z, speed, landed = fall_step(z, speed, jnp.float32(0.0), 0.1)
        if float(landed) > 0.0:
            break
    assert float(fall_damage(landed)) < 100.0


def test_a_drop_of_a_step_is_walked_without_falling() -> None:
    z, speed, landed = fall_step(jnp.float32(18.0), jnp.float32(0.0), jnp.float32(0.0), DT)
    assert (float(z), float(speed), float(landed)) == (0.0, 0.0, 0.0)


PLATEAU = 250.0
# The plateau's edge in x: it holds the nav areas of the first two columns of the yard.
EDGE = 1.5 * SPACING
LADDER_EDGE = 120.0


def _ledge_yard(ladder: bool = False, top: float = PLATEAU) -> RegionSource:
    """A yard of `SIDE` x `SIDE` nav areas whose first two columns stand on a plateau `PLATEAU` high, with a drop
    from the plateau to the ground beside it."""
    half = SPACING / 2
    areas, edges = [], []
    for i, (x, y) in enumerate(itertools.product(range(SIDE), range(SIDE))):
        cx, cy, z = x * SPACING, y * SPACING, top if x < 2 else 0.0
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
                kind = "ladder" if ladder and (x, y) == (1, 0) and dx == 1 else "walk"
                edges += [SimEdge(a, b, SPACING, 1.0, kind), SimEdge(b, a, SPACING, 1.0, kind)]
    everyone = {a.id: [b.id for b in areas] for a in areas}
    nav = SimMap("ledge_coop", None, tuple(areas), tuple(edges), visibility_matrix([a.id for a in areas], everyone), ())
    ground = (-200.0, -200.0, -20.0, SIDE * SPACING + 100.0, SIDE * SPACING + 100.0, 0.0)
    # With a ladder the plateau ends short of the ladder's foot, which hangs in the open over the ground.
    plateau = (-200.0, -200.0, 0.0, LADDER_EDGE if ladder else EDGE, SIDE * SPACING + 100.0, top)
    return RegionSource(nav, _box_mesh([ground, plateau]))


class _Walk(NamedTuple):
    """The learner's height, fall speed, health lost and ladder link at each tick of a walk."""

    heights: np.ndarray
    speeds: np.ndarray
    lost: np.ndarray
    links: np.ndarray
    xs: np.ndarray
    enemy: np.ndarray
    ys: np.ndarray


def _center_near(centers: np.ndarray, xy: tuple[float, float]) -> np.ndarray:
    """The centre of the area whose centre is nearest `xy` in x and y."""
    nearest = int(np.argmin(np.linalg.norm(centers[:, :2] - np.asarray(xy), axis=-1)))
    return np.asarray(centers[nearest])


def _walk(
    falling: bool,
    *,
    start: tuple[float, float, float] = (SPACING, 0.0, PLATEAU),
    goal: tuple[float, float, float] = (400.0, 0.0, 0.0),
    enemy: tuple[float, float, float] | None = None,
    ladder: bool = False,
    steps: int = 60,
) -> _Walk:
    """A walk of the learner from `start` toward `goal` on the ledge yard, with an enemy standing at `enemy`
    (bots then block each other) and the ladder joining the plateau to the ground when `ladder` is set."""
    config = replace(
        level0env.Level0Config(
            batch=2,
            episode_seconds=12.0,
            falling=falling,
            bot_collision=enemy is not None,
            ladder_training=ladder,
        ),
        region_sources={"ledge_coop": _ledge_yard(ladder)},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    position = state.motors.position.at[:, 0].set(jnp.array(start, jnp.float32))
    if enemy is not None:
        position = position.at[:, 1].set(jnp.array(enemy, jnp.float32))
    state = state._replace(motors=state.motors._replace(position=position))
    if ladder:
        # A bot mounts a ladder only when its route takes it: send the learner's route over the ladder.
        centers = np.asarray(state.centers[int(state.map_id[0])])
        route = np.asarray(state.route).copy()
        route[:, 0] = _center_near(centers, (SPACING, 0.0))
        route[:, 1:] = _center_near(centers, (2 * SPACING, 0.0))
        state = state._replace(route=jnp.asarray(route, jnp.float32), route_at=jnp.zeros_like(state.route_at))
    stepper = jax.jit(level0env.step)
    heights, speeds, lost, links, xs, enemies, ys = [], [], [], [], [], [], []
    for k in range(steps):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(move_point=jnp.tile(jnp.array(goal, jnp.float32), (2, 1)))
        if ladder:
            # A bot also has to look at the ladder to mount it, and the scripted view follows the enemy.
            ahead = math.degrees(math.atan2(goal[1] - start[1], goal[0] - start[0]))
            state = state._replace(motors=state.motors._replace(yaw=state.motors.yaw.at[:, 0].set(ahead)))
        result = stepper(state, action)
        state, obs = result.state, result.observation
        heights.append(np.asarray(state.motors.position)[0, 0, 2])
        xs.append(np.asarray(state.motors.position)[0, 0, 0])
        ys.append(np.asarray(state.motors.position)[0, 0, 1])
        enemies.append(np.asarray(state.motors.position)[0, 1])
        if falling:
            speeds.append(np.asarray(state.fall_speed)[0, 0])
            lost.append(np.asarray(state.fall_lost)[0, 0])
        if ladder:
            links.append(np.asarray(state.climb_link)[0, 0])
    return _Walk(
        np.array(heights),
        np.array(speeds),
        np.array(lost),
        np.array(links),
        np.array(xs),
        np.array(enemies),
        np.array(ys),
    )


def test_a_learner_that_walks_off_a_ledge_falls_over_ticks_and_pays_the_engines_damage() -> None:
    dt = level0env.Level0Config().dt
    heights, speeds, lost = _walk(True)[:3]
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
    # The landing speed is the speed at contact, whatever the step.
    landing = math.sqrt(2.0 * GRAVITY * PLATEAU)
    assert landing > 560.0
    assert lost[landed] == pytest.approx(100.0 * (landing - 560.0) / (720.0 - 560.0), rel=1e-4)
    assert lost[-1] == lost[landed]


def _fly_off(top: float, back: bool) -> tuple[np.ndarray, np.ndarray, int, float]:
    """The x and the height after each tick of a learner that runs off a ledge `top` high, the tick it leaves the
    ground, and its speed along x at the end of that tick. From the next tick on it has no move order, or with `back`
    an order to run back over the edge."""
    config = replace(
        level0env.Level0Config(batch=1, episode_seconds=12.0, falling=True),
        region_sources={"ledge_coop": _ledge_yard(top=top)},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    position = state.motors.position.at[:, 0].set(jnp.array([SPACING / 2, 0.0, top], jnp.float32))
    state = state._replace(motors=state.motors._replace(position=position))
    stepper = jax.jit(level0env.step)
    xs, heights, left, speed = [], [], None, 0.0
    for k in range(40):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        goal = (400.0, 0.0, 0.0) if left is None or not back else (-100.0, 0.0, top)
        action = action._replace(
            move_point=jnp.array([goal], jnp.float32),
            has_move_point=jnp.array([left is None or back]),
            speed=jnp.array([RUN_SPEED], jnp.float32),
        )
        result = stepper(state, action)
        state, obs = result.state, result.observation
        if left is None and float(state.fall_speed[0, 0]) > 0.0:
            left, speed = k, float(state.walk.velocity[0, 0])
        xs.append(float(state.motors.position[0, 0, 0]))
        heights.append(float(state.motors.position[0, 0, 2]))
    assert left is not None
    return np.array(xs), np.array(heights), left, speed


def test_a_stop_order_does_not_hold_a_learner_in_the_air() -> None:
    top, dt = 128.0, level0env.Level0Config().dt
    xs, heights, left, speed = _fly_off(top, back=False)
    seconds = math.sqrt(2.0 * top / GRAVITY)
    landed = left + math.ceil(seconds / dt - 1e-6) - 1
    assert heights[landed - 1] > 1.0
    assert heights[landed] == pytest.approx(0.0, abs=1e-3)
    # It flies on at the speed it left the ledge with for the time of the fall (0.57 s: 96 units at the full run speed),
    # give or take the tick it lands in.
    assert speed > 0.9 * RUN_SPEED
    assert xs[landed] - xs[left - 1] == pytest.approx(speed * seconds, abs=speed * dt)
    assert np.diff(xs[left : landed + 1]) == pytest.approx(speed * dt, abs=0.01)
    # On the ground it stops.
    assert xs[-1] == xs[-2]


def test_an_order_to_run_back_in_the_air_does_not_take_a_learner_back_over_the_edge() -> None:
    top = 128.0
    xs, heights, left, _ = _fly_off(top, back=True)
    # The order brakes it in the air, and then moves it back at the little speed that the air allows.
    assert xs[left + 1] > xs[left]
    assert xs[left + 1] - xs[left] < RUN_SPEED * 0.1
    assert np.diff(xs[left + 1 : left + 5]).min() >= -weightmotion.AIR_GAIN_SPEED * 0.1 * 1.05
    assert xs.min() >= SPACING / 2 - 1.0
    assert xs[heights < 1.0].min() >= EDGE
    assert heights[-1] == pytest.approx(0.0, abs=1e-3)


def test_a_learner_that_walks_off_a_ledge_lands_in_one_tick_when_falling_is_off() -> None:
    heights = _walk(False).heights
    assert set(np.round(heights, 3)) == {PLATEAU, 0.0}


AWAY = (300.0, 300.0, 0.0)
# A learner that walks off the ledge on this line lands at about x 234.
LANE_Y = -22.0
ENEMY_BELOW = (172.0, -160.0, 0.0)  # the enemy walks to where the learner comes down, and waits there


def _over(enemy: tuple[float, float, float]) -> _Walk:
    """The walk off the ledge along `LANE_Y` with an enemy that starts at `enemy`."""
    return _walk(True, start=(SPACING, LANE_Y, PLATEAU), goal=(400.0, LANE_Y, 0.0), enemy=enemy, steps=40)


def test_an_enemy_far_below_does_not_hold_a_falling_learner() -> None:
    free = _over(AWAY)
    below = _over(ENEMY_BELOW)
    first = int(np.argmax(free.heights < PLATEAU - 1e-3))
    # While the learner's box is clear of the enemy's at the start and the end of the step, it moves as it does
    # with no enemy near, over the enemy's head.
    clear = int(np.argmax(free.heights < STANCE_HEIGHTS[0]))
    assert clear > first
    np.testing.assert_allclose(below.xs[:clear], free.xs[:clear], atol=1e-3)
    np.testing.assert_allclose(below.heights[:clear], free.heights[:clear], atol=1e-3)
    # The step that would drop it into his box ends on his head instead.
    assert below.heights[clear] == pytest.approx(STANCE_HEIGHTS[0], abs=1e-3)


def test_a_learner_falling_over_an_enemy_lands_on_his_head_and_never_ends_a_step_inside_his_box() -> None:
    below = _over(ENEMY_BELOW)
    over_him = np.all(
        np.abs(below.enemy[:, :2] - np.stack([below.xs, below.ys], axis=-1)) < 2 * HULL_HALF_WIDTH, axis=-1
    )
    reach = (below.heights < below.enemy[:, 2] + STANCE_HEIGHTS[0] - 1e-3) & (
        below.enemy[:, 2] < below.heights + STANCE_HEIGHTS[0]
    )
    inside = over_him & reach
    assert not np.any(inside)
    assert np.any(over_him & (below.heights > below.enemy[:, 2] + STANCE_HEIGHTS[0] - 1e-3))


def test_a_learner_that_falls_onto_an_enemy_stands_on_his_head_while_he_stays() -> None:
    free = _over(AWAY)
    held = _over(ENEMY_BELOW)
    first = int(np.argmax(free.heights < PLATEAU - 1e-3))
    landed = first + int(np.argmin(free.speeds[first:] > 0.0))
    assert held.heights[landed] == pytest.approx(STANCE_HEIGHTS[0], abs=1e-3)
    # The enemy has not moved yet: it keeps standing on his head, with no fall speed to pay damage for.
    assert held.heights[landed + 1] == pytest.approx(STANCE_HEIGHTS[0], abs=1e-3)
    assert held.lost[-1] < free.lost[-1]


def test_a_learner_that_climbs_down_a_ladder_takes_no_fall_damage() -> None:
    walk = _walk(True, goal=(192.0, 0.0, 0.0), enemy=AWAY, ladder=True, steps=80)
    on_ladder = walk.links >= 0
    assert on_ladder.any()
    assert np.any((walk.heights > 20.0) & (walk.heights < PLATEAU - 20.0))
    assert walk.heights[-1] == pytest.approx(0.0, abs=1e-3)
    np.testing.assert_array_equal(walk.speeds, 0.0)
    np.testing.assert_array_equal(walk.lost, 0.0)


def test_with_falling_off_the_state_has_no_fall_fields() -> None:
    state, _ = level0env.reset(jax.random.key(3), level0env.Level0Config(batch=4, episode_seconds=2.0, map_seeds=2))
    assert state.fall_speed is None
    assert state.fall_lost is None


def _drop_run(height: float, steps: int = 70) -> tuple[list[float], list[bool], list[float]]:
    """The learner's lost health (in full healths), done flag and own-health input at each tick of a walk off a
    plateau `height` high on the ledge yard."""
    config = replace(
        level0env.Level0Config(batch=2, episode_seconds=12.0, falling=True),
        region_sources={"ledge_coop": _ledge_yard(top=height)},
        region_count=1,
        held_out=(),
    )
    state, obs = level0env.reset(jax.random.key(3), config)
    position = state.motors.position.at[:, 0].set(jnp.array((SPACING, 0.0, height), jnp.float32))
    state = state._replace(motors=state.motors._replace(position=position))
    stepper = jax.jit(level0env.step)
    lost, done, health = [], [], []
    for k in range(steps):
        action = level0env.scripted_policy(obs, jax.random.key(k))
        action = action._replace(move_point=jnp.tile(jnp.array((400.0, 0.0, 0.0), jnp.float32), (2, 1)))
        result = stepper(state, action)
        state, obs = result.state, result.observation
        lost.append(float(np.asarray(state.fall_lost)[0, 0]))
        done.append(bool(np.asarray(result.done)[0]))
        health.append(float(np.asarray(obs.health)[0]))
    return lost, done, health


def test_a_250_unit_drop_takes_the_engines_damage_from_the_learners_health() -> None:
    lost, done, health = _drop_run(250.0)
    expected = 100.0 * (math.sqrt(2.0 * 800.0 * 250.0) - 560.0) / (720.0 - 560.0)
    assert lost[-1] == pytest.approx(expected, rel=1e-4)
    assert health[0] == 1.0
    assert health[-1] == 0.5, "a hurt learner reads the one hurt value, not what is left"
    assert not any(done[:-1])


def test_a_drop_above_the_fatal_height_ends_the_episode_as_a_death() -> None:
    _, done, health = _drop_run(330.0)
    assert health[-1] == 0.0
    first = done.index(True)
    assert first < 40  # long before the episode's own end
    assert all(done[first:])


def test_a_drop_of_the_safe_height_costs_no_health() -> None:
    lost, done, health = _drop_run(196.0)
    assert lost[-1] == 0.0
    assert health[-1] == 1.0
    assert not any(done)


def test_with_falling_off_the_observation_has_no_health() -> None:
    _, obs = level0env.reset(jax.random.key(3), level0env.Level0Config(batch=4, episode_seconds=2.0, map_seeds=2))
    assert obs.health is None
