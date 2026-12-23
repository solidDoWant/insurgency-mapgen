"""With an order, level 0's `time` term grades the time taken against the path length over the ordered stance and
gait speed, and the cost per round applies only when the order says fire = no."""

from __future__ import annotations

from dataclasses import replace
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, level0order
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, reset, scripted_policy, step
from mapgen.sim.movement import CROUCH_RUN_SPEED, CROUCH_WALK_SPEED, RUN_SPEED, SPRINT_SPEED, WALK_SPEED

TIME_WEIGHT = 0.5
SHOT_WEIGHT = 0.3
SMALL = Level0Config(
    batch=8,
    episode_seconds=2.0,
    map_seeds=2,
    orders=True,
    reward_weights={"path_error": 0.01, "hit": 1.0, "time": TIME_WEIGHT, "shot": SHOT_WEIGHT},
)


def _with_goal_for(state: level0env.Level0State, speed: float, crouch: bool) -> level0env.Level0State:
    """`state` with the order's speed and stance (never prone, whose crawl has one speed), and the goal placed as a
    reset places it for that order."""
    shape = state.step.shape
    order = state.order._replace(
        speed=jnp.full(shape, speed, jnp.float32), crouch=jnp.full(shape, crouch), prone=jnp.zeros(shape, jnp.bool_)
    )
    state = state._replace(order=order)
    distance = level0env.goal_distance(state)
    return state._replace(goal=jax.vmap(level0env._route_point)(state.route, state.route_arc, distance))


def _ordered(speed: float, crouch: bool, fire: bool = False) -> tuple[level0env.Level0State, object]:
    state, obs = reset(jax.random.key(3), SMALL)
    shape = state.step.shape
    state = _with_goal_for(state, speed, crouch)
    order = state.order._replace(
        speed=jnp.full(shape, speed, jnp.float32),
        crouch=jnp.full(shape, crouch),
        fire=jnp.full(shape, fire),
    )
    return state._replace(order=order), obs


def _time_paid(state: level0env.Level0State, obs: object) -> np.ndarray:
    action = scripted_policy(obs, jax.random.key(0))  # type: ignore[arg-type]
    free = state._replace(weights=state.weights.at[:, 3].set(0.0))
    return np.asarray(step(free, action).reward - step(state, action).reward)


@pytest.mark.parametrize(
    ("speed", "crouch", "gait"),
    [
        (WALK_SPEED, False, WALK_SPEED),
        (RUN_SPEED, False, RUN_SPEED),
        (SPRINT_SPEED, False, SPRINT_SPEED),
        (WALK_SPEED, True, CROUCH_WALK_SPEED),
        (RUN_SPEED, True, CROUCH_RUN_SPEED),
    ],
)
def test_a_bot_that_takes_the_path_over_gait_speed_seconds_gets_a_time_ratio_of_one(
    speed: float, crouch: bool, gait: float
) -> None:
    state, obs = _ordered(speed, crouch)
    ideal = np.asarray(level0env.ideal_seconds(state))
    path = gait * np.asarray(state.steps) * np.asarray(state.dt) * level0env.GOAL_FRACTION
    # The ideal is the time to come within reach of the goal: the path less the reach radius, over the gait.
    np.testing.assert_allclose(ideal, (path - level0env.REACH_RADIUS) / gait, rtol=1e-5)
    # The cost of a step is the weight times its share of the ideal time: the steps of exactly the ideal time
    # pay the weight once, the ratio 1.
    per_step = _time_paid(state, obs)
    expected = TIME_WEIGHT * np.asarray(state.dt) / ideal * ~np.asarray(state.reached)
    np.testing.assert_allclose(per_step, expected, rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(per_step * ideal / np.asarray(state.dt), TIME_WEIGHT, rtol=1e-4)


def test_a_goal_inside_the_reach_radius_has_an_ideal_of_one_step() -> None:
    state, _ = _ordered(WALK_SPEED, True)
    # Five steps of the crouch walk cover less than the reach radius.
    state = state._replace(steps=jnp.full_like(state.steps, 5))
    assert (np.asarray(level0env.goal_distance(state)) < level0env.REACH_RADIUS).all()
    ideal = np.asarray(level0env.ideal_seconds(state))
    assert ideal.min() > 0.0
    np.testing.assert_allclose(ideal, np.asarray(state.dt), rtol=1e-5)


def test_the_time_term_reads_the_order_and_not_the_urgency() -> None:
    walk, _ = _ordered(WALK_SPEED, False)
    run, _ = _ordered(RUN_SPEED, False)
    # The same episode: the walk's path to the goal is the walk's share of the run's.
    np.testing.assert_allclose(
        np.asarray(level0env.goal_distance(walk)) / np.asarray(level0env.goal_distance(run)),
        WALK_SPEED / RUN_SPEED,
        rtol=1e-5,
    )
    walk_ideal = (np.asarray(level0env.goal_distance(walk)) - level0env.REACH_RADIUS) / WALK_SPEED
    np.testing.assert_allclose(level0env.ideal_seconds(walk), walk_ideal, rtol=1e-5)
    # A walking bot is graded on its own order: the step costs a share of the walk's ideal time.
    state = walk._replace(order=walk.order._replace(speed=jnp.full(walk.step.shape, RUN_SPEED, jnp.float32)))
    assert not np.allclose(level0env.goal_distance(state), level0env.goal_distance(walk))
    state, _ = reset(jax.random.key(3), replace(SMALL, urgency=True, orders=False))
    assert state.urgency is not None
    assert level0env.ideal_seconds(state) is None


def _shot_paid(state: level0env.Level0State, obs: object) -> np.ndarray:
    action = scripted_policy(obs, jax.random.key(0))._replace(fire=jnp.ones(state.step.shape, jnp.bool_))  # type: ignore[arg-type]
    free = state._replace(weights=state.weights.at[:, 6].set(0.0))
    return np.asarray(step(free, action).reward - step(state, action).reward)


def test_the_cost_per_round_is_charged_under_fire_no_and_zero_under_fire_yes() -> None:
    no, obs = _ordered(RUN_SPEED, False, fire=False)
    yes, _ = _ordered(RUN_SPEED, False, fire=True)
    # A round that hits is not charged, so some episodes pay nothing; the others pay the weight for the round.
    paid = _shot_paid(no, obs)
    assert (paid > 0).sum() >= 4
    np.testing.assert_allclose(paid[paid > 0], SHOT_WEIGHT, rtol=1e-5)
    np.testing.assert_allclose(_shot_paid(yes, obs), 0.0, atol=1e-9)


def _point_at(route: np.ndarray, distance: float) -> np.ndarray:
    """The point `distance` along the route polyline, by walking its segments."""
    for a, b in pairwise(route):
        length = float(np.linalg.norm(b - a))
        if distance <= length and length > 0:
            return np.asarray(a + (b - a) * (distance / length))
        distance -= length
    return np.asarray(route[-1])


@pytest.mark.parametrize(
    ("speed", "crouch"), [(WALK_SPEED, False), (RUN_SPEED, False), (WALK_SPEED, True), (RUN_SPEED, True)]
)
def test_a_reset_places_the_goal_where_the_ordered_gait_arrives_in_the_episode(speed: float, crouch: bool) -> None:
    config = replace(SMALL, batch=16, order_stage="movement")
    state, _ = reset(jax.random.key(11), config)
    gait = np.asarray(level0order.ordered_speed(state.order))
    seconds = np.asarray(state.steps) * np.asarray(state.dt)
    for i in range(16):
        # The goal lies 0.8 of the episode's walk at the gait along the route.
        distance = float(gait[i] * seconds[i] * level0env.GOAL_FRACTION)
        np.testing.assert_allclose(
            np.asarray(state.goal[i]), _point_at(np.asarray(state.route[i]), distance), rtol=1e-4, atol=1e-2
        )
        ideal = (distance - level0env.REACH_RADIUS) / gait[i]
        np.testing.assert_allclose(ideal, np.asarray(level0env.ideal_seconds(state))[i], rtol=1e-5)
    assert gait.min() < RUN_SPEED  # the draw has slow orders, which the old run-speed goal could not be reached in


def _obedient(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """Walk the route to the next waypoint at the speed and stance of the order, firing nothing."""
    return level0env.walking_policy(obs, key)._replace(
        speed=level0order.ordered_speed(obs.order), crouch=jnp.asarray(obs.order.crouch)
    )


def test_a_bot_that_obeys_a_walk_or_a_crouch_order_reaches_the_goal_with_a_time_ratio_near_one() -> None:
    config = replace(
        SMALL,
        batch=32,
        episode_seconds=4.0,
        order_stage="movement",
        crouch=True,
        reward_weights={"path_error": 0.0, "hit": 0.0, "time": 1.0},
    )
    result = level0env.rollout(jax.random.key(5), config, _obedient)
    gait = np.asarray(level0order.ordered_speed(result.observations.order))[0]
    reached = np.asarray(result.info.reached)
    # With weight 1 the reward's time cost over the episode is the ratio of the time taken to the ideal time.
    cost = -np.asarray(result.rewards).sum(axis=0)
    assert (gait <= WALK_SPEED).any()
    assert ((gait == CROUCH_WALK_SPEED) | (gait == CROUCH_RUN_SPEED)).any()
    # A sprint loses so much speed at each corner that one in thirty ends some steps short of its goal.
    slower = gait < SPRINT_SPEED
    assert reached[-1, slower].all()
    # The replay draws the goal at the tick the ordered pace gets there.
    np.testing.assert_allclose(result.goal_tick, np.asarray(result.lengths) * level0env.GOAL_FRACTION)
    # The ideal is the time to come within reach of the goal, so a bot that goes as ordered pays about once; the step
    # it arrives on is paid too, and the first steps are slower than the gait.
    assert 0.85 < cost[slower].mean() < 1.1
    assert cost[slower].max() < 1.25


@pytest.mark.parametrize(("speed", "crouch"), [(WALK_SPEED, False), (RUN_SPEED, True)])
def test_the_bot_is_shown_the_route_point_at_the_ordered_pace(speed: float, crouch: bool) -> None:
    state, _ = _ordered(speed, crouch)
    state = state._replace(time=jnp.full(state.step.shape, 0.7, jnp.float32))
    shown = jax.vmap(lambda s: level0env.knowledge(s, False).map.route_point, in_axes=(level0env.EPISODE_AXES,))(state)
    gait = float(level0order.ordered_speed(state.order)[0])
    for i in range(state.step.shape[0]):
        np.testing.assert_allclose(
            np.asarray(shown[i]), _point_at(np.asarray(state.route[i]), gait * 0.7), rtol=1e-4, atol=1e-2
        )
