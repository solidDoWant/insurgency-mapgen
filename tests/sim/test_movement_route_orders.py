"""A movement order points at the route's next area, issued again as soon as the bot enters it, so a bot that sees
only the order and walks straight to its move point gets round a bend without slowing; arrival is still graded at
the goal."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0io, level0order, movementexam, trainer
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map
from mapgen.sim.movement import RUN_SPEED


def _config(order_stage: str = "movement") -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        episode_seconds=9.0,
        with_target=False,
        orders=True,
        order_stage=order_stage,
        reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 5.0},
        fixed_maps=(micro_map("corner", 8, 0),),
    )


def _straight_to_the_order(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """A bot that knows only the order: the learner's decode of a move offset straight to the order's move point."""
    del key
    assert obs.order is not None
    batch = obs.time.shape[0]
    move = (obs.order.move_point - obs.position) / level0io.MOVE_SCALE
    action = jnp.concatenate([move, jnp.zeros((batch, level0io.ACTION - level0io.MOVE))], axis=-1)
    intent = trainer.to_intent(obs, action)
    # The bot looks along its walk: the motor walks across the view slower, and the view is what the learner owns.
    heading = jnp.degrees(jnp.arctan2(move[:, 1], move[:, 0]))
    turn = (heading - obs.yaw + 180.0) % 360.0 - 180.0
    return intent._replace(view_change=jnp.stack([turn, jnp.zeros_like(turn)], axis=-1))


def _facing_the_order(state: level0env.State, obs: level0env.Observation) -> level0env.State:
    """The learner looks along its walk: the motor walks across the view slower, and a bot that walks straight does not."""
    assert obs.order is not None
    walk = obs.order.move_point - obs.position
    heading = jnp.degrees(jnp.arctan2(walk[:, 1], walk[:, 0]))
    motors = state.motors
    return state._replace(motors=motors._replace(yaw=motors.yaw.at[:, level0env.LEARNER].set(heading)))


def test_a_bot_that_walks_straight_to_the_movement_order_reaches_every_goal_round_a_corner() -> None:
    episodes = movementexam.play(_straight_to_the_order, _config(), 0)
    assert len(episodes) == 32
    assert [i for i, e in enumerate(episodes) if not e["reached"]] == []
    # The same seed gives the same records, byte for byte.
    again = movementexam.play(_straight_to_the_order, _config(), 0)
    assert json.dumps(episodes, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_the_movement_order_points_into_the_next_area_at_every_step_and_the_goal_stays_put() -> None:
    config = _config()
    state, obs = level0env.reset(jax.random.key(3), config)
    goal = np.asarray(state.goal).copy()
    centers = np.asarray(state.centers)[0]
    last_area = np.linalg.norm(centers[:, None, :2] - goal[None, :, :2], axis=-1).argmin(0)
    moved = False
    for index in range(40):
        assert obs.order is not None
        point = np.asarray(obs.order.move_point)
        bot = np.linalg.norm(centers[:, None, :2] - np.asarray(obs.position)[None, :, :2], axis=-1).argmin(0)
        aim = np.linalg.norm(centers[:, None, :2] - point[None, :, :2], axis=-1).argmin(0)
        # Short of the goal's area, the move point is never in the area the bot stands in.
        assert ((aim != bot) | (bot == last_area)).all()
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        new_point = np.asarray(result.observation.order.move_point) if result.observation.order is not None else point
        moved |= bool((new_point != point).any())
        state, obs = result.state, result.observation
        np.testing.assert_array_equal(np.asarray(state.goal), goal)
    assert moved  # the move point moved on in some episode, so the order was issued again
    # The goal lies further along the route than the first move point: the order is not the goal.
    first = level0env.reset(jax.random.key(3), config)[1].order
    assert first is not None
    assert (np.linalg.norm(goal - np.asarray(first.move_point), axis=-1) > 1.0).all()


def test_a_bot_that_walks_straight_to_the_movement_order_keeps_its_speed_through_the_corners() -> None:
    config = _config()
    state, obs = level0env.reset(jax.random.key(3), config)
    assert obs.order is not None
    # A walk or crouch gait is slow enough that the straight line to the next area's centre clips the bend's inner wall,
    # and the bot slides along it: that is a wall, not a waypoint. Only the episodes ordered to run are held to a steady
    # speed.
    runs = np.asarray(level0order.ordered_speed(obs.order)) >= RUN_SPEED
    assert runs.sum() > 0
    speeds, arrived = [], []
    for index in range(int(config.episode_seconds / config.dt)):
        state = _facing_the_order(state, obs)
        obs = obs._replace(yaw=state.motors.yaw[:, level0env.LEARNER])
        intent = _straight_to_the_order(obs, jax.random.key(index))
        result = level0env.step(state, intent._replace(view_change=jnp.zeros_like(intent.view_change)))
        speeds.append(np.linalg.norm(np.asarray(result.state.velocity)[:, :2], axis=-1))
        arrived.append(np.asarray(state.reached))
        state, obs = result.state, result.observation
    assert np.asarray(state.reached).all()
    # From the second step (the motor's first step may start from rest) to the goal, no bot slows for a waypoint:
    # each run keeps the speed it holds most of the way.
    speed, en_route = np.array(speeds)[1:], ~np.array(arrived)[1:]
    walking = [episode for episode in range(speed.shape[1]) if runs[episode] and en_route[:, episode].sum() > 1]
    assert len(walking) > runs.sum() // 2
    slowed = [
        episode
        for episode in walking
        if speed[en_route[:, episode], episode].min() < 0.95 * np.median(speed[en_route[:, episode], episode])
    ]
    assert slowed == []


def test_an_aim_order_still_points_at_the_goal() -> None:
    state, obs = level0env.reset(jax.random.key(3), _config("aim"))
    assert obs.order is not None
    np.testing.assert_array_equal(np.asarray(obs.order.move_point), np.asarray(state.goal))
