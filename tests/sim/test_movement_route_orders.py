"""A movement order points at the route's next area, issued again as soon as the bot enters it, so a bot that sees
only the order and walks straight to its move point gets round a bend without slowing; arrival is still graded at
the goal."""

from __future__ import annotations

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, level0io, level0order, movementexam, trainer
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map
from mapgen.sim.movement import RUN_SPEED

# Most tests here are about the way to the next area, so their orders come at once. In training an episode can get each
# changed order a step late.
LATENCIES = pytest.mark.parametrize("latency", [0.0, level0order.ORDER_LATENCY], ids=["orders-at-once", "orders-late"])


def _config(order_stage: str = "movement", latency: float = 0.0) -> Level0Config:
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=32,
        episode_seconds=9.0,
        with_target=False,
        orders=True,
        order_stage=order_stage,
        order_latency=latency,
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
    # The bot names no target and leaves the view to the motor, so its view says nothing about where it walks: it
    # keeps its full speed in every direction. A bot that looks at a target walks slower across and back from it.
    return intent._replace(aim_at=jnp.full(batch, -1, jnp.int32), view_change=None)


def test_a_bot_that_walks_straight_to_the_movement_order_reaches_every_goal_round_a_corner() -> None:
    episodes = movementexam.play(_straight_to_the_order, _config(), 0)
    assert len(episodes) == 32
    assert [i for i, e in enumerate(episodes) if not e["reached"]] == []
    # The same seed gives the same records, byte for byte.
    again = movementexam.play(_straight_to_the_order, _config(), 0)
    assert json.dumps(episodes, sort_keys=True) == json.dumps(again, sort_keys=True)


@LATENCIES
def test_the_movement_order_points_into_the_next_area_at_every_step_and_the_goal_stays_put(latency: float) -> None:
    config = _config(latency=latency)
    state, obs = level0env.reset(jax.random.key(3), config)
    goal = np.asarray(state.goal).copy()
    centers = np.asarray(state.centers)[0]
    last_area = np.linalg.norm(centers[:, None, :2] - goal[None, :, :2], axis=-1).argmin(0)
    moved, late, before = False, False, np.full(config.batch, -1)
    for index in range(40):
        assert obs.order is not None
        point = np.asarray(obs.order.move_point)
        bot = np.linalg.norm(centers[:, None, :2] - np.asarray(obs.position)[None, :, :2], axis=-1).argmin(0)
        aim = np.linalg.norm(centers[:, None, :2] - point[None, :, :2], axis=-1).argmin(0)
        # Short of the goal's area, the move point is never in the area the bot stands in. A late order still points
        # there in the step in which the bot has entered the area, and in no later one.
        behind = (aim == bot) & (bot != last_area)
        assert not (behind & (bot == before) if latency else behind).any()
        late |= bool(behind.any())
        before = bot
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        new_point = np.asarray(result.observation.order.move_point) if result.observation.order is not None else point
        moved |= bool((new_point != point).any())
        state, obs = result.state, result.observation
        np.testing.assert_array_equal(np.asarray(state.goal), goal)
    assert late == (latency > 0.0)  # the case with late orders does have some
    assert moved  # the move point moved on in some episode, so the order was issued again
    # The goal lies further along the route than the first move point: the order is not the goal.
    first = level0env.reset(jax.random.key(3), config)[1].order
    assert first is not None
    assert (np.linalg.norm(goal - np.asarray(first.move_point), axis=-1) > 1.0).all()


def _all_run(config: Level0Config) -> level0env.Level0State:
    """Fresh episodes in which every order is a standing run, with the goal where a reset puts it for that order."""
    state, _ = level0env.reset(jax.random.key(3), config)
    assert state.order is not None
    off = jnp.zeros(config.batch, jnp.bool_)
    run = state.order._replace(speed=jnp.full(config.batch, RUN_SPEED, jnp.float32), crouch=off, prone=off)
    state = level0env.with_order(state, run)
    goal = jax.vmap(level0env._route_point)(state.route, state.route_arc, level0env.goal_distance(state))
    return state._replace(goal=goal)


def _turns_around(state: level0env.Level0State, walked: dict[int, float]) -> set[int]:
    """The episodes whose bot came to an area where its route doubles back, after the distance `walked`. A route can
    double back past its own goal, so a bot can arrive before it turns."""
    route, arc = np.asarray(state.route)[..., :2], np.asarray(state.route_arc)
    legs = np.diff(route, axis=1)
    back = (legs[:, 1:] * legs[:, :-1]).sum(-1) < 0.0
    return {episode for episode, way in walked.items() if (back[episode] & (arc[episode, 1:-1] < way)).any()}


def _speeds_en_route(state: level0env.Level0State, config: Level0Config) -> dict[int, np.ndarray]:
    """The speed of each step to the goal, for every episode of `state` that takes more than one step."""
    speeds, arrived = [], []
    obs = level0env.reset(jax.random.key(3), config)[1]._replace(order=state.order)
    for index in range(int(config.episode_seconds / config.dt)):
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        speeds.append(np.linalg.norm(np.asarray(result.state.velocity)[:, :2], axis=-1))
        arrived.append(np.asarray(state.reached))
        state, obs = result.state, result.observation
    assert np.asarray(state.reached).all()
    # From the second step: the motor's first step may start from rest.
    speed, en_route = np.array(speeds)[1:], ~np.array(arrived)[1:]
    walking = [episode for episode in range(speed.shape[1]) if en_route[:, episode].sum() > 1]
    assert len(walking) > config.batch // 2
    return {episode: speed[en_route[:, episode], episode] for episode in walking}


def test_a_bot_that_walks_straight_to_the_movement_order_keeps_its_speed_through_the_corners() -> None:
    # Without the weight's friction and acceleration a bot turns at no cost, so any slower step comes from the order:
    # to the goal, no bot slows for a waypoint, and each run keeps the speed it holds most of the way.
    config = replace(_config(), weight_motion=False)
    speeds = _speeds_en_route(_all_run(config), config)
    assert [episode for episode, speed in speeds.items() if speed.min() < 0.95 * np.median(speed)] == []


@LATENCIES
def test_a_bot_that_walks_by_its_weight_never_stops_at_a_waypoint(latency: float) -> None:
    # A bot speeds up from rest, and loses speed where its route turns, as in the game: a turn around costs most of it.
    # No waypoint brings a moving bot to rest, and a run round the bend keeps nine tenths of its speed.
    config = _config(latency=latency)
    state = _all_run(config)
    whole = {episode: speed for episode, speed in _speeds_en_route(state, config).items() if len(speed) > 5}
    walked = {episode: float(speed.sum()) * config.dt for episode, speed in whole.items()}
    speeds = {episode: speed[5:] for episode, speed in whole.items()}
    assert all(speed.min() > 0.0 for speed in speeds.values())
    if latency:
        return
    slowed = {episode for episode, speed in speeds.items() if speed.min() < 0.9 * RUN_SPEED}
    turned = _turns_around(state, walked)
    assert slowed == turned
    assert all(speeds[episode].min() < 0.5 * RUN_SPEED for episode in turned)
    assert 0 < len(turned) < len(speeds)


def test_an_order_to_aim_or_shoot_on_the_way_walks_the_same_route_as_a_movement_order() -> None:
    walks, aims, shoots = (
        level0env.reset(jax.random.key(3), _config(stage))[1].order for stage in ("movement", "aim", "move-and-shoot")
    )
    for order in (aims, shoots):
        assert order is not None
        np.testing.assert_array_equal(np.asarray(order.move_point), np.asarray(walks.move_point))
