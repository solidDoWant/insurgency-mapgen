"""A movement order points at the route's next waypoint, issued again as the bot moves on, so a bot that sees only
the order and walks straight to its move point gets round a bend; arrival is still graded at the goal."""

from __future__ import annotations

import json

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0io, movementexam, trainer
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map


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
    return trainer.to_intent(obs, action)


def test_a_bot_that_walks_straight_to_the_movement_order_reaches_every_goal_round_a_corner() -> None:
    episodes = movementexam.play(_straight_to_the_order, _config(), 0)
    assert len(episodes) == 32
    assert [i for i, e in enumerate(episodes) if not e["reached"]] == []
    # The same seed gives the same records, byte for byte.
    again = movementexam.play(_straight_to_the_order, _config(), 0)
    assert json.dumps(episodes, sort_keys=True) == json.dumps(again, sort_keys=True)


def test_the_movement_order_is_the_routes_next_waypoint_at_every_step_and_the_goal_stays_put() -> None:
    config = _config()
    state, obs = level0env.reset(jax.random.key(3), config)
    goal = np.asarray(state.goal).copy()
    moved = False
    for index in range(40):
        assert obs.order is not None
        np.testing.assert_array_equal(np.asarray(obs.order.move_point), np.asarray(obs.waypoint))
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        moved |= bool((np.asarray(result.state.progress) != np.asarray(state.progress)).any())
        state, obs = result.state, result.observation
        np.testing.assert_array_equal(np.asarray(state.goal), goal)
    assert moved  # the waypoint moved on in some episode, so the order was issued again
    # The goal lies further along the route than the first waypoint: the order is not the goal.
    assert (
        np.linalg.norm(goal - np.asarray(level0env.reset(jax.random.key(3), config)[1].waypoint), axis=-1) > 1.0
    ).all()


def test_an_aim_order_still_points_at_the_goal() -> None:
    state, obs = level0env.reset(jax.random.key(3), _config("aim"))
    assert obs.order is not None
    np.testing.assert_array_equal(np.asarray(obs.order.move_point), np.asarray(state.goal))
