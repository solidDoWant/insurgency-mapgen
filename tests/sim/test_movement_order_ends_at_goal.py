"""A movement order is a destination order: its move point leads along the route only as far as the route point that
ends the goal's segment, and its lookahead has no point past that. The bot sees the order and not the goal, so an order
that leads on past the goal would take a bot that cuts toward its move point past a goal at a bend."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0io, trainer
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config
from mapgen.sim.micromaps import micro_map


def _config() -> Level0Config:
    # The episode plays on after the goal, so a bot whose order led past the goal would walk on away from it.
    return Level0Config(
        stage=LEVEL0_MOVEMENT.stage,
        batch=16,
        episode_seconds=9.0,
        with_target=False,
        orders=True,
        order_stage="movement",
        end_at_goal=False,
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


def _segment_distance(point: np.ndarray, start: np.ndarray, end: np.ndarray) -> float:
    run = end - start
    share = float(np.clip(np.dot(point - start, run) / max(float(np.dot(run, run)), 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(point - (start + share * run)))


def test_a_bot_that_walks_to_its_movement_order_stops_at_the_end_of_the_goals_segment_with_no_point_beyond() -> None:
    config = _config()
    state, obs = level0env.reset(jax.random.key(5), config)
    goal, route = np.asarray(state.goal).copy(), np.asarray(state.route)
    for index in range(int(config.episode_seconds / config.dt)):
        result = level0env.step(state, _straight_to_the_order(obs, jax.random.key(index)))
        state, obs = result.state, result.observation
    assert obs.order is not None
    assert obs.lookahead is not None
    assert np.asarray(state.reached).all()
    move_point, position = np.asarray(obs.order.move_point), np.asarray(obs.position)
    for episode in range(config.batch):
        # The order's last move point is a route point whose segment from the point before it holds the goal.
        # A route can pass the same area centre more than once, so any of its visits may end that segment.
        points = np.flatnonzero(np.all(route[episode] == move_point[episode], axis=-1))
        gaps = [_segment_distance(goal[episode], route[episode, j - 1], route[episode, j]) for j in points if j > 0]
        assert gaps
        assert min(gaps) < 1e-2
        # The bot stopped there and did not walk on along the route.
        assert np.linalg.norm(position[episode, :2] - move_point[episode, :2]) < level0env.REACH_RADIUS
    # The order has no further point.
    np.testing.assert_array_equal(np.asarray(obs.lookahead), 0.0)
