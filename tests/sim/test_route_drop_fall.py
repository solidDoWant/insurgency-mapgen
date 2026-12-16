"""A bot that goes down a drop the route itself takes has not fallen, however far ahead of the route's pace point
it is."""

from __future__ import annotations

import json
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import level0env, level0io, movementexam
from mapgen.sim.curriculum import LEVEL0_MOVEMENT
from mapgen.sim.jaxmotor import IntentArrays
from mapgen.sim.level0env import Level0Config, walking_policy
from mapgen.sim.movement import RUN_SPEED, SPRINT_SPEED
from mapgen.sim.regions import RegionSource
from tests.sim.test_hullfall import EDGE, _ledge_yard

# A plateau high enough that a bot at its foot is well below a pace point on top, low enough to cost no health.
PLATEAU = 150.0


def _drop_yard() -> RegionSource:
    """The ledge yard's nav mesh, with no collision mesh (the bot walks the nav ground), and each edge from the
    plateau down to the ground beside it a drop."""
    yard = _ledge_yard(top=PLATEAU)
    xs = {a.id: a.center[0] for a in yard.sim.areas}
    edges = tuple(replace(e, kind="drop") if xs[e.source] < EDGE < xs[e.target] else e for e in yard.sim.edges)
    return RegionSource(replace(yard.sim, edges=edges))


def _config() -> Level0Config:
    return replace(
        Level0Config(
            stage=LEVEL0_MOVEMENT.stage,
            batch=32,
            episode_seconds=9.0,
            with_target=False,
            terrain_shares={"drop": 1.0},
            reward_weights={"path_error": 0.0, "hit": 0.0, "goal": 5.0, "fall": 20.0},
        ),
        region_sources={"ledge_coop": _drop_yard()},
        region_count=1,
        held_out=(),
    )


def _sprinting(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
    """The scripted walker at the sprint speed: ahead of the route's pace point, which moves at the run speed."""
    intent = walking_policy(obs, key)
    return intent._replace(speed=jnp.full(obs.time.shape[0], SPRINT_SPEED, jnp.float32))


def _drops(config: Level0Config) -> np.ndarray:
    """Which episodes start above the drop and have their goal below it."""
    state, _ = level0env.reset(jax.random.split(jax.random.key(0))[0], config)
    start = np.asarray(state.motors.position)[:, 0, 2]
    goal = np.asarray(state.goal)[:, 2]
    return (start > PLATEAU / 2) & (goal < PLATEAU / 2)


def test_a_bot_ahead_of_the_pace_that_takes_the_routes_drop_has_not_fallen() -> None:
    assert SPRINT_SPEED > RUN_SPEED
    config = _config()
    drops = _drops(config)
    episodes = movementexam.play(_sprinting, config, 0)
    assert drops.sum() >= 3
    assert all(episodes[i]["reached"] for i in np.flatnonzero(drops))
    assert [episodes[i]["fell"] for i in np.flatnonzero(drops)] == [False] * int(drops.sum())


def test_the_fall_term_charges_nothing_to_a_bot_ahead_of_the_pace_on_the_routes_drop() -> None:
    config = _config()
    drops = _drops(config)
    played = level0env.rollout(jax.random.key(0), config, _sprinting)
    fell = np.asarray(played.info.fell)
    assert drops.sum() >= 3
    assert int(fell[:, drops].sum()) == 0


def test_the_exam_records_of_a_drop_route_are_the_same_bytes_for_a_seed() -> None:
    config = _config()
    first = json.dumps(movementexam.play(_sprinting, config, 0), sort_keys=True)
    second = json.dumps(movementexam.play(_sprinting, config, 0), sort_keys=True)
    assert first == second


def _to_the_goal(config: Level0Config, seed: int) -> level0env.Policy:
    """The learner's own action decode, aimed straight at each episode's goal (of the reset `rollout` and
    `movementexam.play` make from `seed`): it passes no area centre within a unit, so its waypoint stays at the
    start, on the plateau."""
    goal = level0env.reset(jax.random.split(jax.random.key(seed))[0], config)[0].goal

    def policy(obs: level0env.Observation, key: jax.Array) -> IntentArrays:
        action = jnp.zeros((obs.time.shape[0], level0io.ACTION), jnp.float32)
        action = action.at[:, :3].set((goal - obs.position) / level0io.MOVE_SCALE)
        return level0io.action_intents(obs.position, action, lambda: obs.position)

    return policy


def test_the_fall_term_charges_nothing_to_a_learner_that_takes_the_routes_drop_without_touching_a_waypoint() -> None:
    config = replace(_config(), ladder_training=True)
    drops = _drops(config)
    played = level0env.rollout(jax.random.key(0), config, _to_the_goal(config, 0))
    below = np.asarray(played.observations.position)[-1, :, 2] < PLATEAU / 2
    assert int((drops & below).sum()) >= 3
    assert int(np.asarray(played.info.fell)[:, drops].sum()) == 0


def test_the_exam_counts_no_fall_for_a_learner_that_takes_the_routes_drop_without_touching_a_waypoint() -> None:
    config = replace(_config(), ladder_training=True)
    drops = _drops(config)
    episodes = movementexam.play(_to_the_goal(config, 0), config, 0)
    assert drops.sum() >= 3
    assert all(episodes[i]["reached"] for i in np.flatnonzero(drops))
    assert [episodes[i]["fell"] for i in np.flatnonzero(drops)] == [False] * int(drops.sum())
