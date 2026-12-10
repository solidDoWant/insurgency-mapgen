"""What the level-0 bot knows of its target, and where it can stand."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.jaxmotor import idle_intents
from mapgen.sim.level0env import (
    GROUND_HALF_WIDTH,
    Level0Config,
    Level0State,
    Observation,
    placed,
    reset,
    rollout,
    scripted_policy,
    step,
)
from mapgen.sim.trainer import features

CONFIG = Level0Config(batch=4, episode_seconds=2.0, map_seeds=2)


def _walled(state: Level0State) -> Level0State:
    return state._replace(sight=jnp.zeros_like(state.sight), visible=jnp.zeros_like(state.visible))


def _open(state: Level0State) -> Level0State:
    return state._replace(sight=jnp.ones_like(state.sight), visible=jnp.ones_like(state.visible))


def _play(state: Level0State, obs: Observation, steps: int) -> tuple[Level0State, list[Observation]]:
    seen = []
    for _ in range(steps):
        result = step(state, scripted_policy(obs, jax.random.key(0)))
        state, obs = result.state, result.observation
        seen.append(obs)
    return state, seen


def test_a_target_behind_a_wall_is_unknown_and_the_view_does_not_turn_to_it() -> None:
    state, first = reset(jax.random.key(3), CONFIG)
    state = placed(_walled(state))
    _, observed = _play(state, first, 6)
    for obs in observed:
        assert bool(np.all(np.asarray(obs.target_never_seen)))
        np.testing.assert_array_equal(np.asarray(obs.target_seen), np.asarray(obs.position))
        np.testing.assert_array_equal(np.asarray(obs.yaw), np.asarray(first.yaw))
        np.testing.assert_array_equal(np.asarray(obs.pitch), np.asarray(first.pitch))


def test_the_target_appears_when_it_comes_into_sight_and_the_memory_holds_once_it_hides() -> None:
    state, obs = reset(jax.random.key(3), CONFIG)
    state, _ = _play(placed(_walled(state)), obs, 3)
    result = step(_open(state), scripted_policy(obs, jax.random.key(0)))
    state, obs = result.state, result.observation
    assert not bool(np.any(np.asarray(obs.target_never_seen)))
    np.testing.assert_allclose(np.asarray(obs.target_seen), np.asarray(obs.target_position), atol=1e-3)
    np.testing.assert_allclose(np.asarray(obs.target_age), 0.0, atol=1e-6)
    last_seen = np.asarray(obs.target_position)
    state, later = _play(_walled(state), obs, 4)
    for k, hidden in enumerate(later, start=1):
        np.testing.assert_allclose(np.asarray(hidden.target_seen), last_seen, atol=1e-3)
        np.testing.assert_allclose(np.asarray(hidden.target_age), k * float(state.dt[0]), atol=1e-4)
        assert not bool(np.any(np.asarray(hidden.target_never_seen)))
    assert not np.allclose(np.asarray(later[-1].target_position), last_seen)


def _off_the_ground(obs: Observation, key: jax.Array) -> object:
    batch = obs.time.shape[0]
    return idle_intents(batch)._replace(
        has_move_point=jnp.ones(batch, jnp.bool_), move_point=obs.position + jnp.asarray([0.0, 600.0, 0.0])
    )


def test_a_bot_pushed_toward_empty_space_stays_on_the_ground_of_its_map() -> None:
    config = Level0Config(batch=8, episode_seconds=4.0, map_seeds=2)
    played = rollout(jax.random.key(5), config, _off_the_ground)  # type: ignore[arg-type]
    maps = config.maps()
    position = np.asarray(played.observations.position)[:, :, :2]
    moved = 0.0
    for episode, map_id in enumerate(np.asarray(played.info.map_id)[0]):
        m = maps[int(map_id)]
        spans = sorted(
            float(np.linalg.norm(m.centers[a][:2] - m.centers[b][:2]))
            for a, near in enumerate(m.neighbors)
            for b in near
        )
        width = GROUND_HALF_WIDTH * spans[len(spans) // 2]
        segments = [(m.centers[a][:2], m.centers[b][:2]) for a, near in enumerate(m.neighbors) for b in near]
        for p in position[:, episode]:
            distance = min(_to_segment(p, a, b) for a, b in segments)
            assert distance <= width + 1e-2
        moved += float(np.abs(np.diff(position[:, episode], axis=0)).sum())
    assert moved > 0.0


def _to_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    along = b - a
    t = float(np.clip(np.dot(p - a, along) / max(float(np.dot(along, along)), 1e-9), 0.0, 1.0))
    return float(np.linalg.norm(p - (a + along * t)))


def _moved_target(state: Level0State, offset: float) -> Level0State:
    position = state.motors.position.at[:, 1].add(jnp.asarray([offset, -offset, 0.0]))
    return state._replace(motors=state.motors._replace(position=position))


def test_the_policy_input_ignores_where_a_hidden_target_is_now() -> None:
    state, obs = reset(jax.random.key(3), CONFIG)
    state, _ = _play(placed(_walled(state)), obs, 2)
    result = step(_open(state), scripted_policy(obs, jax.random.key(0)))
    seen_state, obs = result.state, result.observation
    elsewhere = _moved_target(seen_state, 300.0)
    assert not np.allclose(np.asarray(elsewhere.motors.position), np.asarray(seen_state.motors.position))
    left, right = _walled(seen_state), _walled(elsewhere)
    obs_left, obs_right = obs, obs
    for _ in range(5):
        action = scripted_policy(obs_left, jax.random.key(0))
        res_left, res_right = step(left, action), step(right, action)
        left, right = res_left.state, res_right.state
        obs_left, obs_right = res_left.observation, res_right.observation
        np.testing.assert_array_equal(np.asarray(features(obs_left)), np.asarray(features(obs_right)))
        assert not np.allclose(np.asarray(obs_left.target_position), np.asarray(obs_right.target_position))
        for name in ("position", "yaw", "pitch"):
            np.testing.assert_array_equal(
                np.asarray(getattr(left.motors, name)[:, 0]), np.asarray(getattr(right.motors, name)[:, 0])
            )
