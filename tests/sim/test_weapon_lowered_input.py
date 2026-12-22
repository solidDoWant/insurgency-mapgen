"""The policy's own weapon-lowered input: it shows a lowered weapon and the seconds until it is ready, and with the
switch off the observation and the network input are as they were without it."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim import trainer
from mapgen.sim.jaxmotor import RAISE_SECONDS
from mapgen.sim.level0env import Level0Config, Level0State, Observation, map_episodes, reset
from mapgen.sim.level0env import _observe as _observe_one
from mapgen.sim.limits import MAX_SPEED

SMALL = Level0Config(batch=2, episode_seconds=1.0, map_seeds=2)


def _state(lowering: bool) -> Level0State:
    episodes, _ = reset(jax.random.key(0), replace(SMALL, weapon_lowering=lowering))
    return episodes


def _observe(state: Level0State) -> Observation:
    obs: Observation = map_episodes(_observe_one, state)
    return obs


def test_the_observation_has_no_weapon_input_with_the_switch_off() -> None:
    obs = _observe(_state(False))
    assert obs.weapon_wait is None
    assert trainer.features(obs, True).shape[-1] == trainer.feature_count(True)


def test_a_lowered_weapon_shows_the_seconds_until_it_is_ready_and_counts_down() -> None:
    state = _state(True)
    assert float(_observe(state).weapon_wait[0]) == 0.0
    ready_at = state.time[:, None] + RAISE_SECONDS
    sprinting = state._replace(motors=state.motors._replace(weapon_ready_at=state.motors.weapon_ready_at + ready_at))
    assert abs(float(_observe(sprinting).weapon_wait[0]) - RAISE_SECONDS) < 1e-6
    later = sprinting._replace(time=sprinting.time + 0.15)
    assert abs(float(_observe(later).weapon_wait[0]) - 0.05) < 1e-6
    done = sprinting._replace(time=sprinting.time + 0.5)
    assert float(_observe(done).weapon_wait[0]) == 0.0


def test_the_network_input_grows_by_the_weapon_features_only_with_the_switch_on() -> None:
    state = _state(True)
    obs = _observe(state)
    assert trainer.features(obs).shape[-1] == trainer.feature_count(False, True) == trainer.FEATURES + 2
    lowered = trainer.features(obs._replace(weapon_wait=jnp.full(obs.time.shape, RAISE_SECONDS / 2, jnp.float32)), True)
    assert float(lowered[0, -2]) == 1.0
    assert abs(float(lowered[0, -1]) - 0.5) < 1e-6
    ready = trainer.features(obs, True)
    assert float(ready[0, -2]) == 0.0
    assert float(ready[0, -1]) == 0.0
    assert trainer.feature_count(True, True) == trainer.feature_count(True) + 2


def test_a_sprint_lowers_the_weapon_the_policy_sees_and_it_is_ready_after() -> None:
    from mapgen.sim.level0env import rollout, scripted_policy  # noqa: PLC0415

    waits: list[Any] = []

    def policy(obs: Any, key: jax.Array) -> Any:
        waits.append(obs.weapon_wait)
        # No request means the run speed; only a request above it is a sprint. A held trigger ends a sprint.
        count = obs.time.shape[0]
        return scripted_policy(obs, key)._replace(
            speed=jnp.full(count, MAX_SPEED, jnp.float32), fire=jnp.zeros(count, jnp.bool_)
        )

    config = replace(SMALL, episode_seconds=3.0, weapon_lowering=True)
    rollout(jax.random.key(7), config, policy)
    stacked = jnp.stack([w for w in waits if w is not None])
    assert float(stacked.max()) > 0.0
    assert float(stacked.max()) <= RAISE_SECONDS + 1e-6
