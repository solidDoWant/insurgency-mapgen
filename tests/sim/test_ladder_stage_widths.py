from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp

from mapgen.sim import level0env, rays
from mapgen.sim.grenadestage import THROW_FEATURES, GrenadeEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.trainer import TrainConfig, Trainer, feature_count, features


def _config() -> TrainConfig:
    return TrainConfig(hidden=8, rollout_episodes=4, bc_steps=1, ladder_training=True)


def test_the_observation_is_as_wide_as_the_network_input_with_ladder_training(tmp_path: Path) -> None:
    config = _config()
    trainer = Trainer(tmp_path, config)
    _, obs = level0env.reset(jax.random.key(0), trainer._env(4))
    width = features(obs, config.senses).shape[-1]
    assert width == feature_count(config.senses, ladders=True) + rays.ray_features(config.rays)


def test_the_cloning_observation_is_as_wide_as_the_network_input_with_ladder_training(tmp_path: Path) -> None:
    config = _config()
    trainer = Trainer(tmp_path, config)
    _, obs = level0env.reset(jax.random.key(0), trainer._bc_env())
    width = features(obs, config.senses).shape[-1]
    assert width == feature_count(config.senses, ladders=True) + rays.ray_features(config.rays)


def test_positional_cloning_reshapes_to_the_input_width_with_ladder_training() -> None:
    env = PositionalEnvironment(_config())
    env._clone(env.trainer._initial().params)  # a wrong width fails the reshape


def test_the_grenade_head_pads_to_the_input_width_with_ladder_training() -> None:
    env = GrenadeEnvironment(_config())
    params = env.trainer._initial().params
    assert env._trunk(params, jnp.zeros((2, THROW_FEATURES))).shape == (2, 8)  # a wrong width fails the first layer
