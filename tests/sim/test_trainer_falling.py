"""`TrainConfig.falling` turns on the fall model and shows the bot its health."""

from __future__ import annotations

from pathlib import Path

import jax
import pytest

from mapgen.sim import level0env, rays
from mapgen.sim.trainer import FEATURES, TrainConfig, Trainer, features, initial_params, level0_net


def _trainer(tmp_path: Path, **changes: object) -> Trainer:
    return Trainer(tmp_path, TrainConfig(stage="movement", exam_episodes=4, **changes))  # type: ignore[arg-type]


def test_falling_is_off_by_default() -> None:
    assert TrainConfig().falling is False


@pytest.mark.parametrize("falling", [False, True])
def test_the_environment_and_the_network_input_follow_the_falling_switch(tmp_path: Path, falling: bool) -> None:
    trainer = _trainer(tmp_path, falling=falling)
    env = trainer._env(4)
    assert env.falling is falling
    _, obs = level0env.reset(jax.random.key(1), env)
    assert (obs.health is not None) is falling
    width = features(obs).shape[-1]
    # The network never reads the health: level 0 under level 1 has none.
    assert width == FEATURES + rays.ray_features(trainer.config.rays)
    net = level0_net(trainer.config)
    params = initial_params(net, trainer.config)
    assert params["params"]["Dense_0"]["kernel"].shape[0] == width
