"""`TrainConfig.falling` turns on the fall model and shows the bot its health."""

from __future__ import annotations

from pathlib import Path

import jax
import pytest

from mapgen.sim import fingerprint, level0env, rays
from mapgen.sim.trainer import FEATURES, HEALTH_FEATURES, TrainConfig, Trainer, features, initial_params, level0_net


def _trainer(tmp_path: Path, **changes: object) -> Trainer:
    return Trainer(tmp_path, TrainConfig(stage="movement", bc_episodes=4, exam_episodes=4, **changes))  # type: ignore[arg-type]


def test_falling_is_off_by_default() -> None:
    assert TrainConfig().falling is False


@pytest.mark.parametrize("falling", [False, True])
def test_the_environment_and_the_network_input_follow_the_falling_switch(tmp_path: Path, falling: bool) -> None:
    trainer = _trainer(tmp_path, falling=falling)
    env = trainer._env(4)
    assert env.falling is falling
    assert trainer._bc_env().falling is falling
    _, obs = level0env.reset(jax.random.key(1), env)
    assert (obs.health is not None) is falling
    width = features(obs).shape[-1]
    assert width == FEATURES + (HEALTH_FEATURES if falling else 0)
    net = level0_net(trainer.config)
    params = initial_params(net, trainer.config)
    assert params["params"]["Dense_0"]["kernel"].shape[0] == width + rays.ray_features(trainer.config.rays)
    # The ring encoder splits the input before its last block, which must count the health.
    assert net.after_rays == (HEALTH_FEATURES if falling else 0)


def test_a_checkpoint_trained_without_falling_is_retrained_when_it_is_on() -> None:
    old = fingerprint.level0_fingerprint(TrainConfig())
    new = fingerprint.level0_fingerprint(TrainConfig(falling=True))
    verdict = fingerprint.compare(old, new)
    assert verdict.action == "retrain"
    assert "observation" in verdict.fields
    assert fingerprint.compare(old, fingerprint.level0_fingerprint(TrainConfig())).action == "ok"


def test_falling_with_orders_is_refused() -> None:
    with pytest.raises(ValueError, match="falling"):
        TrainConfig(orders=True, falling=True)
