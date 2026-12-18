"""The level-0 aim, positional, grenade and move-and-shoot stages start from the network they are given."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import numpy as np
import pytest
from flax import serialization

from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.grenadestage import GrenadeEnvironment
from mapgen.sim.positionalstage import PositionalEnvironment
from mapgen.sim.shootstage import MoveAndShootEnvironment
from mapgen.sim.trainer import Trainer, TrainerError, read_config, reset_log_std

SMALL: dict[str, Any] = {
    "hidden": 8,
    "rollout_episodes": 4,
    "exam_episodes": 4,
    "episode_seconds": 1.0,
    "ppo_epochs": 1,
}
STAGES: dict[str, Callable[[Any], Any]] = {
    "aim": AimEnvironment,
    "positional": PositionalEnvironment,
    "grenade": GrenadeEnvironment,
    "shoot": MoveAndShootEnvironment,
}


def _config() -> Any:
    from mapgen.sim.trainer import TrainConfig  # noqa: PLC0415

    return TrainConfig(**SMALL)


def _leaves(params: object) -> list[np.ndarray]:
    return [np.asarray(x) for x in jax.tree.leaves(params)]


@pytest.mark.parametrize("key", ["aim_bc_steps", "aim_bc_plateau_exams"])
def test_a_config_with_a_removed_aim_cloning_key_fails_naming_it(tmp_path: Path, key: str) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(f"{key}: 0\n", encoding="utf-8")
    with pytest.raises(TrainerError, match=f"removed key {key}:"):
        read_config(path)


@pytest.mark.parametrize("stage", ["positional", "grenade"])
def test_a_stage_with_no_checkpoint_starts_from_the_initialized_network(stage: str) -> None:
    env = STAGES[stage](_config())
    state = env.start(None)
    initial = env.trainer._initial().params
    got = state.params["level0"] if stage == "grenade" else state.params
    assert state.step == 0
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(got), _leaves(initial), strict=True))


def test_the_aim_stage_starts_from_the_given_weights_with_the_initial_noise() -> None:
    env = AimEnvironment(_config())
    initial = env.trainer._initial().params
    trained = {"params": {**initial["params"], "log_std": initial["params"]["log_std"] + 1.5}}
    state = env.start(bytes(serialization.to_bytes({"params": trained})))
    assert state.step == 0
    assert np.allclose(np.asarray(state.params["params"]["log_std"]), env.config.initial_log_std)
    kept = {k: v for k, v in state.params["params"].items() if k != "log_std"}
    given = {k: v for k, v in trained["params"].items() if k != "log_std"}
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(kept), _leaves(given), strict=True))


def test_the_aim_stage_hands_ppo_the_initial_noise_not_the_movement_stage_noise() -> None:
    env = AimEnvironment(_config())
    initial = env.trainer._initial().params
    noisy = {"params": {**initial["params"], "log_std": initial["params"]["log_std"] + 1.5}}
    start = reset_log_std(noisy, env.config.initial_log_std)
    expected = np.full(5, env.config.initial_log_std, np.float32)
    assert np.allclose(np.asarray(start["params"]["log_std"]), expected)


def test_a_resumed_aim_stage_keeps_its_saved_weights() -> None:
    env = AimEnvironment(_config())
    first = env.start(None)
    resumed = env.start(env.save(first))
    assert all(np.array_equal(a, b) for a, b in zip(_leaves(resumed.params), _leaves(first.params), strict=True))


def test_no_stage_trainer_has_a_cloning_step() -> None:
    for build in (AimEnvironment, PositionalEnvironment, MoveAndShootEnvironment):
        trainer = build(_config()).trainer
        assert isinstance(trainer, Trainer)
        assert not hasattr(trainer, "_bc")
        assert not hasattr(trainer, "cloning")


def test_an_aim_step_logs_no_cloning_loss() -> None:
    env = AimEnvironment(_config())
    state = env.step(env.start(None), 0)
    assert state.step == 1
    assert "bc_loss" not in env.logged
    assert "policy_loss" in env.logged
