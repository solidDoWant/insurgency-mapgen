"""A PPO stage resumed from its own checkpoint equals the same run without the stop."""

from __future__ import annotations

from typing import Any

import jax
import numpy as np
import pytest

from mapgen.sim import aimstage, positionalstage, shootstage
from mapgen.sim.trainer import FEATURES, MOVE, TrainConfig

BEFORE = 2
AFTER = 2


def _config(**settings: Any) -> TrainConfig:
    base: dict[str, Any] = {
        "hidden": 8,
        "rollout_episodes": 8,
        "exam_episodes": 8,
        "episode_seconds": 1.0,
        "bc_steps": 1,
        "ppo_epochs": 1,
        "ppo_lr_decay_iterations": 10,
    }
    return TrainConfig(**{**base, **settings})


def _train(env: Any, state: Any, first: int, count: int) -> Any:
    for step in range(first, first + count):
        state = env.step(state, step)
    return state


def _leaves(state: Any) -> list[Any]:
    return [np.asarray(x) for x in jax.tree.leaves((state.params, state.opt_state))]


STAGES = [
    (aimstage.AimEnvironment, "aim"),
    (shootstage.MoveAndShootEnvironment, "shoot"),
    (positionalstage.PositionalEnvironment, "positional"),
]


@pytest.mark.parametrize(("cls", "name"), STAGES)
def test_a_resumed_stage_has_the_same_parameters_and_optimiser_as_an_uninterrupted_one(cls: Any, name: str) -> None:
    env = cls(_config())
    straight = _train(env, env.start(None), 0, BEFORE + AFTER)
    env = cls(_config())
    stopped = _train(env, env.start(None), 0, BEFORE)
    resumed_env = cls(_config())
    resumed = resumed_env.start(env.save(stopped))
    assert resumed.step == BEFORE
    resumed = _train(resumed_env, resumed, BEFORE, AFTER)
    assert resumed.step == straight.step
    for a, b in zip(_leaves(resumed), _leaves(straight), strict=True):
        assert a.tobytes() == b.tobytes()


def test_a_stage_started_from_another_stage_checkpoint_begins_at_iteration_zero() -> None:
    aim = aimstage.AimEnvironment(_config())
    state = _train(aim, aim.start(None), 0, 2)
    shoot = shootstage.MoveAndShootEnvironment(_config())
    started = shoot.start(aim.save(state))
    assert started.step == 0
    counts = [np.asarray(x) for x in jax.tree.leaves(started.opt_state) if np.ndim(x) == 0]
    assert all(c == 0 for c in counts)


def test_the_log_std_floor_holds_the_noise_up() -> None:
    env = aimstage.AimEnvironment(_config(min_log_std=-0.5, initial_log_std=-3.0))
    state = env.start(None)

    _, _, log_std, _ = env.trainer._apply(state.params, np.zeros((1, FEATURES), np.float32))
    assert float(log_std.max()) == pytest.approx(-0.5)


def test_the_log_std_floor_leaves_the_view_angle_head_alone() -> None:
    env = aimstage.AimEnvironment(_config(min_log_std=-0.5, initial_log_std=-3.0))
    state = env.start(None)

    _, _, log_std, _ = env.trainer._apply(state.params, np.zeros((1, FEATURES), np.float32))
    assert np.allclose(np.asarray(log_std)[..., :MOVE], -0.5)
    assert np.allclose(np.asarray(log_std)[..., MOVE:], -3.0)


def test_the_view_floor_holds_only_the_view_noise_up() -> None:
    env = aimstage.AimEnvironment(_config(min_log_std_view=-1.0, initial_log_std=-3.0))
    state = env.start(None)

    _, _, log_std, _ = env.trainer._apply(state.params, np.zeros((1, FEATURES), np.float32))
    assert np.allclose(np.asarray(log_std)[..., MOVE:], -1.0)
    assert np.allclose(np.asarray(log_std)[..., :MOVE], -3.0)
