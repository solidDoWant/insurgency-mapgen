"""The level-0 urgency: each episode draws a weight of time against risk, the bot sees it, and it scales the time
cost, so moving fast versus pieing is a choice the policy learns. Off, nothing changes."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import aimexam, positionalexam, trainer
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVE_AND_SHOOT, LEVEL0_MOVEMENT, LEVEL0_POSITIONAL
from mapgen.sim.level0env import Level0Config, Level0State, reset, scripted_policy, step
from mapgen.sim.trainer import TrainConfig, Trainer, stage_reward_weights

TIME_WEIGHT = 0.5
SMALL = Level0Config(
    batch=8,
    episode_seconds=1.0,
    map_seeds=2,
    reward_weights={"path_error": 0.01, "hit": 1.0, "time": TIME_WEIGHT, "exposed": 0.2},
)


def _rollout(state: Level0State, obs: object, steps: int = 6) -> list[np.ndarray]:
    """The observations' policy inputs and the rewards of `steps` scripted steps from `state`, as host arrays."""
    out = []
    for k in range(steps):
        result = step(state, scripted_policy(obs, jax.random.key(k)))  # type: ignore[arg-type]
        out += [np.asarray(trainer.features(result.observation)), np.asarray(result.reward)]
        state, obs = result.state, result.observation
    return out


def test_with_the_switch_off_no_episode_has_an_urgency_and_the_input_is_unchanged() -> None:
    state, obs = reset(jax.random.key(1), SMALL)
    assert state.urgency is None
    assert obs.urgency is None
    assert trainer.features(obs).shape[-1] == trainer.feature_count()
    assert trainer.feature_count(True, True, True) == trainer.feature_count(True, True, True, False)


def test_with_the_switch_off_the_rollout_is_byte_identical_to_an_unweighted_time_cost() -> None:
    # Off, the time term is the plain weight x seconds it always was: the same as an urgency of exactly 1.
    off_state, off_obs = reset(jax.random.key(4), SMALL)
    on_state, _ = reset(jax.random.key(4), replace(SMALL, urgency=True))
    full = off_state._replace(urgency=jnp.ones_like(on_state.urgency))
    off = _rollout(off_state, off_obs)
    weighted = _rollout(full, off_obs)
    for a, b in zip(off[1::2], weighted[1::2], strict=True):
        assert a.tobytes() == b.tobytes()
    other = _rollout(off_state, off_obs)
    assert all(a.tobytes() == b.tobytes() for a, b in zip(off, other, strict=True))
    # The switch changes no other draw: the episodes are the same setups. The two resets compile separately,
    # so on another XLA build they may differ in the last bits.
    np.testing.assert_allclose(np.asarray(off_state.route), np.asarray(on_state.route), rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(off_state.motors.position), np.asarray(on_state.motors.position), rtol=1e-6, atol=1e-4
    )


def test_the_same_key_draws_the_same_urgencies_and_they_cover_zero_to_one() -> None:
    config = replace(SMALL, batch=256, urgency=True)
    a, obs = reset(jax.random.key(5), config)
    b, _ = reset(jax.random.key(5), config)
    c, _ = reset(jax.random.key(6), config)
    urgency = np.asarray(a.urgency)
    # Two separate compilations may differ in the last bits on another XLA build.
    np.testing.assert_allclose(urgency, np.asarray(b.urgency), rtol=1e-6, atol=1e-7)
    assert not np.allclose(urgency, np.asarray(c.urgency), rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(np.asarray(obs.urgency), urgency, rtol=1e-6, atol=1e-7)
    assert urgency.min() >= 0.0
    assert urgency.max() <= 1.0
    assert urgency.min() < 0.05
    assert urgency.max() > 0.95
    # Uniform: each tenth of [0, 1] holds a share near a tenth (256 draws: about 26 each).
    counts, _ = np.histogram(urgency, bins=10, range=(0.0, 1.0))
    assert counts.min() >= 10


def test_the_time_cost_of_a_step_is_the_urgency_times_the_weight_times_the_step() -> None:
    state, obs = reset(jax.random.key(7), replace(SMALL, urgency=True))
    action = scripted_policy(obs, jax.random.key(0))
    free = state._replace(weights=state.weights.at[:, 3].set(0.0))
    paid = step(state, action).reward
    unpaid = step(free, action).reward
    expected = np.asarray(state.urgency) * TIME_WEIGHT * np.asarray(state.dt) * ~np.asarray(state.reached)
    assert np.asarray(state.urgency).std() > 0.1
    np.testing.assert_allclose(np.asarray(unpaid - paid), expected, rtol=1e-5, atol=1e-6)


def test_the_bot_sees_its_urgency_as_its_last_input() -> None:
    state, obs = reset(jax.random.key(8), replace(SMALL, urgency=True))
    inputs = trainer.features(obs)
    assert inputs.shape[-1] == trainer.feature_count(urgency=True) == trainer.FEATURES + trainer.URGENCY_FEATURES
    assert np.asarray(inputs[:, -1]).tobytes() == np.asarray(state.urgency, np.float32).tobytes()


def _env(folder: Path, stage: str) -> Level0Config:
    folder.mkdir()
    config = TrainConfig(hidden=8, rollout_episodes=4, urgency=True)
    env = Trainer(folder, replace_stage(config, stage)).env
    if stage == LEVEL0_AIM.name:
        return aimexam.aim_config(env)
    if stage == LEVEL0_POSITIONAL.name:
        return positionalexam.positional_config(
            replace(env, reward_weights=stage_reward_weights(config, LEVEL0_POSITIONAL.name))
        )
    if stage == LEVEL0_MOVE_AND_SHOOT.name:
        return replace(env, guns="full", reward_weights=stage_reward_weights(config, LEVEL0_MOVE_AND_SHOOT.name))
    return env


def replace_stage(config: TrainConfig, stage: str) -> TrainConfig:
    return config.model_copy(update={"stage": "movement"}) if stage == LEVEL0_MOVEMENT.name else config


@pytest.mark.parametrize(
    "stage", [LEVEL0_MOVEMENT.name, LEVEL0_AIM.name, LEVEL0_MOVE_AND_SHOOT.name, LEVEL0_POSITIONAL.name]
)
def test_every_level0_stage_observes_the_urgency_with_one_input_width(tmp_path: Path, stage: str) -> None:
    env = replace(_env(tmp_path / "run", stage), batch=2, map_seeds=1)
    assert env.urgency
    state, obs = reset(jax.random.key(9), env)
    assert obs.urgency is not None
    assert np.asarray(trainer.features(obs)[:, -1]).tobytes() == np.asarray(state.urgency, np.float32).tobytes()
    # The aim stage pays for the health removed and for nothing else: time costs nothing there, however urgent.
    assert (env.reward_weights.get("time", 0.0) > 0.0) == (stage != LEVEL0_AIM.name)


def test_the_positional_stage_pays_for_time_only_with_the_urgency_switch() -> None:
    on = stage_reward_weights(TrainConfig(urgency=True, reward_positional_time=0.7), LEVEL0_POSITIONAL.name)
    assert on["time"] == 0.7
    on_exam = stage_reward_weights(TrainConfig(urgency=True, reward_positional_time=0.7), LEVEL0_POSITIONAL.name)
    assert on_exam["time"] == 0.7
    assert "time" not in stage_reward_weights(TrainConfig(), LEVEL0_POSITIONAL.name)
    assert "time" not in stage_reward_weights(TrainConfig(), LEVEL0_POSITIONAL.name)
    assert TrainConfig().reward_positional_time == 0.5
