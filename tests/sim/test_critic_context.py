"""The critic's own inputs: the share of the episode left and the goal, which the actor never reads."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, movementstage
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import (
    CRITIC_CONTEXT_FEATURES,
    TrainConfig,
    Trainer,
    TrainerError,
    critic_context,
    features,
    initial_params,
    level0_net,
    plain_width,
)

REAL_TRAINER = Trainer
CONFIG = TrainConfig(hidden=32, rollout_episodes=64, exam_episodes=8, episode_seconds=4.0, seed=1)


def _explained_variance(tmp_path: Path, monkeypatch: object, context: bool) -> float:
    monkeypatch.setattr(  # type: ignore[attr-defined]
        movementstage,
        "Trainer",
        lambda run_dir, c: REAL_TRAINER(run_dir, c.model_copy(update={"critic_context": context})),
    )
    env = MovementEnvironment(CONFIG, tmp_path)
    state = env.trainer._initial()
    seen = []
    for i in range(400):
        state = env.steps(state, i, 1)
        seen.append(float(env.logged["explained_variance"]))
    return float(np.mean(seen[-5:]))


def test_the_critic_explains_more_of_the_return_with_the_goal_and_time_left(
    tmp_path: Path, monkeypatch: object
) -> None:
    without = _explained_variance(tmp_path / "plain", monkeypatch, False)
    with_context = _explained_variance(tmp_path / "context", monkeypatch, True)
    assert with_context > without + 0.15


def test_the_actor_ignores_the_critic_inputs_and_the_value_reads_them() -> None:
    config = CONFIG.model_copy(update={"critic_context": True})
    net = level0_net(config)
    params = initial_params(net, config)
    width = plain_width(config)
    x = jax.random.normal(jax.random.key(3), (4, width + CRITIC_CONTEXT_FEATURES))
    other = x.at[:, width:].add(1.0)
    mean, logits, _, value = net.apply(params, x)  # type: ignore[misc]
    mean2, logits2, _, value2 = net.apply(params, other)  # type: ignore[misc]
    assert jnp.array_equal(mean, mean2)
    assert jnp.array_equal(logits, logits2)
    assert not jnp.allclose(value, value2)


def test_the_movement_stage_trains_with_the_critic_inputs(tmp_path: Path) -> None:
    env = MovementEnvironment(CONFIG, tmp_path)
    assert env.config.critic_context
    assert isinstance(env.trainer, Trainer)


def test_the_time_left_is_the_share_of_each_episodes_own_step_limit() -> None:
    state = SimpleNamespace(
        steps=jnp.asarray([10, 20, 20]), step=jnp.asarray([5, 5, 25]), goal=jnp.zeros((3, 3), jnp.float32)
    )
    obs = SimpleNamespace(position=jnp.zeros((3, 3), jnp.float32))
    left = critic_context(state, obs)[:, 0]  # type: ignore[arg-type]
    assert np.allclose(np.asarray(left), [0.5, 0.75, 0.0])


def test_the_policy_value_reads_the_goal_and_time_left_of_the_episode(tmp_path: Path) -> None:
    trainer = MovementEnvironment(CONFIG, tmp_path).trainer
    params = trainer._initial().params
    state, obs = level0env.reset(jax.random.key(0), replace(trainer.env, batch=1))
    with pytest.raises(TrainerError):
        trainer.policy_outputs(params, obs)
    plain = features(obs, trainer.config.senses)
    expected = trainer.net.apply(params, jnp.concatenate([plain, critic_context(state, obs)], axis=-1))[3]  # type: ignore[misc]
    padded = trainer.net.apply(params, jnp.concatenate([plain, jnp.zeros((1, CRITIC_CONTEXT_FEATURES))], axis=-1))[3]  # type: ignore[misc]
    assert float(expected[0]) != float(padded[0])
    value = trainer.policy_outputs(params, obs, state)["value"]
    assert abs(value - float(expected[0]) / trainer.config.return_scale) < 1e-4


def test_the_aim_stage_starts_from_the_movement_checkpoint_when_the_run_has_no_critic_context(tmp_path: Path) -> None:
    movement = MovementEnvironment(CONFIG, tmp_path)
    saved = movement.save(movement.step(movement.start(None), 0))
    assert CONFIG.critic_context is False
    aim = AimEnvironment(CONFIG)
    state = aim.start(saved)
    stepped = aim.step(state, 0)
    assert stepped.step == 1
    kept = movement.trainer.params_from_bytes(saved)["params"]
    assert np.array_equal(
        np.asarray(state.params["params"]["Dense_0"]["kernel"]), np.asarray(kept["Dense_0"]["kernel"])
    )


def _critic_kernel(params: object, depth: int) -> np.ndarray:
    return np.asarray(params["params"][f"Dense_{depth + 2}"]["kernel"])  # type: ignore[index]


@pytest.mark.parametrize("critic_context_in_checkpoint", [True, False])
def test_the_critic_kernel_is_cut_or_zero_padded_to_the_receiving_network(
    tmp_path: Path, critic_context_in_checkpoint: bool
) -> None:
    config = TrainConfig(hidden=8, rollout_episodes=2, exam_episodes=2, episode_seconds=1.0, seed=1)
    source = Trainer(tmp_path / "source", config.model_copy(update={"critic_context": critic_context_in_checkpoint}))
    target = Trainer(
        tmp_path / "target", config.model_copy(update={"critic_context": not critic_context_in_checkpoint})
    )
    saved = source.state_bytes(source._initial())
    before = _critic_kernel(source._initial().params, source.net.depth)
    after = _critic_kernel(target.params_from_bytes(saved), target.net.depth)
    rows = min(before.shape[0], after.shape[0])
    assert before.shape[0] != after.shape[0]
    assert after.shape[0] == before.shape[0] + (-1 if critic_context_in_checkpoint else 1) * CRITIC_CONTEXT_FEATURES
    assert np.array_equal(after[:rows], before[:rows])
    assert not after[rows:].any()


def test_a_corrupt_checkpoint_raises_its_own_error(tmp_path: Path) -> None:
    trainer = Trainer(tmp_path, TrainConfig(hidden=8, rollout_episodes=2, exam_episodes=2, episode_seconds=1.0))
    with pytest.raises(Exception) as caught:  # noqa: PT011 - any error type but a layout refusal
        trainer.params_from_bytes(b"\xc1not msgpack")
    assert not isinstance(caught.value, TrainerError)
