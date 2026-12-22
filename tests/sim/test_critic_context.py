"""The critic's own inputs: the share of the episode left and the goal, which the actor never reads."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import level0env, movementstage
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


def _valued(params: Any) -> Any:
    """`params` with a random value layer: a fresh one values everything at 0, whatever it reads."""
    terms = len(level0env.REWARD_TERMS)
    inner = dict(params["params"])
    (name,) = [
        n for n, layer in inner.items() if isinstance(layer, dict) and np.shape(layer["kernel"])[-1:] == (terms,)
    ]
    kernel = jax.random.normal(jax.random.key(5), np.shape(inner[name]["kernel"]))
    inner[name] = {**inner[name], "kernel": kernel}
    return {**params, "params": inner}


def _explained_variance(tmp_path: Path, monkeypatch: object, context: bool) -> float:
    monkeypatch.setattr(  # ty: ignore[missing-attribute]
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
    params = _valued(initial_params(net, config))
    width = plain_width(config)
    x = jax.random.normal(jax.random.key(3), (4, width + CRITIC_CONTEXT_FEATURES))
    other = x.at[:, width:].add(1.0)
    mean, logits, _, value = net.apply(params, x)  # ty: ignore[invalid-assignment]
    mean2, logits2, _, value2 = net.apply(params, other)  # ty: ignore[invalid-assignment]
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
    left = critic_context(state, obs)[:, 0]  # ty: ignore[invalid-argument-type]
    assert np.allclose(np.asarray(left), [0.5, 0.75, 0.0])


def test_the_policy_value_reads_the_goal_and_time_left_of_the_episode(tmp_path: Path) -> None:
    trainer = MovementEnvironment(CONFIG, tmp_path).trainer
    params = _valued(trainer._initial().params)
    state, obs = level0env.reset(jax.random.key(0), replace(trainer.env, batch=1))
    with pytest.raises(TrainerError):
        trainer.policy_outputs(params, obs)
    plain = features(obs, trainer.config.senses)
    weights = jnp.asarray(state.weights, jnp.float32)
    given = jnp.concatenate([plain, critic_context(state, obs), weights], axis=-1)
    blank = jnp.concatenate([plain, jnp.zeros((1, CRITIC_CONTEXT_FEATURES)), weights], axis=-1)
    expected, padded = trainer._apply(params, given)[3], trainer._apply(params, blank)[3]
    assert float(expected[0]) != float(padded[0])
    value = trainer.policy_outputs(params, obs, state)["value"]
    assert abs(value - float(expected[0]) / trainer.config.return_scale) < 1e-4
