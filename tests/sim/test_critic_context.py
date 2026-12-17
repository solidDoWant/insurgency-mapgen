"""The critic's own inputs: the share of the episode left and the goal, which the actor never reads."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim import movementstage
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import (
    CRITIC_CONTEXT_FEATURES,
    TrainConfig,
    Trainer,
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
