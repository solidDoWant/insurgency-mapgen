"""The level-0 critic across a curriculum hand-over: the value has one output per reward term, weighed by each
episode's own reward weights, so a stage paid for other terms than the stage before starts with a critic of its
own (0 for the terms it has never been paid), while the episodes it rehearses keep the earlier stage's values."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rlax
from flax import serialization

from mapgen.sim import curriculum_run, level0env
from mapgen.sim.aimstage import AimEnvironment
from mapgen.sim.curriculum import LEVEL0_AIM, LEVEL0_MOVEMENT
from mapgen.sim.movementstage import MovementEnvironment
from mapgen.sim.trainer import TrainConfig, Trainer, features, with_term_values

# The movement stage reads the critic inputs and the later stages do not: the hand-over resizes them.
CONFIG = TrainConfig(hidden=16, rollout_episodes=16, exam_episodes=4, episode_seconds=1.0, ppo_epochs=2, seed=1)
# What the stale critic of the movement stage predicted for every episode, in return units.
MOVEMENT_VALUE = 4.0
GOAL = level0env.REWARD_TERMS.index("goal")


def _value_layer(params: Any) -> str:
    """The name of the value layer: the one with an output per reward term."""
    terms = len(level0env.REWARD_TERMS)
    names = [
        n
        for n, layer in params["params"].items()
        if isinstance(layer, dict) and np.shape(layer["kernel"])[-1:] == (terms,)
    ]
    assert len(names) == 1
    return str(names[0])


def _old_movement_checkpoint(trainer: Trainer) -> bytes:
    """A movement checkpoint of the network as it was: one value output, predicting `MOVEMENT_VALUE` everywhere
    with some noise across states."""
    params = trainer._initial().params
    name = _value_layer(params)
    hidden = np.shape(params["params"][name]["kernel"])[0]
    scale = trainer.config.return_scale
    kernel = np.random.default_rng(0).normal(0.0, 0.1 * scale, (hidden, 1)).astype(np.float32)
    old = {"kernel": kernel, "bias": np.full(1, MOVEMENT_VALUE * scale, np.float32)}
    return bytes(serialization.to_bytes({"params": {"params": {**params["params"], name: old}}}))


class _Rehearsed:
    """The episodes `source` draws for `stage`'s mix: its own, with the stage's gun mode (`rehearsal.drawn_configs`)."""

    def __init__(self, source: Any, stage: Any) -> None:
        self.source = source
        self.config = replace(source.episode_config(), guns=stage.episode_config().guns)

    def episode_config(self) -> Any:
        return self.config

    def draw_episodes(self, key: Any, config: Any) -> Any:
        return self.source.draw_episodes(key, config)


def _values_and_advantages(trainer: Trainer, params: Any, env: Any, seed: int) -> tuple[float, float, float]:
    """The mean value and the mean size of the advantage (GAE as the trainer computes it) on fresh episodes of
    `env`'s own, and their mean return, all in return units."""
    state, obs = env.draw_episodes(jax.random.key(seed), env.episode_config())
    _, _, _, values, rewards, *_ = trainer._collect(params, state, obs, jax.random.key(seed + 1))
    c = trainer.config
    values = values / c.return_scale
    bootstrap = jnp.concatenate([values, jnp.zeros_like(values[:1])])
    discounts = jnp.full_like(rewards, c.gamma)
    gae = jax.vmap(rlax.truncated_generalized_advantage_estimation, in_axes=(1, 1, None, 1), out_axes=1)
    advantages = gae(rewards, discounts, c.gae_lambda, bootstrap)
    returns = jnp.sum(rewards, axis=0)
    return float(jnp.mean(values)), float(jnp.mean(jnp.abs(advantages))), float(jnp.mean(returns))


def test_an_old_single_value_becomes_the_goal_terms_value() -> None:
    old = {"params": {"Dense_6": {"kernel": np.ones((3, 1), np.float32), "bias": np.full(1, 2.0, np.float32)}}}
    wide = with_term_values(old, goal_weight=2.0)["params"]["Dense_6"]
    assert np.shape(wide["kernel"]) == (3, len(level0env.REWARD_TERMS))
    assert np.allclose(wide["kernel"][:, GOAL], 5.0)
    assert np.allclose(np.delete(wide["kernel"], GOAL, axis=1), 0.0)
    assert np.allclose(wide["bias"], 10.0 * np.eye(len(level0env.REWARD_TERMS))[GOAL])
    assert with_term_values(with_term_values(old, 2.0), 2.0)["params"]["Dense_6"]["kernel"].shape[1] > 1


def test_a_fresh_network_values_every_term_at_zero() -> None:
    trainer = AimEnvironment(CONFIG).trainer
    params = trainer._initial().params
    layer = params["params"][_value_layer(params)]
    assert not np.asarray(layer["kernel"]).any()
    assert not np.asarray(layer["bias"]).any()


def test_the_aim_critic_values_its_own_episodes_near_zero_while_rehearsed_movement_keeps_its_value(
    tmp_path: Path,
) -> None:
    """Movement hands aim a critic that predicts +4 everywhere; aim pays hits only, so its return is about 0.
    From the start and after a few iterations, aim's own episodes are valued near 0 and their advantages are
    not made of the old value, while the movement episodes it rehearses start at the movement value and then
    learn their own return."""
    movement = MovementEnvironment(CONFIG, tmp_path)
    aim = AimEnvironment(CONFIG)
    aim.rehearse_with(0.5, [movement])
    state = aim.start(_old_movement_checkpoint(movement.trainer))

    value, advantage, returns = _values_and_advantages(aim.trainer, state.params, aim, 11)
    assert value == pytest.approx(0.0, abs=1e-6)
    # With every value at 0 the advantages are the pay alone, discounted: nothing of the old value is in them. How
    # much that is goes by whether the untrained bot happens to hit (none, or two hits in sixteen episodes).
    assert advantage <= returns + 1e-6
    rehearsed, _, _ = _values_and_advantages(aim.trainer, state.params, _Rehearsed(movement, aim), 12)
    assert rehearsed == pytest.approx(MOVEMENT_VALUE, abs=0.5)

    for i in range(3):
        state = aim.step(state, i)
    value, advantage, returns = _values_and_advantages(aim.trainer, state.params, aim, 13)
    assert abs(value - returns) < 0.05
    assert advantage < 0.05
    # The rehearsed episodes' values learn their own return, apart from aim's.
    rehearsed, _, paid = _values_and_advantages(aim.trainer, state.params, _Rehearsed(movement, aim), 14)
    assert abs(rehearsed - paid) < abs(MOVEMENT_VALUE - paid)


def test_the_curriculum_stages_hand_over_in_order_and_carry_the_critic(tmp_path: Path) -> None:
    """Each stage of the real curriculum starts from the checkpoint the stage before it saves, and the critic
    reaches the last stage as movement left it: no stage resets a term's value."""
    config = CONFIG.model_copy(update={"curriculum": "level0", "fixed_weapon": True})
    envs = curriculum_run.environments(config, tmp_path)
    # The level-0 stages, in the order the curriculum runs them.
    order = [s.name for s in curriculum_run.stages_for(config) if s.name in envs]
    assert len(order) == len(envs)
    assert order[:2] == [LEVEL0_MOVEMENT.name, LEVEL0_AIM.name]
    checkpoint: bytes | None = None
    carried: Any = None
    for name in order:
        env = envs[name]
        state = env.start(checkpoint)
        params = state.params.get("level0", state.params)
        layer = params["params"][_value_layer(params)]
        if carried is None:
            # The movement stage's critic, as if trained: it values the goal term.
            layer["bias"] = jnp.asarray(layer["bias"]).at[GOAL].set(0.1)
            carried = {k: np.asarray(v) for k, v in layer.items()}
        for key in ("kernel", "bias"):
            assert np.array_equal(np.asarray(layer[key]), carried[key]), name
        checkpoint = env.save(state)


def test_the_policy_value_of_a_critic_without_context_reads_the_stage_reward_weights() -> None:
    trainer = AimEnvironment(CONFIG).trainer
    assert not trainer.config.critic_context
    params = trainer._initial().params
    name = _value_layer(params)
    kernel = np.asarray(jax.random.normal(jax.random.key(5), np.shape(params["params"][name]["kernel"])))
    params = {**params, "params": {**params["params"], name: {**params["params"][name], "kernel": kernel}}}
    _, obs = level0env.reset(jax.random.key(0), replace(trainer.env, batch=1))
    own = trainer.env.reward_weights
    weights = jnp.asarray([[own.get(t, 0.0) for t in level0env.REWARD_TERMS]], jnp.float32)
    x = jnp.concatenate([features(obs, trainer.config.senses), weights], axis=-1)
    expected = float(trainer._apply(params, x)[3][0]) / trainer.config.return_scale
    assert expected != 0.0
    assert trainer.policy_outputs(params, obs)["value"] == pytest.approx(expected, abs=1e-5)
