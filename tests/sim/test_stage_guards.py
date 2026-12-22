"""The grenade and level-2 stages resume with their optimiser, and the level-2 PPO loss has its guards."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim import grenadestage
from mapgen.sim.curriculum_run import environments
from mapgen.sim.level2policy import (
    CONTEXT,
    ENEMY_TOKEN,
    HEAD_SIZES,
    SLOTS,
    SOUND_TOKEN,
    TOKEN,
    Inputs,
    Masks,
    Net,
    log_prob,
    ppo_loss,
)
from mapgen.sim.level2stage import LEVEL2
from mapgen.sim.trainer import TrainConfig
from tests.sim.test_grenadeexam import FLOOR, WALL, _config
from tests.sim.test_level2stage import _config as level2_config


def _leaves(state: Any) -> list[Any]:
    return [np.asarray(x) for x in jax.tree.leaves((state.params, state.opt_state))]


def _batch(rows: int = 6, players: int = 2) -> tuple[Net, Any, dict[str, Any]]:
    net = Net(width=8)
    key = jax.random.key(0)
    tokens = jax.random.normal(key, (rows, players, TOKEN))
    context = jnp.zeros((rows, CONTEXT))
    enemies = jax.random.normal(key, (rows, 4, ENEMY_TOKEN))
    sounds = jax.random.normal(key, (rows, 4, SOUND_TOKEN))
    alive = jnp.ones((rows, players), bool)
    masks = Masks(jnp.ones((rows, SLOTS + 1), bool), jnp.ones((rows, HEAD_SIZES[2]), bool))
    params = net.init(key, Inputs(tokens, context, enemies, sounds), alive, masks)
    logits, value = net.apply(params, Inputs(tokens, context, enemies, sounds), alive, masks)
    actions = jnp.stack([jnp.argmax(h, axis=-1) for h in logits], axis=-1)
    batch = {
        "tokens": tokens,
        "context": context,
        "enemies": enemies,
        "sounds": sounds,
        "alive": alive,
        "mask_area": masks.area,
        "mask_route": masks.route,
        "mask_resupply": jnp.ones(rows, bool),
        "actions": actions,
        "logp": log_prob(logits, actions),
        "value": value,
        "advantage": jnp.ones((rows, players)),
        "target": jnp.asarray(value) + 5.0,
    }
    return net, params, batch


def test_level2_value_clip_limits_the_value_loss() -> None:
    net, params, batch = _batch()
    args: dict[str, Any] = {"clip": 0.2, "value_coef": 1.0, "entropy_coef": 0.0}
    _, plain = ppo_loss(net, params, batch, **args)
    _, clipped = ppo_loss(net, params, batch, value_clip=1.0, **args)
    # The value equals the rollout's value, the target is 5 above: the unclipped loss is 25, the clip leaves it.
    assert float(plain["value_loss"]) == pytest.approx(25.0, rel=1e-4)
    assert float(clipped["value_loss"]) == pytest.approx(25.0, rel=1e-4)
    moved = {**batch, "value": batch["value"] - 3.0}
    _, plain = ppo_loss(net, params, moved, **args)
    _, clipped = ppo_loss(net, params, moved, value_clip=1.0, **args)
    # The value is 3 over the rollout's; clipped to 1 over it, it is 7 below the target (the larger loss, 49).
    assert float(plain["value_loss"]) == pytest.approx(25.0, rel=1e-4)
    assert float(clipped["value_loss"]) == pytest.approx(49.0, rel=1e-4)


def test_level2_clip_fraction_counts_decisions_outside_the_clip() -> None:
    net, params, batch = _batch()
    args: dict[str, Any] = {"clip": 0.2, "value_coef": 1.0, "entropy_coef": 0.0}
    assert float(ppo_loss(net, params, batch, **args)[1]["clip_fraction"]) == 0.0
    shifted = {**batch, "logp": batch["logp"] - 1.0}
    assert float(ppo_loss(net, params, shifted, **args)[1]["clip_fraction"]) == 1.0


def _two_steps(env: Any) -> Any:
    state = env.start(None)
    for step in range(2):
        state = env.step(state, step)
    return state


def test_a_resumed_level2_stage_equals_an_uninterrupted_one(tmp_path: Path) -> None:
    config = level2_config(tmp_path)
    first = environments(config, tmp_path / "a")[LEVEL2[0].name]
    state = first.start(None)
    straight = first.step(first.step(state, 0), 1)
    again = environments(config, tmp_path / "b")[LEVEL2[0].name]
    stopped = again.step(again.start(None), 0)
    resumed = again.start(again.save(stopped))
    assert resumed.step == 1
    resumed = again.step(resumed, 1)
    for a, b in zip(_leaves(resumed), _leaves(straight), strict=True):
        assert a.tobytes() == b.tobytes()


def test_a_level2_stage_started_from_another_stage_begins_at_iteration_zero(tmp_path: Path) -> None:
    config = level2_config(tmp_path)
    envs = environments(config, tmp_path / "run")
    state = envs[LEVEL2[0].name].step(envs[LEVEL2[0].name].start(None), 0)
    started = envs[LEVEL2[1].name].start(envs[LEVEL2[0].name].save(state))
    assert started.step == 0


def test_a_level2_update_starts_from_the_chances_the_rollout_recorded(tmp_path: Path) -> None:
    """With unchanged parameters the loss gives each decision the chance it was drawn with, up to rounding."""
    env: Any = environments(level2_config(tmp_path), tmp_path / "run")[LEVEL2[0].name]
    state = env.start(None)
    rows, _ = env._rollout(state, 0, 0, 1.0)
    assert rows is not None
    inputs = Inputs(rows["tokens"], rows["context"], rows["enemies"], rows["sounds"])
    logits, _ = env.net.apply(
        state.params, inputs, rows["alive"], Masks(rows["mask_area"], rows["mask_route"], rows["mask_resupply"])
    )
    lives = rows["alive"].astype(bool)
    assert lives.any()
    apart = (rows["logp"] - np.asarray(log_prob(logits, rows["actions"])))[lives]
    assert np.abs(apart).max() < 1e-4
    assert abs(apart.mean()) < FIRST_EPOCH_KL


# The KL of the first epoch is rounding alone, so a target must lie above it for that epoch to count.
FIRST_EPOCH_KL = 1e-5


def test_level2_metrics_carry_the_guard_numbers(tmp_path: Path) -> None:
    config = level2_config(tmp_path, target_kl=FIRST_EPOCH_KL, value_clip=1.0)
    env = environments(config, tmp_path / "run")[LEVEL2[0].name]
    env.step(env.start(None), 0)
    rows = [json.loads(x) for x in (tmp_path / "run" / "metrics.jsonl").read_text().splitlines()]
    row = next(r for r in rows if r["phase"] == "ppo")
    assert row["grad_norm"] >= 0.0
    assert 0.0 <= row["clip_fraction"] <= 1.0
    assert row["epochs"] >= 1


def _grenade_env() -> grenadestage.GrenadeEnvironment:
    config = TrainConfig(hidden=8, rollout_episodes=8, exam_episodes=8, grenade_lr_decay_iterations=10)
    env = grenadestage.GrenadeEnvironment(config)
    env.train_config = replace(_config(FLOOR, WALL), batch=8)
    return env


def test_a_resumed_grenade_stage_equals_an_uninterrupted_one() -> None:
    env = _grenade_env()
    straight = env.step(env.step(env.start(None), 0), 1)
    stopped_env = _grenade_env()
    stopped = stopped_env.step(stopped_env.start(None), 0)
    resumed_env = _grenade_env()
    resumed = resumed_env.start(stopped_env.save(stopped))
    assert resumed.step == 1
    resumed = resumed_env.step(resumed, 1)
    for a, b in zip(_leaves(resumed), _leaves(straight), strict=True):
        assert a.tobytes() == b.tobytes()


def test_the_grenade_stage_reports_one_sample_per_throw_of_its_last_call() -> None:
    env = _grenade_env()
    state = env.start(None)
    for step in range(2):
        state = env.step(state, step)
        assert env.samples == env.train_config.batch
