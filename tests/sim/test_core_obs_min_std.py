"""Tests for observation normalization std floor (`obs_min_std`) and constant-input protection."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build.core_players import CorePlayers
from mapgen.build.core_policy import load_core_model
from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.checkpoint import META_NAME, LoadedCorePolicy, load_core_policy, save_core_checkpoint
from mapgen.sim.core.exams_eval import _eval_policy_step, _extract_policy_meta
from mapgen.sim.core.exams_l0 import make_l0_combat_env_from_map_spec
from mapgen.sim.core.hierarchy import (
    eval_frozen_policy_per_agent,
    eval_frozen_policy_single,
)
from mapgen.sim.core.map_bridge import map_spec_from_simmap
from mapgen.sim.core.step import L0_MACRO_OBS_INDICES, OBS_LAYOUT_VERSION, obs_dim
from mapgen.sim.core.train_runner import (
    CoreLevel,
    CoreTrainConfig,
    _build_checkpoint_extra_meta,
    default_training_map_spec,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.policy import Observation
from mapgen.sim.rl_norm import (
    DEFAULT_OBS_MIN_STD,
    RunningStats,
    init_running_stats,
    normalize_obs,
    obs_min_std_from_meta,
    update_running_stats,
)
from mapgen.sim.rl_trainer_core import RecurrentActorCritic, TrainerConfig, init_train_state
from tests.sim.test_core_players import _corridor_simmap


def _make_zero_var_policy(
    tmp_path: Path,
    *,
    name: str,
    level: CoreLevel,
    obs_width: int,
    num_rays: int = 8,
    obs_min_std: float | None = DEFAULT_OBS_MIN_STD,
    probe_channel: int = 5,
) -> tuple[Path, LoadedCorePolicy]:
    """Create a policy whose first encoder layer reads only `probe_channel` with zero running variance."""
    env = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_width,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=1,
        num_agents=1,
        max_episode_steps=4,
    )

    def _reset(key: jax.Array, params: None) -> tuple[jax.Array, jax.Array]:
        del key, params
        return jnp.zeros((1,), dtype=jnp.float32), jnp.zeros((1, obs_width), dtype=jnp.float32)

    rl_cfg = TrainerConfig(hidden_dim=8, obs_min_std=0.0 if obs_min_std is None else obs_min_std)
    state = init_train_state(jax.random.PRNGKey(31), env, _reset, None, rl_cfg)
    w1 = jnp.zeros_like(state.params.enc_w1).at[probe_channel, :].set(0.15)
    var = jnp.ones((obs_width,), dtype=jnp.float32).at[probe_channel].set(0.0)
    state = state._replace(
        params=state.params._replace(enc_w1=w1),
        obs_stats=RunningStats(
            mean=jnp.zeros((obs_width,), dtype=jnp.float32),
            var=var,
            count=jnp.asarray(100.0, dtype=jnp.float32),
        ),
    )
    extra_meta: dict[str, Any] = {"obs_layout_version": OBS_LAYOUT_VERSION}
    if obs_min_std is not None:
        extra_meta["obs_min_std"] = float(obs_min_std)

    ckpt_dir = tmp_path / name
    save_core_checkpoint(
        ckpt_dir,
        state,
        level=level,
        obs_dim=obs_width,
        action_dim=FLAT_ACTION_DIM,
        config=CoreTrainConfig(
            num_rays=num_rays,
            hidden_dim=8,
            obs_min_std=0.0 if obs_min_std is None else obs_min_std,
        ),
        step=1,
        prng_key=jax.random.PRNGKey(32),
        extra_meta=extra_meta,
    )
    if obs_min_std is None:
        # Simulate a legacy checkpoint saved before `obs_min_std` existed in meta.json.
        meta_path = ckpt_dir / META_NAME
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta.get("extra_meta", {}).pop("obs_min_std", None)
        meta.get("config", {}).pop("obs_min_std", None)
        meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return ckpt_dir, load_core_policy(ckpt_dir)


def test_normalize_obs_min_std_bounds_constant_channels_and_preserves_legacy_default() -> None:
    """`min_std=0.1` bounds zero-variance perturbations while `min_std=0.0` is bit-for-bit unchanged."""
    stats = RunningStats(
        mean=jnp.asarray([0.0, 1.0, 2.0], dtype=jnp.float32),
        var=jnp.asarray([0.0, 0.0001, 4.0], dtype=jnp.float32),
        count=jnp.asarray(100.0, dtype=jnp.float32),
    )
    obs = jnp.asarray([[0.5, 1.5, 4.0]], dtype=jnp.float32)

    default_norm = normalize_obs(obs, stats)
    zero_floor_norm = normalize_obs(obs, stats, min_std=0.0)
    np.testing.assert_array_equal(np.asarray(default_norm), np.asarray(zero_floor_norm))
    # Without a std floor, zero/tiny-variance channels slam straight to clip=10.0.
    assert float(default_norm[0, 0]) == 10.0
    assert float(default_norm[0, 1]) == 10.0

    floored = normalize_obs(obs, stats, min_std=DEFAULT_OBS_MIN_STD)
    # Channel 0 (var=0) and channel 1 (std=0.01 < 0.1) are bounded by 0.5 / 0.1 = 5.0.
    np.testing.assert_allclose(float(floored[0, 0]), 5.0, atol=1e-6)
    np.testing.assert_allclose(float(floored[0, 1]), 5.0, atol=1e-6)
    # Channel 2 (std=2.0 >= 0.1) is untouched by the floor.
    np.testing.assert_array_equal(np.asarray(floored[:, 2]), np.asarray(default_norm[:, 2]))


def test_obs_min_std_from_meta_and_config_validation() -> None:
    """`obs_min_std_from_meta` defaults to 0.0 for legacy metadata and validates config bounds."""
    assert DEFAULT_OBS_MIN_STD == 0.1
    assert obs_min_std_from_meta(None) == 0.0
    assert obs_min_std_from_meta({}) == 0.0
    assert obs_min_std_from_meta({"extra_meta": {}, "config": {}}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": True}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": -0.5}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": float("nan")}) == 0.0
    assert obs_min_std_from_meta({"obs_min_std": 0.2}) == 0.2
    assert obs_min_std_from_meta({"extra_meta": {"obs_min_std": 0.15}}) == 0.15
    assert obs_min_std_from_meta({"config": {"obs_min_std": 0.1}}) == 0.1
    # Explicit 0.0 in extra_meta takes precedence over config.
    assert obs_min_std_from_meta({"extra_meta": {"obs_min_std": 0.0}, "config": {"obs_min_std": 0.1}}) == 0.0

    cfg = CoreTrainConfig()
    assert cfg.obs_min_std == DEFAULT_OBS_MIN_STD
    assert cfg.to_rl_trainer_config().obs_min_std == DEFAULT_OBS_MIN_STD
    assert TrainerConfig().obs_min_std == 0.0

    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    extra_default = _build_checkpoint_extra_meta([spec], stride=1, max_ticks=300, level="level0")
    extra_custom = _build_checkpoint_extra_meta(
        [spec], stride=1, max_ticks=300, level="level0", cfg=CoreTrainConfig(obs_min_std=0.25)
    )
    assert extra_default["obs_min_std"] == DEFAULT_OBS_MIN_STD
    assert extra_custom["obs_min_std"] == 0.25

    for bad in (-0.01, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="obs_min_std"):
            CoreTrainConfig(obs_min_std=bad)
        with pytest.raises(ValueError, match="obs_min_std"):
            TrainerConfig(obs_min_std=bad)


def test_l0_combat_rollout_constant_channels_are_masked_or_bounded_by_obs_min_std() -> None:
    """Every constant (std==0) channel in an L0 combat rollout is either macro-masked or bounded by `obs_min_std`."""
    spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    batch_size = 8
    steps = 16
    env_spec, reset_fn, step_fn = make_l0_combat_env_from_map_spec(spec, batch_size=batch_size, max_ticks=64)
    assert isinstance(env_spec.obs_spec, ArraySpec)
    width = env_spec.obs_spec.shape[0]

    key = jax.random.PRNGKey(41)
    k_reset, key = jax.random.split(key)
    env_state, obs = reset_fn(k_reset, spec.tables)
    stats = update_running_stats(init_running_stats((width,)), obs)
    for _ in range(steps):
        k_act, k_step, key = jax.random.split(key, 3)
        act = jax.random.uniform(k_act, (batch_size, FLAT_ACTION_DIM), minval=-1.0, maxval=1.0, dtype=jnp.float32)
        env_state, step_out = step_fn(k_step, env_state, act, spec.tables)
        stats = update_running_stats(stats, step_out.obs)

    std_np = np.asarray(jnp.sqrt(jnp.maximum(stats.var, 0.0)))
    constant_channels = [i for i in range(width) if float(std_np[i]) == 0.0]
    assert len(constant_channels) > 0

    masked_set = set(L0_MACRO_OBS_INDICES)
    unmasked_constant = [i for i in constant_channels if i not in masked_set]
    assert len(unmasked_constant) > 0

    # Perturb every channel by +0.5 above its running mean:
    # - With default `obs_min_std=0.1`, every unmasked constant channel stays bounded at 5.0 (never slams to 10).
    # - With legacy `min_std=0.0`, those same unmasked constant channels slam to clip=10.0.
    perturbed = stats.mean[None, :] + jnp.float32(0.5)
    normed_protected = np.asarray(normalize_obs(perturbed, stats, clip=10.0, min_std=DEFAULT_OBS_MIN_STD))[0]
    normed_unprotected = np.asarray(normalize_obs(perturbed, stats, clip=10.0, min_std=0.0))[0]

    for ch in constant_channels:
        if ch in masked_set:
            assert float(stats.mean[ch]) == 0.0
        else:
            assert abs(float(normed_protected[ch])) <= 0.5 / DEFAULT_OBS_MIN_STD + 1e-5
            assert abs(float(normed_protected[ch])) < 10.0
            assert float(normed_unprotected[ch]) == 10.0


def test_obs_min_std_consistent_across_training_and_all_inference_paths(tmp_path: Path) -> None:
    """Checkpoint, hierarchy, exams, and live CorePlayers all apply `obs_min_std` and keep legacy checkpoints exact."""
    sim_map = replace(_corridor_simmap(), doors=())
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=8)
    base_dim = obs_dim(spec.config.caps)
    num_rays = spec.config.caps.rays
    probe_channel = 5  # view_pitch (not in L0_MACRO_OBS_INDICES)

    _, new_pol = _make_zero_var_policy(
        tmp_path,
        name="ckpt_min_std",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        obs_min_std=DEFAULT_OBS_MIN_STD,
        probe_channel=probe_channel,
    )
    _, legacy_pol = _make_zero_var_policy(
        tmp_path,
        name="ckpt_legacy",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        obs_min_std=None,
        probe_channel=probe_channel,
    )

    assert obs_min_std_from_meta(new_pol.meta) == DEFAULT_OBS_MIN_STD
    assert obs_min_std_from_meta(legacy_pol.meta) == 0.0

    batch_size = 2
    num_agents = spec.config.caps.agents
    obs = jnp.zeros((batch_size, base_dim), dtype=jnp.float32).at[:, probe_channel].set(0.5)
    obs_all = jnp.broadcast_to(obs[:, None, :], (batch_size, num_agents, base_dim))
    h0 = jnp.zeros((batch_size, 8), dtype=jnp.float32)
    h_all = jnp.zeros((batch_size, num_agents, 8), dtype=jnp.float32)
    done0 = jnp.zeros((batch_size,), dtype=jnp.bool_)

    # Reference forward pass from RecurrentActorCritic._norm_obs for both min_std=0.1 and min_std=0.0.
    env_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(base_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=4,
    )
    for pol, expected_min_std in ((new_pol, DEFAULT_OBS_MIN_STD), (legacy_pol, 0.0)):
        model = RecurrentActorCritic.from_spec(env_spec, TrainerConfig(hidden_dim=8, obs_min_std=expected_min_std))
        ref_normed = model._norm_obs(obs, pol.obs_norm)
        ref_h, ref_feat = model.gru_step(pol.params.gru, h0, model.encode(pol.params, ref_normed), done0)
        ref_act = jnp.tanh((ref_feat @ pol.params.pi_w + pol.params.pi_b).astype(jnp.float32))

        # 1. checkpoint.py (`act_fn`)
        act_ckpt, h_ckpt, _ = pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
        np.testing.assert_allclose(np.asarray(act_ckpt), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_ckpt), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

        # 2. hierarchy.py (`eval_frozen_policy_single` & `eval_frozen_policy_per_agent`)
        act_hier, h_hier = eval_frozen_policy_single(pol, obs, h0, done0)
        np.testing.assert_allclose(np.asarray(act_hier), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_hier), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

        act_pa, h_pa = eval_frozen_policy_per_agent(pol, obs_all, h_all, done0)
        np.testing.assert_allclose(np.asarray(act_pa[:, 0, :]), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_pa[:, 0, :]), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

        # 3. exams_eval.py (`_extract_policy_meta` + `_eval_policy_step`)
        p_meta = _extract_policy_meta(pol)
        assert p_meta.obs_min_std == expected_min_std
        act_exam, h_exam = _eval_policy_step(pol.params, pol.obs_norm, obs, h0, done_b=done0, p_meta=p_meta)
        np.testing.assert_allclose(np.asarray(act_exam), np.asarray(ref_act), atol=1e-6, rtol=1e-6)
        np.testing.assert_allclose(np.asarray(h_exam), np.asarray(ref_h), atol=1e-6, rtol=1e-6)

    # Confirm min_std=0.1 and legacy min_std=0.0 produce measurably different outputs on the perturbed zero-var channel.
    new_act, _, _ = new_pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
    legacy_act, _, _ = legacy_pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
    assert float(jnp.max(jnp.abs(new_act - legacy_act))) > 1e-4


def test_live_core_players_respects_obs_min_std_and_legacy_default(tmp_path: Path) -> None:
    """`load_core_model` and `CorePlayers.decide` honor `obs_min_std` and default legacy checkpoints to 0.0."""
    sim_map = replace(_corridor_simmap(), doors=())
    spec = map_spec_from_simmap(sim_map, num_agents=8, num_rays=8)
    base_dim = obs_dim(spec.config.caps)
    num_rays = spec.config.caps.rays
    probe_channel = 5  # view_pitch (not in L0_MACRO_OBS_INDICES)

    new_dir, _ = _make_zero_var_policy(
        tmp_path,
        name="live_min_std",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        obs_min_std=DEFAULT_OBS_MIN_STD,
        probe_channel=probe_channel,
    )
    legacy_dir, _ = _make_zero_var_policy(
        tmp_path,
        name="live_legacy",
        level="level0",
        obs_width=base_dim,
        num_rays=num_rays,
        obs_min_std=None,
        probe_channel=probe_channel,
    )

    new_model = load_core_model(new_dir)
    legacy_model = load_core_model(legacy_dir)
    assert new_model.obs_min_std == DEFAULT_OBS_MIN_STD
    assert legacy_model.obs_min_std == 0.0

    live_obs = Observation(
        time=1.0,
        player=1,
        position=(200.0, 80.0, 0.0),
        health=100,
        view=(0.0, -45.0),  # non-zero view_pitch -> probe_channel = 0.5
        nav_area=0,
    )
    batch_obs = [live_obs] * 32
    fresh = np.ones((32,), dtype=np.bool_)
    new_players = CorePlayers(new_model, sim_map)
    legacy_players = CorePlayers(legacy_model, sim_map)
    live_new_act, _ = new_players.decide(batch_obs, new_players.no_memory(), fresh)
    live_legacy_act, _ = legacy_players.decide(batch_obs, legacy_players.no_memory(), fresh)
    assert float(np.max(np.abs(live_new_act - live_legacy_act))) > 1e-4
