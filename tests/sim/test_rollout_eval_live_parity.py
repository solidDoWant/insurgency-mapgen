"""Live numerical parity and zero-recompilation tests for bf16 rollout, fp32 eval, and dynamic PPO hparams."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.train_runner as tr_mod
from mapgen.sim.core.adapters import FLAT_ACTION_DIM, make_level0_env_from_map_spec
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy
from mapgen.sim.core.exams_eval import _eval_policy_step, _extract_policy_meta
from mapgen.sim.core.step import ENEMY_SET_K, ENEMY_SLOT_DIM, enemy_set_obs_start
from mapgen.sim.core.train_runner import (
    DEFAULT_OBS_MIN_STD,
    CoreTrainConfig,
    default_training_map_spec,
    train_level0_core,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec, PRNGKey, StepOut, make_step_out
from mapgen.sim.rl_dist import hybrid_bernoulli_mode
from mapgen.sim.rl_ppo import cast_bf16
from mapgen.sim.rl_trainer_core import (
    RecurrentActorCritic,
    RecurrentPolicyState,
    TrainerConfig,
    cast_params_for_bf16_forward,
    init_train_state,
    make_dynamic_ppo_hparams,
    make_train_step_with_dynamic_hparams,
)


def _rollout_step_logits(
    model: RecurrentActorCritic,
    params: Any,
    obs_stats: Any,
    *,
    hidden: jax.Array,
    prev_done: jax.Array,
    obs: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Compute ``(pi_raw, next_hidden)`` matching ``RecurrentActorCritic.step``."""
    normed = model._norm_obs(obs, obs_stats)
    if model.config.use_bf16:
        fwd_params = cast_params_for_bf16_forward(params)
        enc = model.encode(fwd_params, cast_bf16(normed))
        next_hidden_raw, feat = model.gru_step(fwd_params.gru, hidden.astype(jnp.bfloat16), enc, prev_done)
        next_hidden = next_hidden_raw.astype(jnp.float32)
    else:
        fwd_params = params
        enc = model.encode(fwd_params, normed)
        next_hidden, feat = model.gru_step(fwd_params.gru, hidden, enc, prev_done)
    pi_raw = (feat.astype(fwd_params.pi_w.dtype) @ fwd_params.pi_w + fwd_params.pi_b).astype(jnp.float32)
    return pi_raw, next_hidden


def _collect_parity_obs_sequence(
    map_spec: Any,
    reset_fn: Any,
    step_fn: Any,
    *,
    batch_size: int,
    num_rays: int,
) -> jax.Array:
    """Collect a 4-step level-0 observation sequence with populated visible enemy slots."""
    env_state, obs_0 = reset_fn(jax.random.key(101), map_spec.tables)
    obs_seq_list: list[jax.Array] = [obs_0]
    e_start = enemy_set_obs_start(num_rays)
    for t in range(3):
        k_act, k_step = jax.random.split(jax.random.key(200 + t))
        rand_act = jax.random.uniform(k_act, (batch_size, FLAT_ACTION_DIM), minval=-1.0, maxval=1.0, dtype=jnp.float32)
        env_state, step_out = step_fn(k_step, env_state, rand_act, map_spec.tables)
        slot_noise = (
            jax.random.uniform(
                jax.random.key(300 + t),
                (batch_size, 3, ENEMY_SLOT_DIM),
                minval=-0.5,
                maxval=0.5,
                dtype=jnp.float32,
            )
            .at[:, :, 0]
            .set(1.0)
        )
        obs_t = step_out.obs.at[:, e_start : e_start + 3 * ENEMY_SLOT_DIM].set(
            slot_noise.reshape((batch_size, 3 * ENEMY_SLOT_DIM))
        )
        obs_seq_list.append(obs_t)
    return jnp.stack(obs_seq_list, axis=0)


def _assert_non_boundary_binary_mode_agreement(
    bf16_mode: np.ndarray,
    fp32_mode: np.ndarray,
    fp32_logits: np.ndarray,
    binary_indices: tuple[int, ...],
    *,
    margin: float = 0.1,
) -> None:
    """Assert deterministic binary mode agreement wherever fp32 logits are outside ``[-margin, +margin]``."""
    for bin_idx in binary_indices:
        non_boundary = np.abs(fp32_logits[..., bin_idx]) > margin
        if np.any(non_boundary):
            np.testing.assert_array_equal(
                bf16_mode[..., bin_idx][non_boundary],
                fp32_mode[..., bin_idx][non_boundary],
            )


def _assert_bf16_sequence_parity(
    model_bf16: RecurrentActorCritic,
    model_fp32: RecurrentActorCritic,
    loaded: LoadedCorePolicy,
    *,
    obs_seq: jax.Array,
    done_seq: jax.Array,
    loaded_logits_seq: list[jax.Array],
    hidden_dim: int,
) -> None:
    """Verify full bf16 PPO forward pass matches fp32 loaded policy logits and non-boundary mode actions."""
    t_len, batch_size = int(obs_seq.shape[0]), int(obs_seq.shape[1])
    norm_obs_seq = model_bf16._norm_obs(obs_seq.astype(jnp.bfloat16), loaded.obs_norm)
    dummy_actions = jnp.zeros((t_len, batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
    _, _, _, pi_raw_bf16_seq = model_bf16.eval_sequence_with_raw(
        cast_bf16(loaded.params),
        cast_bf16(jnp.zeros((batch_size, hidden_dim), dtype=jnp.float32)),
        cast_bf16(norm_obs_seq),
        dummy_actions,
        done_seq,
    )
    loaded_logits_arr = np.asarray(jnp.stack(loaded_logits_seq, axis=0))
    bf16_logits_arr = np.asarray(pi_raw_bf16_seq.astype(jnp.float32))
    assert float(np.max(np.abs(bf16_logits_arr - loaded_logits_arr))) < 5e-2
    bf16_seq_mode = np.asarray(
        hybrid_bernoulli_mode(
            pi_raw_bf16_seq.astype(jnp.float32),
            model_bf16.binary_action_indices,
            categorical_slices=model_bf16.categorical_action_slices,
        )
    )
    fp32_seq_mode = np.asarray(
        hybrid_bernoulli_mode(
            jnp.stack(loaded_logits_seq, axis=0),
            model_fp32.binary_action_indices,
            categorical_slices=model_fp32.categorical_action_slices,
        )
    )
    _assert_non_boundary_binary_mode_agreement(
        bf16_seq_mode, fp32_seq_mode, loaded_logits_arr, model_bf16.binary_action_indices
    )


def test_bf16_rollout_vs_fp32_exam_eval_and_load_core_policy_parity(tmp_path: Path) -> None:
    """bf16 rollout matches fp32 exam eval and load_core_policy within tight tolerances; fp32 parity is < 1e-5."""
    num_rays, batch_size = 8, 4
    map_spec = default_training_map_spec(num_agents=4, num_rays=num_rays, enable_rays=True)
    bucket_rays = int(map_spec.config.caps.rays)
    train_cfg = CoreTrainConfig(
        iterations=2,
        batch_size=batch_size,
        horizon=8,
        hidden_dim=32,
        num_minibatches=2,
        num_epochs=1,
        use_bf16=True,
        obs_min_std=DEFAULT_OBS_MIN_STD,
        action_dist="hybrid_bernoulli",
        include_l1_directive=True,
        num_agents=4,
        num_rays=num_rays,
        checkpoint_every=0,
        seed=17,
    )
    result = train_level0_core(map_spec, tmp_path / "l0_bf16_parity", train_cfg)
    assert result.checkpoint_path is not None

    loaded = load_core_policy(result.checkpoint_path)
    p_meta = _extract_policy_meta(loaded)
    assert p_meta.action_dist == "hybrid_bernoulli"
    assert (p_meta.enemy_set_k, p_meta.enemy_slot_dim, p_meta.enemy_set_start) == (
        ENEMY_SET_K,
        ENEMY_SLOT_DIM,
        enemy_set_obs_start(bucket_rays),
    )
    assert loaded.params.enemy_attn is not None

    env_spec, reset_fn, step_fn = make_level0_env_from_map_spec(
        map_spec, batch_size=batch_size, include_l1_directive=True, auto_reset=True
    )
    rl_cfg_bf16 = train_cfg.to_rl_trainer_config(
        level="level0", action_dim=FLAT_ACTION_DIM, obs_width=p_meta.obs_dim, num_rays=bucket_rays
    )
    rl_cfg_fp32 = replace(rl_cfg_bf16, use_bf16=False)
    model_bf16 = RecurrentActorCritic.from_spec(env_spec, rl_cfg_bf16)
    model_fp32 = RecurrentActorCritic.from_spec(env_spec, rl_cfg_fp32)

    obs_seq = _collect_parity_obs_sequence(map_spec, reset_fn, step_fn, batch_size=batch_size, num_rays=bucket_rays)
    done_seq = jnp.zeros((int(obs_seq.shape[0]), batch_size), dtype=jnp.bool_).at[2, 1].set(True)

    bundle = (loaded.params, loaded.obs_norm, loaded.popart_state)
    h_fp32 = h_bf16_obs = h_loaded = h_exam = jnp.zeros((batch_size, p_meta.hidden_dim), dtype=jnp.float32)
    loaded_logits_seq: list[jax.Array] = []

    for t in range(int(obs_seq.shape[0])):
        obs_t, done_t, step_key = obs_seq[t], done_seq[t], jax.random.key(400 + t)
        fp32_logits, h_fp32_next = _rollout_step_logits(
            model_fp32, loaded.params, loaded.obs_norm, hidden=h_fp32, prev_done=done_t, obs=obs_t
        )
        fp32_mode_act = hybrid_bernoulli_mode(
            fp32_logits, model_fp32.binary_action_indices, categorical_slices=model_fp32.categorical_action_slices
        )
        fp32_sample_act, fp32_ps_next, _ = model_fp32.step(
            step_key, bundle, RecurrentPolicyState(h_fp32, done_t), obs_t
        )
        loaded_mode_act, h_loaded_next, loaded_logits = loaded.act_fn(
            obs_t, h_loaded, prev_done=done_t, deterministic=True
        )
        loaded_sample_act, h_loaded_sample_next, _ = loaded.act_fn(
            obs_t, h_loaded, key=step_key, prev_done=done_t, deterministic=False
        )
        exam_mode_act, h_exam_next = _eval_policy_step(
            loaded.params, loaded.obs_norm, obs_t, h_exam, done_b=done_t, p_meta=p_meta, deterministic=True
        )
        obs_t_bf16 = obs_t.astype(jnp.bfloat16)
        bf16_obs_logits, h_bf16_obs_next = _rollout_step_logits(
            model_bf16, loaded.params, loaded.obs_norm, hidden=h_bf16_obs, prev_done=done_t, obs=obs_t_bf16
        )
        _, bf16_ps_next, _ = model_bf16.step(step_key, bundle, RecurrentPolicyState(h_bf16_obs, done_t), obs_t_bf16)
        bf16_obs_mode_act = hybrid_bernoulli_mode(
            bf16_obs_logits, model_bf16.binary_action_indices, categorical_slices=model_bf16.categorical_action_slices
        )

        # Strict fp32 rollout vs load_core_policy vs exam eval parity (< 1e-5)
        np.testing.assert_allclose(np.asarray(fp32_logits), np.asarray(loaded_logits), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(h_fp32_next), np.asarray(h_loaded_next), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(h_fp32_next), np.asarray(fp32_ps_next.hidden), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(h_fp32_next), np.asarray(h_exam_next), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(fp32_mode_act), np.asarray(loaded_mode_act), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(fp32_mode_act), np.asarray(exam_mode_act), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(fp32_sample_act), np.asarray(loaded_sample_act), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(fp32_ps_next.hidden), np.asarray(h_loaded_sample_next), atol=1e-5)

        # bf16-obs rollout vs fp32 eval parity (< 5e-2 max logit diff, mode agreement off boundary)
        np.testing.assert_allclose(np.asarray(bf16_obs_logits), np.asarray(loaded_logits), atol=5e-2)
        np.testing.assert_allclose(np.asarray(h_bf16_obs_next), np.asarray(bf16_ps_next.hidden), atol=1e-5)
        np.testing.assert_allclose(np.asarray(h_bf16_obs_next), np.asarray(h_loaded_next), atol=5e-2)
        _assert_non_boundary_binary_mode_agreement(
            np.asarray(bf16_obs_mode_act),
            np.asarray(loaded_mode_act),
            np.asarray(loaded_logits),
            model_bf16.binary_action_indices,
        )

        loaded_logits_seq.append(loaded_logits)
        h_fp32, h_bf16_obs, h_loaded, h_exam = h_fp32_next, h_bf16_obs_next, h_loaded_next, h_exam_next

    _assert_bf16_sequence_parity(
        model_bf16,
        model_fp32,
        loaded,
        obs_seq=obs_seq,
        done_seq=done_seq,
        loaded_logits_seq=loaded_logits_seq,
        hidden_dim=p_meta.hidden_dim,
    )


def test_make_train_step_with_dynamic_hparams_zero_recompilations() -> None:
    """make_train_step_with_dynamic_hparams compiles once and triggers 0 retraces across dynamic LR/clip/ent."""
    batch_size = 4
    obs_dim = 8
    action_dim = 4
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32, low=-2.0, high=2.0),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=8,
    )
    trace_count = [0]

    def reset_fn(key: PRNGKey, params: jax.Array) -> tuple[jax.Array, jax.Array]:
        del params
        obs = jax.random.uniform(key, (batch_size, obs_dim), minval=-0.5, maxval=0.5, dtype=jnp.float32)
        return jnp.zeros((batch_size,), dtype=jnp.int32), obs

    def step_fn(key: PRNGKey, state: jax.Array, action: jax.Array, params: jax.Array) -> tuple[jax.Array, StepOut]:
        del params
        trace_count[0] += 1
        next_step = state + jnp.int32(1)
        reward = -jnp.sum(jnp.square(action), axis=-1)
        terminated = jnp.zeros((batch_size,), dtype=jnp.bool_)
        truncated = next_step >= jnp.int32(8)
        obs = jax.random.normal(key, (batch_size, obs_dim), dtype=jnp.float32) * 0.25
        return next_step, make_step_out(obs=obs, reward=reward, terminated=terminated, truncated=truncated)

    cfg = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        use_bf16=True,
        obs_min_std=DEFAULT_OBS_MIN_STD,
        action_dist="hybrid_bernoulli",
        binary_action_indices=(2, 3),
        num_minibatches=2,
        num_epochs=2,
        learning_rate=3e-4,
        clip_eps=0.2,
        ent_coef=0.01,
    )
    env_params = jnp.zeros((), dtype=jnp.float32)
    train_state = init_train_state(jax.random.key(0), spec, reset_fn, env_params, cfg)
    dyn_train_step = make_train_step_with_dynamic_hparams(spec, step_fn, reset_fn, cfg)

    schedules = [
        make_dynamic_ppo_hparams(learning_rate=3e-4, clip_eps=0.20, ent_coef=0.010),
        make_dynamic_ppo_hparams(learning_rate=1e-4, clip_eps=0.15, ent_coef=0.005),
        make_dynamic_ppo_hparams(learning_rate=5e-5, clip_eps=0.10, ent_coef=0.001),
        make_dynamic_ppo_hparams(learning_rate=1e-3, clip_eps=0.30, ent_coef=0.020),
    ]

    for idx, hparams in enumerate(schedules, start=1):
        train_state, metrics = dyn_train_step(jax.random.key(idx), train_state, env_params, hparams)
        assert int(train_state.step) == idx
        assert all(bool(jnp.isfinite(v)) for v in metrics.values())
        assert trace_count[0] == 1, f"Expected 0 new JAX compilations after warmup, got {trace_count[0]} traces"


def test_training_loop_single_batched_host_sync_per_step(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_run_training_loop performs at most 1 batched jax.device_get per step even with pickup tracking."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    cfg = CoreTrainConfig(
        iterations=3,
        batch_size=4,
        horizon=4,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        num_agents=4,
        num_rays=8,
        pickup_order_prob=0.5,
        checkpoint_every=0,
        seed=23,
    )
    real_device_get = jax.device_get
    sync_calls = [0]
    in_loop = [False]

    def _counting_device_get(x: Any) -> Any:
        if in_loop[0]:
            sync_calls[0] += 1
        return real_device_get(x)

    orig_run_loop = tr_mod._run_training_loop

    def _wrapped_run_loop(*args: Any, **kwargs: Any) -> Any:
        in_loop[0] = True
        try:
            return orig_run_loop(*args, **kwargs)
        finally:
            in_loop[0] = False

    monkeypatch.setattr(jax, "device_get", _counting_device_get)
    monkeypatch.setattr(tr_mod, "_run_training_loop", _wrapped_run_loop)

    run_dir = tmp_path / "sync_budget_run"
    result = train_level0_core(map_spec, run_dir, cfg)
    assert result.steps_completed == 3
    assert sync_calls[0] == 3, f"Expected exactly 1 batched device_get per step (3 total), got {sync_calls[0]}"

    rows = [json.loads(line) for line in result.metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [int(r["step"]) for r in rows] == [1, 2, 3]
    assert all("pickup_ordered" in r and "pickup_completed" in r for r in rows)
