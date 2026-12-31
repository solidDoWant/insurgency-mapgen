"""Unit tests for selective FP32 bf16, QK-RMSNorm+gate, RMSNorm+SiLU, Hyperball optimizers, and μP width scaling."""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.checkpoint import (
    CHECKPOINT_SCHEMA_VERSION,
    META_NAME,
    encoder_rmsnorm_silu_from_meta,
    enemy_qk_norm_gate_from_meta,
    load_core_checkpoint,
    load_core_policy,
    mup_base_width_from_meta,
    save_core_checkpoint,
)
from mapgen.sim.core.hierarchy_frozen import eval_frozen_policy_single
from mapgen.sim.core.train_runner_config import CoreTrainConfig
from mapgen.sim.core.train_runner_pfsp import _eval_pfsp_opponent_actions
from mapgen.sim.env_contract import ArraySpec, EnvSpec, StepOut, make_step_out
from mapgen.sim.rl_dist import tanh_gaussian_mode
from mapgen.sim.rl_ppo import polar_express_orthogonalize
from mapgen.sim.rl_rnn import GRUCellBlock, gru_scan, init_gru_carry
from mapgen.sim.rl_trainer_core import (
    ActorCriticParams,
    RecurrentActorCritic,
    TrainerConfig,
    _hyperball_param_mask,
    _make_optimizer,
    _mup_lr_scale_tree,
    cast_params_for_bf16_forward,
    encode_actor_critic_obs,
    encode_enemy_set,
    init_train_state,
    make_dynamic_ppo_hparams,
    make_train_step,
    make_train_step_with_dynamic_hparams,
)


def _make_dummy_env(
    *,
    obs_dim: int = 20,
    action_dim: int = 4,
    batch_size: int = 4,
) -> tuple[EnvSpec, Any, Any]:
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=batch_size,
        num_agents=1,
        max_episode_steps=16,
    )

    def reset_fn(key: jax.Array, _params: None) -> tuple[jax.Array, jax.Array]:
        obs = jax.random.normal(key, (batch_size, obs_dim), dtype=jnp.float32) * 0.5
        return jnp.zeros((batch_size,), dtype=jnp.int32), obs

    def step_fn(key: jax.Array, state: jax.Array, action: jax.Array, _params: None) -> tuple[jax.Array, StepOut]:
        next_step = state + jnp.int32(1)
        obs = jax.random.normal(key, (batch_size, obs_dim), dtype=jnp.float32) * 0.5
        reward = -jnp.mean(jnp.square(action), axis=-1).astype(jnp.float32)
        trunc = next_step >= jnp.int32(8)
        term = jnp.zeros((batch_size,), dtype=jnp.bool_)
        return next_step, make_step_out(obs, reward, term, trunc)

    return spec, reset_fn, step_fn


def test_selective_fp32_bf16_contract_heads_and_gru_carry() -> None:
    spec, reset_fn, step_fn = _make_dummy_env(obs_dim=20, action_dim=4, batch_size=4)
    cfg = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=2,
        use_bf16=True,
        enemy_set_k=2,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=True,
        use_encoder_rmsnorm_silu=True,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.key(0))

    mixed = cast_params_for_bf16_forward(params)
    assert mixed.enc_w1.dtype == jnp.bfloat16
    assert mixed.enc_w2.dtype == jnp.bfloat16
    assert mixed.enemy_attn is not None
    assert mixed.enemy_attn.q_w.dtype == jnp.bfloat16
    assert all(leaf.dtype == jnp.bfloat16 for leaf in jax.tree.leaves(mixed.gru))
    # Output heads and log_std stay strictly FP32.
    assert mixed.pi_w.dtype == jnp.float32
    assert mixed.pi_b.dtype == jnp.float32
    assert mixed.pi_log_std is not None
    assert mixed.pi_log_std.dtype == jnp.float32
    assert mixed.v_w.dtype == jnp.float32
    assert mixed.v_b.dtype == jnp.float32

    # GRUCellBlock keeps carry in FP32 while running bf16 GEMMs on bf16 inputs/params.
    gru = GRUCellBlock(hidden_size=16)
    carry_in = init_gru_carry(4, 16, jnp.float32) + jnp.float32(0.1234567)
    x_seq = jax.random.normal(jax.random.key(1), (6, 4, int(mixed.enc_b1.shape[0]) + 32), dtype=jnp.float32).astype(
        jnp.bfloat16
    )
    done_seq = jnp.zeros((6, 4), dtype=jnp.bool_)
    final_carry, outputs = gru_scan(gru.apply, mixed.gru, carry_in, x_seq, done_seq)
    assert final_carry.dtype == jnp.float32
    assert outputs.dtype == jnp.bfloat16
    assert bool(jnp.all(jnp.isfinite(final_carry)))

    # Full PPO train step under use_bf16=True stays finite and preserves FP32 master params.
    state = init_train_state(jax.random.key(2), spec, reset_fn, None, cfg)
    train_step = make_train_step(spec, step_fn, reset_fn, None, cfg, auto_reset=True)
    new_state, metrics = train_step(jax.random.key(3), state)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in metrics.values())
    assert all(leaf.dtype == jnp.float32 for leaf in jax.tree.leaves(new_state.params))


def test_enemy_qk_rmsnorm_and_output_gate_invariance_and_grads() -> None:
    obs_dim = 24  # 8 self + 4 * 4 enemy slots
    spec, _, _ = _make_dummy_env(obs_dim=obs_dim, action_dim=4, batch_size=2)
    cfg = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=True,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.key(10))
    assert params.enemy_attn is not None
    assert params.enemy_attn.gate_w is not None
    assert params.enemy_attn.gate_b is not None
    assert params.enemy_attn.gate_w.shape == (16, 2)
    assert params.enemy_attn.gate_b.shape == (2,)
    assert float(jnp.max(jnp.abs(params.enemy_attn.gate_w))) == 0.0
    assert float(jnp.max(jnp.abs(params.enemy_attn.gate_b))) == 0.0

    # Permutation invariance over enemy slots (including empty slots).
    self_embed = jax.random.normal(jax.random.key(11), (3, 16), dtype=jnp.float32)
    slots = jax.random.normal(jax.random.key(12), (3, 4, 4), dtype=jnp.float32)
    slots = slots.at[:, :2, 0].set(1.0).at[:, 2:, 0].set(0.0)
    perm = jnp.asarray([2, 1, 3, 0], dtype=jnp.int32)
    out_a = encode_enemy_set(params.enemy_attn, self_embed, slots, use_qk_norm_gate=True)
    out_b = encode_enemy_set(params.enemy_attn, self_embed, slots[:, perm, :], use_qk_norm_gate=True)
    np.testing.assert_allclose(np.asarray(out_a), np.asarray(out_b), atol=1e-5)

    # All-absent slots produce exact zero output.
    empty_slots = slots.at[:, :, 0].set(0.0)
    out_empty = encode_enemy_set(params.enemy_attn, self_embed, empty_slots, use_qk_norm_gate=True)
    np.testing.assert_array_equal(np.asarray(out_empty), np.zeros_like(np.asarray(out_empty)))

    # Non-zero, finite gradients flow through gate_w and gate_b.
    def _loss_fn(attn: Any) -> jax.Array:
        return jnp.sum(jnp.square(encode_enemy_set(attn, self_embed, slots, use_qk_norm_gate=True)))

    grads = jax.grad(_loss_fn)(params.enemy_attn)
    assert bool(jnp.all(jnp.isfinite(grads.gate_w)))
    assert bool(jnp.all(jnp.isfinite(grads.gate_b)))
    assert float(jnp.linalg.norm(grads.gate_w)) > 0.0
    assert float(jnp.linalg.norm(grads.gate_b)) > 0.0


def test_enemy_qk_rmsnorm_and_output_gate_checkpoint_roundtrip(tmp_path: Path) -> None:
    obs_dim = 24  # 8 self + 4 * 4 enemy slots
    spec, reset_fn, _ = _make_dummy_env(obs_dim=obs_dim, action_dim=4, batch_size=2)
    cfg = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=True,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    state = init_train_state(jax.random.key(13), spec, reset_fn, None, cfg)
    # Give gate non-zero weights so gate math is exercised on reload.
    assert state.params.enemy_attn is not None
    tweaked_attn = state.params.enemy_attn._replace(
        gate_w=jnp.full((16, 2), 0.3, dtype=jnp.float32),
        gate_b=jnp.asarray([0.4, -0.2], dtype=jnp.float32),
    )
    state = state._replace(params=state.params._replace(enemy_attn=tweaked_attn))
    ckpt_dir = save_core_checkpoint(
        tmp_path / "ckpt_qk_gate",
        state,
        level="level0",
        obs_dim=obs_dim,
        action_dim=4,
        config=cfg,
        step=5,
        prng_key=jax.random.key(14),
    )
    loaded_pol = load_core_policy(ckpt_dir)
    assert enemy_qk_norm_gate_from_meta(loaded_pol.meta) is True
    assert loaded_pol.params.enemy_attn is not None
    assert loaded_pol.params.enemy_attn.gate_w is not None
    np.testing.assert_allclose(np.asarray(loaded_pol.params.enemy_attn.gate_w), 0.3, atol=1e-6)

    obs = jax.random.normal(jax.random.key(15), (2, obs_dim), dtype=jnp.float32)
    obs = obs.at[:, 8::4].set(1.0)
    h0 = init_gru_carry(2, 16, jnp.float32)
    done0 = jnp.zeros((2,), dtype=jnp.bool_)
    act_pol, h_pol, pi_raw_pol = loaded_pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
    act_frozen, h_frozen = eval_frozen_policy_single(loaded_pol, obs, h0, done0)

    enc_ref = model.encode(state.params, model._norm_obs(obs, state.obs_stats))
    h_ref, feat_ref = model.gru_step(state.params.gru, h0, enc_ref, done0)
    pi_ref = model._pi_raw(state.params, feat_ref)
    act_ref = tanh_gaussian_mode(pi_ref)

    np.testing.assert_allclose(np.asarray(pi_raw_pol), np.asarray(pi_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(act_pol), np.asarray(act_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(act_frozen), np.asarray(act_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(h_pol), np.asarray(h_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(h_frozen), np.asarray(h_ref), atol=1e-5)


def test_encoder_rmsnorm_silu_scale_grads_and_checkpoint(tmp_path: Path) -> None:
    obs_dim = 24  # 8 self + 4 * 4 enemy slots
    spec, reset_fn, _ = _make_dummy_env(obs_dim=obs_dim, action_dim=4, batch_size=2)
    cfg = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_encoder_rmsnorm_silu=True,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.key(20))

    obs = jax.random.normal(jax.random.key(21), (3, obs_dim), dtype=jnp.float32) * 3.0
    obs = obs.at[:, 8::4].set(1.0)
    fused = encode_actor_critic_obs(
        params,
        obs,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_encoder_rmsnorm_silu=True,
    )
    self_h = fused[:, :16]
    enemy_ctx = fused[:, 16:]
    self_rms = jnp.sqrt(jnp.mean(jnp.square(self_h), axis=-1))
    enemy_rms = jnp.sqrt(jnp.mean(jnp.square(enemy_ctx), axis=-1))
    np.testing.assert_allclose(np.asarray(self_rms), np.ones(3), atol=1e-3)
    np.testing.assert_allclose(np.asarray(enemy_rms), np.ones(3), atol=1e-3)

    # Gradients flow cleanly through encoder and enemy attention.
    grads = jax.grad(
        lambda p: jnp.sum(
            encode_actor_critic_obs(p, obs, enemy_set_k=4, enemy_slot_dim=4, use_encoder_rmsnorm_silu=True)
        )
    )(params)
    assert bool(jnp.all(jnp.isfinite(grads.enc_w1)))
    assert bool(jnp.all(jnp.isfinite(grads.enc_w2)))
    assert grads.enemy_attn is not None
    assert bool(jnp.all(jnp.isfinite(grads.enemy_attn.out_w)))

    # Checkpoint round-trip matches model directly.
    state = init_train_state(jax.random.key(22), spec, reset_fn, None, cfg)
    ckpt_dir = save_core_checkpoint(
        tmp_path / "ckpt_rmsnorm_silu",
        state,
        level="level0",
        obs_dim=obs_dim,
        action_dim=4,
        config=cfg,
        step=3,
        prng_key=jax.random.key(23),
    )
    loaded_pol = load_core_policy(ckpt_dir)
    assert encoder_rmsnorm_silu_from_meta(loaded_pol.meta) is True
    h0 = init_gru_carry(3, 16, jnp.float32)
    done0 = jnp.zeros((3,), dtype=jnp.bool_)
    act_pol, _, pi_raw_pol = loaded_pol.act_fn(obs, h0, prev_done=done0, deterministic=True)
    act_frozen, _ = eval_frozen_policy_single(loaded_pol, obs, h0, done0)

    enc_ref = model.encode(state.params, model._norm_obs(obs, state.obs_stats))
    _, feat_ref = model.gru_step(state.params.gru, h0, enc_ref, done0)
    pi_ref = model._pi_raw(state.params, feat_ref)
    np.testing.assert_allclose(np.asarray(pi_raw_pol), np.asarray(pi_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(act_pol), np.asarray(act_frozen), atol=1e-5)


@pytest.mark.parametrize("optimizer_mode", ["adamh", "muonh"])
def test_hyperball_optimizers_norm_invariance_and_train_step(
    optimizer_mode: str,
    tmp_path: Path,
) -> None:
    obs_dim = 24
    spec, reset_fn, step_fn = _make_dummy_env(obs_dim=obs_dim, action_dim=4, batch_size=4)
    cfg = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=2,
        learning_rate=1e-2,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=True,
        optimizer_mode=cast(Any, optimizer_mode),
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.key(30))
    opt = _make_optimizer(cfg)
    opt_state = opt.init(cast(optax.Params, params))
    mask = _hyperball_param_mask(params)

    # Record initial Frobenius norms for all leaves.
    init_norms = jax.tree.map(lambda w: float(jnp.linalg.norm(w)), params)

    cur_p = params
    cur_s = opt_state
    for step_idx in range(5):
        g_key = jax.random.key(100 + step_idx)
        leaves, treedef = jax.tree_util.tree_flatten(cur_p)
        keys = jax.random.split(g_key, len(leaves))
        grads = jax.tree_util.tree_unflatten(
            treedef,
            [jax.random.normal(k, leaf.shape, dtype=jnp.float32) * 0.5 for k, leaf in zip(keys, leaves, strict=True)],
        )
        updates, cur_s = opt.update(grads, cur_s, cast(optax.Params, cur_p))
        cur_p = cast(ActorCriticParams, optax.apply_updates(cast(optax.Params, cur_p), updates))

    final_norms = jax.tree.map(lambda w: float(jnp.linalg.norm(w)), cur_p)
    for is_hb, r0, r1 in zip(
        jax.tree.leaves(mask), jax.tree.leaves(init_norms), jax.tree.leaves(final_norms), strict=True
    ):
        if bool(is_hb):
            np.testing.assert_allclose(r1, r0, rtol=1e-5, atol=1e-5)

    # Excluded heads/biases/log_std/gate_w must NOT be sphere-locked.
    assert abs(float(jnp.linalg.norm(cur_p.v_w)) - float(jnp.linalg.norm(params.v_w))) > 1e-3
    assert abs(float(jnp.linalg.norm(cur_p.pi_w)) - float(jnp.linalg.norm(params.pi_w))) > 1e-3
    assert cur_p.pi_log_std is not None
    assert float(jnp.linalg.norm(cur_p.pi_log_std)) > 1e-3
    assert cur_p.enemy_attn is not None
    assert cur_p.enemy_attn.gate_w is not None
    assert float(jnp.linalg.norm(cur_p.enemy_attn.gate_w)) > 1e-3

    # Full PPO step (including dynamic LR != base LR) stays finite and preserves exact sphere radii.
    state = init_train_state(jax.random.key(31), spec, reset_fn, None, cfg)
    init_state_norms = jax.tree.map(lambda w: float(jnp.linalg.norm(w)), state.params)
    dyn_step = make_train_step_with_dynamic_hparams(spec, step_fn, reset_fn, cfg, auto_reset=True)
    dyn_hp = make_dynamic_ppo_hparams(learning_rate=5e-3, clip_eps=0.15, ent_coef=0.005)
    next_state, metrics = dyn_step(jax.random.key(32), state, None, dyn_hp)
    assert all(bool(jnp.all(jnp.isfinite(v))) for v in metrics.values())
    next_norms = jax.tree.map(lambda w: float(jnp.linalg.norm(w)), next_state.params)
    for is_hb, r0, r1 in zip(
        jax.tree.leaves(_hyperball_param_mask(next_state.params)),
        jax.tree.leaves(init_state_norms),
        jax.tree.leaves(next_norms),
        strict=True,
    ):
        if bool(is_hb):
            np.testing.assert_allclose(r1, r0, rtol=1e-5, atol=1e-5)

    # Checkpoint save + full resume restores opt_state cleanly.
    ckpt_dir = save_core_checkpoint(
        tmp_path / f"ckpt_{optimizer_mode}",
        next_state,
        level="level0",
        obs_dim=obs_dim,
        action_dim=4,
        config=cfg,
        step=1,
        prng_key=jax.random.key(33),
    )
    tmpl = init_train_state(jax.random.key(34), spec, reset_fn, None, cfg)
    loaded = load_core_checkpoint(ckpt_dir, tmpl)
    assert loaded.step == 1
    assert all(bool(jnp.all(jnp.isfinite(x))) for x in jax.tree.leaves(loaded.train_state.opt_state))


def test_polar_express_orthogonalize_shapes_and_zero() -> None:
    for shape in ((16, 16), (32, 12), (12, 32)):
        g = jax.random.normal(jax.random.key(shape[0] + shape[1]), shape, dtype=jnp.float32)
        ortho = polar_express_orthogonalize(g)
        assert ortho.shape == shape
        assert bool(jnp.all(jnp.isfinite(ortho)))
        gram = (ortho @ ortho.T) if shape[0] <= shape[1] else (ortho.T @ ortho)
        eye = jnp.eye(min(shape), dtype=jnp.float32)
        np.testing.assert_allclose(np.asarray(gram), np.asarray(eye), atol=5e-2)

    zeros = jnp.zeros((8, 12), dtype=jnp.float32)
    ortho_zero = polar_express_orthogonalize(zeros)
    np.testing.assert_array_equal(np.asarray(ortho_zero), np.zeros((8, 12), dtype=np.float32))


def test_mup_width_scaling_logit_std_lr_tree_and_checkpoint(tmp_path: Path) -> None:
    obs_dim = 20
    obs = jax.random.normal(jax.random.key(40), (128, obs_dim), dtype=jnp.float32)

    stds: dict[int, float] = {}
    for width in (64, 256):
        spec, _, _ = _make_dummy_env(obs_dim=obs_dim, action_dim=8, batch_size=128)
        cfg = TrainerConfig(
            horizon=8,
            hidden_dim=width,
            num_minibatches=2,
            num_epochs=1,
            use_encoder_rmsnorm_silu=True,
            mup_base_width=64,
        )
        model = RecurrentActorCritic.from_spec(spec, cfg)
        params = model.init_params(jax.random.key(41))
        enc = model.encode(params, obs)
        _, feat = model.gru_step(params.gru, init_gru_carry(128, width, jnp.float32), enc, jnp.zeros((128,), jnp.bool_))
        pi_raw = model._pi_raw(params, feat)
        stds[width] = float(jnp.std(pi_raw))

    # O(1) readout logit std across 4x width scaling (64 -> 256).
    ratio = stds[256] / max(stds[64], 1e-8)
    assert 0.5 <= ratio <= 2.0, f"Expected O(1) pi_raw std ratio across 64->256, got {stds} (ratio={ratio:.3f})"

    # Verify per-leaf μP LR multipliers.
    spec128, reset128, _ = _make_dummy_env(obs_dim=24, action_dim=4, batch_size=2)
    cfg128 = TrainerConfig(
        horizon=8,
        hidden_dim=128,
        num_minibatches=2,
        num_epochs=1,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=True,
        mup_base_width=64,
        optimizer_mode="muonh",
    )
    model128 = RecurrentActorCritic.from_spec(spec128, cfg128)
    p128 = model128.init_params(jax.random.key(42))
    scales = _mup_lr_scale_tree(p128, hidden_dim=128, mup_base_width=64)
    assert float(scales.enc_w1) == 1.0
    assert float(scales.enc_b1) == 1.0
    assert float(scales.enc_w2) == pytest.approx(0.5)
    assert float(scales.pi_w) == pytest.approx(0.5)
    assert float(scales.v_w) == pytest.approx(0.5)
    assert float(scales.pi_b) == 1.0
    assert float(scales.v_b) == 1.0
    assert scales.enemy_attn is not None
    assert float(scales.enemy_attn.q_w) == pytest.approx(0.5)
    assert float(scales.enemy_attn.gate_w) == 1.0

    # Checkpoint save -> load_core_policy -> eval_frozen_policy_single preserves exact μP readout scale.
    state128 = init_train_state(jax.random.key(43), spec128, reset128, None, cfg128)
    ckpt_dir = save_core_checkpoint(
        tmp_path / "ckpt_mup",
        state128,
        level="level0",
        obs_dim=24,
        action_dim=4,
        config=cfg128,
        step=2,
        prng_key=jax.random.key(44),
    )
    loaded_pol = load_core_policy(ckpt_dir)
    assert mup_base_width_from_meta(loaded_pol.meta) == 64
    assert loaded_pol.meta["required_features"] == ["mup_base_width", "use_enemy_qk_norm_gate"]
    obs2 = jax.random.normal(jax.random.key(45), (2, 24), dtype=jnp.float32)
    h0 = init_gru_carry(2, 128, jnp.float32)
    done0 = jnp.zeros((2,), dtype=jnp.bool_)
    act_pol, _, pi_raw_pol = loaded_pol.act_fn(obs2, h0, prev_done=done0, deterministic=True)
    act_frozen, _ = eval_frozen_policy_single(loaded_pol, obs2, h0, done0)

    enc_ref = model128.encode(state128.params, model128._norm_obs(obs2, state128.obs_stats))
    _, feat_ref = model128.gru_step(state128.params.gru, h0, enc_ref, done0)
    pi_ref = model128._pi_raw(state128.params, feat_ref)
    np.testing.assert_allclose(np.asarray(pi_raw_pol), np.asarray(pi_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(act_pol), np.asarray(act_frozen), atol=1e-5)


def test_core_train_config_and_cli_flags() -> None:
    cfg = CoreTrainConfig(
        optimizer_mode="muonh",
        use_enemy_qk_norm_gate=True,
        use_encoder_rmsnorm_silu=True,
        mup_base_width=64,
    )
    rl_cfg = cfg.to_rl_trainer_config(level="level0")
    assert rl_cfg.optimizer_mode == "muonh"
    assert rl_cfg.use_enemy_qk_norm_gate is True
    assert rl_cfg.use_encoder_rmsnorm_silu is True
    assert rl_cfg.mup_base_width == 64

    # Verify CLI parsers in train_l0, train_l1, train_l2 accept the new flags cleanly.
    train_dir = str(Path(__file__).resolve().parents[2] / "scripts" / "train")
    if train_dir not in sys.path:
        sys.path.insert(0, train_dir)
    train_l0 = importlib.import_module("train_l0")
    train_l1 = importlib.import_module("train_l1")
    train_l2 = importlib.import_module("train_l2")

    common_flags = [
        "--maps-dir",
        "/tmp/maps",
        "--out-dir",
        "/tmp/out",
        "--optimizer-mode",
        "muonh",
        "--use-enemy-qk-norm-gate",
        "--use-encoder-rmsnorm-silu",
        "--mup-base-width",
        "64",
    ]
    for mod, extra in (
        (train_l0, []),
        (train_l1, ["--l0-checkpoint", "/tmp/l0"]),
        (train_l2, []),
    ):
        args = mod.build_parser().parse_args(common_flags + extra)
        plan = mod.build_plan(args)
        assert plan["hyperparams"]["optimizer_mode"] == "muonh"
        assert plan["hyperparams"]["use_enemy_qk_norm_gate"] is True
        assert plan["hyperparams"]["use_encoder_rmsnorm_silu"] is True
        assert plan["hyperparams"]["mup_base_width"] == 64


def test_pfsp_opponent_actions_match_mup_and_arch_flags() -> None:
    obs_dim = 24
    spec, reset_fn, _ = _make_dummy_env(obs_dim=obs_dim, action_dim=FLAT_ACTION_DIM, batch_size=2)
    cfg = TrainerConfig(
        horizon=8,
        hidden_dim=256,
        num_minibatches=2,
        num_epochs=1,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=True,
        use_encoder_rmsnorm_silu=True,
        mup_base_width=64,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    state = init_train_state(jax.random.key(60), spec, reset_fn, None, cfg)
    # Give pi_w larger weights so skipping mup_readout_scale (0.25) would visibly shift tanh outputs.
    params = state.params._replace(pi_w=state.params.pi_w * jnp.float32(10.0))

    obs_all = jax.random.normal(jax.random.key(61), (2, 3, obs_dim), dtype=jnp.float32)
    obs_all = obs_all.at[:, :, 8::4].set(1.0)
    opp_hidden = jnp.zeros((2, 3, 256), dtype=jnp.float32)
    pfsp_act, pfsp_h = _eval_pfsp_opponent_actions(model, params, state.obs_stats, opp_hidden, obs_all)

    # Compare agent 0 directly against RecurrentActorCritic._pi_raw.
    obs0 = obs_all[:, 0, :]
    normed0 = model._norm_obs(obs0, state.obs_stats)
    enc0 = model.encode(params, normed0)
    h0_ref, feat0 = model.gru_step(params.gru, opp_hidden[:, 0, :], enc0, jnp.zeros((2,), dtype=jnp.bool_))
    act0_ref = tanh_gaussian_mode(model._pi_raw(params, feat0))
    act0_unscaled = tanh_gaussian_mode(feat0 @ params.pi_w + params.pi_b)

    np.testing.assert_allclose(np.asarray(pfsp_act[:, 0, :]), np.asarray(act0_ref), atol=1e-5)
    np.testing.assert_allclose(np.asarray(pfsp_h[:, 0, :]), np.asarray(h0_ref), atol=1e-5)
    assert float(jnp.max(jnp.abs(act0_ref - act0_unscaled))) > 1e-2


def test_resume_checkpoint_rejects_arch_mismatch(tmp_path: Path) -> None:
    obs_dim = 24
    spec, reset_fn, _ = _make_dummy_env(obs_dim=obs_dim, action_dim=4, batch_size=2)
    base_cfg = TrainerConfig(
        horizon=8,
        hidden_dim=32,
        num_minibatches=2,
        num_epochs=1,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=True,
        use_encoder_rmsnorm_silu=True,
        mup_base_width=16,
    )
    state = init_train_state(jax.random.key(70), spec, reset_fn, None, base_cfg)
    ckpt_dir = save_core_checkpoint(
        tmp_path / "ckpt_arch_guard",
        state,
        level="level0",
        obs_dim=obs_dim,
        action_dim=4,
        config=base_cfg,
        step=1,
        prng_key=jax.random.key(71),
    )

    # Matching config loads cleanly.
    tmpl_ok = init_train_state(jax.random.key(72), spec, reset_fn, None, base_cfg)
    loaded = load_core_checkpoint(ckpt_dir, tmpl_ok, expected_config=base_cfg)
    assert loaded.step == 1

    # Each architecture flag mismatch raises a clear ValueError.
    for bad_cfg, field_name in (
        (
            TrainerConfig(
                horizon=8,
                hidden_dim=32,
                num_minibatches=2,
                num_epochs=1,
                enemy_set_k=4,
                enemy_slot_dim=4,
                use_enemy_qk_norm_gate=False,
                use_encoder_rmsnorm_silu=True,
                mup_base_width=16,
            ),
            "use_enemy_qk_norm_gate",
        ),
        (
            TrainerConfig(
                horizon=8,
                hidden_dim=32,
                num_minibatches=2,
                num_epochs=1,
                enemy_set_k=4,
                enemy_slot_dim=4,
                use_enemy_qk_norm_gate=True,
                use_encoder_rmsnorm_silu=False,
                mup_base_width=16,
            ),
            "use_encoder_rmsnorm_silu",
        ),
        (
            TrainerConfig(
                horizon=8,
                hidden_dim=32,
                num_minibatches=2,
                num_epochs=1,
                enemy_set_k=4,
                enemy_slot_dim=4,
                use_enemy_qk_norm_gate=True,
                use_encoder_rmsnorm_silu=True,
                mup_base_width=None,
            ),
            "mup_base_width",
        ),
    ):
        bad_tmpl = init_train_state(jax.random.key(73), spec, reset_fn, None, bad_cfg)
        with pytest.raises(ValueError, match=field_name):
            load_core_checkpoint(ckpt_dir, bad_tmpl, expected_config=bad_cfg)


def test_checkpoint_schema_version_v2_and_legacy_v1_compat(tmp_path: Path) -> None:
    obs_dim = 24
    spec, reset_fn, _ = _make_dummy_env(obs_dim=obs_dim, action_dim=4, batch_size=2)
    cfg = TrainerConfig(
        horizon=8,
        hidden_dim=16,
        num_minibatches=2,
        num_epochs=1,
        enemy_set_k=4,
        enemy_slot_dim=4,
        use_enemy_qk_norm_gate=False,
    )
    state = init_train_state(jax.random.key(80), spec, reset_fn, None, cfg)
    ckpt_dir = save_core_checkpoint(
        tmp_path / "ckpt_v2",
        state,
        level="level0",
        obs_dim=obs_dim,
        action_dim=4,
        config=cfg,
        step=2,
        prng_key=jax.random.key(81),
    )
    meta_path = ckpt_dir / META_NAME
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    assert meta["schema_version"] == CHECKPOINT_SCHEMA_VERSION == 2
    attn_fields = meta["trees"]["params"]["fields"]["enemy_attn"]["fields"]
    assert "gate_w" not in attn_fields
    assert "gate_b" not in attn_fields

    # Legacy schema_version=1 checkpoints still load cleanly.
    meta["schema_version"] = 1
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pol_v1 = load_core_policy(ckpt_dir)
    assert pol_v1.params.enemy_attn is not None
    assert pol_v1.params.enemy_attn.gate_w is None
    assert pol_v1.params.enemy_attn.gate_b is None

    # Unsupported future schema_version raises ValueError.
    meta["schema_version"] = 99
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="schema_version"):
        load_core_policy(ckpt_dir)
