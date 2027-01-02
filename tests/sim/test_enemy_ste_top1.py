"""Focused unit tests for Straight-Through Top-1 primary + soft context enemy-slot attention."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.build import core_policy
from mapgen.sim.core.adapters import FLAT_ACTION_DIM
from mapgen.sim.core.checkpoint import (
    enemy_ste_top1_from_meta,
    load_core_checkpoint,
    load_core_policy,
    save_core_checkpoint,
)
from mapgen.sim.core.step import ENEMY_SET_K, ENEMY_SLOT_DIM
from mapgen.sim.core.train_runner_config import (
    CoreTrainConfig,
    _build_checkpoint_extra_meta,
    _build_run_info,
    default_training_map_spec,
)
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_trainer_core import (
    ENEMY_ATTN_HEADS,
    EnemyAttentionParams,
    RecurrentActorCritic,
    RecurrentPolicyState,
    RolloutCarry,
    TrainerConfig,
    TrainState,
    encode_enemy_set,
)


def _dummy_ac_and_params(
    *,
    obs_dim: int = 32 + ENEMY_SET_K * ENEMY_SLOT_DIM,
    action_dim: int = FLAT_ACTION_DIM,
    use_enemy_ste_top1: bool = False,
) -> tuple[RecurrentActorCritic, Any]:
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=2,
        num_agents=1,
        max_episode_steps=8,
    )
    cfg = TrainerConfig(
        horizon=4,
        hidden_dim=16,
        num_minibatches=1,
        num_epochs=1,
        enemy_set_k=ENEMY_SET_K,
        enemy_slot_dim=ENEMY_SLOT_DIM,
        enemy_set_start=32,
        use_enemy_ste_top1=use_enemy_ste_top1,
    )
    ac = RecurrentActorCritic.from_spec(spec, cfg)
    params = ac.init_params(jax.random.PRNGKey(11))
    return ac, params


def _make_head_isolated_attn(
    hidden_dim: int = 8,
    slot_dim: int = ENEMY_SLOT_DIM,
    d_head: int = 4,
) -> EnemyAttentionParams:
    """Build 2-head attention params with identity out_w so Head 0 and Head 1 outputs stay disjoint."""
    attn_dim = ENEMY_ATTN_HEADS * d_head
    k1, k2, k3 = jax.random.split(jax.random.PRNGKey(42), 3)
    return EnemyAttentionParams(
        q_w=jax.random.normal(k1, (hidden_dim, attn_dim), dtype=jnp.float32) * 0.5,
        q_b=jnp.zeros((attn_dim,), dtype=jnp.float32),
        k_w=jax.random.normal(k2, (slot_dim, attn_dim), dtype=jnp.float32) * 0.5,
        k_b=jnp.zeros((attn_dim,), dtype=jnp.float32),
        v_w=jax.random.normal(k3, (slot_dim, attn_dim), dtype=jnp.float32) * 0.3,
        v_b=jnp.zeros((attn_dim,), dtype=jnp.float32),
        out_w=jnp.eye(attn_dim, dtype=jnp.float32),
        out_b=jnp.zeros((attn_dim,), dtype=jnp.float32),
    )


def test_ste_top1_head0_commits_exact_argmax_and_passes_qk_gradients() -> None:
    """With 2 visible enemies, Head 0 matches the exact argmax enemy value while Q/K grads stay finite and non-zero."""
    d_head = 4
    attn = _make_head_isolated_attn(hidden_dim=8, slot_dim=ENEMY_SLOT_DIM, d_head=d_head)
    self_embed = jax.random.normal(jax.random.PRNGKey(3), (2, 8), dtype=jnp.float32)

    slot_a = jnp.asarray([1.0, 0.9, 0.25, 0.05, 0.3, 0.15, -0.02, 0.0, 0.8, 1.0, 0.5, 0.4, 0.3, 0.6], dtype=jnp.float32)
    slot_b = jnp.asarray(
        [1.0, 0.85, -0.25, -0.03, 0.4, -0.15, 0.03, 0.5, -0.4, 1.0, 0.3, 0.2, 0.7, 0.5], dtype=jnp.float32
    )
    slots = jnp.zeros((2, ENEMY_SET_K, ENEMY_SLOT_DIM), dtype=jnp.float32)
    slots = slots.at[0, 1].set(slot_a).at[0, 4].set(slot_b)
    slots = slots.at[1, 0].set(slot_b).at[1, 5].set(slot_a)

    # Determine the true argmax slot for Head 0 directly from Q*K^T / sqrt(d_head).
    q = (self_embed @ attn.q_w + attn.q_b).reshape((2, ENEMY_ATTN_HEADS, d_head))
    k = (slots @ attn.k_w + attn.k_b).reshape((2, ENEMY_SET_K, ENEMY_ATTN_HEADS, d_head))
    v = (slots @ attn.v_w + attn.v_b).reshape((2, ENEMY_SET_K, ENEMY_ATTN_HEADS, d_head))
    present = slots[..., 0] > 0.5
    scores_0 = jnp.einsum("bd,bkd->bk", q[:, 0, :], k[:, :, 0, :]) / jnp.float32(np.sqrt(d_head))
    masked_scores_0 = jnp.where(present, scores_0, jnp.float32(-1e9))
    argmax_idx = jnp.argmax(masked_scores_0, axis=-1)

    out_ste = encode_enemy_set(attn, self_embed, slots, use_enemy_ste_top1=True)
    out_soft = encode_enemy_set(attn, self_embed, slots, use_enemy_ste_top1=False)

    # Head 0 forward output equals tanh(v[argmax_idx, head=0]) with zero blending from the second enemy.
    expected_head0 = jnp.tanh(v[jnp.arange(2), argmax_idx, 0, :])
    np.testing.assert_allclose(np.asarray(out_ste[:, :d_head]), np.asarray(expected_head0), atol=1e-6)
    # Head 0 differs from soft attention because soft blends both enemies.
    assert float(jnp.max(jnp.abs(out_ste[:, :d_head] - out_soft[:, :d_head]))) > 1e-3
    # Head 1 remains bit-identical to standard soft attention.
    np.testing.assert_array_equal(np.asarray(out_ste[:, d_head:]), np.asarray(out_soft[:, d_head:]))

    # Permutation invariance still holds with STE top-1 enabled.
    perm = jnp.asarray([4, 7, 2, 0, 1, 5, 6, 3], dtype=jnp.int32)
    out_ste_perm = encode_enemy_set(attn, self_embed, slots[:, perm, :], use_enemy_ste_top1=True)
    np.testing.assert_allclose(np.asarray(out_ste), np.asarray(out_ste_perm), atol=1e-6)

    # Gradients through a Head-0-only loss must flow smoothly through w_soft into Q and K.
    def head0_loss(a: EnemyAttentionParams) -> jax.Array:
        y = encode_enemy_set(a, self_embed, slots, use_enemy_ste_top1=True)
        return jnp.sum(jnp.square(y[:, :d_head]))

    grads = jax.grad(head0_loss)(attn)
    for name, g in (("q_w", grads.q_w), ("q_b", grads.q_b), ("k_w", grads.k_w)):
        assert bool(jnp.all(jnp.isfinite(g))), f"non-finite gradient in {name}"
        assert float(jnp.linalg.norm(g)) > 1e-6, f"zero gradient in {name}"
    assert bool(jnp.all(jnp.isfinite(grads.k_b)))


def test_ste_top1_zero_visible_enemies_exact_zero_no_nan() -> None:
    """With 0 visible enemies, STE top-1 outputs exact 0.0 and produces finite gradients."""
    attn = _make_head_isolated_attn()
    self_embed = jax.random.normal(jax.random.PRNGKey(9), (3, 8), dtype=jnp.float32)
    empty_slots = jnp.zeros((3, ENEMY_SET_K, ENEMY_SLOT_DIM), dtype=jnp.float32)

    out = encode_enemy_set(attn, self_embed, empty_slots, use_enemy_ste_top1=True)
    np.testing.assert_array_equal(np.asarray(out), np.zeros_like(np.asarray(out)))

    grads = jax.grad(lambda a: jnp.sum(encode_enemy_set(a, self_embed, empty_slots, use_enemy_ste_top1=True)))(attn)
    for leaf in jax.tree_util.tree_leaves(grads):
        assert bool(jnp.all(jnp.isfinite(leaf)))


def test_ste_top1_false_default_bit_identical() -> None:
    """use_enemy_ste_top1=False (default) is 100% bit-identical to omitting the flag."""
    _, params = _dummy_ac_and_params(use_enemy_ste_top1=False)
    assert params.enemy_attn is not None
    self_embed = jax.random.normal(jax.random.PRNGKey(13), (4, 16), dtype=jnp.float32)
    slots = jax.random.normal(jax.random.PRNGKey(14), (4, ENEMY_SET_K, ENEMY_SLOT_DIM), dtype=jnp.float32)
    slots = slots.at[:, :2, 0].set(1.0).at[:, 2:, 0].set(0.0)

    out_default = encode_enemy_set(params.enemy_attn, self_embed, slots)
    out_false = encode_enemy_set(params.enemy_attn, self_embed, slots, use_enemy_ste_top1=False)
    np.testing.assert_array_equal(np.asarray(out_default), np.asarray(out_false))


def test_ste_top1_checkpoint_config_and_cli_roundtrip(tmp_path: Path) -> None:
    """use_enemy_ste_top1 propagates through config, checkpoints, load_core_policy, and train_l0 CLI."""
    assert core_policy.NETWORK_OPTIONS.get("use_enemy_ste_top1") == "enemy_ste_top1_from_meta"

    cfg_default = CoreTrainConfig()
    assert cfg_default.use_enemy_ste_top1 is False
    assert cfg_default.to_rl_trainer_config(level="level0").use_enemy_ste_top1 is False

    cfg_ste = CoreTrainConfig(use_enemy_ste_top1=True)
    assert cfg_ste.to_rl_trainer_config(level="level0").use_enemy_ste_top1 is True

    map_spec = default_training_map_spec()
    extra = _build_checkpoint_extra_meta(
        [map_spec],
        stride=1,
        max_ticks=64,
        level="level0",
        cfg=cfg_ste,
    )
    assert extra["use_enemy_ste_top1"] is True
    run_info = _build_run_info(
        "level0",
        [map_spec],
        cfg_ste,
        stride=1,
        map_digest="abc",
        map_digests={map_spec.map_name: "abc"},
        resolved_npc=None,
    )
    assert run_info["use_enemy_ste_top1"] is True

    obs_dim = 32 + ENEMY_SET_K * ENEMY_SLOT_DIM
    ac, params = _dummy_ac_and_params(obs_dim=obs_dim, use_enemy_ste_top1=True)
    obs_stats = init_running_stats((obs_dim,))
    carry = RolloutCarry(
        env_state=jnp.zeros((1,), dtype=jnp.float32),
        obs=jnp.zeros((1, obs_dim), dtype=jnp.float32),
        policy_state=RecurrentPolicyState(
            hidden=jnp.zeros((1, 16), dtype=jnp.float32),
            prev_done=jnp.zeros((1,), dtype=jnp.bool_),
        ),
    )
    ts = TrainState(
        params=params,
        opt_state=(),
        obs_stats=obs_stats,
        popart_state=init_popart(),
        carry=carry,
        step=jnp.int32(7),
    )
    ckpt_dir = tmp_path / "ckpt_ste_top1"
    save_core_checkpoint(
        ckpt_dir,
        ts,
        level="level0",
        obs_dim=obs_dim,
        action_dim=FLAT_ACTION_DIM,
        config=ac.config,
        step=7,
        prng_key=jax.random.PRNGKey(0),
        extra_meta={"use_enemy_ste_top1": True},
    )
    loaded_pol = load_core_policy(ckpt_dir)
    assert enemy_ste_top1_from_meta(loaded_pol.meta) is True
    assert "use_enemy_ste_top1" in loaded_pol.meta["required_features"]

    # Loaded policy act_fn matches RecurrentActorCritic forward pass bit-for-bit.
    test_obs = jnp.zeros((2, obs_dim), dtype=jnp.float32)
    test_obs = test_obs.at[:, :32].set(0.2)
    test_obs = test_obs.at[:, 32].set(1.0).at[:, 32 + 5].set(0.15).at[:, 32 + 6].set(-0.04)
    test_obs = test_obs.at[:, 32 + ENEMY_SLOT_DIM].set(1.0).at[:, 32 + ENEMY_SLOT_DIM + 5].set(-0.15)
    act_loaded, _, _ = loaded_pol.act_fn(test_obs, deterministic=True)
    normed = ac._norm_obs(test_obs, obs_stats)
    enc = ac.encode(params, normed)
    _, feat = ac.gru_step(params.gru, jnp.zeros((2, 16), dtype=jnp.float32), enc, jnp.zeros((2,), dtype=jnp.bool_))
    expected_act = jnp.tanh(ac._pi_raw(params, feat))
    np.testing.assert_array_equal(np.asarray(act_loaded), np.asarray(expected_act))

    # Resuming with mismatched use_enemy_ste_top1=False must fail fast.
    with pytest.raises(ValueError, match="use_enemy_ste_top1"):
        load_core_checkpoint(ckpt_dir, ts, expected_config=CoreTrainConfig(use_enemy_ste_top1=False))

    # Verify train_l0.py CLI parser exposes --use-enemy-ste-top1 with default=False.
    root = Path(__file__).resolve().parents[2]
    script_path = root / "scripts" / "train" / "train_l0.py"
    spec = importlib.util.spec_from_file_location("train_l0_cli_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    parser = mod.build_parser()
    base_argv = ["--maps-dir", str(tmp_path), "--out-dir", str(tmp_path)]
    defaults = parser.parse_args(base_argv)
    assert defaults.use_enemy_ste_top1 is False
    parsed = parser.parse_args([*base_argv, "--use-enemy-ste-top1"])
    assert parsed.use_enemy_ste_top1 is True
