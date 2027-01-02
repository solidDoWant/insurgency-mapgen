"""Targeted unit tests for L1/L2 speedup PR 1:

1. ``fused_gru_step`` and ``bf16`` parity in frozen/rollout inference.
2. Flat ``(B*K, D)`` ``eval_frozen_policy_per_agent`` parity with per-agent evaluation.
3. L2 frozen-L1 inner-tick phase-lock eliminating auto-reset stride phase desync.
4. Persistent multi-pass ``StagedEnvParamsCache`` reuse (with ``nav_progress_scale`` refresh)
   and pre-loaded lower policy reuse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mapgen.sim.core.hierarchy_l2 as l2_mod
import mapgen.sim.core.train_runner_config as cfg_mod
import mapgen.sim.core.train_runner_loop as loop_mod
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.explosives import NUM_L1_UTILITY_CHOICES
from mapgen.sim.core.hierarchy_directives import (
    L1_ACTION_DIM,
    empty_bot_order,
    empty_l1_directive,
)
from mapgen.sim.core.hierarchy_frozen import (
    _eval_frozen_forward,
    eval_frozen_policy_per_agent,
    eval_frozen_policy_single,
)
from mapgen.sim.core.hierarchy_l1 import _HierStrideCarry
from mapgen.sim.core.hierarchy_l2 import (
    _CommanderEnvCtx,
    _step_commander_l1_directive_and_obs,
)
from mapgen.sim.core.map_bridge import compute_common_map_pad_target
from mapgen.sim.core.step import OBS_LAYOUT_VERSION, sim_reset
from mapgen.sim.core.train_runner import (
    CoreTrainConfig,
    StagedEnvParamsCache,
    default_training_map_spec,
)
from mapgen.sim.core.train_runner_config import _load_lower_policies
from mapgen.sim.core.train_runner_loop import _stage_active_env_params
from mapgen.sim.env_contract import ArraySpec, EnvSpec
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_rnn import GRUCellBlock
from mapgen.sim.rl_trainer_core import (
    ActionDistMode,
    RecurrentActorCritic,
    RecurrentPolicyState,
    TrainerConfig,
    encode_actor_critic_obs,
    normalize_actor_critic_obs,
)


def _make_synthetic_policy(
    *,
    obs_dim: int = 32,
    hidden_dim: int = 16,
    action_dim: int = 14,
    action_dist: ActionDistMode = "hybrid_bernoulli",
    binary_action_indices: tuple[int, ...] = (6, 7),
    categorical_action_slices: tuple[tuple[int, int], ...] = ((10, 14),),
    seed: int = 0,
) -> tuple[LoadedCorePolicy, RecurrentActorCritic]:
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=4,
        num_agents=1,
        max_episode_steps=100,
    )
    cfg = TrainerConfig(
        hidden_dim=hidden_dim,
        action_dist=action_dist,
        binary_action_indices=binary_action_indices if action_dist == "hybrid_bernoulli" else (),
        categorical_action_slices=categorical_action_slices if action_dist == "hybrid_bernoulli" else (),
        use_obs_norm=True,
    )
    model = RecurrentActorCritic.from_spec(spec, cfg)
    params = model.init_params(jax.random.key(seed))
    obs_norm = init_running_stats((obs_dim,))
    meta: dict[str, Any] = {
        "obs_dim": obs_dim,
        "action_dim": action_dim,
        "obs_layout_version": OBS_LAYOUT_VERSION,
        "config": {
            "use_obs_norm": True,
            "obs_clip": 10.0,
            "action_dist": action_dist,
            "binary_action_indices": list(cfg.binary_action_indices),
            "categorical_action_slices": [list(s) for s in cfg.categorical_action_slices],
        },
    }

    def _dummy_act_fn(*_a: Any, **_kw: Any) -> tuple[jax.Array, jax.Array, jax.Array]:
        z = jnp.zeros((1,), dtype=jnp.float32)
        return z, z, z

    return (
        LoadedCorePolicy(
            params=params,
            obs_norm=obs_norm,
            popart_state=init_popart(),
            meta=meta,
            act_fn=_dummy_act_fn,
        ),
        model,
    )


def test_eval_frozen_forward_fused_gru_and_bf16_parity() -> None:
    """_eval_frozen_forward with fused_gru_step matches reference GRUCellBlock in fp32 and stays close in bf16."""
    policy, _ = _make_synthetic_policy(obs_dim=28, hidden_dim=16, action_dim=14, action_dist="tanh_gaussian")
    key = jax.random.key(7)
    k_obs, k_h = jax.random.split(key)
    obs = jax.random.normal(k_obs, (5, 28), dtype=jnp.float32)
    hidden = jax.random.normal(k_h, (5, 16), dtype=jnp.float32)
    done = jnp.array([False, True, False, False, True], dtype=jnp.bool_)

    # Reference unfused GRUCellBlock forward pass.
    normed = normalize_actor_critic_obs(obs, policy.obs_norm, use_obs_norm=True, obs_clip=10.0, obs_min_std=0.0)
    enc = encode_actor_critic_obs(policy.params, normed)
    ref_h, ref_feat = cast(
        tuple[jax.Array, jax.Array], GRUCellBlock(hidden_size=16).apply(policy.params.gru, hidden, enc, done)
    )
    ref_act = jnp.tanh(ref_feat @ policy.params.pi_w + policy.params.pi_b)

    act_fp32, h_fp32 = _eval_frozen_forward(policy, obs, hidden, done, use_bf16=False)
    np.testing.assert_allclose(np.asarray(act_fp32), np.asarray(ref_act), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(np.asarray(h_fp32), np.asarray(ref_h), rtol=1e-5, atol=1e-5)

    act_bf16, h_bf16 = _eval_frozen_forward(policy, obs, hidden, done, use_bf16=True)
    assert act_bf16.dtype == jnp.float32
    assert h_bf16.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(act_bf16)))
    assert bool(jnp.all(jnp.isfinite(h_bf16)))
    np.testing.assert_allclose(np.asarray(act_bf16), np.asarray(act_fp32), rtol=5e-2, atol=5e-2)
    np.testing.assert_allclose(np.asarray(h_bf16), np.asarray(h_fp32), rtol=5e-2, atol=5e-2)


def test_recurrent_actor_critic_step_and_value_bf16_parity() -> None:
    """RecurrentActorCritic.step and predict_value run encoder+GRU in bf16 while keeping outputs fp32."""
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(24,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(6,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=4,
        num_agents=1,
        max_episode_steps=100,
    )
    cfg_fp32 = TrainerConfig(hidden_dim=16, use_bf16=False)
    cfg_bf16 = TrainerConfig(hidden_dim=16, use_bf16=True)
    model_fp32 = RecurrentActorCritic.from_spec(spec, cfg_fp32)
    model_bf16 = RecurrentActorCritic.from_spec(spec, cfg_bf16)

    params = model_fp32.init_params(jax.random.key(3))
    bundle = (params, init_running_stats((24,)), init_popart())
    obs = jax.random.normal(jax.random.key(4), (4, 24), dtype=jnp.float32)
    h0 = jax.random.normal(jax.random.key(5), (4, 16), dtype=jnp.float32)
    ps = RecurrentPolicyState(h0, jnp.array([False, True, False, False], dtype=jnp.bool_))

    act_32, ps_32, _aux_32 = model_fp32.step(jax.random.key(6), bundle, ps, obs)
    act_16, ps_16, aux_16 = model_bf16.step(jax.random.key(6), bundle, ps, obs)

    assert act_16.dtype == jnp.float32
    assert ps_16.hidden.dtype == jnp.float32
    assert aux_16["log_prob"].dtype == jnp.float32
    assert aux_16["value"].dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(act_16), np.asarray(act_32), rtol=5e-2, atol=5e-2)
    np.testing.assert_allclose(np.asarray(ps_16.hidden), np.asarray(ps_32.hidden), rtol=5e-2, atol=5e-2)

    val_32 = model_fp32.predict_value(bundle, h0, obs)
    val_16 = model_bf16.predict_value(bundle, h0, obs)
    assert val_16.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(val_16), np.asarray(val_32), rtol=5e-2, atol=5e-2)


def test_eval_frozen_policy_per_agent_flat_matches_single() -> None:
    """Flat (B*A, D) eval_frozen_policy_per_agent matches per-slot eval_frozen_policy_single."""
    base_obs_dim = 20
    suf_dim = 8
    policy, _ = _make_synthetic_policy(
        obs_dim=base_obs_dim + suf_dim,
        hidden_dim=16,
        action_dim=14,
        action_dist="hybrid_bernoulli",
        binary_action_indices=(6, 7),
        categorical_action_slices=((10, 14),),
        seed=11,
    )
    b_size, n_agents = 3, 5
    k1, k2, k3 = jax.random.split(jax.random.key(12), 3)
    obs_all = jax.random.normal(k1, (b_size, n_agents, base_obs_dim), dtype=jnp.float32)
    h_all = jax.random.normal(k2, (b_size, n_agents, 16), dtype=jnp.float32)
    suf_all = jax.random.normal(k3, (b_size, n_agents, suf_dim), dtype=jnp.float32)
    done = jnp.array([False, True, False], dtype=jnp.bool_)
    mask_all = jnp.ones((b_size, n_agents, 4), dtype=jnp.bool_).at[:, 1, 2].set(False)

    act_batch, h_batch = eval_frozen_policy_per_agent(
        policy,
        obs_all,
        h_all,
        done,
        suffix_all=suf_all,
        require_suffix=True,
        categorical_masks=(mask_all,),
        use_bf16=False,
    )
    assert act_batch.shape == (b_size, n_agents, 14)
    assert h_batch.shape == (b_size, n_agents, 16)

    for a in range(n_agents):
        act_a, h_a = eval_frozen_policy_single(
            policy,
            obs_all[:, a, :],
            h_all[:, a, :],
            done,
            suffix=suf_all[:, a, :],
            categorical_masks=(mask_all[:, a, :],),
            use_bf16=False,
        )
        np.testing.assert_allclose(np.asarray(act_batch[:, a, :]), np.asarray(act_a), rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(np.asarray(h_batch[:, a, :]), np.asarray(h_a), rtol=1e-5, atol=1e-5)


def test_l2_inner_tick_phase_lock_ignores_lane_tick_desync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase-locked inner_tick_idx gating fires frozen L1 only on inner_tick_idx % lower_stride == 0."""
    spec = default_training_map_spec(num_agents=4, num_rays=4)
    batch_size = 4
    num_agents = 4
    sim_state, _ = sim_reset(jax.random.key(0), spec.tables, spec.config, batch_size=batch_size, rules=spec.rules)
    # Desynchronize lane ticks across all 3 phases {0, 2, 4} mod 6 plus odd tick 1.
    desync_state = sim_state._replace(tick=jnp.array([0, 2, 4, 1], dtype=jnp.int32))
    sentinel_act = jnp.full((batch_size, num_agents, L1_ACTION_DIM), 7.0, dtype=jnp.float32)
    sentinel_h = jnp.full((batch_size, num_agents, 8), 3.0, dtype=jnp.float32)
    carry = _HierStrideCarry(
        state=desync_state,
        lower_hidden=sentinel_h,
        l0_hidden=jnp.zeros((batch_size, num_agents, 8), dtype=jnp.float32),
        last_lower_action=sentinel_act,
        active_directive=empty_l1_directive(batch_size, num_agents),
        final_obs=jnp.zeros((batch_size, 1), dtype=jnp.float32),
        reward=jnp.zeros((batch_size,), dtype=jnp.float32),
        terminated=jnp.zeros((batch_size,), dtype=jnp.bool_),
        truncated=jnp.zeros((batch_size,), dtype=jnp.bool_),
        done=jnp.zeros((batch_size,), dtype=jnp.bool_),
        stage_captured=jnp.zeros((batch_size,), dtype=jnp.bool_),
        kills=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        team_kills=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        deaths=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        damage_dealt=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        team_damage=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        blast_damage=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        cache_damage=jnp.zeros((batch_size,), dtype=jnp.float32),
    )

    dummy_policy, _ = _make_synthetic_policy(obs_dim=32, hidden_dim=8, action_dim=L1_ACTION_DIM)

    def _dummy_mask_fn(key: jax.Array, state: Any, tables: Any, config: Any) -> jax.Array:
        del key, state, tables, config
        return jnp.ones((batch_size, num_agents), dtype=jnp.bool_)

    ctx = _CommanderEnvCtx(
        config=spec.config,
        active_rules=spec.rules,
        resolved_batch=batch_size,
        resolved_max_ticks=600,
        decision_stride=10,
        num_agents=num_agents,
        controlled_agent=0,
        step_obs_dim=100,
        mask_fn=_dummy_mask_fn,
        npc_policy=None,
        lower_policy=dummy_policy,
        l0_policy=dummy_policy,
        throw_policy=None,
        min_defenders=1,
        max_defenders=2,
        lower_stride=6,
        lower_h_dim=8,
        l0_h_dim=8,
        ctrl_start=0,
        ctrl_stop=2,
        l0_use_l0_only_obs=True,
    )
    orders = empty_bot_order(batch_size, num_agents)

    def _stub_eval_l1(
        _ctx: Any,
        _pol: Any,
        *,
        st: Any,
        prev_h: jax.Array,
        done: jax.Array,
        orders: Any,
        params: Any,
        s0: int,
        s1: int,
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        del st, done, orders, params
        new_act = jnp.full((batch_size, num_agents, L1_ACTION_DIM), 99.0, dtype=jnp.float32)
        new_h = prev_h + jnp.float32(1.0)
        obs_ctrl = jnp.zeros((batch_size, s1 - s0, 100), dtype=jnp.float32)
        return new_act, new_h, obs_ctrl

    monkeypatch.setattr(l2_mod, "_eval_commander_l1_on_ctrl", _stub_eval_l1)
    monkeypatch.setattr(
        l2_mod,
        "build_obs_agents",
        lambda *_a, **kw: jnp.zeros(
            (batch_size, int(kw["stop_agent"]) - int(kw["start_agent"]), 100),
            dtype=jnp.float32,
        ),
    )
    monkeypatch.setattr(l2_mod, "slice_l0_obs", lambda obs, _caps: obs)

    fired_ticks: list[int] = []
    for t in range(10):
        next_act, next_h, _dir, _obs = _step_commander_l1_directive_and_obs(
            ctx,
            dummy_policy,
            carry,
            orders,
            spec.tables,
            s0=0,
            s1=2,
            inner_tick_idx=jnp.int32(t),
        )
        if bool(jnp.all(next_act == jnp.float32(99.0))):
            fired_ticks.append(t)
            np.testing.assert_allclose(np.asarray(next_h), np.asarray(sentinel_h + 1.0))
        else:
            np.testing.assert_allclose(np.asarray(next_act), np.asarray(sentinel_act))
            np.testing.assert_allclose(np.asarray(next_h), np.asarray(sentinel_h))

    # Even with desynced lane ticks [0, 2, 4, 1], frozen L1 fires ONLY on inner ticks 0 and 6 (2/10 = 20%).
    assert fired_ticks == [0, 6]
    assert NUM_L1_UTILITY_CHOICES > 0


def test_persistent_staged_cache_reuses_tables_and_refreshes_nav_scale(monkeypatch: pytest.MonkeyPatch) -> None:
    """StagedEnvParamsCache reuses padded tables across passes while refreshing mutable nav_progress_scale."""
    spec_a = default_training_map_spec(num_agents=4, num_rays=4)
    spec_b = spec_a._replace(map_name="map_b")
    specs = [spec_a, spec_b]
    pad_target = compute_common_map_pad_target(specs, unify_rules=True)
    dev = jax.devices()[0]

    orig_pad = loop_mod.pad_sim_static_tables
    pad_calls = {"count": 0}

    def _counting_pad(*args: Any, **kwargs: Any) -> Any:
        pad_calls["count"] += 1
        return orig_pad(*args, **kwargs)

    monkeypatch.setattr(loop_mod, "pad_sim_static_tables", _counting_pad)

    cache = StagedEnvParamsCache(dev, num_maps=2, pad_target=pad_target, force_enable=True)
    assert cache.enabled

    # Pass 1: nav_progress_scale = 0.0010 populates cache for map 0 and map 1.
    p1_specs = [s._replace(tables=s.tables._replace(nav_progress_scale=jnp.float32(0.0010))) for s in specs]
    t0_p1 = _stage_active_env_params(
        p1_specs,
        None,
        map_idx=0,
        prev_map_idx=None,
        map_rotate_every=10,
        default_dev=dev,
        pad_target=pad_target,
        staged_cache=cache.entries,
    )
    t1_p1 = _stage_active_env_params(
        p1_specs,
        None,
        map_idx=1,
        prev_map_idx=0,
        map_rotate_every=10,
        default_dev=dev,
        pad_target=pad_target,
        staged_cache=cache.entries,
    )
    assert pad_calls["count"] == 2
    assert float(t0_p1.nav_progress_scale) == pytest.approx(0.0010)
    assert float(t1_p1.nav_progress_scale) == pytest.approx(0.0010)

    # Pass 2: nav_progress_scale = 0.0005 hits cache with 0 pad calls and refreshes nav_progress_scale.
    p2_specs = [s._replace(tables=s.tables._replace(nav_progress_scale=jnp.float32(0.0005))) for s in specs]
    t0_p2 = _stage_active_env_params(
        p2_specs,
        None,
        map_idx=0,
        prev_map_idx=1,
        map_rotate_every=10,
        default_dev=dev,
        pad_target=pad_target,
        staged_cache=cache.entries,
    )
    assert pad_calls["count"] == 2
    assert float(t0_p2.nav_progress_scale) == pytest.approx(0.0005)
    assert t0_p2.walk_dist is t0_p1.walk_dist

    cache.clear()
    assert cache.entries == {}


def test_load_lower_policies_reuses_preloaded_objects(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """_load_lower_policies skips disk weight loading when preloaded_lower_policy/preloaded_l0_policy are passed."""
    ckpt_l1 = tmp_path / "l1"
    ckpt_l0 = tmp_path / "l0"
    ckpt_l1.mkdir()
    ckpt_l0.mkdir()
    (ckpt_l1 / "meta.json").write_text('{"schema_version": 2, "policy_version": 2}', encoding="utf-8")
    (ckpt_l0 / "meta.json").write_text('{"schema_version": 2, "policy_version": 2}', encoding="utf-8")
    (ckpt_l1 / "weights.npz").write_bytes(b"l1")
    (ckpt_l0 / "weights.npz").write_bytes(b"l0")

    pol_l1, _ = _make_synthetic_policy(obs_dim=16, hidden_dim=8, action_dim=14, seed=1)
    pol_l0, _ = _make_synthetic_policy(obs_dim=16, hidden_dim=8, action_dim=14, seed=2)

    def _fail_load(_path: Path) -> Any:
        raise AssertionError("load_core_policy should not be called when preloaded policy is provided")

    monkeypatch.setattr(cfg_mod, "load_core_policy", _fail_load)
    cfg = CoreTrainConfig(lower_checkpoint=ckpt_l1, l0_checkpoint=ckpt_l0)
    out_l1, dig_l1, out_l0, dig_l0 = _load_lower_policies(
        cfg,
        preloaded_lower_policy=pol_l1,
        preloaded_l0_policy=pol_l0,
    )
    assert out_l1 is pol_l1
    assert out_l0 is pol_l0
    assert isinstance(dig_l1, str)
    assert len(dig_l1) > 0
    assert isinstance(dig_l0, str)
    assert len(dig_l0) > 0
