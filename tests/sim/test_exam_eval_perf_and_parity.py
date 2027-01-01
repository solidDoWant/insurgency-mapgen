"""Performance, compilation-cache, and numerical-parity tests for core exam evaluators."""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    CoreTrainConfig,
    MapSpec,
    default_training_map_spec,
    evaluate_l0_combat_on_map,
    idle_sim_action,
    load_core_policy,
    train_level0_core,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.exams import CoreExamConfig, evaluate_policy_on_map, run_core_exam
from mapgen.sim.core.exams_eval import (
    _can_use_l0_only_obs,
    _eval_exam_rollout_jit,
    _eval_policy_step,
    _extract_policy_meta,
)
from mapgen.sim.core.exams_l0 import (
    _eval_l0_combat_rollout_jit,
    _eval_l0_obedience_rollout_jit,
    evaluate_l0_obedience_on_map,
)
from mapgen.sim.core.exams_metrics import _ExamBatchOut, _metrics_from_batch_out
from mapgen.sim.core.hierarchy import _align_lower_obs
from mapgen.sim.core.step import build_obs, build_obs_single, sim_reset, sim_step, slice_l0_obs
from mapgen.sim.rl_dist import hybrid_bernoulli_mode
from mapgen.sim.rl_rnn import GRUCellBlock
from mapgen.sim.rl_trainer_core import encode_actor_critic_obs, mup_readout_scale, normalize_actor_critic_obs


@pytest.fixture(scope="module")
def exam_map_4() -> MapSpec:
    return default_training_map_spec(num_agents=4, num_rays=8)


@pytest.fixture(scope="module")
def tiny_l0_checkpoint(tmp_path_factory: pytest.TempPathFactory, exam_map_4: MapSpec) -> Path:
    run_dir = tmp_path_factory.mktemp("exam_perf_l0") / "run"
    cfg = CoreTrainConfig(
        iterations=1,
        horizon=4,
        batch_size=2,
        num_minibatches=2,
        num_epochs=1,
        hidden_dim=16,
        max_ticks=32,
        seed=17,
        include_l1_directive=True,
    )
    train_level0_core([exam_map_4], run_dir, cfg)
    return run_dir / "checkpoints" / "latest"


def _perturb_policy(policy: LoadedCorePolicy, *, delta: float) -> LoadedCorePolicy:
    """Return a copy of ``policy`` with perturbed weights and obs_norm (same shapes/dtypes)."""
    new_params = jax.tree.map(
        lambda x: (x + jnp.asarray(delta, dtype=x.dtype)) if isinstance(x, jax.Array) else x,
        policy.params,
    )
    new_norm = policy.obs_norm._replace(
        mean=policy.obs_norm.mean + jnp.float32(delta),
        count=policy.obs_norm.count + jnp.float32(100.0),
    )
    return policy._replace(params=new_params, obs_norm=new_norm)


def _jit_cache_size(fn: Any) -> int:
    """Return the compiled executable count of a ``jax.jit``-wrapped function."""
    return int(fn._cache_size())


def test_build_obs_l0_only_bit_exact_with_slice(exam_map_4: MapSpec) -> None:
    """``build_obs(..., l0_only=True)`` must match ``slice_l0_obs(build_obs(...))`` bit-for-bit."""
    state, _ = sim_reset(
        jax.random.PRNGKey(0), exam_map_4.tables, exam_map_4.config, batch_size=3, rules=exam_map_4.rules
    )
    full = build_obs(state, exam_map_4.config, max_ticks=300, tables=exam_map_4.tables)
    l0_sliced = slice_l0_obs(full, exam_map_4.config.caps)
    l0_fast = build_obs(state, exam_map_4.config, max_ticks=300, tables=exam_map_4.tables, l0_only=True)
    np.testing.assert_array_equal(np.asarray(l0_fast), np.asarray(l0_sliced))

    single_fast = build_obs_single(
        state, exam_map_4.config, agent_idx=0, max_ticks=300, tables=exam_map_4.tables, l0_only=True
    )
    np.testing.assert_array_equal(np.asarray(single_fast), np.asarray(l0_sliced[:, 0, :]))


def test_sim_step_skip_obs_matches_state_and_info(exam_map_4: MapSpec) -> None:
    """``sim_step(..., skip_obs=True)`` must produce identical state, reward, done flags, and info."""
    state, _ = sim_reset(
        jax.random.PRNGKey(1), exam_map_4.tables, exam_map_4.config, batch_size=2, rules=exam_map_4.rules, skip_obs=True
    )
    action = idle_sim_action(2, exam_map_4.config.caps.agents)
    key = jax.random.PRNGKey(2)

    s_ref, out_ref = sim_step(
        key, state, action, exam_map_4.tables, exam_map_4.config, rules=exam_map_4.rules, max_ticks=64
    )
    s_fast, out_fast = sim_step(
        key, state, action, exam_map_4.tables, exam_map_4.config, rules=exam_map_4.rules, max_ticks=64, skip_obs=True
    )

    assert out_fast.obs.shape == (2, 0)
    assert out_fast.obs.dtype == jnp.float32
    for ref_leaf, fast_leaf in zip(jax.tree.leaves(s_ref), jax.tree.leaves(s_fast), strict=True):
        np.testing.assert_array_equal(np.asarray(fast_leaf), np.asarray(ref_leaf))
    np.testing.assert_array_equal(np.asarray(out_fast.reward), np.asarray(out_ref.reward))
    np.testing.assert_array_equal(np.asarray(out_fast.terminated), np.asarray(out_ref.terminated))
    np.testing.assert_array_equal(np.asarray(out_fast.truncated), np.asarray(out_ref.truncated))
    for k in out_ref.info:
        np.testing.assert_array_equal(np.asarray(out_fast.info[k]), np.asarray(out_ref.info[k]))


def test_eval_policy_step_fused_gru_matches_flax_gru(exam_map_4: MapSpec, tiny_l0_checkpoint: Path) -> None:
    """``_eval_policy_step`` using ``fused_gru_step`` must match Flax ``GRUCellBlock.apply`` numerically."""
    policy = load_core_policy(tiny_l0_checkpoint)
    p_meta = _extract_policy_meta(policy)
    assert _can_use_l0_only_obs(p_meta, None, exam_map_4.config.caps)

    state, _ = sim_reset(
        jax.random.PRNGKey(3), exam_map_4.tables, exam_map_4.config, batch_size=4, rules=exam_map_4.rules
    )
    obs = build_obs_single(state, exam_map_4.config, agent_idx=0, max_ticks=32, tables=exam_map_4.tables, l0_only=True)
    hidden = jax.random.normal(jax.random.PRNGKey(4), (4, p_meta.hidden_dim), dtype=jnp.float32)
    done = jnp.asarray([False, True, False, True], dtype=jnp.bool_)

    act_fast, h_fast = _eval_policy_step(
        policy.params, policy.obs_norm, obs, hidden, done_b=done, p_meta=p_meta, deterministic=True
    )

    flat_obs = _align_lower_obs(
        obs, p_meta.obs_dim, allow_pickup_pad=p_meta.allow_pickup_pad, obs_layout_version=p_meta.obs_layout_version
    )
    normed = normalize_actor_critic_obs(
        flat_obs,
        policy.obs_norm,
        use_obs_norm=p_meta.use_obs_norm,
        obs_clip=p_meta.obs_clip,
        obs_min_std=p_meta.obs_min_std,
        enemy_set_k=p_meta.enemy_set_k,
        enemy_slot_dim=p_meta.enemy_slot_dim,
        enemy_set_start=p_meta.enemy_set_start,
    )
    enc = encode_actor_critic_obs(
        policy.params,
        normed,
        enemy_set_k=p_meta.enemy_set_k,
        enemy_slot_dim=p_meta.enemy_slot_dim,
        enemy_set_start=p_meta.enemy_set_start,
        use_enemy_qk_norm_gate=p_meta.use_enemy_qk_norm_gate,
        use_encoder_rmsnorm_silu=p_meta.use_encoder_rmsnorm_silu,
    )
    gru = GRUCellBlock(hidden_size=p_meta.hidden_dim)
    h_ref, feat_ref = cast(tuple[jax.Array, jax.Array], gru.apply(policy.params.gru, hidden, enc, done))
    pi_proj = feat_ref @ policy.params.pi_w
    if p_meta.mup_base_width is not None:
        pi_proj = pi_proj * jnp.asarray(
            mup_readout_scale(p_meta.hidden_dim, p_meta.mup_base_width), dtype=pi_proj.dtype
        )
    pi_raw = (pi_proj + policy.params.pi_b).astype(jnp.float32)
    act_ref = hybrid_bernoulli_mode(
        pi_raw, p_meta.binary_action_indices, categorical_slices=p_meta.categorical_action_slices
    )

    np.testing.assert_allclose(np.asarray(h_fast), np.asarray(h_ref), atol=1e-5, rtol=1e-5)
    np.testing.assert_allclose(np.asarray(act_fast), np.asarray(act_ref), atol=1e-5, rtol=1e-5)


def test_metrics_from_batch_out_uses_single_device_get(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_metrics_from_batch_out`` must perform exactly one batched ``jax.device_get`` transfer."""
    calls = 0
    orig_device_get = jax.device_get

    def _counting_device_get(x: Any) -> Any:
        nonlocal calls
        calls += 1
        return orig_device_get(x)

    monkeypatch.setattr(jax, "device_get", _counting_device_get)

    z = jnp.zeros((4,), dtype=jnp.float32)
    batch_out = _ExamBatchOut(
        won=jnp.ones((4,), dtype=jnp.float32),
        total_reward=jnp.full((4,), 2.0, dtype=jnp.float32),
        kills=jnp.ones((4,), dtype=jnp.float32),
        team_kills=z,
        deaths=z,
        objectives=z,
        damage_dealt=jnp.full((4,), 50.0, dtype=jnp.float32),
        extreme_pitch_ticks=z,
        alive_ticks=jnp.full((4,), 10.0, dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=z,
        no_vis_alive_ticks=jnp.full((4,), 5.0, dtype=jnp.float32),
        aim_yaw_error_sum=z,
        aim_pitch_error_sum=z,
        aim_visible_ticks=z,
        empty_mag_reload_ticks=z,
        empty_mag_ticks=z,
        stuck_walk_ticks=z,
        walk_cmd_ticks=jnp.full((4,), 4.0, dtype=jnp.float32),
        directive_progress_u=jnp.full((4,), 12.0, dtype=jnp.float32),
        fire_order_ticks=z,
        no_vis_fire_ticks=z,
        loaded_reload_ticks=z,
        no_vis_pitch_hist=jnp.zeros((4, 181), dtype=jnp.int32),
        no_vis_crouch_ticks=z,
        no_vis_speed_hist=jnp.zeros((4, 301), dtype=jnp.int32),
        target_route_angle_hist=jnp.zeros((4, 181), dtype=jnp.int32),
        cache_damage=z,
        frags_thrown=z,
        ordnance_thrown=jnp.zeros((4, 8), dtype=jnp.float32),
    )
    metrics = _metrics_from_batch_out(batch_out, episodes=4)
    assert calls == 1
    assert metrics.win_rate == pytest.approx(1.0)
    assert metrics.mean_reward == pytest.approx(2.0)
    assert metrics.directive_progress_u == pytest.approx(12.0)


def test_periodic_exam_eval_zero_recompiles_across_checkpoints(
    exam_map_4: MapSpec,
    tiny_l0_checkpoint: Path,
) -> None:
    """Subsequent periodic exam calls with updated ``(params, obs_norm)`` must incur 0 new compilations."""
    p1 = load_core_policy(tiny_l0_checkpoint)
    p2 = _perturb_policy(p1, delta=0.01)
    p3 = _perturb_policy(p1, delta=-0.02)
    cfg1 = CoreExamConfig(episodes_per_map=2, max_ticks=8, seed=101)
    cfg2 = CoreExamConfig(episodes_per_map=2, max_ticks=8, seed=202)
    cfg3 = CoreExamConfig(episodes_per_map=2, max_ticks=12, seed=303)

    # 1. Full-team exam (level0-8v8)
    evaluate_policy_on_map(exam_map_4, p1, cfg=cfg1, control_full_team=True, fixed_objective_directive=True)
    team_cache_after_first = _jit_cache_size(_eval_exam_rollout_jit)
    evaluate_policy_on_map(exam_map_4, p2, cfg=cfg2, control_full_team=True, fixed_objective_directive=True)
    evaluate_policy_on_map(exam_map_4, p3, cfg=cfg3, control_full_team=True, fixed_objective_directive=True)
    assert _jit_cache_size(_eval_exam_rollout_jit) == team_cache_after_first

    # 2. Single-agent exam (control_full_team=False)
    evaluate_policy_on_map(exam_map_4, p1, cfg=cfg1, control_full_team=False, fixed_objective_directive=True)
    single_cache_after_first = _jit_cache_size(_eval_exam_rollout_jit)
    evaluate_policy_on_map(exam_map_4, p2, cfg=cfg2, control_full_team=False, fixed_objective_directive=True)
    assert _jit_cache_size(_eval_exam_rollout_jit) == single_cache_after_first

    # 3. L0 combat duel exam
    evaluate_l0_combat_on_map(exam_map_4, p1, cfg=cfg1, max_ticks=8)
    combat_cache_after_first = _jit_cache_size(_eval_l0_combat_rollout_jit)
    evaluate_l0_combat_on_map(exam_map_4, p2, cfg=cfg2, max_ticks=8)
    evaluate_l0_combat_on_map(exam_map_4, p3, cfg=cfg3, max_ticks=12)
    assert _jit_cache_size(_eval_l0_combat_rollout_jit) == combat_cache_after_first

    # 4. L0 obedience exam (including varying directive_renew_ticks and pickup_order_prob)
    evaluate_l0_obedience_on_map(exam_map_4, p1, episodes_per_map=2, max_ticks=8, directive_renew_ticks=4, seed=101)
    ob_cache_after_first = _jit_cache_size(_eval_l0_obedience_rollout_jit)
    evaluate_l0_obedience_on_map(exam_map_4, p2, episodes_per_map=2, max_ticks=8, directive_renew_ticks=6, seed=202)
    evaluate_l0_obedience_on_map(
        exam_map_4, p3, episodes_per_map=2, max_ticks=8, directive_renew_ticks=0, pickup_order_prob=0.5, seed=303
    )
    assert _jit_cache_size(_eval_l0_obedience_rollout_jit) == ob_cache_after_first


def test_run_core_exam_deterministic_and_schema_preserved(
    exam_map_4: MapSpec,
    tiny_l0_checkpoint: Path,
    tmp_path: Path,
) -> None:
    """``run_core_exam`` must produce bit-identical scores and preserve the ``exams.json`` contract."""
    cfg = CoreExamConfig(episodes_per_map=2, max_ticks=8, seed=77)
    out_a = tmp_path / "exams_a.json"
    out_b = tmp_path / "exams_b.json"

    entry_a = run_core_exam(tiny_l0_checkpoint, [exam_map_4], stage="level0-test", cfg=cfg, out_path=out_a)
    entry_b = run_core_exam(tiny_l0_checkpoint, [exam_map_4], stage="level0-test", cfg=cfg, out_path=out_b)

    assert entry_a == entry_b
    assert out_a.is_file()
    assert isinstance(entry_a["passed"], bool)
    assert np.isfinite(entry_a["elo"])
    for key, val in entry_a["scores"].items():
        assert np.isfinite(val), f"Non-finite score {key}={val}"
