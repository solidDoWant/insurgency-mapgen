"""Performance, compilation-cache, and numerical-parity tests for core exam evaluators."""

from __future__ import annotations

from dataclasses import replace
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
    exams_eval,
    idle_sim_action,
    load_core_policy,
    train_level0_core,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.exams import CoreExamConfig, evaluate_policy_on_map, run_core_exam
from mapgen.sim.core.exams_eval import (
    _EXAM_WHILE_CHUNK_SIZE,
    _can_use_l0_only_obs,
    _eval_exam_rollout_jit,
    _eval_l2_exam_rollout_jit,
    _eval_l2_lower_stack,
    _eval_policy_step,
    _ExamCarry,
    _extract_policy_meta,
    _half_team_ctrl_slice,
    _l1_obedience_select_action,
    _L1ObedienceCarry,
    _L2ExamCarry,
    _select_full_team_flat_actions,
    _select_l2_exam_ctrl_action,
)
from mapgen.sim.core.exams_l0 import (
    _eval_l0_combat_rollout_jit,
    _eval_l0_obedience_rollout_jit,
    evaluate_l0_obedience_exam,
    evaluate_l0_obedience_on_map,
)
from mapgen.sim.core.exams_metrics import _ExamBatchOut, _metrics_from_batch_out
from mapgen.sim.core.hierarchy import _align_lower_obs, empty_bot_order, empty_l1_directive
from mapgen.sim.core.map_bridge import (
    compute_common_map_pad_target,
    map_spec_from_simmap,
    pad_single_map_spec,
)
from mapgen.sim.core.objectives import step_objectives
from mapgen.sim.core.state import OUTCOME_ATTACK_WIN
from mapgen.sim.core.step import build_obs, build_obs_single, sim_reset, sim_step, slice_l0_obs
from mapgen.sim.map import SimArea, SimEdge, SimMap, SimObjective, SimStage, visibility_matrix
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

    # 4. L0 obedience exam (including varying max_ticks, directive_renew_ticks, and pickup_order_prob)
    evaluate_l0_obedience_on_map(exam_map_4, p1, episodes_per_map=2, max_ticks=8, directive_renew_ticks=4, seed=101)
    ob_cache_after_first = _jit_cache_size(_eval_l0_obedience_rollout_jit)
    evaluate_l0_obedience_on_map(exam_map_4, p2, episodes_per_map=2, max_ticks=12, directive_renew_ticks=6, seed=202)
    evaluate_l0_obedience_on_map(
        exam_map_4, p3, episodes_per_map=2, max_ticks=16, directive_renew_ticks=0, pickup_order_prob=0.5, seed=303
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


@pytest.mark.parametrize("controlled_agent", [0, 2])
def test_half_team_select_full_team_flat_actions_bit_exact_with_full(
    exam_map_4: MapSpec,
    tiny_l0_checkpoint: Path,
    controlled_agent: int,
) -> None:
    """Half-team ``ctrl_slice`` path must match full-team evaluation bit-for-bit on all controlled slots."""
    policy = load_core_policy(tiny_l0_checkpoint)
    p_meta = _extract_policy_meta(policy)
    batch_size = 3
    num_agents = exam_map_4.config.caps.agents
    state, _ = sim_reset(
        jax.random.PRNGKey(11),
        exam_map_4.tables,
        exam_map_4.config,
        batch_size=batch_size,
        rules=exam_map_4.rules,
        skip_obs=True,
    )
    z = jnp.zeros((batch_size,), dtype=jnp.float32)
    init_h = jax.random.normal(jax.random.PRNGKey(12), (batch_size, num_agents, p_meta.hidden_dim), dtype=jnp.float32)
    carry = _ExamCarry(
        state=state,
        policy_hidden=init_h,
        lower_hidden=jnp.zeros((batch_size, num_agents, 1), dtype=jnp.float32),
        last_policy_action=jnp.zeros((batch_size, num_agents, p_meta.action_dim), dtype=jnp.float32),
        active_directive=empty_l1_directive(batch_size, num_agents),
        total_reward=z,
        kills=z,
        team_kills=z,
        deaths=z,
        objectives=z,
        damage_dealt=z,
        cache_damage=z,
        frags_thrown=z,
        ordnance_thrown=jnp.zeros((batch_size, 8), dtype=jnp.float32),
        extreme_pitch_ticks=z,
        alive_ticks=z,
        no_vis_extreme_pitch_ticks=z,
        no_vis_alive_ticks=z,
        visible_enemy_streak=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        aim_yaw_error_sum=z,
        aim_pitch_error_sum=z,
        aim_visible_ticks=z,
        empty_mag_reload_ticks=z,
        empty_mag_ticks=z,
        stuck_walk_ticks=z,
        walk_cmd_ticks=z,
        fire_order_ticks=z,
        no_vis_fire_ticks=z,
        loaded_reload_ticks=z,
        no_vis_pitch_hist=jnp.zeros((batch_size, 181), dtype=jnp.int32),
        crouch_ticks=z,
        no_vis_crouch_ticks=z,
        no_vis_speed_hist=jnp.zeros((batch_size, 301), dtype=jnp.int32),
        target_route_angle_hist=jnp.zeros((batch_size, 181), dtype=jnp.int32),
        pistol_ticks=z,
        knife_ticks=z,
        fire_aim_yaw_error_sum=z,
        fire_aim_pitch_error_sum=z,
        fire_aim_ticks=z,
    )

    ctrl_slice = _half_team_ctrl_slice(num_agents, controlled_agent)
    start, end = ctrl_slice
    assert end - start == num_agents // 2

    act_key = jax.random.PRNGKey(13)
    full_act, full_h, _, full_last, _ = _select_full_team_flat_actions(
        carry,
        act_key,
        exam_map_4.tables,
        exam_map_4.config,
        mode="policy",
        obs_max_ticks=32,
        policy_params=policy.params,
        policy_obs_norm=policy.obs_norm,
        policy_meta=p_meta,
        lower_params=None,
        lower_obs_norm=None,
        lower_meta=None,
        fixed_objective_directive=True,
        deterministic=True,
        ctrl_slice=None,
    )
    half_act, half_h, _, half_last, _ = _select_full_team_flat_actions(
        carry,
        act_key,
        exam_map_4.tables,
        exam_map_4.config,
        mode="policy",
        obs_max_ticks=32,
        policy_params=policy.params,
        policy_obs_norm=policy.obs_norm,
        policy_meta=p_meta,
        lower_params=None,
        lower_obs_norm=None,
        lower_meta=None,
        fixed_objective_directive=True,
        deterministic=True,
        ctrl_slice=ctrl_slice,
    )

    np.testing.assert_allclose(
        np.asarray(half_act[:, start:end, :]), np.asarray(full_act[:, start:end, :]), atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(half_h[:, start:end, :]), np.asarray(full_h[:, start:end, :]), atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(half_last[:, start:end, :]), np.asarray(full_last[:, start:end, :]), atol=1e-6, rtol=1e-6
    )


def test_exam_early_exit_while_loop_bit_exact_with_full_horizon(
    exam_map_4: MapSpec,
    tiny_l0_checkpoint: Path,
) -> None:
    """Early-exit ``while_loop`` rollouts must match exact-horizon metrics bit-for-bit once all lanes finish."""
    policy = load_core_policy(tiny_l0_checkpoint)
    short_rules = replace(exam_map_4.rules, round_time_ticks=6)
    short_map = exam_map_4._replace(rules=short_rules)

    # 1. Team exam: round ends at tick 6, so max_ticks=6 (no early exit) and max_ticks=24 (early exit) match 0.0 diff.
    m_exact = evaluate_policy_on_map(
        short_map,
        policy,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=6, seed=41),
        control_full_team=True,
        fixed_objective_directive=True,
    )
    m_long = evaluate_policy_on_map(
        short_map,
        policy,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=24, seed=41),
        control_full_team=True,
        fixed_objective_directive=True,
    )
    assert m_long == m_exact

    # 2. L0 combat duel exam: round_time_ticks=6 terminates all duels by tick 6 -> max_ticks=6 vs 24 match 0.0 diff.
    c_exact = evaluate_l0_combat_on_map(
        short_map,
        policy,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=6, seed=42),
        max_ticks=6,
    )
    c_long = evaluate_l0_combat_on_map(
        short_map,
        policy,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=24, seed=42),
        max_ticks=24,
    )
    assert c_long == c_exact

    # 3. L0 obedience exam: round_time_ticks=6 terminates all lanes by tick 6 -> max_ticks=6 vs 24 match 0.0 diff.
    o_exact = evaluate_l0_obedience_on_map(
        short_map,
        policy,
        episodes_per_map=2,
        max_ticks=6,
        directive_renew_ticks=3,
        seed=43,
    )
    o_long = evaluate_l0_obedience_on_map(
        short_map,
        policy,
        episodes_per_map=2,
        max_ticks=24,
        directive_renew_ticks=3,
        seed=43,
    )
    assert o_long == o_exact


def _make_shaped_map_spec(
    name: str,
    *,
    num_areas: int,
    stage_kinds: tuple[str, ...],
    num_agents: int = 4,
    num_rays: int = 8,
) -> MapSpec:
    """Build a synthetic ``MapSpec`` with distinct nav area count, grid bounds, and stage rules."""
    areas = tuple(
        SimArea(
            i + 1,
            (i * 120.0, 0.0, 0.0),
            0,
            (
                (i * 120.0 - 50.0, -50.0, 0.0),
                (i * 120.0 + 50.0, -50.0, 0.0),
                (i * 120.0 + 50.0, 50.0, 0.0),
                (i * 120.0 - 50.0, 50.0, 0.0),
            ),
            None,
        )
        for i in range(num_areas)
    )
    edges = tuple(
        SimEdge(areas[i].id, areas[j].id, 120.0, 1.0, "walk") for i in range(num_areas - 1) for j in (i + 1,)
    ) + tuple(SimEdge(areas[i + 1].id, areas[i].id, 120.0, 1.0, "walk") for i in range(num_areas - 1))
    sees = {a.id: [b.id for b in areas] for a in areas}
    vis = visibility_matrix([a.id for a in areas], sees)
    stages = tuple(
        SimStage(
            index=s_idx,
            objective=SimObjective(
                kind=kind,
                position=areas[min(num_areas - 1, s_idx + 1)].center,
                nav_areas=(areas[min(num_areas - 1, s_idx + 1)].id,),
            ),
            attacker_spawn=None,
            defender_spawn=None,
        )
        for s_idx, kind in enumerate(stage_kinds)
    )
    sim_map = replace(SimMap(name, None, areas, edges, vis, stages), ray_visibility=vis)
    return map_spec_from_simmap(sim_map, num_agents=num_agents, num_rays=num_rays)


def test_lazy_exam_padding_compiles_once_and_matches_unpadded_bit_exact(
    tiny_l0_checkpoint: Path,
) -> None:
    """Lazy common-shape exam padding compiles once across differently-shaped maps with 0.0 metric diff."""
    policy = load_core_policy(tiny_l0_checkpoint)
    spec_small = _make_shaped_map_spec("small_exam", num_areas=4, stage_kinds=("capture_zone",))
    spec_large = _make_shaped_map_spec("large_exam", num_areas=65, stage_kinds=("capture_zone", "cache"))
    assert spec_small.config.caps.areas != spec_large.config.caps.areas
    assert spec_small.tables.hull_grid is not None
    assert spec_large.tables.hull_grid is not None
    assert spec_small.tables.hull_grid.shape != spec_large.tables.hull_grid.shape
    assert spec_small.rules.num_stages != spec_large.rules.num_stages
    assert spec_small.rules.stage_is_cache != spec_large.rules.stage_is_cache

    pad_target = compute_common_map_pad_target([spec_small, spec_large], unify_rules=True)
    cfg_small = CoreExamConfig(episodes_per_map=2, max_ticks=12, seed=51)
    cfg_large = CoreExamConfig(episodes_per_map=2, max_ticks=12, seed=52)

    # Unpadded ground truth on each map.
    ref_team_small = evaluate_policy_on_map(
        spec_small, policy, cfg=cfg_small, control_full_team=True, fixed_objective_directive=True
    )
    ref_team_large = evaluate_policy_on_map(
        spec_large, policy, cfg=cfg_large, control_full_team=True, fixed_objective_directive=True
    )
    ref_combat_small = evaluate_l0_combat_on_map(spec_small, policy, cfg=cfg_small, max_ticks=12)
    ref_combat_large = evaluate_l0_combat_on_map(spec_large, policy, cfg=cfg_large, max_ticks=12)
    ref_ob_small = evaluate_l0_obedience_on_map(
        spec_small, policy, episodes_per_map=2, max_ticks=12, directive_renew_ticks=4, seed=51
    )
    ref_ob_large = evaluate_l0_obedience_on_map(
        spec_large, policy, episodes_per_map=2, max_ticks=12, directive_renew_ticks=4, seed=52
    )

    # Padded evaluation: clear caches and verify exactly 1 compilation per exam type across both maps.
    cast(Any, _eval_exam_rollout_jit).clear_cache()
    pad_team_small = evaluate_policy_on_map(
        spec_small,
        policy,
        cfg=cfg_small,
        control_full_team=True,
        fixed_objective_directive=True,
        pad_target=pad_target,
    )
    pad_team_large = evaluate_policy_on_map(
        spec_large,
        policy,
        cfg=cfg_large,
        control_full_team=True,
        fixed_objective_directive=True,
        pad_target=pad_target,
    )
    assert _jit_cache_size(_eval_exam_rollout_jit) == 1
    assert pad_team_small == ref_team_small
    assert pad_team_large == ref_team_large

    cast(Any, _eval_l0_combat_rollout_jit).clear_cache()
    pad_combat_small = evaluate_l0_combat_on_map(spec_small, policy, cfg=cfg_small, max_ticks=12, pad_target=pad_target)
    pad_combat_large = evaluate_l0_combat_on_map(spec_large, policy, cfg=cfg_large, max_ticks=12, pad_target=pad_target)
    assert _jit_cache_size(_eval_l0_combat_rollout_jit) == 1
    assert pad_combat_small == ref_combat_small
    assert pad_combat_large == ref_combat_large

    cast(Any, _eval_l0_obedience_rollout_jit).clear_cache()
    pad_ob_agg = evaluate_l0_obedience_exam(
        policy,
        [spec_small, spec_large],
        episodes_per_map=2,
        max_ticks=12,
        directive_renew_ticks=4,
        seed=51,
    )
    assert _jit_cache_size(_eval_l0_obedience_rollout_jit) == 1
    assert pad_ob_agg.episodes == ref_ob_small.episodes + ref_ob_large.episodes
    assert pad_ob_agg.active_windows == ref_ob_small.active_windows + ref_ob_large.active_windows


def test_padded_single_stage_map_wins_on_final_real_stage_not_padded_stage() -> None:
    """Capturing the final real stage of a padded map must end in ``OUTCOME_ATTACK_WIN``."""
    spec_one = _make_shaped_map_spec("one_stage", num_areas=4, stage_kinds=("capture_zone",))
    spec_three = _make_shaped_map_spec(
        "three_stage", num_areas=10, stage_kinds=("capture_zone", "capture_zone", "cache")
    )
    pad_target = compute_common_map_pad_target([spec_one, spec_three], unify_rules=True)
    padded_one = pad_single_map_spec(spec_one, pad_target)
    assert padded_one.rules.num_stages == 3

    state, _ = sim_reset(
        jax.random.PRNGKey(9),
        padded_one.tables,
        padded_one.config,
        batch_size=1,
        rules=padded_one.rules,
        skip_obs=True,
    )
    # Place all attackers inside stage 0 zone/nav-area and push capture_progress to completion on this tick.
    assert padded_one.tables.objective_zones is not None
    zone_pos = padded_one.tables.objective_zones[0, :3]
    is_att = state.agents.team == padded_one.rules.attacking_team
    new_pos = jnp.where(is_att[..., None], zone_pos[None, None, :], state.agents.pos + jnp.float32(5000.0))
    new_area = jnp.where(is_att, jnp.int32(1), state.agents.area_idx)
    ready_state = state._replace(
        agents=state.agents._replace(pos=new_pos, area_idx=new_area, alive=jnp.where(is_att, True, False)),
        objectives=state.objectives._replace(capture_progress=jnp.asarray([0.9999], dtype=jnp.float32)),
    )
    obj_out = step_objectives(
        ready_state.agents,
        ready_state.objectives,
        jnp.zeros((1,), dtype=jnp.float32),
        padded_one.tables,
        padded_one.config,
        rules=padded_one.rules,
    )
    assert bool(obj_out.stage_captured[0])
    assert int(obj_out.objectives.outcome[0]) == OUTCOME_ATTACK_WIN
    assert int(obj_out.objectives.stage[0]) == 0


@pytest.mark.parametrize(("max_ticks", "round_time_ticks"), [(6, 60), (12, 60), (24, 5)])
def test_chunked_while_loop_matches_unchunked_bit_exact(
    exam_map_4: MapSpec,
    tiny_l0_checkpoint: Path,
    max_ticks: int,
    round_time_ticks: int,
) -> None:
    """Chunked ``while_loop`` exam rollouts must match ``while_chunk_size=1`` bit-for-bit across all tick regimes."""
    policy = load_core_policy(tiny_l0_checkpoint)
    p_meta = _extract_policy_meta(policy)
    rules = replace(exam_map_4.rules, round_time_ticks=round_time_ticks)
    config = exam_map_4.config
    tables = exam_map_4.tables

    # 1. Full-team exam (policy mode)
    team_ref = _eval_exam_rollout_jit(
        jax.random.PRNGKey(31),
        tables,
        policy.params,
        policy.obs_norm,
        lower_params=None,
        lower_obs_norm=None,
        config=config,
        rules=rules,
        mode="policy",
        episodes_per_map=2,
        max_ticks=jnp.int32(max_ticks),
        obs_max_ticks=jnp.int32(32),
        controlled_agent=0,
        control_full_team=True,
        fixed_objective_directive=True,
        deterministic=True,
        policy_meta=p_meta,
        lower_meta=None,
        while_chunk_size=1,
    )
    team_chunked = _eval_exam_rollout_jit(
        jax.random.PRNGKey(31),
        tables,
        policy.params,
        policy.obs_norm,
        lower_params=None,
        lower_obs_norm=None,
        config=config,
        rules=rules,
        mode="policy",
        episodes_per_map=2,
        max_ticks=jnp.int32(max_ticks),
        obs_max_ticks=jnp.int32(32),
        controlled_agent=0,
        control_full_team=True,
        fixed_objective_directive=True,
        deterministic=True,
        policy_meta=p_meta,
        lower_meta=None,
        while_chunk_size=_EXAM_WHILE_CHUNK_SIZE,
    )
    assert _metrics_from_batch_out(team_chunked, 2) == _metrics_from_batch_out(team_ref, 2)
    for ref_leaf, chunk_leaf in zip(jax.tree.leaves(team_ref), jax.tree.leaves(team_chunked), strict=True):
        np.testing.assert_array_equal(np.asarray(chunk_leaf), np.asarray(ref_leaf))

    # 2. L0 1v1 combat duel exam
    combat_ref = _eval_l0_combat_rollout_jit(
        jax.random.PRNGKey(32),
        tables,
        policy.params,
        policy.obs_norm,
        lower_params=None,
        lower_obs_norm=None,
        config=config,
        rules=rules,
        mode="policy",
        episodes_per_map=2,
        max_ticks=jnp.int32(max_ticks),
        controlled_agent=0,
        lo=jnp.float32(120.0),
        hi=jnp.float32(360.0),
        aim_jitter_deg=jnp.float32(20.0),
        enemy_spawn_jitter=jnp.float32(16.0),
        num_allies=0,
        num_enemies=1,
        off_axis_prob=jnp.float32(0.5),
        occluded_prob=jnp.float32(0.25),
        low_ammo_prob=jnp.float32(0.1),
        long_range_prob=jnp.float32(0.2),
        pitch_stop_prob=jnp.float32(0.0),
        damage_reward_scale=jnp.float32(0.01),
        kill_reward=jnp.float32(1.0),
        death_penalty=jnp.float32(-0.25),
        team_damage_penalty=jnp.float32(-0.01),
        team_kill_penalty=jnp.float32(-0.5),
        policy_meta=p_meta,
        lower_meta=None,
        deterministic=True,
        while_chunk_size=1,
    )
    combat_chunked = _eval_l0_combat_rollout_jit(
        jax.random.PRNGKey(32),
        tables,
        policy.params,
        policy.obs_norm,
        lower_params=None,
        lower_obs_norm=None,
        config=config,
        rules=rules,
        mode="policy",
        episodes_per_map=2,
        max_ticks=jnp.int32(max_ticks),
        controlled_agent=0,
        lo=jnp.float32(120.0),
        hi=jnp.float32(360.0),
        aim_jitter_deg=jnp.float32(20.0),
        enemy_spawn_jitter=jnp.float32(16.0),
        num_allies=0,
        num_enemies=1,
        off_axis_prob=jnp.float32(0.5),
        occluded_prob=jnp.float32(0.25),
        low_ammo_prob=jnp.float32(0.1),
        long_range_prob=jnp.float32(0.2),
        pitch_stop_prob=jnp.float32(0.0),
        damage_reward_scale=jnp.float32(0.01),
        kill_reward=jnp.float32(1.0),
        death_penalty=jnp.float32(-0.25),
        team_damage_penalty=jnp.float32(-0.01),
        team_kill_penalty=jnp.float32(-0.5),
        policy_meta=p_meta,
        lower_meta=None,
        deterministic=True,
        while_chunk_size=_EXAM_WHILE_CHUNK_SIZE,
    )
    assert _metrics_from_batch_out(combat_chunked, 2) == _metrics_from_batch_out(combat_ref, 2)
    for ref_leaf, chunk_leaf in zip(jax.tree.leaves(combat_ref), jax.tree.leaves(combat_chunked), strict=True):
        np.testing.assert_array_equal(np.asarray(chunk_leaf), np.asarray(ref_leaf))

    # 3. L0 obedience exam
    ob_cfg = replace(config, enable_gear_toggles=True)
    ob_ref = _eval_l0_obedience_rollout_jit(
        jax.random.PRNGKey(33),
        tables,
        policy.params,
        policy.obs_norm,
        config=ob_cfg,
        rules=rules,
        episodes_per_map=2,
        max_ticks=jnp.int32(max_ticks),
        obs_max_ticks=jnp.int32(32),
        directive_renew_ticks=jnp.int32(4),
        controlled_agent=0,
        enable_pickups=False,
        pickup_order_prob=jnp.float32(0.0),
        deterministic=True,
        policy_meta=p_meta,
        while_chunk_size=1,
    )
    ob_chunked = _eval_l0_obedience_rollout_jit(
        jax.random.PRNGKey(33),
        tables,
        policy.params,
        policy.obs_norm,
        config=ob_cfg,
        rules=rules,
        episodes_per_map=2,
        max_ticks=jnp.int32(max_ticks),
        obs_max_ticks=jnp.int32(32),
        directive_renew_ticks=jnp.int32(4),
        controlled_agent=0,
        enable_pickups=False,
        pickup_order_prob=jnp.float32(0.0),
        deterministic=True,
        policy_meta=p_meta,
        while_chunk_size=_EXAM_WHILE_CHUNK_SIZE,
    )
    for ref_leaf, chunk_leaf in zip(jax.tree.leaves(ob_ref), jax.tree.leaves(ob_chunked), strict=True):
        np.testing.assert_array_equal(np.asarray(chunk_leaf), np.asarray(ref_leaf))


def test_l2_scripted_exam_skips_build_obs_and_half_team_l2_lower_matches_full(
    exam_map_4: MapSpec,
    tiny_l0_checkpoint: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """L2 -> scripted skips ``_build_obs``; half-team L2 -> L0 matches full-team bit-for-bit on controlled slots."""
    l0_policy = load_core_policy(tiny_l0_checkpoint)
    l0_meta = _extract_policy_meta(l0_policy)
    batch_size = 2
    num_agents = exam_map_4.config.caps.agents
    state, _ = sim_reset(
        jax.random.PRNGKey(61),
        exam_map_4.tables,
        exam_map_4.config,
        batch_size=batch_size,
        rules=exam_map_4.rules,
        skip_obs=True,
    )
    z = jnp.zeros((batch_size,), dtype=jnp.float32)
    carry = _L2ExamCarry(
        state=state,
        l2_hidden=jnp.zeros((batch_size, l0_meta.hidden_dim), dtype=jnp.float32),
        l1_hidden=jnp.zeros((batch_size, num_agents, 1), dtype=jnp.float32),
        l0_hidden=jax.random.normal(
            jax.random.PRNGKey(62), (batch_size, num_agents, l0_meta.hidden_dim), dtype=jnp.float32
        ),
        active_orders=empty_bot_order(batch_size, num_agents),
        last_l1_action=jnp.zeros((batch_size, num_agents, 19), dtype=jnp.float32),
        active_directive=empty_l1_directive(batch_size, num_agents),
        total_reward=z,
        kills=z,
        team_kills=z,
        deaths=z,
        objectives=z,
        damage_dealt=z,
        cache_damage=z,
        frags_thrown=z,
        ordnance_thrown=jnp.zeros((batch_size, 8), dtype=jnp.float32),
        extreme_pitch_ticks=z,
        alive_ticks=z,
        no_vis_extreme_pitch_ticks=z,
        no_vis_alive_ticks=z,
        visible_enemy_streak=jnp.zeros((batch_size, num_agents), dtype=jnp.int32),
        aim_yaw_error_sum=z,
        aim_pitch_error_sum=z,
        aim_visible_ticks=z,
        empty_mag_reload_ticks=z,
        empty_mag_ticks=z,
        stuck_walk_ticks=z,
        walk_cmd_ticks=z,
        fire_order_ticks=z,
        no_vis_fire_ticks=z,
        loaded_reload_ticks=z,
        no_vis_pitch_hist=jnp.zeros((batch_size, 181), dtype=jnp.int32),
        crouch_ticks=z,
        no_vis_crouch_ticks=z,
        no_vis_speed_hist=jnp.zeros((batch_size, 301), dtype=jnp.int32),
        target_route_angle_hist=jnp.zeros((batch_size, 181), dtype=jnp.int32),
        pistol_ticks=z,
        knife_ticks=z,
        fire_aim_yaw_error_sum=z,
        fire_aim_pitch_error_sum=z,
        fire_aim_ticks=z,
    )

    # 1. L2 -> scripted (disable_l2_orders=True, l1_params=None, l0_params=None) must never call build_obs_agents.
    orig_build_obs = exams_eval.build_obs_agents

    def _fail_build_obs(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("build_obs_agents must not be called when L2 runs with scripted lower bots")

    monkeypatch.setattr(exams_eval, "build_obs_agents", _fail_build_obs)
    ctrl_mask = state.agents.active_mask & (state.agents.team == state.agents.team[:, :1])
    _select_l2_exam_ctrl_action(
        carry,
        jax.random.PRNGKey(63),
        exam_map_4.tables,
        exam_map_4.config,
        exam_map_4.rules,
        obs_max_ticks=32,
        controlled_agent=0,
        ctrl_mask=ctrl_mask,
        l2_params=l0_policy.params,
        l2_obs_norm=l0_policy.obs_norm,
        l2_meta=l0_meta,
        l1_params=None,
        l1_obs_norm=None,
        l1_meta=None,
        l0_params=None,
        l0_obs_norm=None,
        l0_meta=None,
        deterministic=True,
        disable_l2_orders=True,
    )
    monkeypatch.setattr(exams_eval, "build_obs_agents", orig_build_obs)

    # 2. Half-team _eval_l2_lower_stack matches full-team evaluation on controlled slots.
    obs_all = build_obs(state, exam_map_4.config, max_ticks=32, tables=exam_map_4.tables, l0_only=True)
    done_b = jnp.zeros((batch_size,), dtype=jnp.bool_)
    ctrl_slice = _half_team_ctrl_slice(num_agents, 0)
    start, end = ctrl_slice
    full_flat, _, full_l0_h, _, _ = _eval_l2_lower_stack(
        carry,
        carry.active_orders,
        obs_all.reshape(batch_size * num_agents, -1),
        jnp.broadcast_to(done_b[:, None], (batch_size, num_agents)).reshape(batch_size * num_agents),
        batch_size=batch_size,
        num_agents=num_agents,
        k_l1=jax.random.PRNGKey(64),
        k_l0=jax.random.PRNGKey(65),
        l1_params=None,
        l1_obs_norm=None,
        l1_meta=None,
        l0_params=l0_policy.params,
        l0_obs_norm=l0_policy.obs_norm,
        l0_meta=l0_meta,
        deterministic=True,
        ctrl_slice=None,
    )
    half_flat, _, half_l0_h, _, _ = _eval_l2_lower_stack(
        carry,
        carry.active_orders,
        obs_all[:, start:end, :].reshape(batch_size * (end - start), -1),
        jnp.broadcast_to(done_b[:, None], (batch_size, end - start)).reshape(batch_size * (end - start)),
        batch_size=batch_size,
        num_agents=num_agents,
        k_l1=jax.random.PRNGKey(64),
        k_l0=jax.random.PRNGKey(65),
        l1_params=None,
        l1_obs_norm=None,
        l1_meta=None,
        l0_params=l0_policy.params,
        l0_obs_norm=l0_policy.obs_norm,
        l0_meta=l0_meta,
        deterministic=True,
        ctrl_slice=ctrl_slice,
    )
    np.testing.assert_allclose(
        np.asarray(half_flat[:, start:end, :]), np.asarray(full_flat[:, start:end, :]), atol=1e-6, rtol=1e-6
    )
    np.testing.assert_allclose(
        np.asarray(half_l0_h[:, start:end, :]), np.asarray(full_l0_h[:, start:end, :]), atol=1e-6, rtol=1e-6
    )
    assert _eval_l2_exam_rollout_jit is not None
    assert _l1_obedience_select_action is not None
    assert _L1ObedienceCarry is not None
