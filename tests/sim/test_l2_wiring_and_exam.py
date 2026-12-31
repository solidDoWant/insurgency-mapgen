"""Tests for Level-2 order conditioning in Level-1, fail-fast L2 guards, and real L2 held-out exams."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    COMMANDER_ACTION_DIM,
    GOAL_LEAVE,
    GOAL_TAKE,
    L1_ACTION_DIM,
    L2_ORDER_DIM,
    BotOrder,
    CoreTrainConfig,
    default_training_map_spec,
    l1_order_obs_dim,
    load_core_policy,
    make_level2_commander_env_from_map_spec,
    obs_dim,
    project_l2_order_obs,
    train_level0_core,
    train_level1_core,
    train_level2_core,
)
from mapgen.sim.core.adapters import COMMANDER_GLOBAL_DIM, extract_commander_obs
from mapgen.sim.core.exams import CoreExamConfig
from mapgen.sim.core.exams_eval import evaluate_level2_commander_exam, evaluate_policy_on_map
from mapgen.sim.core.hierarchy import eval_frozen_policy_per_agent, sample_synthetic_l2_orders
from mapgen.sim.core.step import sim_reset


@pytest.fixture(scope="module")
def tiny_map_4() -> Any:
    """Build a minimal 4-agent, 8-ray MapSpec for fast hierarchy and exam tests."""
    return default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)


@pytest.fixture(scope="module")
def base_l0_and_plain_l1(tmp_path_factory: pytest.TempPathFactory, tiny_map_4: Any) -> tuple[Path, Path]:
    """Train tiny L0 (goal-conditioned) and plain L1 (without L2 orders) checkpoints once per module."""
    root = tmp_path_factory.mktemp("l2_wiring_base")
    l0_res = train_level0_core(
        tiny_map_4,
        root / "l0",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            include_l1_directive=True,
            seed=101,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        tiny_map_4,
        root / "l1_plain",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=False,
            seed=102,
        ),
    )
    assert l1_res.checkpoint_path is not None
    return l0_res.checkpoint_path, l1_res.checkpoint_path


def test_l2_commander_rejects_l1_without_l2_order_suffix(
    tiny_map_4: Any,
    base_l0_and_plain_l1: tuple[Path, Path],
) -> None:
    """L2 fails fast with ValueError when given an L1 checkpoint that would silently drop l2_order_obs."""
    l0_ckpt, plain_l1_ckpt = base_l0_and_plain_l1
    l0_pol = load_core_policy(l0_ckpt)
    plain_l1_pol = load_core_policy(plain_l1_ckpt)
    assert int(plain_l1_pol.meta["obs_dim"]) == obs_dim(tiny_map_4.config.caps)

    with pytest.raises(ValueError, match=r"--include-l2-order"):
        make_level2_commander_env_from_map_spec(
            tiny_map_4,
            decision_stride=4,
            batch_size=2,
            lower_policy=plain_l1_pol,
            l0_policy=l0_pol,
        )

    # eval_frozen_policy_per_agent with require_suffix=True also refuses silent suffix drop.
    base_obs = jnp.zeros((2, 4, obs_dim(tiny_map_4.config.caps)), dtype=jnp.float32)
    h0 = jnp.zeros((2, 4, 16), dtype=jnp.float32)
    done0 = jnp.zeros((2,), dtype=jnp.bool_)
    l2_suffix = jnp.ones((2, 4, L2_ORDER_DIM), dtype=jnp.float32)
    with pytest.raises(ValueError, match="Refusing to silently drop"):
        eval_frozen_policy_per_agent(plain_l1_pol, base_obs, h0, done0, suffix_all=l2_suffix, require_suffix=True)


def test_resume_plain_l1_into_include_l2_order_expands_weights_for_frozen_and_joint(
    tmp_path: Path,
    tiny_map_4: Any,
    base_l0_and_plain_l1: tuple[Path, Path],
) -> None:
    """Resuming a plain L1 checkpoint into include_l2_order=True expands weights and runs frozen & joint steps."""
    l0_ckpt, plain_l1_ckpt = base_l0_and_plain_l1
    plain_l1_pol = load_core_policy(plain_l1_ckpt)
    base_w = obs_dim(tiny_map_4.config.caps)
    expected_w = l1_order_obs_dim(tiny_map_4.config.caps)
    assert expected_w == base_w + L2_ORDER_DIM

    # 0-iteration resume verifies exact weight preservation + zero-padded trailing L2 order rows.
    expanded_res = train_level1_core(
        tiny_map_4,
        tmp_path / "l1_expanded_zero_iter",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_ckpt,
            resume_from=plain_l1_ckpt,
            include_l2_order=True,
            l2_order_dropout_prob=0.25,
            control_full_team=True,
            seed=201,
        ),
    )
    assert expanded_res.checkpoint_path is not None
    expanded_pol = load_core_policy(expanded_res.checkpoint_path)
    assert int(expanded_pol.meta["obs_dim"]) == expected_w
    plain_enc_in = int(plain_l1_pol.params.enc_w1.shape[0])
    assert expanded_pol.params.enc_w1.shape == (plain_enc_in + L2_ORDER_DIM, 16)
    np.testing.assert_array_equal(
        np.asarray(expanded_pol.params.enc_w1[:plain_enc_in]),
        np.asarray(plain_l1_pol.params.enc_w1),
    )
    np.testing.assert_array_equal(
        np.asarray(expanded_pol.params.enc_w1[plain_enc_in:]),
        np.zeros((L2_ORDER_DIM, 16), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(expanded_pol.obs_norm.mean[:base_w]),
        np.asarray(plain_l1_pol.obs_norm.mean),
    )
    np.testing.assert_array_equal(
        np.asarray(expanded_pol.obs_norm.mean[base_w:]),
        np.zeros((L2_ORDER_DIM,), dtype=np.float32),
    )
    np.testing.assert_array_equal(
        np.asarray(expanded_pol.obs_norm.var[base_w:]),
        np.ones((L2_ORDER_DIM,), dtype=np.float32),
    )

    # Frozen L1 training step after resume expansion produces finite metrics and checkpoint.
    frozen_res = train_level1_core(
        tiny_map_4,
        tmp_path / "l1_expanded_frozen",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_ckpt,
            resume_from=plain_l1_ckpt,
            include_l2_order=True,
            l2_order_dropout_prob=0.25,
            control_full_team=True,
            seed=202,
        ),
    )
    assert frozen_res.steps_completed == 1
    assert frozen_res.checkpoint_path is not None
    assert math.isfinite(float(frozen_res.final_metrics["mean_reward"]))

    # Joint L0+L1 training step after resume expansion also runs finitely.
    joint_res = train_level1_core(
        tiny_map_4,
        tmp_path / "l1_expanded_joint",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_ckpt,
            resume_from=plain_l1_ckpt,
            include_l2_order=True,
            l2_order_dropout_prob=0.25,
            control_full_team=True,
            unfreeze_lower_lr_scale=0.1,
            seed=203,
        ),
    )
    assert joint_res.steps_completed == 1
    assert joint_res.checkpoint_path is not None
    assert math.isfinite(float(joint_res.final_metrics["mean_reward"]))
    assert math.isfinite(float(joint_res.final_metrics["lower_kl_ref"]))

    # Standalone L1 exam accepts the include_l2_order=True checkpoint (zero-padding L2_ORDER_DIM).
    l0_pol = load_core_policy(l0_ckpt)
    standalone_m = evaluate_policy_on_map(
        tiny_map_4,
        load_core_policy(frozen_res.checkpoint_path),
        lower_policy=l0_pol,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=8, seed=7),
        control_full_team=True,
    )
    assert math.isfinite(standalone_m.win_rate)
    assert math.isfinite(standalone_m.mean_reward)


def test_l1_with_l2_order_responds_to_distinct_bot_orders_under_l2(
    tmp_path: Path,
    tiny_map_4: Any,
    base_l0_and_plain_l1: tuple[Path, Path],
) -> None:
    """An L1 checkpoint trained with include_l2_order=True is accepted by L2 and changes output per BotOrder."""
    l0_ckpt, _ = base_l0_and_plain_l1
    l0_pol = load_core_policy(l0_ckpt)

    l1_res = train_level1_core(
        tiny_map_4,
        tmp_path / "l1_ord",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_ckpt,
            include_l2_order=True,
            l2_order_dropout_prob=0.25,
            seed=301,
        ),
    )
    assert l1_res.checkpoint_path is not None
    l1_pol = load_core_policy(l1_res.checkpoint_path)
    assert int(l1_pol.meta["obs_dim"]) == l1_order_obs_dim(tiny_map_4.config.caps)

    # Verify synthetic L2 order sampler respects dropout_prob and produces finite fields.
    sim_st, _ = sim_reset(jax.random.key(0), tiny_map_4.tables, tiny_map_4.config, batch_size=128)
    sampled_orders = jax.jit(sample_synthetic_l2_orders)(
        jax.random.key(11), sim_st, tiny_map_4.tables, dropout_prob=0.25
    )
    drop_frac = float(np.mean(~np.asarray(sampled_orders.has_order)))
    assert 0.15 <= drop_frac <= 0.35

    # Give L1 non-zero weights on the L2 order suffix so distinct BotOrders visibly shift L1 directives.
    sens_w1 = l1_pol.params.enc_w1.at[-L2_ORDER_DIM:, :].set(1.5)
    l1_sens = l1_pol._replace(params=l1_pol.params._replace(enc_w1=sens_w1))

    obs_all = jnp.zeros((2, 4, obs_dim(tiny_map_4.config.caps)), dtype=jnp.float32)
    h0 = jnp.zeros((2, 4, 16), dtype=jnp.float32)
    done0 = jnp.zeros((2,), dtype=jnp.bool_)
    order_take = BotOrder(
        goal_kind=jnp.full((2, 4), GOAL_TAKE, dtype=jnp.int8),
        target_xy=jnp.broadcast_to(jnp.asarray([[[500.0, 0.0]]], dtype=jnp.float32), (2, 4, 2)),
        urgency=jnp.ones((2, 4), dtype=jnp.float32),
        utility_intent=jnp.ones((2, 4), dtype=jnp.bool_),
        has_order=jnp.ones((2,), dtype=jnp.bool_),
    )
    order_leave = BotOrder(
        goal_kind=jnp.full((2, 4), GOAL_LEAVE, dtype=jnp.int8),
        target_xy=jnp.broadcast_to(jnp.asarray([[[-500.0, 200.0]]], dtype=jnp.float32), (2, 4, 2)),
        urgency=jnp.zeros((2, 4), dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 4), dtype=jnp.bool_),
        has_order=jnp.ones((2,), dtype=jnp.bool_),
    )
    sim_2, _ = sim_reset(jax.random.key(5), tiny_map_4.tables, tiny_map_4.config, batch_size=2)
    suf_take = project_l2_order_obs(order_take, sim_2.agents)
    suf_leave = project_l2_order_obs(order_leave, sim_2.agents)
    act_take, _ = eval_frozen_policy_per_agent(l1_sens, obs_all, h0, done0, suffix_all=suf_take, require_suffix=True)
    act_leave, _ = eval_frozen_policy_per_agent(l1_sens, obs_all, h0, done0, suffix_all=suf_leave, require_suffix=True)
    assert act_take.shape == (2, 4, L1_ACTION_DIM)
    assert float(np.max(np.abs(np.asarray(act_take) - np.asarray(act_leave)))) > 1e-3

    # End-to-end L2 commander env accepts l1_sens + l0_pol and runs cleanly under jit.
    env_spec, reset_fn, step_fn = make_level2_commander_env_from_map_spec(
        tiny_map_4,
        decision_stride=4,
        batch_size=2,
        auto_reset=False,
        lower_policy=l1_sens,
        l0_policy=l0_pol,
        lower_stride=2,
    )
    assert env_spec.action_spec.shape == (COMMANDER_ACTION_DIM,)
    st0, _ = jax.jit(reset_fn)(jax.random.key(9), tiny_map_4.tables)
    # Assign all slots to group 0 (indices 21.. = -1.0) with distinct group-0 goal_kind and target offsets.
    cmd_take = (
        jnp.zeros((2, COMMANDER_ACTION_DIM), dtype=jnp.float32)
        .at[:, 0]
        .set(1.0)
        .at[:, 1]
        .set(0.9)
        .at[:, 2]
        .set(0.8)
        .at[:, 21:]
        .set(-1.0)
    )
    cmd_leave = (
        jnp.zeros((2, COMMANDER_ACTION_DIM), dtype=jnp.float32)
        .at[:, 0]
        .set(1.0)
        .at[:, 1]
        .set(-0.9)
        .at[:, 2]
        .set(-0.8)
        .at[:, 21:]
        .set(-1.0)
    )
    st_take, _ = jax.jit(step_fn)(jax.random.key(10), st0, cmd_take, tiny_map_4.tables)
    st_leave, _ = jax.jit(step_fn)(jax.random.key(10), st0, cmd_leave, tiny_map_4.tables)
    l1_diff = float(np.max(np.abs(np.asarray(st_take.last_lower_action) - np.asarray(st_leave.last_lower_action))))
    assert l1_diff > 1e-3


def test_evaluate_level2_commander_exam_returns_real_metrics_for_l1_l0_and_direct_l0(
    tmp_path: Path,
    tiny_map_4: Any,
    base_l0_and_plain_l1: tuple[Path, Path],
) -> None:
    """evaluate_level2_commander_exam runs full L2->L1->L0 and direct L2->L0 rollouts with finite diagnostics."""
    l0_ckpt, plain_l1_ckpt = base_l0_and_plain_l1

    l1_res = train_level1_core(
        tiny_map_4,
        tmp_path / "l1_ord",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=2,
            lower_checkpoint=l0_ckpt,
            include_l2_order=True,
            seed=401,
        ),
    )
    assert l1_res.checkpoint_path is not None

    l2_res = train_level2_core(
        tiny_map_4,
        tmp_path / "l2",
        CoreTrainConfig(
            iterations=0,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=4,
            lower_checkpoint=l1_res.checkpoint_path,
            l0_checkpoint=l0_ckpt,
            seed=402,
        ),
    )
    assert l2_res.checkpoint_path is not None

    exam_cfg = CoreExamConfig(episodes_per_map=2, max_ticks=12, seed=42)

    # Full L2 -> L1 -> L0 exam.
    m_full = evaluate_level2_commander_exam(
        l2_res.checkpoint_path,
        [tiny_map_4],
        cfg=exam_cfg,
        l1_policy=l1_res.checkpoint_path,
        l0_policy=l0_ckpt,
    )
    assert m_full.episodes == 2
    assert 0.0 <= m_full.win_rate <= 1.0
    assert m_full.objectives_per_round >= 0.0
    assert math.isfinite(m_full.lives_ratio)
    assert 0.0 <= m_full.no_vis_crouch_frac <= 1.0
    assert m_full.no_vis_median_speed_u_s >= 0.0
    assert 0.0 <= m_full.stuck_walk_frac <= 1.0
    assert math.isfinite(m_full.aim_yaw_error_deg)
    assert math.isfinite(m_full.aim_pitch_error_deg)
    assert math.isfinite(m_full.no_vis_median_pitch_deg)
    assert math.isfinite(m_full.kills_per_episode)
    assert math.isfinite(m_full.deaths_per_episode)
    assert math.isfinite(m_full.damage_dealt_per_episode)
    assert math.isfinite(m_full.team_kills_per_episode)
    # Same-seed no_order comparison deltas are populated and exact.
    assert 0.0 <= m_full.no_order_win_rate <= 1.0
    assert m_full.no_order_objectives_per_round >= 0.0
    assert m_full.order_win_rate_delta == pytest.approx(m_full.win_rate - m_full.no_order_win_rate)
    assert m_full.order_obj_delta == pytest.approx(m_full.objectives_per_round - m_full.no_order_objectives_per_round)

    # Direct L2 -> L0 exam (no L1).
    m_direct = evaluate_level2_commander_exam(
        l2_res.checkpoint_path,
        [tiny_map_4],
        cfg=exam_cfg,
        l1_policy=None,
        l0_policy=l0_ckpt,
    )
    assert m_direct.episodes == 2
    assert 0.0 <= m_direct.win_rate <= 1.0
    assert math.isfinite(m_direct.lives_ratio)
    assert 0.0 <= m_direct.no_vis_crouch_frac <= 1.0
    assert m_direct.no_vis_median_speed_u_s >= 0.0

    # Passing plain L1 (without L2_ORDER_DIM) to evaluate_level2_commander_exam must also fail fast!
    with pytest.raises(ValueError, match=r"--include-l2-order"):
        evaluate_level2_commander_exam(
            l2_res.checkpoint_path,
            [tiny_map_4],
            cfg=exam_cfg,
            l1_policy=plain_l1_ckpt,
            l0_policy=l0_ckpt,
        )


def test_l2_min_order_hold_ticks_prevents_order_thrashing(tiny_map_4: Any) -> None:
    """min_order_hold_ticks applies the tick-0 order immediately and holds it until tick % hold == 0."""
    _, reset_fn, step_fn = make_level2_commander_env_from_map_spec(
        tiny_map_4,
        decision_stride=10,
        batch_size=2,
        max_ticks=200,
        auto_reset=False,
        npc_policy=None,
        min_order_hold_ticks=50,
    )
    cmd_take = (
        jnp.zeros((2, COMMANDER_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0).at[:, 1].set(0.9).at[:, 21:].set(-1.0)
    )
    cmd_leave = (
        jnp.zeros((2, COMMANDER_ACTION_DIM), dtype=jnp.float32)
        .at[:, 0]
        .set(1.0)
        .at[:, 1]
        .set(-0.9)
        .at[:, 21:]
        .set(-1.0)
    )

    st, _ = jax.jit(reset_fn)(jax.random.key(61), tiny_map_4.tables)
    # Tick 0 -> first order applies immediately.
    st, _ = jax.jit(step_fn)(jax.random.key(62), st, cmd_take, tiny_map_4.tables)
    assert bool(jnp.all(st.active_orders.has_order))
    assert bool(jnp.all(st.active_orders.goal_kind == jnp.int8(GOAL_TAKE)))

    # Ticks 10, 20, 30, 40 -> attempting GOAL_LEAVE is held at GOAL_TAKE.
    for i in range(4):
        st, _ = jax.jit(step_fn)(jax.random.key(63 + i), st, cmd_leave, tiny_map_4.tables)
        assert bool(jnp.all(st.active_orders.goal_kind == jnp.int8(GOAL_TAKE)))

    # Tick 50 (50 % 50 == 0) -> GOAL_LEAVE now replaces GOAL_TAKE.
    st, _ = jax.jit(step_fn)(jax.random.key(70), st, cmd_leave, tiny_map_4.tables)
    assert bool(jnp.all(st.active_orders.goal_kind == jnp.int8(GOAL_LEAVE)))

    # With min_order_hold_ticks=0, replacement applies immediately at tick 10.
    _, reset_0, step_0 = make_level2_commander_env_from_map_spec(
        tiny_map_4,
        decision_stride=10,
        batch_size=2,
        max_ticks=200,
        auto_reset=False,
        npc_policy=None,
        min_order_hold_ticks=0,
    )
    st0, _ = jax.jit(reset_0)(jax.random.key(71), tiny_map_4.tables)
    st0, _ = jax.jit(step_0)(jax.random.key(72), st0, cmd_take, tiny_map_4.tables)
    assert bool(jnp.all(st0.active_orders.goal_kind == jnp.int8(GOAL_TAKE)))
    st0, _ = jax.jit(step_0)(jax.random.key(73), st0, cmd_leave, tiny_map_4.tables)
    assert bool(jnp.all(st0.active_orders.goal_kind == jnp.int8(GOAL_LEAVE)))


def test_l2_commander_obs_reports_running_stage_and_counterattack_clock(tiny_map_4: Any) -> None:
    """L2 clock channel reports counter_ticks share of stage/counterattack clock, falling back only when untimed."""
    clock_idx = -COMMANDER_GLOBAL_DIM + 7
    round_ticks = 3000
    ctr_ticks = 450
    base, full_obs = sim_reset(jax.random.key(81), tiny_map_4.tables, tiny_map_4.config, batch_size=2)

    # Normal stage at start: counter_ticks == round_ticks -> 1.0 even when episode tick > 0.
    st_stage_start = base._replace(
        tick=jnp.asarray([500, 1000], dtype=jnp.int32),
        objectives=base.objectives._replace(
            counterattack=jnp.asarray([False, False], dtype=jnp.bool_),
            counter_ticks=jnp.asarray([round_ticks, round_ticks // 2], dtype=jnp.int32),
        ),
    )
    obs_stage = extract_commander_obs(
        full_obs,
        st_stage_start,
        controlled_agent=0,
        controlled_mask=None,
        team_commander=True,
        max_ticks=6000,
        attacking_team=tiny_map_4.rules.attacking_team,
        tables=tiny_map_4.tables,
        round_time_ticks=round_ticks,
        counterattack_duration_ticks=ctr_ticks,
    )
    np.testing.assert_allclose(np.asarray(obs_stage[:, clock_idx]), [1.0, 0.5], atol=1e-5)

    # Counterattack active: normalized by counterattack_duration_ticks.
    st_ctr = base._replace(
        tick=jnp.asarray([1200, 1400], dtype=jnp.int32),
        objectives=base.objectives._replace(
            counterattack=jnp.asarray([True, True], dtype=jnp.bool_),
            counter_ticks=jnp.asarray([ctr_ticks, ctr_ticks // 2], dtype=jnp.int32),
        ),
    )
    obs_ctr = extract_commander_obs(
        full_obs,
        st_ctr,
        controlled_agent=0,
        controlled_mask=None,
        team_commander=True,
        max_ticks=6000,
        attacking_team=tiny_map_4.rules.attacking_team,
        tables=tiny_map_4.tables,
        round_time_ticks=round_ticks,
        counterattack_duration_ticks=ctr_ticks,
    )
    np.testing.assert_allclose(np.asarray(obs_ctr[:, clock_idx]), [1.0, 0.5], atol=1e-5)

    # Untimed fallback (counter_ticks == 0): falls back to 1 - tick / max_ticks.
    st_untimed = base._replace(
        tick=jnp.asarray([1500, 4500], dtype=jnp.int32),
        objectives=base.objectives._replace(
            counterattack=jnp.asarray([False, False], dtype=jnp.bool_),
            counter_ticks=jnp.asarray([0, 0], dtype=jnp.int32),
        ),
    )
    obs_untimed = extract_commander_obs(
        full_obs,
        st_untimed,
        controlled_agent=0,
        controlled_mask=None,
        team_commander=True,
        max_ticks=6000,
        attacking_team=tiny_map_4.rules.attacking_team,
        tables=tiny_map_4.tables,
        round_time_ticks=round_ticks,
        counterattack_duration_ticks=ctr_ticks,
    )
    np.testing.assert_allclose(np.asarray(obs_untimed[:, clock_idx]), [0.75, 0.25], atol=1e-5)

    # End-to-end L2 env uses rules.round_time_ticks even when max_ticks differs.
    _, reset_env, step_env = make_level2_commander_env_from_map_spec(
        tiny_map_4,
        decision_stride=10,
        batch_size=2,
        max_ticks=200,
        auto_reset=False,
        npc_policy=None,
        randomize_round_clock=False,
    )
    env_st, env_obs0 = jax.jit(reset_env)(jax.random.key(82), tiny_map_4.tables)
    np.testing.assert_allclose(np.asarray(env_obs0[:, clock_idx]), [1.0, 1.0], atol=1e-5)
    zero_cmd = jnp.zeros((2, COMMANDER_ACTION_DIM), dtype=jnp.float32)
    env_st1, step_out1 = jax.jit(step_env)(jax.random.key(83), env_st, zero_cmd, tiny_map_4.tables)
    expected_after_10 = float(env_st1.sim_state.objectives.counter_ticks[0]) / float(tiny_map_4.rules.round_time_ticks)
    np.testing.assert_allclose(
        np.asarray(step_out1.obs[:, clock_idx]),
        [expected_after_10, expected_after_10],
        atol=1e-5,
    )
