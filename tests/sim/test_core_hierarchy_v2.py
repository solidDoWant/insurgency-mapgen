"""Tests for goal-conditioned hierarchy v2, world-anchored directives, and differential-LR unfreezing."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from mapgen.build.core_policy import CoreModelError, load_core_model, takes_directive
from mapgen.sim.core import (
    COMMANDER_ACTION_DIM,
    FLAT_ACTION_DIM,
    GOAL_HOLD,
    GOAL_TAKE,
    HIERARCHY_VERSION,
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    L1_TARGET_SCALE,
    L2_ORDER_DIM,
    L2_ORDER_DIST_SCALE,
    BotOrder,
    CoreTrainConfig,
    HierarchicalEnvState,
    L0DirectiveEnvState,
    L1Directive,
    build_differential_lr_optimizer,
    decode_l1_directive,
    default_training_map_spec,
    l0_directive_obs_dim,
    l0_obs_dim,
    l1_order_obs_dim,
    load_core_policy,
    make_level0_env_from_map_spec,
    make_level1_hierarchical_env,
    make_level2_commander_env_from_map_spec,
    obs_dim,
    project_l1_directive_obs,
    project_l2_order_obs,
    sample_synthetic_l1_directives,
    train_level0_core,
    train_level1_core,
    validate_lower_policy_obs_dim,
)
from mapgen.sim.core.exams import (
    CoreExamConfig,
    L1ObedienceMetrics,
    _median_angle_from_hist,
    _tick_target_route_angle_hist,
    evaluate_l1_obedience_exam,
    evaluate_l1_obedience_on_map,
    evaluate_policy_on_map,
)
from mapgen.sim.core.explosives import (
    C4_DETONATE_MAX_RANGE,
    NUM_L1_UTILITY_CHOICES,
    ORD_C4,
    ORD_DETONATE_C4,
    ORD_FRAG,
    ORD_NONE,
    ORD_SMOKE,
    l1_utility_action_mask,
)
from mapgen.sim.core.hierarchy import eval_frozen_policy_single
from mapgen.sim.core.hierarchy_directives import empty_bot_order
from mapgen.sim.core.hierarchy_joint import _carry_joint_utility_fulfilled
from mapgen.sim.core.state import BucketCaps, init_empty_state
from mapgen.sim.core.step import LEGACY_OBS_LAYOUT_VERSION, LEGACY_V6_OBS_LAYOUT_VERSION, sim_reset


def _make_agents_proxy(pos_xy: jax.Array, yaw: jax.Array) -> Any:
    """Create a lightweight agents object exposing ``pos`` and ``yaw``."""

    class _Agents:
        def __init__(self, p: jax.Array, y: jax.Array) -> None:
            self.pos = jnp.concatenate([p, jnp.zeros((*p.shape[:-1], 1), dtype=jnp.float32)], axis=-1)
            self.yaw = y

    return _Agents(pos_xy, yaw)


def test_hierarchy_constants_and_checkpoint_version_validation(tmp_path: Path) -> None:
    """Constants match v2 layout, checkpoints record hierarchy_version=2, and mismatched versions are refused."""
    assert HIERARCHY_VERSION == 2
    assert L1_ACTION_DIM == 14
    assert NUM_L1_UTILITY_CHOICES == 10
    assert L1_DIRECTIVE_DIM == 14
    assert L2_ORDER_DIM == 10
    assert l0_directive_obs_dim(BucketCaps(rays=32)) == l0_obs_dim(BucketCaps(rays=32)) + L1_DIRECTIVE_DIM
    assert l0_directive_obs_dim(BucketCaps(rays=32)) == 315
    assert l1_order_obs_dim(BucketCaps(rays=32)) == obs_dim(BucketCaps(rays=32)) + L2_ORDER_DIM

    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    l0_res = train_level0_core(
        map_spec,
        tmp_path / "l0",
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
            seed=11,
        ),
    )
    assert l0_res.checkpoint_path is not None
    meta = json.loads((l0_res.checkpoint_path / "meta.json").read_text(encoding="utf-8"))
    assert meta["extra_meta"]["hierarchy_version"] == 2
    assert meta["extra_meta"]["action_layout_version"] == 4
    assert meta["obs_dim"] == l0_directive_obs_dim(map_spec.config.caps)
    assert meta["action_dim"] == FLAT_ACTION_DIM

    # Mismatched hierarchy_version=1 is rejected by validate_lower_policy_obs_dim.
    l0_pol = load_core_policy(l0_res.checkpoint_path)
    bad_pol = l0_pol._replace(meta={**l0_pol.meta, "extra_meta": {**l0_pol.meta["extra_meta"], "hierarchy_version": 1}})
    with pytest.raises(ValueError, match="hierarchy_version"):
        validate_lower_policy_obs_dim(bad_pol, map_spec.config.caps)

    # Legacy v5 and v6 checkpoints validate cleanly by obs_layout_version.
    caps32 = BucketCaps(rays=32)
    l0_v7_32 = l0_obs_dim(caps32)  # 196
    for v5_dim, expect_dir in ((194, False), (201, False), (202, True), (209, True)):
        v5_pol = l0_pol._replace(
            meta={**l0_pol.meta, "obs_dim": v5_dim, "extra_meta": {"obs_layout_version": LEGACY_OBS_LAYOUT_VERSION}}
        )
        assert validate_lower_policy_obs_dim(v5_pol, caps32) == v5_dim
        stub_model = SimpleNamespace(policy=v5_pol, level="level0", rays=32)
        assert takes_directive(stub_model, l0_v7_32) is expect_dir  # ty: ignore[invalid-argument-type]
    for v6_dim, expect_dir in ((201, False), (208, False), (215, True), (222, True)):
        v6_pol = l0_pol._replace(
            meta={**l0_pol.meta, "obs_dim": v6_dim, "extra_meta": {"obs_layout_version": LEGACY_V6_OBS_LAYOUT_VERSION}}
        )
        assert validate_lower_policy_obs_dim(v6_pol, caps32) == v6_dim
        stub_model = SimpleNamespace(policy=v6_pol, level="level0", rays=32)
        assert takes_directive(stub_model, l0_v7_32) is expect_dir  # ty: ignore[invalid-argument-type]

    # Also rejected by live puppet loader load_core_model.
    meta_path = l0_res.checkpoint_path / "meta.json"
    bad_meta = {**meta, "extra_meta": {**meta["extra_meta"], "hierarchy_version": 1}}
    meta_path.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(CoreModelError, match="hierarchy_version"):
        load_core_model(l0_res.checkpoint_path)


def test_world_anchored_l1_directive_reprojection_on_turn() -> None:
    """Turning an agent by 90 degrees mid-stride rotates move/watch into the new body frame with fixed world target."""
    # Agent at (100, 200) facing +X (yaw = 0 deg).
    pos0 = jnp.array([[[100.0, 200.0]]], dtype=jnp.float32)
    yaw0 = jnp.array([[0.0]], dtype=jnp.float32)
    agents0 = _make_agents_proxy(pos0, yaw0)

    # L1 issues: move_fwd=+0.5 (+512 along +X), move_right=0, watch_yaw_delta=0 (watch +X), urgency=0.5 (raw=0.0),
    # utility_kind=ORD_FRAG (index 4+1=5 in 9-way slice [4:13]).
    l1_act = jnp.zeros((1, 1, L1_ACTION_DIM), dtype=jnp.float32).at[0, 0, 0].set(0.5).at[0, 0, 5].set(1.0)
    directive = decode_l1_directive(l1_act, agents0)
    assert bool(directive.has_directive[0, 0])
    np.testing.assert_allclose(np.asarray(directive.target_xy[0, 0]), [100.0 + 0.5 * L1_TARGET_SCALE, 200.0], atol=1e-4)
    np.testing.assert_allclose(float(directive.watch_yaw[0, 0]), 0.0, atol=1e-4)
    np.testing.assert_allclose(float(directive.urgency[0, 0]), 0.5, atol=1e-5)
    assert bool(directive.utility_intent[0, 0])
    assert int(directive.utility_kind[0, 0]) == 1

    # At issue tick (yaw = 0): target and watch are straight ahead (+fwd, 0 right), ORD_FRAG one-hot at [6].
    frag_oh = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    obs0 = np.asarray(project_l1_directive_obs(directive, agents0))[0, 0]
    assert obs0.shape == (L1_DIRECTIVE_DIM,)
    np.testing.assert_allclose(obs0, [1.0, 0.0, 0.5, 1.0, 0.0, 0.5, *frag_oh], atol=1e-5)

    # Mid-stride: agent turns +90 deg CCW (now facing +Y; world +X is now strictly to agent's RIGHT).
    agents_turned = _make_agents_proxy(pos0, jnp.array([[90.0]], dtype=jnp.float32))
    obs_turned = np.asarray(project_l1_directive_obs(directive, agents_turned))[0, 0]
    np.testing.assert_allclose(obs_turned, [0.0, 1.0, 0.5, 0.0, 1.0, 0.5, *frag_oh], atol=1e-5)

    # Mid-stride: agent moves halfway toward world target (pos=(356, 200), yaw=0) -> dist_norm drops to 0.25.
    agents_moved = _make_agents_proxy(jnp.array([[[356.0, 200.0]]], dtype=jnp.float32), yaw0)
    obs_moved = np.asarray(project_l1_directive_obs(directive, agents_moved))[0, 0]
    np.testing.assert_allclose(obs_moved, [1.0, 0.0, 0.25, 1.0, 0.0, 0.5, *frag_oh], atol=1e-5)

    # At target (dist < 1e-3): move_dir_fwd and move_dir_right are zeroed cleanly without NaN.
    agents_arrived = _make_agents_proxy(directive.target_xy, yaw0)
    obs_arrived = np.asarray(project_l1_directive_obs(directive, agents_arrived))[0, 0]
    np.testing.assert_allclose(obs_arrived, [0.0, 0.0, 0.0, 1.0, 0.0, 0.5, *frag_oh], atol=1e-5)


def test_inactive_l1_directive_and_l2_order_produce_all_zeros() -> None:
    """has_directive=0 produces all-zero 8-dim obs, and has_order=0 produces all-zero 10-dim obs."""
    agents = _make_agents_proxy(
        jnp.array([[[50.0, -30.0], [10.0, 20.0]]], dtype=jnp.float32),
        jnp.array([[45.0, -90.0]], dtype=jnp.float32),
    )
    # Non-zero target/watch/urgency/utility but has_directive=False -> all 15 channels must be 0.0.
    inactive_dir = L1Directive(
        has_directive=jnp.zeros((1, 2), dtype=jnp.bool_),
        target_xy=jnp.full((1, 2, 2), 999.0, dtype=jnp.float32),
        watch_yaw=jnp.full((1, 2), 120.0, dtype=jnp.float32),
        urgency=jnp.ones((1, 2), dtype=jnp.float32),
        utility_intent=jnp.ones((1, 2), dtype=jnp.bool_),
        utility_kind=jnp.ones((1, 2), dtype=jnp.int8),
    )
    dir_obs = np.asarray(project_l1_directive_obs(inactive_dir, agents))
    assert dir_obs.shape == (1, 2, L1_DIRECTIVE_DIM)
    np.testing.assert_array_equal(dir_obs, np.zeros((1, 2, L1_DIRECTIVE_DIM), dtype=np.float32))

    # decode_l1_directive always emits active directives (no opt-out button); utility_kind=0 leaves one-hot all zeros.
    l1_no_util = jnp.zeros((1, 2, L1_ACTION_DIM), dtype=jnp.float32).at[:, :, 4].set(1.0)
    decoded_active = decode_l1_directive(l1_no_util, agents)
    assert bool(jnp.all(decoded_active.has_directive))
    assert not bool(jnp.any(decoded_active.utility_intent))
    np.testing.assert_array_equal(
        np.asarray(project_l1_directive_obs(decoded_active, agents))[..., 6:],
        np.zeros((1, 2, 8), dtype=np.float32),
    )

    # Legacy 6-dim L1 actions preserve output 0 as has_directive (> 0.0) so v10e/v6 play bit-identically.
    legacy_l1 = jnp.array([[[-0.5, 0.5, 0.0, 0.0, 1.0, 1.0], [0.5, 0.5, 0.0, 0.0, 1.0, 1.0]]], dtype=jnp.float32)
    decoded_legacy = decode_l1_directive(legacy_l1, agents)
    assert not bool(decoded_legacy.has_directive[0, 0])
    assert bool(decoded_legacy.has_directive[0, 1])
    assert int(decoded_legacy.utility_kind[0, 0]) == 0
    assert int(decoded_legacy.utility_kind[0, 1]) == 1

    # Inactive BotOrder -> all 10 channels zero.
    inactive_order = BotOrder(
        goal_kind=jnp.full((1, 2), GOAL_TAKE, dtype=jnp.int8),
        target_xy=jnp.full((1, 2, 2), 500.0, dtype=jnp.float32),
        urgency=jnp.ones((1, 2), dtype=jnp.float32),
        utility_intent=jnp.ones((1, 2), dtype=jnp.bool_),
        has_order=jnp.zeros((1,), dtype=jnp.bool_),
    )
    ord_obs = np.asarray(project_l2_order_obs(inactive_order, agents))
    assert ord_obs.shape == (1, 2, L2_ORDER_DIM)
    np.testing.assert_array_equal(ord_obs, np.zeros((1, 2, L2_ORDER_DIM), dtype=np.float32))


def test_l0_synthetic_directive_sampler_mix_and_persistence_with_enemies() -> None:
    """Synthetic L1 directive sampler matches 30/50/20 proportions and persists when enemies are visible."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    batch_size = 16
    sim_state, _ = sim_reset(jax.random.key(0), map_spec.tables, map_spec.config, batch_size=batch_size)
    sampled = jax.jit(sample_synthetic_l1_directives)(jax.random.key(42), sim_state, map_spec.tables)
    has_dir = np.asarray(sampled.has_directive)
    no_dir_frac = float(np.mean(~has_dir))
    assert no_dir_frac == 0.0, f"Expected 0% no-directive (opt-out removed), got {no_dir_frac:.3f}"
    assert np.all(np.isfinite(np.asarray(sampled.target_xy)))
    assert np.all(np.isfinite(np.asarray(sampled.watch_yaw)))
    assert np.all((np.asarray(sampled.urgency) >= 0.0) & (np.asarray(sampled.urgency) <= 1.0))

    # Standalone L0 env with include_l1_directive=True appends 8-dim suffix and keeps directive active with enemies.
    env_spec, reset_fn, step_fn = make_level0_env_from_map_spec(
        map_spec,
        batch_size=2,
        max_ticks=16,
        auto_reset=False,
        include_l1_directive=True,
    )
    assert env_spec.obs_spec.shape == (l0_directive_obs_dim(map_spec.config.caps),)
    state0, obs0 = jax.jit(reset_fn)(jax.random.key(7), map_spec.tables)
    assert isinstance(state0, L0DirectiveEnvState)
    assert obs0.shape == (2, l0_directive_obs_dim(map_spec.config.caps))

    # Force active directive and visible enemy in sight_matrix, then step -> directive must persist!
    forced_dir = L1Directive(
        has_directive=jnp.ones((2, 4), dtype=jnp.bool_),
        target_xy=jnp.broadcast_to(jnp.array([[[400.0, 0.0]]], dtype=jnp.float32), (2, 4, 2)),
        watch_yaw=jnp.zeros((2, 4), dtype=jnp.float32),
        urgency=jnp.full((2, 4), 0.8, dtype=jnp.float32),
        utility_intent=jnp.zeros((2, 4), dtype=jnp.bool_),
        utility_kind=jnp.zeros((2, 4), dtype=jnp.int8),
    )
    all_sight = jnp.ones_like(state0.sim_state.perception.sight_matrix)
    state_with_enemy = L0DirectiveEnvState(
        sim_state=state0.sim_state._replace(perception=state0.sim_state.perception._replace(sight_matrix=all_sight)),
        directive=forced_dir,
        utility_fulfilled=jnp.zeros((2, 4), dtype=jnp.bool_),
    )
    state1, out1 = jax.jit(step_fn)(
        jax.random.key(8),
        state_with_enemy,
        jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32),
        map_spec.tables,
    )
    assert bool(jnp.all(state1.directive.has_directive))
    np.testing.assert_allclose(np.asarray(out1.obs[:, -L1_DIRECTIVE_DIM + 5]), 0.8, atol=1e-5)


def test_l1_hierarchical_env_zero_action_blending_under_jit(tmp_path: Path) -> None:
    """L1 outputs 6-dim directives, L0 alone drives raw 10Hz actions with zero blending, and steps under jit."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    l0_res = train_level0_core(
        map_spec,
        tmp_path / "l0_goal",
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
            seed=13,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l0_pol = load_core_policy(l0_res.checkpoint_path)

    # Standalone L0 with zeroed directive suffix evaluates cleanly via eval_frozen_policy_single.
    base_obs = jnp.zeros((2, obs_dim(map_spec.config.caps)), dtype=jnp.float32)
    h0 = jnp.zeros((2, 16), dtype=jnp.float32)
    done0 = jnp.zeros((2,), dtype=jnp.bool_)
    standalone_act, _ = eval_frozen_policy_single(l0_pol, base_obs, h0, done0)
    assert standalone_act.shape == (2, FLAT_ACTION_DIM)

    # Make L0 weights zero on the trailing 8 directive inputs to prove L1 action does NOT blend into raw controls!
    zero_dir_w1 = l0_pol.params.enc_w1.at[-L1_DIRECTIVE_DIM:, :].set(0.0)
    l0_dir_blind = l0_pol._replace(params=l0_pol.params._replace(enc_w1=zero_dir_w1))

    env_spec, reset_fn, step_fn = make_level1_hierarchical_env(
        map_spec.tables,
        map_spec.config,
        lower_policy=l0_dir_blind,
        decision_stride=3,
        batch_size=2,
        rules=map_spec.rules,
        auto_reset=False,
    )
    assert env_spec.action_spec.shape == (L1_ACTION_DIM,)
    st0, _ = jax.jit(reset_fn)(jax.random.key(31), map_spec.tables)
    act_a = jnp.full((2, L1_ACTION_DIM), -1.0, dtype=jnp.float32)
    act_b = jnp.full((2, L1_ACTION_DIM), 1.0, dtype=jnp.float32)
    st_a, _ = jax.jit(step_fn)(jax.random.key(32), st0, act_a, map_spec.tables)
    st_b, _ = jax.jit(step_fn)(jax.random.key(32), st0, act_b, map_spec.tables)
    # Because L0 ignores the directive suffix and there is ZERO action blending, trajectories are identical!
    np.testing.assert_allclose(np.asarray(st_a.sim_state.agents.pos), np.asarray(st_b.sim_state.agents.pos), atol=1e-6)

    # Now make L0 sensitive to the directive suffix -> different L1 directives produce different trajectories!
    sens_w1 = l0_pol.params.enc_w1.at[-L1_DIRECTIVE_DIM:, :].set(2.5)
    l0_dir_sens = l0_pol._replace(
        params=l0_pol.params._replace(enc_w1=sens_w1, pi_w=jnp.ones_like(l0_pol.params.pi_w) * 0.5)
    )
    _, reset_s, step_s = make_level1_hierarchical_env(
        map_spec.tables,
        map_spec.config,
        lower_policy=l0_dir_sens,
        decision_stride=3,
        batch_size=2,
        rules=map_spec.rules,
        auto_reset=False,
    )
    st0_s, _ = jax.jit(reset_s)(jax.random.key(31), map_spec.tables)
    st_sa, _ = jax.jit(step_s)(jax.random.key(32), st0_s, act_a, map_spec.tables)
    st_sb, _ = jax.jit(step_s)(jax.random.key(32), st0_s, act_b, map_spec.tables)
    diff_pos = float(np.max(np.abs(np.asarray(st_sa.sim_state.agents.pos) - np.asarray(st_sb.sim_state.agents.pos))))
    diff_yaw = float(np.max(np.abs(np.asarray(st_sa.sim_state.agents.yaw) - np.asarray(st_sb.sim_state.agents.yaw))))
    assert max(diff_pos, diff_yaw) > 1e-3


def test_l2_order_projection_and_commander_env_with_l1_l0_under_jit(tmp_path: Path) -> None:
    """L2 projects BotOrder into 10-dim body-relative obs and runs L1 -> L0 with zero blending under jit."""
    agents0 = _make_agents_proxy(jnp.array([[[0.0, 0.0]]], dtype=jnp.float32), jnp.array([[0.0]], dtype=jnp.float32))
    order = BotOrder(
        goal_kind=jnp.array([[GOAL_HOLD]], dtype=jnp.int8),
        target_xy=jnp.array([[[1024.0, 0.0]]], dtype=jnp.float32),
        urgency=jnp.array([[0.75]], dtype=jnp.float32),
        utility_intent=jnp.array([[True]], dtype=jnp.bool_),
        has_order=jnp.array([True], dtype=jnp.bool_),
    )
    # At yaw=0: target +X is forward, dist=1024/2048=0.5, goal_kind=GOAL_HOLD -> one-hot [0,0,1,0].
    obs0 = np.asarray(project_l2_order_obs(order, agents0))[0, 0]
    assert obs0.shape == (L2_ORDER_DIM,)
    np.testing.assert_allclose(
        obs0,
        [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1024.0 / L2_ORDER_DIST_SCALE, 0.75, 1.0],
        atol=1e-5,
    )
    # Turn agent +90 deg CCW -> world +X is now to the right.
    agents90 = _make_agents_proxy(jnp.array([[[0.0, 0.0]]], dtype=jnp.float32), jnp.array([[90.0]], dtype=jnp.float32))
    obs90 = np.asarray(project_l2_order_obs(order, agents90))[0, 0]
    np.testing.assert_allclose(
        obs90,
        [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1024.0 / L2_ORDER_DIST_SCALE, 0.75, 1.0],
        atol=1e-5,
    )

    # End-to-end L2 -> L1 -> L0 under jax.jit with zero action blending.
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    l0_res = train_level0_core(
        map_spec,
        tmp_path / "l0",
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
            seed=21,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        map_spec,
        tmp_path / "l1",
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
            include_l2_order=True,
            seed=23,
        ),
    )
    assert l1_res.checkpoint_path is not None
    l0_pol = load_core_policy(l0_res.checkpoint_path)
    l1_pol = load_core_policy(l1_res.checkpoint_path)
    assert int(l1_pol.meta["action_dim"]) == L1_ACTION_DIM

    # Passing directive L1 without l0_policy must raise ValueError.
    with pytest.raises(ValueError, match="requires l0_policy"):
        make_level2_commander_env_from_map_spec(map_spec, batch_size=2, lower_policy=l1_pol)

    # With both L1 and L0, L2 steps cleanly under jax.jit.
    env_spec, reset_fn, step_fn = make_level2_commander_env_from_map_spec(
        map_spec,
        decision_stride=4,
        batch_size=2,
        auto_reset=False,
        lower_policy=l1_pol,
        l0_policy=l0_pol,
        lower_stride=2,
    )
    assert env_spec.action_spec.shape == (COMMANDER_ACTION_DIM,)
    st0, obs_l2 = jax.jit(reset_fn)(jax.random.key(51), map_spec.tables)
    assert obs_l2.shape == (2, env_spec.obs_spec.shape[0])
    cmd_act = jnp.zeros((2, COMMANDER_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0)
    st1, out1 = jax.jit(step_fn)(jax.random.key(52), st0, cmd_act, map_spec.tables)
    assert jnp.all(jnp.isfinite(out1.obs))
    assert jnp.all(jnp.isfinite(out1.reward))
    assert st1.last_lower_action.shape == (2, 4, L1_ACTION_DIM)


def test_differential_lr_optimizer_and_config_validation() -> None:
    """build_differential_lr_optimizer applies exact lower_lr_scale and freezes lower params at 0.0."""
    assert CoreTrainConfig().unfreeze_lower_lr_scale == 0.0
    with pytest.raises(ValueError, match="unfreeze_lower_lr_scale"):
        CoreTrainConfig(unfreeze_lower_lr_scale=-0.1)

    base_lr = 1e-3
    params = {
        "upper": jnp.array([1.0, 2.0], dtype=jnp.float32),
        "lower": jnp.array([1.0, 2.0], dtype=jnp.float32),
    }
    grads = {
        "upper": jnp.array([0.5, -0.5], dtype=jnp.float32),
        "lower": jnp.array([0.5, -0.5], dtype=jnp.float32),
    }

    # scale = 0.0 -> lower strictly frozen, upper updates normally.
    tx_frozen = build_differential_lr_optimizer(base_lr=base_lr, max_grad_norm=10.0, lower_lr_scale=0.0)
    opt_state_f = tx_frozen.init(params)
    updates_f, _ = tx_frozen.update(grads, opt_state_f, params)
    new_f = cast(dict[str, jax.Array], optax.apply_updates(params, updates_f))
    np.testing.assert_array_equal(np.asarray(new_f["lower"]), np.asarray(params["lower"]))
    assert float(np.max(np.abs(np.asarray(new_f["upper"]) - np.asarray(params["upper"])))) > 1e-4

    # scale = 0.1 -> lower step is exactly 0.1x upper step on identical gradients.
    tx_unfrozen = build_differential_lr_optimizer(base_lr=base_lr, max_grad_norm=10.0, lower_lr_scale=0.1)
    opt_state_u = tx_unfrozen.init(params)
    raw_u, _ = tx_unfrozen.update(grads, opt_state_u, params)
    updates_u = cast(dict[str, jax.Array], raw_u)
    np.testing.assert_allclose(
        np.asarray(updates_u["lower"]), 0.1 * np.asarray(updates_u["upper"]), rtol=1e-5, atol=1e-7
    )

    # Also supports l2 / l1 / l0 top-level labels.
    params_3 = {
        "l2": jnp.array([1.0], dtype=jnp.float32),
        "l1": jnp.array([1.0], dtype=jnp.float32),
        "l0": jnp.array([1.0], dtype=jnp.float32),
    }
    grads_3 = {k: jnp.array([0.25], dtype=jnp.float32) for k in params_3}
    opt_state_3 = tx_unfrozen.init(params_3)
    raw_3, _ = tx_unfrozen.update(grads_3, opt_state_3, params_3)
    updates_3 = cast(dict[str, jax.Array], raw_3)
    np.testing.assert_allclose(np.asarray(updates_3["l1"]), 0.1 * np.asarray(updates_3["l2"]), rtol=1e-5, atol=1e-7)
    np.testing.assert_allclose(np.asarray(updates_3["l0"]), 0.1 * np.asarray(updates_3["l2"]), rtol=1e-5, atol=1e-7)


def test_target_route_angle_deg_and_l1_obedience_exam(tmp_path: Path) -> None:
    """target_route_angle_deg measures exact hop alignment and evaluate_l1_obedience_exam runs deterministically."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    # Exact geometric check on _tick_target_route_angle_hist:
    # Agent at (0, 0) in area 0, walk_next[0, 1] = 1 -> area 1 center is (+X).
    # Lane 0 orders (+100, 0) -> 0 deg; Lane 1 orders (0, +100) -> 90 deg; Lane 2 orders (-100, 0) -> 180 deg.
    state = init_empty_state(jax.random.PRNGKey(0), batch_size=3, caps=map_spec.config.caps)
    centers_xy = map_spec.tables.area_centers[:, :2]
    hop_dir = centers_xy[1] - centers_xy[0]
    hop_unit = hop_dir / jnp.maximum(jnp.hypot(hop_dir[0], hop_dir[1]), jnp.float32(1e-6))
    perp_unit = jnp.array([-hop_unit[1], hop_unit[0]], dtype=jnp.float32)
    pos0 = jnp.broadcast_to(jnp.array([centers_xy[0, 0], centers_xy[0, 1], 0.0], dtype=jnp.float32), (3, 4, 3))
    state = state._replace(
        agents=state.agents._replace(
            alive=jnp.ones((3, 4), dtype=jnp.bool_),
            active_mask=jnp.ones((3, 4), dtype=jnp.bool_),
            pos=pos0,
            area_idx=jnp.zeros((3, 4), dtype=jnp.int32),
            waypoint_area_idx=jnp.full((3, 4), jnp.int32(-1), dtype=jnp.int32),
        )
    )
    targets = jnp.stack(
        [
            centers_xy[0] + jnp.float32(200.0) * hop_unit,
            centers_xy[0] + jnp.float32(200.0) * perp_unit,
            centers_xy[0] - jnp.float32(200.0) * hop_unit,
        ],
        axis=0,
    )
    directive = L1Directive(
        has_directive=jnp.ones((3, 4), dtype=jnp.bool_),
        target_xy=jnp.broadcast_to(targets[:, None, :], (3, 4, 2)),
        watch_yaw=jnp.zeros((3, 4), dtype=jnp.float32),
        urgency=jnp.ones((3, 4), dtype=jnp.float32),
        utility_intent=jnp.zeros((3, 4), dtype=jnp.bool_),
        utility_kind=jnp.zeros((3, 4), dtype=jnp.int8),
    )
    alive_ctrl = jnp.zeros((3, 4), dtype=jnp.bool_).at[:, 0].set(True)
    hist = np.asarray(
        jax.device_get(_tick_target_route_angle_hist(state, directive, map_spec.tables, alive_ctrl=alive_ctrl))
    )
    assert _median_angle_from_hist(hist[0]) == pytest.approx(0.0, abs=1.0)
    assert _median_angle_from_hist(hist[1]) == pytest.approx(90.0, abs=1.0)
    assert _median_angle_from_hist(hist[2]) == pytest.approx(180.0, abs=1.0)

    # End-to-end L1 (include_l2_order=True) + frozen L0: team exam reports target_route_angle_deg and
    # evaluate_l1_obedience_exam reports deterministic obedience metrics across MOVE/TAKE/HOLD/LEAVE.
    l0_res = train_level0_core(
        [map_spec],
        tmp_path / "l0",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            checkpoint_every=1,
            include_l1_directive=True,
            seed=21,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l1_res = train_level1_core(
        [map_spec],
        tmp_path / "l1",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=2,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=4,
            num_rays=8,
            decision_stride=4,
            checkpoint_every=1,
            lower_checkpoint=l0_res.checkpoint_path,
            include_l2_order=True,
            seed=22,
        ),
    )
    assert l1_res.checkpoint_path is not None
    l0_pol = load_core_policy(l0_res.checkpoint_path)
    l1_pol = load_core_policy(l1_res.checkpoint_path)

    team_m = evaluate_policy_on_map(
        map_spec,
        l1_pol,
        lower_policy=l0_pol,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=16, seed=7),
        control_full_team=True,
    )
    assert 0.0 <= team_m.target_route_angle_deg <= 180.0

    ob1 = evaluate_l1_obedience_on_map(
        map_spec,
        l1_pol,
        l0_policy=l0_pol,
        episodes_per_map=4,
        max_ticks=24,
        order_renew_ticks=12,
        seed=42,
    )
    ob2 = evaluate_l1_obedience_exam(
        l1_res.checkpoint_path,
        [map_spec],
        l0_policy=l0_res.checkpoint_path,
        episodes_per_map=4,
        max_ticks=24,
        order_renew_ticks=12,
        seed=42,
    )
    assert isinstance(ob1, L1ObedienceMetrics)
    assert ob1 == ob2
    assert ob1.episodes == 4
    assert ob1.move_take_samples > 0
    assert ob1.hold_alive_ticks > 0
    assert ob1.leave_windows > 0
    assert 0.0 <= ob1.l2_order_target_angle_deg <= 180.0
    assert 0.0 <= ob1.l2_order_hold_within_200u_frac <= 1.0
    assert np.isfinite(ob1.l2_order_leave_progress_u)


def test_l1_10way_utility_mask_and_direct_c4_detonation(tmp_path: Path) -> None:
    """L1 10-way mask enables ORD_DETONATE_C4 only within 2500u, and selecting it detonates C4 directly."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    sim_state, _ = sim_reset(jax.random.PRNGKey(70), map_spec.tables, map_spec.config, batch_size=2)

    # No active C4 -> index 9 (ORD_DETONATE_C4) is masked OFF.
    mask0 = l1_utility_action_mask(sim_state.agents, sim_state.pickups, sim_state.world)
    assert mask0.shape == (2, 4, NUM_L1_UTILITY_CHOICES)
    assert not bool(jnp.any(mask0[:, :, ORD_DETONATE_C4]))

    # Plant own C4 for agent 0: lane 0 within 2500u (300u away), lane 1 beyond 2500u (2600u away).
    ag0_pos = sim_state.agents.pos[:, 0, :]
    c4_pos = jnp.stack(
        [
            ag0_pos[0] + jnp.asarray([300.0, 0.0, 0.0], dtype=jnp.float32),
            ag0_pos[1] + jnp.asarray([C4_DETONATE_MAX_RANGE + 100.0, 0.0, 0.0], dtype=jnp.float32),
        ],
        axis=0,
    )
    world_with_c4 = sim_state.world._replace(
        ordnance_active=sim_state.world.ordnance_active.at[:, 0].set(True),
        ordnance_pos=sim_state.world.ordnance_pos.at[:, 0, :].set(c4_pos),
        ordnance_kind=sim_state.world.ordnance_kind.at[:, 0].set(jnp.int8(ORD_C4)),
        ordnance_owner=sim_state.world.ordnance_owner.at[:, 0].set(jnp.int16(0)),
    )
    mask1 = l1_utility_action_mask(sim_state.agents, sim_state.pickups, world_with_c4)
    assert bool(mask1[0, 0, ORD_DETONATE_C4]) is True
    assert bool(mask1[1, 0, ORD_DETONATE_C4]) is False
    # Other agents cannot detonate agent 0's C4.
    assert bool(mask1[0, 1, ORD_DETONATE_C4]) is False

    # End-to-end: L1 selects ORD_DETONATE_C4 (slot 4 + 9 = 13) -> detonates C4 directly without L0 detonate action!
    l0_res = train_level0_core(
        map_spec,
        tmp_path / "l0_c4",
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
            seed=71,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l0_pol = load_core_policy(l0_res.checkpoint_path)
    _, reset_h1, step_h1 = make_level1_hierarchical_env(
        map_spec.tables,
        map_spec.config,
        lower_policy=l0_pol,
        decision_stride=2,
        batch_size=2,
        rules=map_spec.rules,
        auto_reset=False,
    )
    st0, _ = jax.jit(reset_h1)(jax.random.PRNGKey(72), map_spec.tables)
    st0_c4 = st0._replace(sim_state=st0.sim_state._replace(world=world_with_c4))
    l1_det_act = jnp.full((2, L1_ACTION_DIM), -1.0, dtype=jnp.float32).at[:, 4 + ORD_DETONATE_C4].set(1.0)
    st1, _ = jax.jit(step_h1)(jax.random.PRNGKey(73), st0_c4, l1_det_act, map_spec.tables)
    # C4 detonated and cleared from world.ordnance_active!
    assert not bool(st1.sim_state.world.ordnance_active[0, 0])


def test_joint_l1_repeating_same_utility_kind_does_not_double_pay_fulfilled() -> None:
    """Joint L1 carries utility_fulfilled across strides when utility_kind repeats, resetting only on new orders."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8, enable_rays=True)
    sim_state, _ = sim_reset(jax.random.PRNGKey(80), map_spec.tables, map_spec.config, batch_size=2)

    def _dir(kind: int, active: bool = True) -> L1Directive:
        return L1Directive(
            has_directive=jnp.full((2, 4), active, dtype=jnp.bool_),
            target_xy=jnp.zeros((2, 4, 2), dtype=jnp.float32),
            watch_yaw=jnp.zeros((2, 4), dtype=jnp.float32),
            urgency=jnp.ones((2, 4), dtype=jnp.float32),
            utility_intent=jnp.full((2, 4), kind > ORD_NONE, dtype=jnp.bool_),
            utility_kind=jnp.full((2, 4), kind, dtype=jnp.int8),
        )

    fulfilled_true = jnp.zeros((2, 4), dtype=jnp.bool_).at[0, 0].set(True)
    state_smoke = HierarchicalEnvState(
        sim_state=sim_state,
        lower_hidden=jnp.zeros((2, 4, 16), dtype=jnp.float32),
        l0_hidden=jnp.zeros((2, 4, 1), dtype=jnp.float32),
        active_orders=empty_bot_order(2, 4),
        last_lower_action=jnp.zeros((2, 4, L1_ACTION_DIM), dtype=jnp.float32),
        active_directive=_dir(ORD_SMOKE, active=True),
        utility_fulfilled=fulfilled_true,
    )

    # Repeating the exact same utility_kind (ORD_SMOKE -> ORD_SMOKE) preserves utility_fulfilled=True (no double-pay).
    carried_same = _carry_joint_utility_fulfilled(state_smoke, _dir(ORD_SMOKE, active=True))
    assert bool(carried_same[0, 0]) is True
    assert bool(carried_same[1, 0]) is False

    # Changing utility_kind to a NEW order (ORD_SMOKE -> ORD_FRAG) resets utility_fulfilled to False.
    carried_new = _carry_joint_utility_fulfilled(state_smoke, _dir(ORD_FRAG, active=True))
    assert not bool(jnp.any(carried_new))

    # Clearing utility_kind (ORD_SMOKE -> ORD_NONE) resets utility_fulfilled to False.
    carried_none = _carry_joint_utility_fulfilled(state_smoke, _dir(ORD_NONE, active=True))
    assert not bool(jnp.any(carried_none))


def _make_wall_route_test_tables() -> tuple[Any, float]:
    """Build a synthetic 5-area nav table with a wall blocking 0->2 and an SDF-free unrouted area 3."""
    from mapgen.sim.core.state import NO_INDEX  # noqa: PLC0415

    base_spec = default_training_map_spec(num_agents=2, num_rays=8, enable_rays=True)
    # 0: (100, 100) start; 1: (100, 300) doorway (+Y); 2: (300, 100) behind wall (+X);
    # 3: (100, 180) unrouted SDF-free (+Y); 4: (500, 100) unreachable behind wall.
    centers = jnp.array(
        [
            [100.0, 100.0, 0.0],
            [100.0, 300.0, 0.0],
            [300.0, 100.0, 0.0],
            [100.0, 180.0, 0.0],
            [500.0, 100.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    d12 = float(np.hypot(200.0, 200.0))
    walk_dist = np.full((5, 5), np.float32(np.inf), dtype=np.float32)
    np.fill_diagonal(walk_dist, 0.0)
    walk_dist[0, 1] = walk_dist[1, 0] = 200.0
    walk_dist[1, 2] = walk_dist[2, 1] = d12
    walk_dist[0, 2] = walk_dist[2, 0] = 200.0 + d12

    walk_next = np.full((5, 5), NO_INDEX, dtype=np.int32)
    np.fill_diagonal(walk_next, np.arange(5, dtype=np.int32))
    walk_next[0, 1], walk_next[1, 0] = 1, 0
    walk_next[1, 2], walk_next[2, 1] = 2, 1
    walk_next[0, 2], walk_next[2, 0] = 1, 1

    sdf = np.full((40, 40), 32.0, dtype=np.float32)
    sdf[11:14, :] = -16.0  # wall at x in [176..224]
    tables = base_spec.tables._replace(
        area_centers=centers,
        num_areas=jnp.int32(5),
        walk_dist=jnp.asarray(walk_dist),
        walk_next=jnp.asarray(walk_next),
        walk_target_col=None,
        area_grid=None,
        area_grid_meta=None,
        hull_sdf_stand=jnp.asarray(sdf),
    )
    return tables, 200.0 + d12


def test_route_projected_hierarchy_obs_around_wall_and_direct_when_clear() -> None:
    """L2 order and L1 directive projections route around walls via walk_next and stay direct when clear."""
    from mapgen.sim.core.hierarchy import project_l1_directive_obs_agent  # noqa: PLC0415
    from mapgen.sim.core.step_waypoints import WAYPOINT_STUCK_TICKS  # noqa: PLC0415
    from mapgen.sim.core.waypoints_pallas import _WAYPOINT_STUCK_TICKS  # noqa: PLC0415

    assert WAYPOINT_STUCK_TICKS == 15
    assert _WAYPOINT_STUCK_TICKS == 15

    tables, expected_route_dist = _make_wall_route_test_tables()
    agents = SimpleNamespace(
        pos=jnp.array([[[100.0, 100.0, 0.0]]], dtype=jnp.float32),
        yaw=jnp.array([[0.0]], dtype=jnp.float32),
        area_idx=jnp.array([[0]], dtype=jnp.int32),
    )

    def _order_to(tx: float, ty: float) -> BotOrder:
        return BotOrder(
            goal_kind=jnp.array([[GOAL_TAKE]], dtype=jnp.int8),
            target_xy=jnp.array([[[tx, ty]]], dtype=jnp.float32),
            urgency=jnp.array([[1.0]], dtype=jnp.float32),
            utility_intent=jnp.array([[False]], dtype=jnp.bool_),
            has_order=jnp.array([True], dtype=jnp.bool_),
        )

    def _dir_to(tx: float, ty: float) -> L1Directive:
        return L1Directive(
            has_directive=jnp.array([[True]], dtype=jnp.bool_),
            target_xy=jnp.array([[[tx, ty]]], dtype=jnp.float32),
            watch_yaw=jnp.array([[0.0]], dtype=jnp.float32),
            urgency=jnp.array([[1.0]], dtype=jnp.float32),
            utility_intent=jnp.array([[False]], dtype=jnp.bool_),
            utility_kind=jnp.array([[ORD_NONE]], dtype=jnp.int8),
        )

    # 1) Wall separates agent (area 0) from target (area 2 at (300, 100)):
    #    - tables=None: straight through wall (+X -> fwd=1, right=0, dist=200)
    #    - tables=tables: routes via doorway area 1 at (100, 300) (+Y -> fwd=0, right=-1, dist=200+d12)
    ord_wall, dir_wall = _order_to(300.0, 100.0), _dir_to(300.0, 100.0)
    np.testing.assert_allclose(
        np.asarray(project_l2_order_obs(ord_wall, agents))[0, 0, 5:8],
        [1.0, 0.0, 200.0 / L2_ORDER_DIST_SCALE],
        atol=1e-5,
    )
    l2_routed = np.asarray(project_l2_order_obs(ord_wall, agents, tables=tables))[0, 0]
    np.testing.assert_allclose(
        l2_routed[5:8], [0.0, -1.0, min(expected_route_dist / L2_ORDER_DIST_SCALE, 1.0)], atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(
            project_l2_order_obs(ord_wall, agents, tables=tables, target_area=jnp.array([[2]], dtype=jnp.int32))
        )[0, 0],
        l2_routed,
        atol=1e-6,
    )

    np.testing.assert_allclose(
        np.asarray(project_l1_directive_obs(dir_wall, agents))[0, 0, 0:3],
        [1.0, 0.0, 200.0 / L1_TARGET_SCALE],
        atol=1e-5,
    )
    l1_routed = np.asarray(project_l1_directive_obs(dir_wall, agents, tables=tables))[0, 0]
    np.testing.assert_allclose(l1_routed[0:3], [0.0, -1.0, min(expected_route_dist / L1_TARGET_SCALE, 1.0)], atol=1e-5)
    np.testing.assert_allclose(
        np.asarray(
            project_l1_directive_obs_agent(
                dir_wall, agents, 0, tables=tables, target_area=jnp.array([2], dtype=jnp.int32)
            )
        )[0],
        l1_routed,
        atol=1e-6,
    )

    # 2) Same nav area (area 0 -> (130, 100)): direct Euclidean vector.
    ord_same, dir_same = _order_to(130.0, 100.0), _dir_to(130.0, 100.0)
    np.testing.assert_allclose(
        np.asarray(project_l2_order_obs(ord_same, agents, tables=tables))[0, 0, 5:8],
        [1.0, 0.0, 30.0 / L2_ORDER_DIST_SCALE],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(project_l1_directive_obs(dir_same, agents, tables=tables))[0, 0, 0:3],
        [1.0, 0.0, 30.0 / L1_TARGET_SCALE],
        atol=1e-5,
    )

    # 3) Unrouted area 3 with SDF-free straight line (straight_free=True): direct Euclidean vector.
    ord_free, dir_free = _order_to(100.0, 180.0), _dir_to(100.0, 180.0)
    np.testing.assert_allclose(
        np.asarray(project_l2_order_obs(ord_free, agents, tables=tables))[0, 0, 5:8],
        [0.0, -1.0, 80.0 / L2_ORDER_DIST_SCALE],
        atol=1e-5,
    )
    np.testing.assert_allclose(
        np.asarray(project_l1_directive_obs(dir_free, agents, tables=tables))[0, 0, 0:3],
        [0.0, -1.0, 80.0 / L1_TARGET_SCALE],
        atol=1e-5,
    )

    # 4) Unreachable area 4 behind wall (unrouted & SDF-blocked): clean Euclidean fallback, no NaN/inf.
    l2_unreach = np.asarray(project_l2_order_obs(_order_to(500.0, 100.0), agents, tables=tables))[0, 0]
    l1_unreach = np.asarray(project_l1_directive_obs(_dir_to(500.0, 100.0), agents, tables=tables))[0, 0]
    assert np.all(np.isfinite(l2_unreach))
    assert np.all(np.isfinite(l1_unreach))
    np.testing.assert_allclose(l2_unreach[5:8], [1.0, 0.0, 400.0 / L2_ORDER_DIST_SCALE], atol=1e-5)
    np.testing.assert_allclose(l1_unreach[0:3], [1.0, 0.0, 400.0 / L1_TARGET_SCALE], atol=1e-5)
