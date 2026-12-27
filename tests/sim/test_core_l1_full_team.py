"""Tests for full-team parameter-shared Level-1 environment wrappers and PPO training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    DEFAULT_DENSE_SHAPING,
    FLAT_ACTION_DIM,
    CoreTrainConfig,
    DenseRewardShaping,
    HierarchicalEnvState,
    compute_dense_step_shaping_per_agent,
    default_training_map_spec,
    load_core_policy,
    make_level1_env_from_map_spec,
    make_level1_hierarchical_env,
    obs_dim,
    train_level0_core,
    train_level1_core,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.exams import CoreExamConfig, evaluate_policy_on_map
from mapgen.sim.core.explosives import ORD_NONE, OrdnanceAction
from mapgen.sim.core.movement import MoveAction, idle_move_action
from mapgen.sim.core.state import NO_INDEX, OUTCOME_ATTACK_WIN, TEAM_SECURITY, SimConfig, SimState, SimStaticTables
from mapgen.sim.core.step import SimAction, sim_reset

FORBIDDEN_ENV_PRIMITIVES = frozenset({"cond", "while", "while_loop", "pure_callback", "io_callback", "host_callback"})


def _assert_no_64bit_leaves(tree: Any) -> None:
    for leaf in jax.tree_util.tree_leaves(tree):
        dtype = getattr(leaf, "dtype", None)
        if dtype is None or jnp.issubdtype(dtype, jax.dtypes.prng_key):
            continue
        assert dtype not in (jnp.float64, jnp.int64, jnp.uint64), f"Found 64-bit leaf {dtype}"


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for val in eqn.params.values():
            if hasattr(val, "jaxpr") or hasattr(val, "eqns"):
                names |= _collect_primitive_names(val)
            elif isinstance(val, (tuple, list)):
                for item in val:
                    if hasattr(item, "jaxpr") or hasattr(item, "eqns"):
                        names |= _collect_primitive_names(item)
    return names


def _make_fixed_npc_policy(*, move_x: float = 0.0, move_y: float = -1.0) -> Any:
    """Return a pure-JAX NPC policy driving every non-controlled slot along a fixed XY vector."""

    def _npc(
        key: jax.Array,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
        *,
        rules: Any = None,
    ) -> SimAction:
        del key, tables, config, rules
        batch_size, num_agents = state.agents.alive.shape
        base = idle_move_action(batch_size, num_agents)
        move_xy = jnp.broadcast_to(
            jnp.asarray([[[move_x, move_y]]], dtype=jnp.float32),
            (batch_size, num_agents, 2),
        )
        move = MoveAction(
            move_xy=move_xy,
            yaw_delta=base.yaw_delta,
            pitch_delta=base.pitch_delta,
            want_stance=base.want_stance,
            want_sprint=base.want_sprint,
            want_jump=base.want_jump,
            want_slide=base.want_slide,
            want_lean=base.want_lean,
        )
        combat = CombatAction(
            fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
            sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        )
        ordnance = OrdnanceAction(
            throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        )
        return SimAction(move=move, combat=combat, ordnance=ordnance)

    return _npc


def test_flat_level1_full_team_controls_all_attackers_and_defenders_use_npc() -> None:
    """All N_att attackers receive per-agent L1 actions while defenders run npc_policy."""
    map_spec = default_training_map_spec(num_agents=8, num_rays=8)
    batch_size = 2
    n_att = 4
    npc = _make_fixed_npc_policy(move_x=0.0, move_y=-1.0)
    env_spec, reset_fn, step_fn = make_level1_env_from_map_spec(
        map_spec,
        decision_stride=4,
        batch_size=batch_size,
        max_ticks=40,
        auto_reset=False,
        npc_policy=npc,
        control_full_team=True,
    )

    expected_obs_dim = obs_dim(map_spec.config.caps)
    assert env_spec.batch_size == batch_size * n_att
    assert env_spec.num_agents == 1
    assert env_spec.obs_spec.shape == (expected_obs_dim,)
    assert env_spec.action_spec.shape == (FLAT_ACTION_DIM,)

    state, obs0 = reset_fn(jax.random.key(0), map_spec.tables)
    assert obs0.shape == (batch_size * n_att, expected_obs_dim)
    assert jnp.all(jnp.isfinite(obs0))

    # Place attackers and defenders well separated so collision/separation never obscures movement.
    spaced_pos = jnp.asarray(
        [
            [-200.0, -300.0, 0.0],
            [-200.0, -100.0, 0.0],
            [-200.0, 100.0, 0.0],
            [-200.0, 300.0, 0.0],
            [200.0, -300.0, 0.0],
            [200.0, -100.0, 0.0],
            [200.0, 100.0, 0.0],
            [200.0, 300.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    state = state._replace(
        agents=state.agents._replace(
            pos=jnp.broadcast_to(spaced_pos[None, :, :], (batch_size, 8, 3)),
            yaw=jnp.zeros((batch_size, 8), dtype=jnp.float32),
        )
    )

    # Give every attacker a +Y action (opposite to the NPC's -Y action).
    action = jnp.zeros((batch_size * n_att, FLAT_ACTION_DIM), dtype=jnp.float32)
    action = action.at[:, 1].set(1.0)

    jaxpr = jax.make_jaxpr(step_fn)(jax.random.key(1), state, action, map_spec.tables)
    prims = _collect_primitive_names(jaxpr)
    assert not (prims & FORBIDDEN_ENV_PRIMITIVES), f"Forbidden primitives found: {prims & FORBIDDEN_ENV_PRIMITIVES}"

    next_state, out = jax.jit(step_fn)(jax.random.key(1), state, action, map_spec.tables)
    _assert_no_64bit_leaves((next_state, out))
    assert out.obs.shape == (batch_size * n_att, expected_obs_dim)
    assert out.reward.shape == (batch_size * n_att,)
    assert out.terminated.shape == (batch_size * n_att,)
    assert out.truncated.shape == (batch_size * n_att,)
    assert out.info["final_obs"].shape == (batch_size * n_att, expected_obs_dim)
    assert jnp.all(jnp.isfinite(out.obs))
    assert jnp.all(jnp.isfinite(out.reward))

    dy = np.asarray(next_state.agents.pos[..., 1] - state.agents.pos[..., 1])
    # All 4 attackers moved +Y (L1 action), all 4 defenders moved -Y (NPC policy).
    assert np.all(dy[:, :n_att] > 1.0), f"Expected all attackers to move +Y, got dy={dy[:, :n_att]}"
    assert np.all(dy[:, n_att:] < -1.0), f"Expected all defenders to move -Y, got dy={dy[:, n_att:]}"


def test_per_agent_dense_shaping_combines_individual_combat_and_shared_objective() -> None:
    """Per-agent shaping assigns individual combat terms and shared team objective progress."""
    map_spec = default_training_map_spec(num_agents=4, num_rays=8)
    prev_state, _ = sim_reset(jax.random.key(0), map_spec.tables, map_spec.config, batch_size=2, rules=map_spec.rules)
    next_state = prev_state._replace(
        objectives=prev_state.objectives._replace(
            capture_progress=jnp.asarray([0.4, 0.2], dtype=jnp.float32),
        )
    )
    # Mark lane 1 as already terminal so its shaping must be zeroed.
    prev_state = prev_state._replace(
        objectives=prev_state.objectives._replace(
            outcome=jnp.asarray([0, OUTCOME_ATTACK_WIN], dtype=jnp.int8),
        )
    )
    step_info = {
        "damage_dealt": jnp.asarray([[50.0, 0.0, 20.0, 0.0], [100.0, 100.0, 0.0, 0.0]], dtype=jnp.float32),
        "kills": jnp.asarray([[1, 0, 0, 0], [1, 0, 0, 0]], dtype=jnp.int32),
        "deaths": jnp.asarray([[0, 1, 0, 0], [0, 0, 1, 0]], dtype=jnp.int32),
        "stage_captured": jnp.asarray([False, True], dtype=jnp.bool_),
    }
    shaping = DenseRewardShaping(
        damage_scale=0.01,
        kill_reward=0.5,
        death_penalty=-0.5,
        capture_progress_scale=0.5,
        stage_complete_reward=1.0,
    )
    rew = np.asarray(
        compute_dense_step_shaping_per_agent(
            prev_state,
            next_state,
            step_info,
            attacking_team=TEAM_SECURITY,
            shaping=shaping,
        )
    )
    assert rew.shape == (2, 4)
    # Lane 0 attacker 0: 0.01*50 + 0.5*1 + 0.5*0.4 = 1.2
    np.testing.assert_allclose(rew[0, 0], 1.2, atol=1e-5)
    # Lane 0 attacker 1: -0.5*1 + 0.5*0.4 = -0.3
    np.testing.assert_allclose(rew[0, 1], -0.3, atol=1e-5)
    # Lane 0 defender 2: 0.01*20 - 0.5*0.4 = 0.0
    np.testing.assert_allclose(rew[0, 2], 0.0, atol=1e-5)
    # Lane 0 defender 3: -0.5*0.4 = -0.2
    np.testing.assert_allclose(rew[0, 3], -0.2, atol=1e-5)
    # Lane 1 was already terminal: all zeros.
    np.testing.assert_allclose(rew[1], 0.0, atol=1e-6)


def test_hierarchical_level1_full_team_runs_per_attacker_l0_and_auto_resets(tmp_path: Path) -> None:
    """Hierarchical full-team L1 runs frozen L0 per attacker, preserves defender NPC, and auto-resets."""
    map_spec = default_training_map_spec(num_agents=8, num_rays=8)
    l0_res = train_level0_core(
        map_spec,
        tmp_path / "l0_run",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=8,
            num_rays=8,
            max_ticks=24,
            seed=7,
            checkpoint_every=0,
        ),
    )
    assert l0_res.checkpoint_path is not None
    l0_policy = load_core_policy(l0_res.checkpoint_path)

    batch_size = 2
    n_att = 4
    npc = _make_fixed_npc_policy(move_x=0.0, move_y=-1.0)
    env_spec, reset_fn, step_fn = make_level1_hierarchical_env(
        map_spec.tables,
        map_spec.config,
        lower_policy=l0_policy,
        decision_stride=6,
        batch_size=batch_size,
        rules=map_spec.rules,
        max_ticks=12,
        auto_reset=True,
        npc_policy=npc,
        reward_shaping=DEFAULT_DENSE_SHAPING,
        control_full_team=True,
    )

    expected_obs_dim = obs_dim(map_spec.config.caps)
    assert env_spec.batch_size == batch_size * n_att
    assert env_spec.obs_spec.shape == (expected_obs_dim,)
    assert env_spec.action_spec.shape == (FLAT_ACTION_DIM,)

    state, obs0 = reset_fn(jax.random.key(0), map_spec.tables)
    assert isinstance(state, HierarchicalEnvState)
    assert obs0.shape == (batch_size * n_att, expected_obs_dim)
    assert state.lower_hidden.shape == (batch_size, 8, 16)

    step_jit = jax.jit(step_fn)
    action = jnp.zeros((batch_size * n_att, FLAT_ACTION_DIM), dtype=jnp.float32)

    # Step 1: 6 ticks (not yet truncated at max_ticks=12); attacker L0 hidden states update, defenders remain zero.
    state1, out1 = step_jit(jax.random.key(1), state, action, map_spec.tables)
    _assert_no_64bit_leaves((state1, out1))
    assert out1.obs.shape == (batch_size * n_att, expected_obs_dim)
    assert out1.reward.shape == (batch_size * n_att,)
    assert jnp.all(jnp.isfinite(out1.obs))
    assert jnp.all(jnp.isfinite(out1.reward))
    assert float(jnp.max(jnp.abs(state1.lower_hidden[:, :n_att, :]))) > 0.0
    assert float(jnp.max(jnp.abs(state1.lower_hidden[:, n_att:, :]))) == 0.0

    # Step 2: reaches tick 12 -> truncates and auto-resets both sim_state and lower_hidden.
    state2, out2 = step_jit(jax.random.key(2), state1, action, map_spec.tables)
    assert out2.truncated.shape == (batch_size * n_att,)
    assert bool(jnp.all(out2.reset_mask))
    assert jnp.all(jnp.isfinite(out2.obs))
    assert jnp.all(jnp.isfinite(out2.info["final_obs"]))
    assert float(jnp.max(jnp.abs(state2.lower_hidden))) == 0.0
    assert bool(jnp.all(state2.sim_state.tick == 0))


def test_train_level1_core_full_team_with_frozen_l0_and_exam_eval(tmp_path: Path) -> None:
    """Full-team L1 PPO trains cleanly with frozen L0 and produces an exam-compatible checkpoint."""
    map_spec = default_training_map_spec(num_agents=8, num_rays=8)
    l0_res = train_level0_core(
        map_spec,
        tmp_path / "l0",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=8,
            num_rays=8,
            max_ticks=24,
            seed=11,
            checkpoint_every=0,
        ),
    )
    assert l0_res.checkpoint_path is not None

    l1_dir = tmp_path / "l1_full_team"
    l1_res = train_level1_core(
        map_spec,
        l1_dir,
        CoreTrainConfig(
            iterations=2,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=8,
            num_rays=8,
            max_ticks=36,
            decision_stride=6,
            lower_checkpoint=l0_res.checkpoint_path,
            control_full_team=True,
            seed=13,
            checkpoint_every=0,
        ),
    )
    assert l1_res.steps_completed == 2
    assert l1_res.checkpoint_path is not None
    assert all(np.isfinite(v) for v in l1_res.final_metrics.values())

    run_info = json.loads(l1_res.run_info_path.read_text(encoding="utf-8"))
    assert run_info["control_full_team"] is True
    assert run_info["level"] == "level1"

    l1_policy = load_core_policy(l1_res.checkpoint_path)
    l0_policy = load_core_policy(l0_res.checkpoint_path)
    assert l1_policy.meta["level"] == "level1"
    assert l1_policy.meta["obs_dim"] == obs_dim(map_spec.config.caps)
    assert l1_policy.meta["action_dim"] == FLAT_ACTION_DIM

    exam_metrics = evaluate_policy_on_map(
        map_spec,
        l1_policy,
        cfg=CoreExamConfig(episodes_per_map=2, max_ticks=24, seed=17),
        lower_policy=l0_policy,
        mode="policy",
        control_full_team=True,
    )
    assert exam_metrics.episodes == 2
    assert np.isfinite(exam_metrics.win_rate)
    assert np.isfinite(exam_metrics.mean_reward)


def test_level1_full_team_backwards_compat_and_validation(tmp_path: Path) -> None:
    """Default control_full_team=False preserves single-agent batching; invalid combos raise."""
    map_spec = default_training_map_spec(num_agents=8, num_rays=8)
    spec_single, _, _ = make_level1_env_from_map_spec(map_spec, batch_size=3, decision_stride=6)
    assert spec_single.batch_size == 3

    res_single = train_level1_core(
        map_spec,
        tmp_path / "l1_single",
        CoreTrainConfig(
            iterations=1,
            batch_size=2,
            horizon=4,
            hidden_dim=16,
            num_minibatches=2,
            num_epochs=1,
            num_agents=8,
            num_rays=8,
            max_ticks=24,
            seed=5,
            checkpoint_every=0,
        ),
    )
    run_info = json.loads(res_single.run_info_path.read_text(encoding="utf-8"))
    assert run_info["control_full_team"] is False

    with pytest.raises(ValueError, match="control_full_team requires num_agents >= 2"):
        CoreTrainConfig(num_agents=1, control_full_team=True)

    with pytest.raises(ValueError, match="control_full_team is only supported for level1"):
        train_level0_core(
            map_spec,
            tmp_path / "l0_invalid",
            CoreTrainConfig(iterations=1, batch_size=2, horizon=4, num_agents=8, num_rays=8, control_full_team=True),
        )

    with pytest.raises(ValueError, match="control_full_team is not supported with use_pfsp"):
        train_level1_core(
            map_spec,
            tmp_path / "l1_pfsp_invalid",
            CoreTrainConfig(
                iterations=1,
                batch_size=2,
                horizon=4,
                num_agents=8,
                num_rays=8,
                use_pfsp=True,
                control_full_team=True,
            ),
        )
