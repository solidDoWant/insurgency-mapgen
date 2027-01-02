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
    L1_ACTION_DIM,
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
    train_level2_core,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.exams import CoreExamConfig, evaluate_policy_on_map
from mapgen.sim.core.explosives import ORD_NONE, OrdnanceAction
from mapgen.sim.core.movement import MoveAction, idle_move_action
from mapgen.sim.core.state import NO_INDEX, OUTCOME_ATTACK_WIN, TEAM_SECURITY, SimConfig, SimState, SimStaticTables
from mapgen.sim.core.step import SimAction, sim_reset

FORBIDDEN_ENV_PRIMITIVES = frozenset({"while", "while_loop", "pure_callback", "io_callback", "host_callback"})
_NUM_AGENTS = 4
_NUM_ATTACKERS = _NUM_AGENTS // 2
_NUM_RAYS = 8
_BATCH_SIZE = 2
_HIDDEN_DIM = 16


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


@pytest.fixture(scope="module")
def shared_map_spec() -> Any:
    """Shared synthetic 4-agent map spec reused across all tests for XLA cache hits."""
    return default_training_map_spec(num_agents=_NUM_AGENTS, num_rays=_NUM_RAYS, enable_rays=True)


@pytest.fixture(scope="module")
def frozen_l0_checkpoint(shared_map_spec: Any, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Create one valid frozen L0 checkpoint for the module without triggering L0 PPO compilation."""
    l0_dir = tmp_path_factory.mktemp("l0_frozen")
    l0_res = train_level0_core(
        shared_map_spec,
        l0_dir,
        CoreTrainConfig(
            iterations=0,
            batch_size=_BATCH_SIZE,
            horizon=2,
            hidden_dim=_HIDDEN_DIM,
            num_minibatches=2,
            num_epochs=1,
            num_agents=_NUM_AGENTS,
            num_rays=_NUM_RAYS,
            max_ticks=12,
            seed=7,
            checkpoint_every=0,
        ),
    )
    assert l0_res.checkpoint_path is not None
    return l0_res.checkpoint_path


def test_flat_level1_full_team_controls_all_attackers_and_defenders_use_npc(shared_map_spec: Any) -> None:
    """All N_att attackers receive per-agent L1 actions while defenders run npc_policy."""
    npc = _make_fixed_npc_policy(move_x=0.0, move_y=-1.0)
    env_spec, reset_fn, step_fn = make_level1_env_from_map_spec(
        shared_map_spec,
        decision_stride=2,
        batch_size=_BATCH_SIZE,
        max_ticks=12,
        auto_reset=False,
        npc_policy=npc,
        control_full_team=True,
    )

    expected_obs_dim = obs_dim(shared_map_spec.config.caps)
    assert env_spec.batch_size == _BATCH_SIZE * _NUM_ATTACKERS
    assert env_spec.num_agents == 1
    assert env_spec.obs_spec.shape == (expected_obs_dim,)
    assert env_spec.action_spec.shape == (FLAT_ACTION_DIM,)

    state, obs0 = reset_fn(jax.random.key(0), shared_map_spec.tables)
    assert obs0.shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert jnp.all(jnp.isfinite(obs0))

    # Place attackers and defenders well separated so collision/separation never obscures movement.
    spaced_pos = jnp.asarray(
        [
            [-200.0, -100.0, 0.0],
            [-200.0, 100.0, 0.0],
            [200.0, -100.0, 0.0],
            [200.0, 100.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    state = state._replace(
        agents=state.agents._replace(
            pos=jnp.broadcast_to(spaced_pos[None, :, :], (_BATCH_SIZE, _NUM_AGENTS, 3)),
            yaw=jnp.zeros((_BATCH_SIZE, _NUM_AGENTS), dtype=jnp.float32),
        )
    )

    # Give every attacker a +Y action (opposite to the NPC's -Y action).
    action = jnp.zeros((_BATCH_SIZE * _NUM_ATTACKERS, FLAT_ACTION_DIM), dtype=jnp.float32)
    action = action.at[:, 1].set(1.0)

    jaxpr = jax.make_jaxpr(step_fn)(jax.random.key(1), state, action, shared_map_spec.tables)
    prims = _collect_primitive_names(jaxpr)
    assert not (prims & FORBIDDEN_ENV_PRIMITIVES), f"Forbidden primitives found: {prims & FORBIDDEN_ENV_PRIMITIVES}"

    next_state, out = jax.jit(step_fn)(jax.random.key(1), state, action, shared_map_spec.tables)
    _assert_no_64bit_leaves((next_state, out))
    assert out.obs.shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert out.reward.shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert out.terminated.shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert out.truncated.shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert out.info["final_obs"].shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert jnp.all(jnp.isfinite(out.obs))
    assert jnp.all(jnp.isfinite(out.reward))

    dy = np.asarray(next_state.agents.pos[..., 1] - state.agents.pos[..., 1])
    # All attackers moved +Y (L1 action), all defenders moved -Y (NPC policy).
    assert np.all(dy[:, :_NUM_ATTACKERS] > 1.0), f"Expected all attackers to move +Y, got dy={dy[:, :_NUM_ATTACKERS]}"
    assert np.all(dy[:, _NUM_ATTACKERS:] < -1.0), f"Expected all defenders to move -Y, got dy={dy[:, _NUM_ATTACKERS:]}"


def test_per_agent_dense_shaping_combines_individual_combat_and_shared_objective(shared_map_spec: Any) -> None:
    """Per-agent shaping assigns individual combat terms and shared team objective progress."""
    prev_state, _ = sim_reset(
        jax.random.key(0),
        shared_map_spec.tables,
        shared_map_spec.config,
        batch_size=_BATCH_SIZE,
        rules=shared_map_spec.rules,
    )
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
    assert rew.shape == (_BATCH_SIZE, _NUM_AGENTS)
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


def test_hierarchical_level1_full_team_runs_per_attacker_l0_and_auto_resets(
    shared_map_spec: Any,
    frozen_l0_checkpoint: Path,
) -> None:
    """Hierarchical full-team L1 runs frozen L0 per attacker, preserves defender NPC, and auto-resets."""
    l0_policy = load_core_policy(frozen_l0_checkpoint)
    npc = _make_fixed_npc_policy(move_x=0.0, move_y=-1.0)
    env_spec, reset_fn, step_fn = make_level1_hierarchical_env(
        shared_map_spec.tables,
        shared_map_spec.config,
        lower_policy=l0_policy,
        decision_stride=2,
        batch_size=_BATCH_SIZE,
        rules=shared_map_spec.rules,
        max_ticks=4,
        auto_reset=True,
        npc_policy=npc,
        reward_shaping=DEFAULT_DENSE_SHAPING,
        control_full_team=True,
    )

    expected_obs_dim = obs_dim(shared_map_spec.config.caps)
    assert env_spec.batch_size == _BATCH_SIZE * _NUM_ATTACKERS
    assert env_spec.obs_spec.shape == (expected_obs_dim,)
    assert env_spec.action_spec.shape == (L1_ACTION_DIM,)

    state, obs0 = reset_fn(jax.random.key(0), shared_map_spec.tables)
    assert isinstance(state, HierarchicalEnvState)
    assert obs0.shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert state.lower_hidden.shape == (_BATCH_SIZE, _NUM_AGENTS, _HIDDEN_DIM)

    step_jit = jax.jit(step_fn)
    action = jnp.zeros((_BATCH_SIZE * _NUM_ATTACKERS, L1_ACTION_DIM), dtype=jnp.float32)

    # Step 1: 2 ticks (not yet truncated at max_ticks=4); attacker L0 hidden states update, defenders remain zero.
    state1, out1 = step_jit(jax.random.key(1), state, action, shared_map_spec.tables)
    _assert_no_64bit_leaves((state1, out1))
    assert out1.obs.shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert out1.reward.shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert jnp.all(jnp.isfinite(out1.obs))
    assert jnp.all(jnp.isfinite(out1.reward))
    assert float(jnp.max(jnp.abs(state1.lower_hidden[:, :_NUM_ATTACKERS, :]))) > 0.0
    assert float(jnp.max(jnp.abs(state1.lower_hidden[:, _NUM_ATTACKERS:, :]))) == 0.0

    # Step 2: reaches tick 4 -> truncates and auto-resets both sim_state and lower_hidden.
    state2, out2 = step_jit(jax.random.key(2), state1, action, shared_map_spec.tables)
    assert out2.truncated.shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert bool(jnp.all(out2.reset_mask))
    assert jnp.all(jnp.isfinite(out2.obs))
    assert jnp.all(jnp.isfinite(out2.info["final_obs"]))
    assert float(jnp.max(jnp.abs(state2.lower_hidden))) == 0.0
    assert bool(jnp.all(state2.sim_state.tick == 0))


def test_train_level1_core_full_team_with_frozen_l0_and_exam_eval(
    shared_map_spec: Any,
    frozen_l0_checkpoint: Path,
    tmp_path: Path,
) -> None:
    """Full-team L1 PPO trains cleanly with frozen L0, updates weights, and evaluates in exams."""
    common_kwargs: dict[str, Any] = {
        "batch_size": _BATCH_SIZE,
        "horizon": 2,
        "hidden_dim": _HIDDEN_DIM,
        "num_minibatches": 2,
        "num_epochs": 1,
        "num_agents": _NUM_AGENTS,
        "num_rays": _NUM_RAYS,
        "max_ticks": 12,
        "decision_stride": 2,
        "lower_checkpoint": frozen_l0_checkpoint,
        "control_full_team": True,
        "seed": 13,
        "checkpoint_every": 0,
    }
    init_res = train_level1_core(shared_map_spec, tmp_path / "l1_init", CoreTrainConfig(iterations=0, **common_kwargs))
    assert init_res.checkpoint_path is not None
    init_policy = load_core_policy(init_res.checkpoint_path)

    l1_res = train_level1_core(
        shared_map_spec,
        tmp_path / "l1_full_team",
        CoreTrainConfig(iterations=1, **common_kwargs),
    )
    assert l1_res.steps_completed == 1
    assert l1_res.checkpoint_path is not None
    assert all(np.isfinite(v) for v in l1_res.final_metrics.values())

    run_info = json.loads(l1_res.run_info_path.read_text(encoding="utf-8"))
    assert run_info["control_full_team"] is True
    assert run_info["level"] == "level1"

    l1_policy = load_core_policy(l1_res.checkpoint_path)
    l0_policy = load_core_policy(frozen_l0_checkpoint)
    assert l1_policy.meta["level"] == "level1"
    assert l1_policy.meta["obs_dim"] == obs_dim(shared_map_spec.config.caps)
    assert l1_policy.meta["action_dim"] == L1_ACTION_DIM
    max_param_diff = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(
            jax.tree_util.tree_leaves(l1_policy.params),
            jax.tree_util.tree_leaves(init_policy.params),
            strict=True,
        )
    )
    assert max_param_diff > 0.0, "Expected PPO update to modify L1 policy parameters"

    exam_metrics = evaluate_policy_on_map(
        shared_map_spec,
        l1_policy,
        cfg=CoreExamConfig(episodes_per_map=_BATCH_SIZE, max_ticks=8, seed=17),
        lower_policy=l0_policy,
        mode="policy",
        control_full_team=True,
    )
    assert exam_metrics.episodes == _BATCH_SIZE
    assert np.isfinite(exam_metrics.win_rate)
    assert np.isfinite(exam_metrics.mean_reward)


def test_level1_full_team_backwards_compat_and_validation(shared_map_spec: Any, tmp_path: Path) -> None:
    """Default control_full_team=False preserves single-agent batching; invalid combos raise."""
    spec_single, _, _ = make_level1_env_from_map_spec(shared_map_spec, batch_size=_BATCH_SIZE, decision_stride=2)
    assert spec_single.batch_size == _BATCH_SIZE

    res_single = train_level1_core(
        shared_map_spec,
        tmp_path / "l1_single",
        CoreTrainConfig(
            iterations=0,
            batch_size=_BATCH_SIZE,
            horizon=2,
            hidden_dim=_HIDDEN_DIM,
            num_minibatches=2,
            num_epochs=1,
            num_agents=_NUM_AGENTS,
            num_rays=_NUM_RAYS,
            max_ticks=12,
            seed=5,
            checkpoint_every=0,
        ),
    )
    run_info = json.loads(res_single.run_info_path.read_text(encoding="utf-8"))
    assert run_info["control_full_team"] is False

    with pytest.raises(ValueError, match="control_full_team requires num_agents >= 2"):
        CoreTrainConfig(num_agents=1, control_full_team=True)

    with pytest.raises(ValueError, match="control_full_team is only supported for level0 and level1"):
        train_level2_core(
            shared_map_spec,
            tmp_path / "l2_invalid",
            CoreTrainConfig(
                iterations=1,
                batch_size=_BATCH_SIZE,
                horizon=2,
                num_agents=_NUM_AGENTS,
                num_rays=_NUM_RAYS,
                control_full_team=True,
            ),
        )

    with pytest.raises(ValueError, match="control_full_team is not supported with use_pfsp"):
        train_level1_core(
            shared_map_spec,
            tmp_path / "l1_pfsp_invalid",
            CoreTrainConfig(
                iterations=1,
                batch_size=_BATCH_SIZE,
                horizon=2,
                num_agents=_NUM_AGENTS,
                num_rays=_NUM_RAYS,
                use_pfsp=True,
                control_full_team=True,
            ),
        )
