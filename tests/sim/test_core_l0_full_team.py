"""Tests for full-team parameter-shared Level-0 environment wrappers, PPO training, and CLI plans."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    FLAT_ACTION_DIM,
    CoreTrainConfig,
    default_training_map_spec,
    l0_directive_obs_dim,
    load_core_policy,
    make_level0_env_from_map_spec,
    train_level0_core,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.exams_l0 import make_l0_combat_env_from_map_spec
from mapgen.sim.core.explosives import ORD_NONE, OrdnanceAction
from mapgen.sim.core.hierarchy import L0DirectiveEnvState, wrap_level0_env_with_synthetic_directives
from mapgen.sim.core.movement import MoveAction, idle_move_action
from mapgen.sim.core.scripted_policy import scripted_sim_action
from mapgen.sim.core.state import NO_INDEX, SimConfig, SimState, SimStaticTables
from mapgen.sim.core.step import SimAction

FORBIDDEN_ENV_PRIMITIVES = frozenset({"while", "while_loop", "pure_callback", "io_callback", "host_callback"})
_REPO_ROOT = Path(__file__).resolve().parents[2]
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


def _load_train_l0() -> Any:
    script_path = _REPO_ROOT / "scripts" / "train" / "train_l0.py"
    spec = importlib.util.spec_from_file_location("train_l0_full_team_test", script_path)
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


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


def test_level0_env_full_team_controls_all_attackers_with_directives(shared_map_spec: Any) -> None:
    """All N_att attackers receive per-agent L0 actions and directives while defenders run npc_policy."""
    npc = _make_fixed_npc_policy(move_x=0.0, move_y=-1.0)
    env_spec, reset_fn, step_fn = make_level0_env_from_map_spec(
        shared_map_spec,
        batch_size=_BATCH_SIZE,
        max_ticks=12,
        auto_reset=False,
        npc_policy=npc,
        include_l1_directive=True,
        directive_renew_ticks=4,
        control_full_team=True,
    )

    expected_obs_dim = l0_directive_obs_dim(shared_map_spec.config.caps)
    assert env_spec.batch_size == _BATCH_SIZE * _NUM_ATTACKERS
    assert env_spec.num_agents == 1
    assert env_spec.obs_spec.shape == (expected_obs_dim,)
    assert env_spec.action_spec.shape == (FLAT_ACTION_DIM,)

    state, obs0 = reset_fn(jax.random.key(0), shared_map_spec.tables)
    assert isinstance(state, L0DirectiveEnvState)
    assert obs0.shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert jnp.all(jnp.isfinite(obs0))

    spaced_pos = jnp.asarray(
        [
            [-200.0, -100.0, 0.0],
            [-200.0, 100.0, 0.0],
            [200.0, -100.0, 0.0],
            [200.0, 100.0, 0.0],
        ],
        dtype=jnp.float32,
    )
    sim_state = state.sim_state._replace(
        agents=state.sim_state.agents._replace(
            pos=jnp.broadcast_to(spaced_pos[None, :, :], (_BATCH_SIZE, _NUM_AGENTS, 3)),
            yaw=jnp.zeros((_BATCH_SIZE, _NUM_AGENTS), dtype=jnp.float32),
        )
    )
    state = state._replace(sim_state=sim_state)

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
    assert out.info["directive_reward"].shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert out.info["final_obs"].shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert jnp.all(jnp.isfinite(out.obs))
    assert jnp.all(jnp.isfinite(out.reward))

    dy = np.asarray(next_state.sim_state.agents.pos[..., 1] - state.sim_state.agents.pos[..., 1])
    assert np.all(dy[:, :_NUM_ATTACKERS] > 0.5), f"Expected all attackers to move +Y, got dy={dy[:, :_NUM_ATTACKERS]}"
    assert np.all(dy[:, _NUM_ATTACKERS:] < -0.5), f"Expected all defenders to move -Y, got dy={dy[:, _NUM_ATTACKERS:]}"


def test_l0_combat_env_full_team_scripted_mask_and_auto_reset(shared_map_spec: Any) -> None:
    """Combat full-team env sets scripted_viewer_mask=False for attackers, True for defenders, and auto-resets."""
    base_spec, base_reset, base_step = make_l0_combat_env_from_map_spec(
        shared_map_spec,
        batch_size=_BATCH_SIZE,
        max_ticks=2,
        auto_reset=False,
        npc_policy=scripted_sim_action,
        num_allies=1,
        num_enemies=2,
        control_full_team=True,
    )
    env_spec, reset_fn, step_fn = wrap_level0_env_with_synthetic_directives(
        base_spec,
        base_reset,
        base_step,
        controlled_agent=0,
        control_full_team=True,
        auto_reset=True,
        directive_renew_ticks=2,
    )
    expected_obs_dim = l0_directive_obs_dim(shared_map_spec.config.caps)
    assert env_spec.batch_size == _BATCH_SIZE * _NUM_ATTACKERS
    assert env_spec.obs_spec.shape == (expected_obs_dim,)

    state, obs0 = reset_fn(jax.random.key(3), shared_map_spec.tables)
    assert isinstance(state, L0DirectiveEnvState)
    assert obs0.shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    scripted0 = np.asarray(state.sim_state.scripted_viewer_mask)
    assert np.all(~scripted0[:, :_NUM_ATTACKERS]), f"Expected False for controlled attackers, got {scripted0}"
    assert np.all(scripted0[:, _NUM_ATTACKERS:]), f"Expected True for defenders, got {scripted0}"

    step_jit = jax.jit(step_fn)
    action = jnp.zeros((_BATCH_SIZE * _NUM_ATTACKERS, FLAT_ACTION_DIM), dtype=jnp.float32)

    state1, out1 = step_jit(jax.random.key(4), state, action, shared_map_spec.tables)
    _assert_no_64bit_leaves((state1, out1))
    assert out1.obs.shape == (_BATCH_SIZE * _NUM_ATTACKERS, expected_obs_dim)
    assert out1.info["valid_mask"].shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert jnp.all(jnp.isfinite(out1.obs))
    assert jnp.all(jnp.isfinite(out1.reward))
    scripted1 = np.asarray(state1.sim_state.scripted_viewer_mask)
    assert np.all(~scripted1[:, :_NUM_ATTACKERS])
    assert np.all(scripted1[:, _NUM_ATTACKERS:])

    # Step 2 reaches max_ticks=2 -> truncates and auto-resets cleanly.
    state2, out2 = step_jit(jax.random.key(5), state1, action, shared_map_spec.tables)
    assert out2.reset_mask.shape == (_BATCH_SIZE * _NUM_ATTACKERS,)
    assert jnp.all(jnp.isfinite(out2.obs))
    assert jnp.all(jnp.isfinite(out2.info["final_obs"]))
    assert bool(jnp.all(state2.sim_state.tick == 0))


def test_train_level0_core_full_team_updates_weights_and_metrics(shared_map_spec: Any, tmp_path: Path) -> None:
    """Full-team L0 PPO trains cleanly, produces finite losses/metrics, and updates weights."""
    common_kwargs: dict[str, Any] = {
        "batch_size": _BATCH_SIZE,
        "horizon": 2,
        "hidden_dim": _HIDDEN_DIM,
        "num_minibatches": 2,
        "num_epochs": 1,
        "num_agents": _NUM_AGENTS,
        "num_rays": _NUM_RAYS,
        "max_ticks": 12,
        "include_l1_directive": True,
        "control_full_team": True,
        "seed": 19,
        "checkpoint_every": 0,
    }
    init_res = train_level0_core(shared_map_spec, tmp_path / "l0_init", CoreTrainConfig(iterations=0, **common_kwargs))
    assert init_res.checkpoint_path is not None
    init_policy = load_core_policy(init_res.checkpoint_path)

    l0_res = train_level0_core(
        shared_map_spec,
        tmp_path / "l0_full_team",
        CoreTrainConfig(iterations=1, **common_kwargs),
    )
    assert l0_res.steps_completed == 1
    assert l0_res.checkpoint_path is not None
    assert all(np.isfinite(v) for v in l0_res.final_metrics.values())

    run_info = json.loads(l0_res.run_info_path.read_text(encoding="utf-8"))
    assert run_info["control_full_team"] is True
    assert run_info["level"] == "level0"

    l0_policy = load_core_policy(l0_res.checkpoint_path)
    assert l0_policy.meta["level"] == "level0"
    assert l0_policy.meta["obs_dim"] == l0_directive_obs_dim(shared_map_spec.config.caps)
    assert l0_policy.meta["action_dim"] == FLAT_ACTION_DIM
    max_param_diff = max(
        float(jnp.max(jnp.abs(a - b)))
        for a, b in zip(
            jax.tree_util.tree_leaves(l0_policy.params),
            jax.tree_util.tree_leaves(init_policy.params),
            strict=True,
        )
    )
    assert max_param_diff > 0.0, "Expected PPO update to modify L0 policy parameters"


def test_train_l0_dry_run_control_full_team_and_backwards_compat(shared_map_spec: Any, tmp_path: Path) -> None:
    """train_l0.py --dry-run --control-full-team keeps Pass 1 single-agent and enables Passes 2-5."""
    train_l0 = _load_train_l0()
    parser = train_l0.build_parser()

    args_default = parser.parse_args(["--maps-dir", str(tmp_path), "--out-dir", str(tmp_path / "out_def"), "--dry-run"])
    plan_default = train_l0.run_training(args_default)
    assert plan_default["hyperparams"]["control_full_team"] is False
    assert all(p["control_full_team"] is False for p in plan_default["curriculum"])

    args_full = parser.parse_args(
        ["--maps-dir", str(tmp_path), "--out-dir", str(tmp_path / "out_ft"), "--dry-run", "--control-full-team"]
    )
    plan_full = train_l0.run_training(args_full)
    assert plan_full["hyperparams"]["control_full_team"] is True
    assert len(plan_full["curriculum"]) == 5
    # Pass 1 (sight_in, num_allies=0) stays single-agent; Passes 2-5 (num_allies > 0) enable full-team.
    assert plan_full["curriculum"][0]["name"] == "sight_in"
    assert plan_full["curriculum"][0]["num_allies"] == 0
    assert plan_full["curriculum"][0]["control_full_team"] is False
    for stage_plan in plan_full["curriculum"][1:]:
        assert stage_plan["num_allies"] > 0
        assert stage_plan["control_full_team"] is True

    # Default control_full_team=False preserves single-agent batching in make_level0_env and train_level0_core.
    spec_single, _, _ = make_level0_env_from_map_spec(shared_map_spec, batch_size=_BATCH_SIZE)
    assert spec_single.batch_size == _BATCH_SIZE

    res_single = train_level0_core(
        shared_map_spec,
        tmp_path / "l0_single",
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

    with pytest.raises(ValueError, match="control_full_team is not supported with use_pfsp"):
        train_level0_core(
            shared_map_spec,
            tmp_path / "l0_pfsp_invalid",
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
