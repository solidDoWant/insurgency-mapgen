"""Tests for wiring frozen Level-0 throw heads into Level-1 and Level-2 environments."""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mapgen.sim.core import (
    COMMANDER_ACTION_DIM,
    FLAT_ACTION_DIM,
    OBS_LAYOUT_VERSION,
    BucketCaps,
    LoadedCorePolicy,
    MapSpec,
    ObjectiveRules,
    OrdnanceAction,
    SimAction,
    SimConfig,
    SimState,
    SimStaticTables,
    default_training_map_spec,
    l0_directive_obs_dim,
    l0_obs_dim,
    make_l0_throw_policy,
    make_level0_env,
    make_level1_env,
    make_level2_commander_env,
)
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_THROW_UNDERHAND_IDX,
    MAX_PITCH_DELTA_DEG,
    MAX_YAW_DELTA_DEG,
)
from mapgen.sim.core.explosives import (
    DEFAULT_THROW_SPEED,
    ORD_FRAG,
    ORD_NONE,
    UNDERHAND_THROW_SPEED,
    make_ordnance_action,
    view_throw_velocity,
)
from mapgen.sim.core.movement import wrap_yaw
from mapgen.sim.core.state import STANCE_CROUCH, STANCE_STAND
from mapgen.sim.core.step import idle_sim_action
from mapgen.sim.core.train_runner_config import CoreTrainConfig
from mapgen.sim.core.train_runner_loop import _build_level_env
from mapgen.sim.rl_norm import init_popart, init_running_stats
from mapgen.sim.rl_rnn import GRUCellBlock
from mapgen.sim.rl_trainer_core import ActorCriticParams

FORBIDDEN_64BIT_DTYPES = {np.dtype("float64"), np.dtype("int64"), np.dtype("uint64")}
FORBIDDEN_ENV_PRIMITIVES = {
    "while",
    "while_loop",
    "pure_callback",
    "io_callback",
    "debug_callback",
    "host_callback",
    "outside_call",
}


def _collect_primitive_names(closed_jaxpr: Any) -> set[str]:
    """Recursively collect primitive names from a ClosedJaxpr and nested subjaxprs."""
    names: set[str] = set()
    jaxpr = closed_jaxpr.jaxpr if hasattr(closed_jaxpr, "jaxpr") else closed_jaxpr
    for eqn in jaxpr.eqns:
        names.add(eqn.primitive.name)
        for val in eqn.params.values():
            if hasattr(val, "eqns") or hasattr(val, "jaxpr"):
                names.update(_collect_primitive_names(val))
            elif isinstance(val, (tuple, list)):
                for item in val:
                    if hasattr(item, "eqns") or hasattr(item, "jaxpr"):
                        names.update(_collect_primitive_names(item))
    return names


def _assert_no_64bit_leaves(tree: Any) -> None:
    """Assert that no array leaf in ``tree`` carries a 64-bit dtype."""
    for leaf in jax.tree_util.tree_leaves(tree):
        if isinstance(leaf, (jax.Array, np.ndarray)):
            assert np.dtype(leaf.dtype) not in FORBIDDEN_64BIT_DTYPES, f"Found 64-bit dtype {leaf.dtype}"


def _make_deterministic_l0_throw_policy(
    caps: BucketCaps,
    *,
    yaw_raw: float = 0.0,
    pitch_raw: float = 0.0,
    deploy_raw: float = 4.0,
    underhand_raw: float = -4.0,
    with_directive: bool = True,
    hidden_dim: int = 8,
) -> LoadedCorePolicy:
    """Build a minimal frozen Level-0 policy with fixed tanh-Gaussian throw-head outputs."""
    obs_width = l0_directive_obs_dim(caps) if with_directive else l0_obs_dim(caps)
    gru = GRUCellBlock(hidden_size=hidden_dim)
    gru_params = gru.init(
        jax.random.PRNGKey(0),
        jnp.zeros((1, hidden_dim), dtype=jnp.float32),
        jnp.zeros((1, hidden_dim), dtype=jnp.float32),
        jnp.zeros((1,), dtype=jnp.bool_),
    )
    pi_b = (
        jnp.zeros((FLAT_ACTION_DIM,), dtype=jnp.float32)
        .at[2]
        .set(jnp.float32(yaw_raw))
        .at[3]
        .set(jnp.float32(pitch_raw))
        .at[FLAT_DEPLOY_UTILITY_IDX]
        .set(jnp.float32(deploy_raw))
        .at[FLAT_THROW_UNDERHAND_IDX]
        .set(jnp.float32(underhand_raw))
    )
    params = ActorCriticParams(
        enc_w1=jnp.zeros((obs_width, hidden_dim), dtype=jnp.float32),
        enc_b1=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        enc_w2=jnp.zeros((hidden_dim, hidden_dim), dtype=jnp.float32),
        enc_b2=jnp.zeros((hidden_dim,), dtype=jnp.float32),
        gru=gru_params,
        pi_w=jnp.zeros((hidden_dim, FLAT_ACTION_DIM), dtype=jnp.float32),
        pi_b=pi_b,
        pi_log_std=jnp.zeros((FLAT_ACTION_DIM,), dtype=jnp.float32),
        v_w=jnp.zeros((hidden_dim, 1), dtype=jnp.float32),
        v_b=jnp.zeros((1,), dtype=jnp.float32),
    )
    return LoadedCorePolicy(
        params=params,
        obs_norm=init_running_stats((obs_width,)),
        popart_state=init_popart(),
        meta={
            "obs_dim": obs_width,
            "action_dim": FLAT_ACTION_DIM,
            "level": "level0",
            "config": {"use_obs_norm": False, "action_dist": "tanh_gaussian", "decision_stride": 1},
            "extra_meta": {
                "obs_layout_version": OBS_LAYOUT_VERSION,
                "action_layout_version": ACTION_LAYOUT_VERSION,
            },
        },
        act_fn=lambda obs, h, d: (
            jnp.zeros((obs.shape[0], FLAT_ACTION_DIM), dtype=jnp.float32),
            h,
            jnp.zeros((obs.shape[0],), dtype=jnp.float32),
        ),
    )


def _open_box_spec(num_agents: int = 4, num_rays: int = 4) -> MapSpec:
    spec = default_training_map_spec(num_agents=num_agents, num_rays=num_rays)
    config = replace(spec.config, dt=0.1, enable_rays=True, enable_explosives=True)
    rules = ObjectiveRules(num_stages=1, round_time_ticks=200)
    return spec._replace(config=config, rules=rules)


def _open_box_tables(num_agents: int = 4, num_rays: int = 4) -> tuple[SimStaticTables, SimConfig, ObjectiveRules]:
    spec = _open_box_spec(num_agents=num_agents, num_rays=num_rays)
    return spec.tables, spec.config, spec.rules


@pytest.mark.parametrize("with_directive", [False, True])
def test_make_l0_throw_policy_uses_learned_aim_underhand_and_stance_vel(with_directive: bool) -> None:
    """Frozen L0 throw wrapper uses learned yaw/pitch, overhand/underhand mode, and thrower velocity."""
    tables, config, rules = _open_box_tables(num_agents=4)
    _, reset_l0, _ = make_level0_env(tables, config, batch_size=2, rules=rules, max_ticks=80, auto_reset=False)
    s0, _ = jax.jit(reset_l0)(jax.random.key(1), tables)
    s0 = s0._replace(
        agents=s0.agents._replace(
            yaw=jnp.zeros_like(s0.agents.yaw),
            pitch=jnp.zeros_like(s0.agents.pitch),
            vel=jnp.broadcast_to(
                jnp.asarray([60.0, -30.0, 0.0], dtype=jnp.float32)[None, None, :], s0.agents.vel.shape
            ),
            stance=jnp.full_like(s0.agents.stance, STANCE_CROUCH),
            frag_stock=jnp.ones_like(s0.agents.frag_stock),
        )
    )

    yaw_raw, pitch_raw = 0.8, 0.5
    over_l0 = _make_deterministic_l0_throw_policy(
        config.caps, yaw_raw=yaw_raw, pitch_raw=pitch_raw, underhand_raw=-4.0, with_directive=with_directive
    )
    under_l0 = _make_deterministic_l0_throw_policy(
        config.caps, yaw_raw=yaw_raw, pitch_raw=pitch_raw, underhand_raw=4.0, with_directive=with_directive
    )
    over_fn = make_l0_throw_policy(over_l0, config, tables=tables, rules=rules, max_ticks=80)
    under_fn = make_l0_throw_policy(under_l0, config, tables=tables, rules=rules, max_ticks=80)

    agent_ids = jnp.arange(config.caps.agents, dtype=jnp.int32)
    target_xy = s0.agents.pos[..., :2] + jnp.asarray([200.0, 0.0], dtype=jnp.float32)

    jaxpr = jax.make_jaxpr(over_fn)(s0, jax.random.key(2), agent_ids, target_xy)
    assert not (_collect_primitive_names(jaxpr) & FORBIDDEN_ENV_PRIMITIVES)

    over_out = jax.jit(over_fn)(s0, jax.random.key(2), agent_ids, target_xy)
    under_out = jax.jit(under_fn)(s0, jax.random.key(2), agent_ids, target_xy)
    _assert_no_64bit_leaves(over_out)
    _assert_no_64bit_leaves(under_out)

    exp_yaw = wrap_yaw(jnp.float32(np.tanh(yaw_raw) * MAX_YAW_DELTA_DEG))
    exp_pitch = jnp.float32(np.tanh(pitch_raw) * MAX_PITCH_DELTA_DEG)
    exp_over_vel = view_throw_velocity(
        jnp.full_like(s0.agents.yaw, exp_yaw),
        jnp.full_like(s0.agents.pitch, exp_pitch),
        s0.agents.stance,
        thrower_vel=s0.agents.vel,
        underhand=jnp.zeros_like(s0.agents.alive, dtype=jnp.bool_),
    )
    exp_under_vel = view_throw_velocity(
        jnp.full_like(s0.agents.yaw, exp_yaw),
        jnp.full_like(s0.agents.pitch, exp_pitch),
        s0.agents.stance,
        thrower_vel=s0.agents.vel,
        underhand=jnp.ones_like(s0.agents.alive, dtype=jnp.bool_),
    )
    np.testing.assert_allclose(np.asarray(over_out.throw_vel), np.asarray(exp_over_vel), atol=1e-4)
    np.testing.assert_allclose(np.asarray(under_out.throw_vel), np.asarray(exp_under_vel), atol=1e-4)
    assert over_out.throw_underhand is not None
    assert not bool(jnp.any(over_out.throw_underhand))
    assert under_out.throw_underhand is not None
    assert bool(jnp.all(under_out.throw_underhand))
    # Underhand speed is strictly slower than overhand speed for the same thrower velocity.
    assert float(jnp.linalg.norm(under_out.throw_vel[0, 0] - s0.agents.vel[0, 0])) < float(
        jnp.linalg.norm(over_out.throw_vel[0, 0] - s0.agents.vel[0, 0])
    )
    assert UNDERHAND_THROW_SPEED < DEFAULT_THROW_SPEED


def test_l0_and_l1_same_throw_head_match_landing_point() -> None:
    """Level 0 and Level 1 with the same throw head produce identical grenade trajectories and landing points."""
    tables, config, rules = _open_box_tables(num_agents=4)
    yaw_raw, pitch_raw = 0.65, 0.35
    underhand_raw = 4.0
    l0_policy = _make_deterministic_l0_throw_policy(
        config.caps, yaw_raw=yaw_raw, pitch_raw=pitch_raw, deploy_raw=4.0, underhand_raw=underhand_raw
    )
    throw_fn = make_l0_throw_policy(l0_policy, config, tables=tables, rules=rules, max_ticks=80, allow_cook=False)

    _, reset_l0, step_l0 = make_level0_env(tables, config, batch_size=2, rules=rules, max_ticks=80, auto_reset=False)
    _, reset_l1, step_l1 = make_level1_env(
        tables,
        config,
        decision_stride=1,
        batch_size=2,
        rules=rules,
        max_ticks=80,
        controlled_agent=0,
        auto_reset=False,
        throw_policy=throw_fn,
    )

    s0_l0, _ = jax.jit(reset_l0)(jax.random.key(11), tables)
    s0_l1, _ = jax.jit(reset_l1)(jax.random.key(11), tables)
    base_agents = s0_l0.agents._replace(
        yaw=jnp.zeros_like(s0_l0.agents.yaw),
        pitch=jnp.zeros_like(s0_l0.agents.pitch),
        vel=jnp.zeros_like(s0_l0.agents.vel),
        stance=jnp.full_like(s0_l0.agents.stance, STANCE_STAND),
        frag_stock=jnp.ones_like(s0_l0.agents.frag_stock),
    )
    s0_l0 = s0_l0._replace(agents=base_agents)
    s0_l1 = s0_l1._replace(agents=base_agents)

    # Level 0 applies the exact same yaw/pitch/deploy/underhand head outputs directly.
    l0_throw_act = (
        jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32)
        .at[:, 2]
        .set(jnp.float32(np.tanh(yaw_raw)))
        .at[:, 3]
        .set(jnp.float32(np.tanh(pitch_raw)))
        .at[:, FLAT_DEPLOY_UTILITY_IDX]
        .set(jnp.float32(1.0))
        .at[:, FLAT_THROW_UNDERHAND_IDX]
        .set(jnp.float32(1.0))
    )
    # Level 1 only requests a throw (yaw/pitch/underhand come from the wired L0 throw policy).
    l1_throw_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
    idle_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32)

    s_l0, _ = jax.jit(step_l0)(jax.random.key(12), s0_l0, l0_throw_act, tables)
    s_l1, _ = jax.jit(step_l1)(jax.random.key(12), s0_l1, l1_throw_act, tables)

    assert int(jnp.sum(s_l0.world.ordnance_active[0])) == 1
    assert int(jnp.sum(s_l1.world.ordnance_active[0])) == 1
    np.testing.assert_allclose(
        np.asarray(s_l0.world.ordnance_vel[0, 0]),
        np.asarray(s_l1.world.ordnance_vel[0, 0]),
        atol=1e-4,
    )

    # Advance both grenades for 10 ticks and confirm identical flight/landing position.
    for step_idx in range(10):
        k = jax.random.key(100 + step_idx)
        s_l0, _ = jax.jit(step_l0)(k, s_l0, idle_act, tables)
        s_l1, _ = jax.jit(step_l1)(k, s_l1, idle_act, tables)

    np.testing.assert_allclose(
        np.asarray(s_l0.world.ordnance_pos[0, 0]),
        np.asarray(s_l1.world.ordnance_pos[0, 0]),
        atol=1e-3,
    )


def _find_owner_ordnance(sim_s: SimState, owner: int) -> tuple[int, np.ndarray]:
    """Return ``(kind, vel)`` for the single active ordnance owned by ``owner`` in lane 0."""
    active = np.asarray(sim_s.world.ordnance_active[0])
    owners = np.asarray(sim_s.world.ordnance_owner[0])
    kinds = np.asarray(sim_s.world.ordnance_kind[0])
    vels = np.asarray(sim_s.world.ordnance_vel[0])
    idx = [i for i in range(len(active)) if active[i] and int(owners[i]) == owner]
    assert len(idx) == 1, f"Expected 1 active ordnance for owner {owner}, got {idx}"
    return int(kinds[idx[0]]), vels[idx[0]]


def test_l2_commander_invokes_l0_throw_policy_and_leaves_scripted_npcs_untouched() -> None:
    """L2 commander delegates controlled throws to L0 throw policy while scripted NPCs keep scripted throws."""
    tables, config, rules = _open_box_tables(num_agents=4)
    l0_policy = _make_deterministic_l0_throw_policy(
        config.caps, yaw_raw=0.9, pitch_raw=0.4, deploy_raw=4.0, underhand_raw=4.0
    )
    throw_fn = make_l0_throw_policy(l0_policy, config, tables=tables, rules=rules, max_ticks=80, allow_cook=False)
    npc_scripted_vel = jnp.asarray([180.0, 240.0, 120.0], dtype=jnp.float32)

    def _scripted_npc_thrower(
        key: Any,
        state: SimState,
        params: SimStaticTables,
        cfg: SimConfig,
        *,
        rules: ObjectiveRules | None = None,
    ) -> SimAction:
        del key, params, cfg, rules
        batch_size, num_agents = state.agents.alive.shape
        base = idle_sim_action(batch_size, num_agents)
        is_t0 = state.tick == jnp.int32(0)
        tk = jnp.zeros((batch_size, num_agents), dtype=jnp.int8).at[:, 2].set(jnp.where(is_t0, ORD_FRAG, ORD_NONE))
        tv = (
            jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32)
            .at[:, 2, :]
            .set(jnp.where(is_t0[:, None], npc_scripted_vel[None, :], jnp.float32(0.0)))
        )
        ord_act: OrdnanceAction = make_ordnance_action(
            throw_kind=tk, throw_vel=tv, detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        )
        return base._replace(ordnance=ord_act)

    common_kw: dict[str, Any] = {
        "decision_stride": 2,
        "batch_size": 2,
        "rules": rules,
        "max_ticks": 80,
        "controlled_agent": 0,
        "auto_reset": False,
        "npc_policy": _scripted_npc_thrower,
        "min_order_hold_ticks": 0,
    }
    _, reset_def, step_def = make_level2_commander_env(tables, config, throw_policy=None, **common_kw)
    _, reset_l0, step_l0 = make_level2_commander_env(tables, config, throw_policy=throw_fn, **common_kw)

    def _prep_state(h_state: Any) -> Any:
        sim_s = h_state.sim_state
        pos = sim_s.agents.pos.at[:, 0, 0].set(jnp.float32(0.0)).at[:, 0, 1].set(jnp.float32(0.0))
        agents = sim_s.agents._replace(
            pos=pos,
            yaw=jnp.zeros_like(sim_s.agents.yaw),
            pitch=jnp.zeros_like(sim_s.agents.pitch),
            vel=jnp.zeros_like(sim_s.agents.vel),
            frag_stock=jnp.ones_like(sim_s.agents.frag_stock),
        )
        ctrl_mask = jnp.broadcast_to(jnp.asarray([True, False, False, False], dtype=jnp.bool_)[None, :], (2, 4))
        return h_state._replace(sim_state=sim_s._replace(agents=agents, controlled_mask=ctrl_mask))

    h0_def = _prep_state(jax.jit(reset_def)(jax.random.key(31), tables)[0])
    h0_l0 = _prep_state(jax.jit(reset_l0)(jax.random.key(31), tables)[0])

    cmd_act = jnp.zeros((2, COMMANDER_ACTION_DIM), dtype=jnp.float32).at[:, 0].set(1.0).at[:, 21:].set(-1.0)
    for g in range(4):
        base = 1 + g * 5
        cmd_act = cmd_act.at[:, base + 1].set(0.2).at[:, base + 4].set(1.0)

    h1_def, _ = jax.jit(step_def)(jax.random.key(32), h0_def, cmd_act, tables)
    h1_l0, _ = jax.jit(step_l0)(jax.random.key(32), h0_l0, cmd_act, tables)

    kind_def_0, vel_def_0 = _find_owner_ordnance(h1_def.sim_state, owner=0)
    kind_l0_0, vel_l0_0 = _find_owner_ordnance(h1_l0.sim_state, owner=0)
    assert kind_def_0 == ORD_FRAG
    assert kind_l0_0 == ORD_FRAG
    assert not np.allclose(vel_def_0[:2], vel_l0_0[:2], atol=1e-2)

    exp_yaw = wrap_yaw(jnp.float32(np.tanh(0.9) * MAX_YAW_DELTA_DEG))
    exp_pitch = jnp.float32(np.tanh(0.4) * MAX_PITCH_DELTA_DEG)
    exp_l0_vel = np.asarray(
        view_throw_velocity(
            jnp.asarray(exp_yaw, dtype=jnp.float32),
            jnp.asarray(exp_pitch, dtype=jnp.float32),
            h0_l0.sim_state.agents.stance[0, 0],
            thrower_vel=jnp.zeros((3,), dtype=jnp.float32),
            underhand=jnp.bool_(True),
        )
    )
    np.testing.assert_allclose(vel_l0_0[:2], exp_l0_vel[:2], atol=1e-2)

    # Scripted NPC slot 2 kept its scripted throw velocity untouched (not overridden by L0 throw policy).
    kind_l0_2, vel_l0_2 = _find_owner_ordnance(h1_l0.sim_state, owner=2)
    assert kind_l0_2 == ORD_FRAG
    np.testing.assert_allclose(vel_l0_2[:2], np.asarray(npc_scripted_vel[:2]), atol=1e-2)


def test_l0_throw_policy_hold_to_cook_persists_across_ticks() -> None:
    """With allow_cook=True, L0 throw policy starts cooking with L0 underhand flag and holds across ticks."""
    tables, config, rules = _open_box_tables(num_agents=4)
    l0_policy = _make_deterministic_l0_throw_policy(
        config.caps, yaw_raw=0.5, pitch_raw=0.2, deploy_raw=4.0, underhand_raw=4.0
    )
    throw_fn = make_l0_throw_policy(l0_policy, config, tables=tables, rules=rules, max_ticks=80, allow_cook=True)

    _, reset_l1, step_l1 = make_level1_env(
        tables,
        config,
        decision_stride=2,
        batch_size=2,
        rules=rules,
        max_ticks=80,
        controlled_agent=0,
        auto_reset=False,
        throw_policy=throw_fn,
    )
    s0, _ = jax.jit(reset_l1)(jax.random.key(41), tables)
    s0 = s0._replace(agents=s0.agents._replace(frag_stock=jnp.ones_like(s0.agents.frag_stock)))
    throw_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_DEPLOY_UTILITY_IDX].set(1.0)
    s1, _ = jax.jit(step_l1)(jax.random.key(42), s0, throw_act, tables)

    # Agent 0 is actively cooking an underhand frag (not immediately launched on tick 0).
    assert int(s1.agents.cooking_kind[0, 0]) == ORD_FRAG
    assert bool(s1.agents.cooking_underhand[0, 0]) is True
    assert int(jnp.sum(s1.world.ordnance_active[0])) == 0


def test_train_runner_wires_l0_throw_policy_into_flat_l1_and_respects_disable_flag() -> None:
    """_build_level_env wires make_l0_throw_policy into flat L1 when l0_policy is provided and enabled."""
    map_spec = _open_box_spec(num_agents=4)
    tables, config = map_spec.tables, map_spec.config
    l0_policy = _make_deterministic_l0_throw_policy(
        config.caps, yaw_raw=0.9, pitch_raw=0.3, deploy_raw=4.0, underhand_raw=4.0
    )

    cfg_on = CoreTrainConfig(batch_size=2, max_ticks=80, use_l0_throw_policy=True)
    cfg_off = CoreTrainConfig(batch_size=2, max_ticks=80, use_l0_throw_policy=False)

    _, reset_on, step_on = _build_level_env(
        "level1",
        map_spec,
        cfg_on,
        stride=2,
        resolved_npc=None,
        track_pickups=False,
        lower_policy=None,
        l0_policy=l0_policy,
    )
    _, reset_off, step_off = _build_level_env(
        "level1",
        map_spec,
        cfg_off,
        stride=2,
        resolved_npc=None,
        track_pickups=False,
        lower_policy=None,
        l0_policy=l0_policy,
    )

    s0_on, _ = jax.jit(reset_on)(jax.random.key(51), tables)
    s0_off, _ = jax.jit(reset_off)(jax.random.key(51), tables)
    s0_on = s0_on._replace(agents=s0_on.agents._replace(frag_stock=jnp.ones_like(s0_on.agents.frag_stock)))
    s0_off = s0_off._replace(agents=s0_off.agents._replace(frag_stock=jnp.ones_like(s0_off.agents.frag_stock)))
    throw_act = jnp.zeros((2, FLAT_ACTION_DIM), dtype=jnp.float32).at[:, FLAT_DEPLOY_UTILITY_IDX].set(1.0)

    s1_on, _ = jax.jit(step_on)(jax.random.key(52), s0_on, throw_act, tables)
    s1_off, _ = jax.jit(step_off)(jax.random.key(52), s0_off, throw_act, tables)

    # With use_l0_throw_policy=True, L0's cook + underhand head is active; with False, immediate overhand throw fires.
    assert int(s1_on.agents.cooking_kind[0, 0]) == ORD_FRAG
    assert bool(s1_on.agents.cooking_underhand[0, 0]) is True
    assert int(jnp.sum(s1_off.world.ordnance_active[0])) == 1
    assert int(s1_off.world.ordnance_kind[0, 0]) == ORD_FRAG
