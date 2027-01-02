"""Level-1 hierarchical environment and shared multi-tick stride carry helpers.

Provides :func:`make_level1_hierarchical_env` (single-agent and parameter-shared full-team
modes) where Level-1 emits 6-dim directives at the decision stride and a frozen Level-0
policy executes at every inner 0.1 s tick, along with the shared stride carry helpers used
by both Level-1 and Level-2 hierarchical environments.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    DenseRewardShaping,
    NpcPolicyFn,
    ThrowPolicyFn,
    _finalize_step_info,
    _resolve_tick_action,
    _select_lane_mask,
    _validate_controlled_agent,
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
    decode_flat_action_for_layout,
    decode_per_agent_flat_actions_for_layout,
    extract_commander_obs,
    slice_flat_action_for_layout,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.explosives import ORD_DETONATE_C4, latch_ordered_utility_kind, ordnance_action_mask
from mapgen.sim.core.hierarchy_directives import (
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    BotOrder,
    HierarchicalEnvState,
    L1Directive,
    _HierStrideCarry,
    _init_l2_order_route_state,
    _l2_order_progress_reward_with_next,
    _maybe_renew_l2_orders,
    decode_l1_directive,
    empty_bot_order,
    empty_l1_directive,
    l1_order_obs_dim,
    project_l1_directive_obs,
    project_l2_order_obs,
    sample_synthetic_l2_orders,
)
from mapgen.sim.core.hierarchy_frozen import (
    can_use_l0_only_obs,
    eval_frozen_policy_single,
    policy_action_layout_version,
    policy_hidden_dim,
    validate_lower_policy_obs_dim,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import npc_scripted_lane_mask
from mapgen.sim.core.state import SimConfig, SimState, SimStaticTables
from mapgen.sim.core.step import (
    _build_obs,
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    build_obs_agents,
    build_obs_single,
    l0_obs_dim,
    obs_dim,
    randomize_episode_round_clock,
    randomize_episode_stage,
    sim_reset,
    sim_step,
)
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    ResetFn,
    StepFn,
    StepOut,
    auto_reset_step,
    make_step_out,
)


def _init_hier_stride_carry(
    env_state: HierarchicalEnvState,
    *,
    resolved_batch: int,
    step_obs_dim: int,
    num_agents: int,
) -> _HierStrideCarry:
    """Create initial zeroed :class:`_HierStrideCarry` before running a decision stride ``lax.scan``."""
    return _HierStrideCarry(
        state=env_state.sim_state,
        lower_hidden=env_state.lower_hidden,
        l0_hidden=env_state.l0_hidden,
        last_lower_action=env_state.last_lower_action,
        active_directive=env_state.active_directive,
        final_obs=jnp.zeros((resolved_batch, step_obs_dim), dtype=jnp.float32),
        reward=jnp.zeros((resolved_batch,), dtype=jnp.float32),
        terminated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        truncated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        done=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        stage_captured=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        team_kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        deaths=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        damage_dealt=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        team_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        blast_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        cache_damage=jnp.zeros((resolved_batch,), dtype=jnp.float32),
    )


def _compute_hier_step_reward(
    prev_state: SimState,
    stepped_state: SimState,
    out: StepOut,
    *,
    controlled_agent: int,
    attacking_team: int,
    reward_shaping: DenseRewardShaping | None,
    controlled_mask: jax.Array | None = None,
    tables: SimStaticTables | None = None,
    move_xy: jax.Array | None = None,
) -> jax.Array:
    """Compute per-tick reward combining outcome reward and optional dense shaping."""
    step_reward = out.reward[:, controlled_agent].astype(jnp.float32)
    if reward_shaping is None:
        return step_reward
    return step_reward + compute_dense_step_shaping(
        prev_state,
        stepped_state,
        out.info,
        controlled_agent=controlled_agent,
        attacking_team=attacking_team,
        shaping=reward_shaping,
        controlled_mask=controlled_mask,
        tables=tables,
        move_xy=move_xy,
    )


def _update_hier_stride_carry(
    carry: _HierStrideCarry,
    *,
    stepped_state: SimState,
    next_lower_h: jax.Array,
    next_l0_h: jax.Array,
    next_last_lower_action: jax.Array | None = None,
    next_active_directive: L1Directive | None = None,
    step_obs: jax.Array,
    step_reward: jax.Array,
    out: StepOut,
) -> _HierStrideCarry:
    """Update :class:`_HierStrideCarry` for one inner tick while freezing already-done lanes."""
    was_done = carry.done
    active = ~was_done
    resolved_last_lower = carry.last_lower_action if next_last_lower_action is None else next_last_lower_action
    resolved_directive = carry.active_directive if next_active_directive is None else next_active_directive
    return _HierStrideCarry(
        state=_select_lane_mask(was_done, carry.state, stepped_state),
        lower_hidden=jnp.where(was_done[:, None, None], carry.lower_hidden, next_lower_h),
        l0_hidden=jnp.where(was_done[:, None, None], carry.l0_hidden, next_l0_h),
        last_lower_action=jnp.where(was_done[:, None, None], carry.last_lower_action, resolved_last_lower),
        active_directive=_select_lane_mask(was_done, carry.active_directive, resolved_directive),
        final_obs=jnp.where(was_done[:, None], carry.final_obs, step_obs),
        reward=jnp.where(was_done, carry.reward, carry.reward + step_reward),
        terminated=jnp.where(was_done, carry.terminated, out.terminated),
        truncated=jnp.where(was_done, carry.truncated, out.truncated),
        done=jnp.logical_or(was_done, jnp.logical_or(out.terminated, out.truncated)),
        stage_captured=carry.stage_captured | (active & out.info["stage_captured"]),
        kills=jnp.where(active[:, None], carry.kills + out.info["kills"], carry.kills),
        team_kills=jnp.where(active[:, None], carry.team_kills + out.info["team_kills"], carry.team_kills),
        deaths=jnp.where(active[:, None], carry.deaths + out.info["deaths"], carry.deaths),
        damage_dealt=jnp.where(active[:, None], carry.damage_dealt + out.info["damage_dealt"], carry.damage_dealt),
        team_damage=jnp.where(active[:, None], carry.team_damage + out.info["team_damage"], carry.team_damage),
        blast_damage=jnp.where(active[:, None], carry.blast_damage + out.info["blast_damage"], carry.blast_damage),
        cache_damage=jnp.where(active, carry.cache_damage + out.info["cache_damage"], carry.cache_damage),
    )


def _init_hier_team_stride_carry(
    env_state: HierarchicalEnvState,
    *,
    resolved_batch: int,
    n_att: int,
    step_obs_dim: int,
    num_agents: int,
) -> _HierStrideCarry:
    """Create initial zeroed :class:`_HierStrideCarry` for a full-team Level-1 stride."""
    return _HierStrideCarry(
        state=env_state.sim_state,
        lower_hidden=env_state.lower_hidden,
        l0_hidden=env_state.l0_hidden,
        last_lower_action=env_state.last_lower_action,
        active_directive=env_state.active_directive,
        final_obs=jnp.zeros((resolved_batch, n_att, step_obs_dim), dtype=jnp.float32),
        reward=jnp.zeros((resolved_batch, n_att), dtype=jnp.float32),
        terminated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        truncated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        done=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        stage_captured=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        team_kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        deaths=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        damage_dealt=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        team_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        blast_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        cache_damage=jnp.zeros((resolved_batch,), dtype=jnp.float32),
    )


def _finalize_hier_team_step_out(
    final_carry: _HierStrideCarry,
    active_orders: BotOrder,
    *,
    resolved_batch: int,
    n_att: int,
    step_obs_dim: int,
    valid_mask: jax.Array,
    auto_reset: bool,
    reset_key: PRNGKey,
    reset_fn: ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    params: SimStaticTables,
    utility_fulfilled: jax.Array | None = None,
    cached_obs_dim: int | None = None,
) -> tuple[HierarchicalEnvState, StepOut]:
    """Flatten hierarchical full-team stride outputs to ``B * N_att`` lanes with optional auto-reset."""
    policy_batch = resolved_batch * n_att
    resolved_fulfilled = (
        jnp.zeros(final_carry.state.agents.alive.shape, dtype=jnp.bool_)
        if utility_fulfilled is None
        else utility_fulfilled.astype(jnp.bool_)
    )
    post_hier = HierarchicalEnvState(
        sim_state=final_carry.state,
        lower_hidden=final_carry.lower_hidden,
        l0_hidden=final_carry.l0_hidden,
        active_orders=active_orders,
        last_lower_action=final_carry.last_lower_action,
        active_directive=final_carry.active_directive,
        utility_fulfilled=resolved_fulfilled,
        cached_l0_obs=None if cached_obs_dim is None else final_carry.final_obs[:, :, :cached_obs_dim],
    )
    final_obs_flat = final_carry.final_obs.reshape((policy_batch, step_obs_dim))
    reward_flat = final_carry.reward.reshape((policy_batch,))
    term_flat = jnp.broadcast_to(final_carry.terminated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))
    trunc_flat = jnp.broadcast_to(final_carry.truncated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))

    if auto_reset:
        done_b = jnp.logical_or(final_carry.terminated, final_carry.truncated)
        done_flat = jnp.logical_or(term_flat, trunc_flat)
        reset_hier, reset_obs_flat = reset_fn(reset_key, params)
        next_hier = _select_lane_mask(done_b, reset_hier, post_hier)
        next_obs_flat = jnp.where(done_flat[:, None], reset_obs_flat, final_obs_flat)
    else:
        next_hier = post_hier
        next_obs_flat = final_obs_flat

    base_info: dict[str, Any] = {
        "outcome": final_carry.state.objectives.outcome,
        "tick": final_carry.state.tick,
        "stage_captured": final_carry.stage_captured,
        "kills": final_carry.kills,
        "team_kills": final_carry.team_kills,
        "deaths": final_carry.deaths,
        "damage_dealt": final_carry.damage_dealt,
        "team_damage": final_carry.team_damage,
        "blast_damage": final_carry.blast_damage,
        "cache_damage": final_carry.cache_damage,
        "episode_return": final_carry.state.episode_return,
        "valid_mask": valid_mask,
        "terminal_timeout": trunc_flat,
    }
    info = _finalize_step_info(base_info, final_obs_flat, None)
    return next_hier, make_step_out(next_obs_flat, reward_flat, term_flat, trunc_flat, info=info)


def _reset_level1_sim_state(
    key: PRNGKey,
    params: SimStaticTables,
    config: SimConfig,
    *,
    resolved_batch: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    randomize_stage: bool,
    randomize_round_clock: bool,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
    scripted_viewer_mask: jax.Array | None = None,
    obs_stop_agent: int | None = None,
) -> tuple[SimState, jax.Array]:
    """Reset the underlying simulator state for Level-1 hierarchical environments."""
    zones = params.objective_zones
    eff_stages = (
        int(zones.shape[1] if zones.ndim == 3 else zones.shape[0])
        if zones is not None
        else int(active_rules.num_stages)
    )
    run_stage_rand = randomize_stage and active_rules.num_stages > 1
    stage_refreshes_perc = run_stage_rand and (eff_stages > 1 or cache_near_spawn_prob > 0.0)
    obs_dirty = run_stage_rand or randomize_round_clock
    slice_obs = obs_stop_agent is not None
    sim_state, full_obs = sim_reset(
        key,
        params,
        config,
        batch_size=resolved_batch,
        rules=active_rules,
        skip_perception=stage_refreshes_perc,
        skip_obs=obs_dirty or slice_obs,
        scripted_viewer_mask=scripted_viewer_mask,
    )
    if run_stage_rand:
        k_stage = jax.random.fold_in(key, 7)
        sim_state = randomize_episode_stage(
            k_stage,
            sim_state,
            params,
            active_rules,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            config=config,
            scripted_viewer_mask=scripted_viewer_mask,
        )
    if randomize_round_clock:
        k_clock = jax.random.fold_in(key, 8)
        sim_state = randomize_episode_round_clock(k_clock, sim_state, active_rules, max_ticks=resolved_max_ticks)
    if slice_obs:
        assert obs_stop_agent is not None
        full_obs = build_obs_agents(
            sim_state,
            config,
            start_agent=0,
            stop_agent=obs_stop_agent,
            max_ticks=resolved_max_ticks,
            tables=params,
        )
    elif obs_dirty:
        full_obs = _build_obs(sim_state, config, max_ticks=resolved_max_ticks, tables=params)
    return sim_state, full_obs


def _build_l1_reset_state_and_obs(
    key: PRNGKey,
    params: SimStaticTables,
    config: SimConfig,
    *,
    resolved_batch: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    lower_h_dim: int,
    randomize_stage: bool,
    randomize_round_clock: bool,
    include_l2_order: bool,
    l2_order_dropout_prob: float,
    n_att: int | None,
    controlled_agent: int = 0,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
    npc_policy: NpcPolicyFn | None = None,
    cached_obs_dim: int | None = None,
) -> tuple[HierarchicalEnvState, jax.Array]:
    """Reset sim state, sample optional synthetic L2 orders, and build initial L1 state and obs."""
    num_agents = config.caps.agents
    lane_mask = npc_scripted_lane_mask(npc_policy, resolved_batch)
    reset_scripted_mask = (
        None
        if lane_mask is None
        else (
            lane_mask[:, None]
            & (
                (jnp.arange(num_agents, dtype=jnp.int32) >= jnp.int32(n_att))
                if n_att is not None
                else (jnp.arange(num_agents, dtype=jnp.int32) != jnp.int32(controlled_agent))
            )[None, :]
        )
    )
    k_reset, k_ord = jax.random.split(key) if include_l2_order else (key, key)
    sim_state, full_obs = _reset_level1_sim_state(
        k_reset,
        params,
        config,
        resolved_batch=resolved_batch,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
        scripted_viewer_mask=reset_scripted_mask,
        obs_stop_agent=n_att,
    )
    if include_l2_order:
        orders = sample_synthetic_l2_orders(k_ord, sim_state, params, dropout_prob=l2_order_dropout_prob)
        proj = (
            project_l2_order_obs(orders, sim_state.agents, agent_slice=(0, n_att))
            if n_att is not None
            else project_l2_order_obs(orders, sim_state.agents, agent_slice=(controlled_agent, controlled_agent + 1))
        )
    else:
        orders = empty_bot_order(resolved_batch, num_agents)
        proj = None
    if n_att is not None:
        base_obs = full_obs
        obs_3d = jnp.concatenate([base_obs, proj], axis=-1) if proj is not None else base_obs
        obs = obs_3d.reshape((resolved_batch * n_att, int(obs_3d.shape[-1])))
        cached_l0_obs = None if cached_obs_dim is None else base_obs[:, :, :cached_obs_dim]
    else:
        base_obs = extract_commander_obs(full_obs, sim_state, controlled_agent=controlled_agent, controlled_mask=None)
        obs = jnp.concatenate([base_obs, proj[:, 0, :]], axis=-1) if proj is not None else base_obs
        cached_l0_obs = None if cached_obs_dim is None else base_obs[:, :cached_obs_dim]
    hier_state = HierarchicalEnvState(
        sim_state=sim_state,
        lower_hidden=jnp.zeros((resolved_batch, num_agents, lower_h_dim), dtype=jnp.float32),
        l0_hidden=jnp.zeros((resolved_batch, num_agents, 1), dtype=jnp.float32),
        active_orders=orders,
        last_lower_action=jnp.zeros((resolved_batch, num_agents, L1_ACTION_DIM), dtype=jnp.float32),
        active_directive=empty_l1_directive(resolved_batch, num_agents),
        utility_fulfilled=jnp.zeros((resolved_batch, num_agents), dtype=jnp.bool_),
        cached_l0_obs=cached_l0_obs,
    )
    return hier_state, obs


def _single_agent_scripted_mask(
    npc_policy: NpcPolicyFn | None,
    resolved_batch: int,
    num_agents: int,
    controlled_agent: int,
) -> jax.Array | None:
    """Return ``bool[B, A]`` scripted-viewer mask excluding ``controlled_agent``, or ``None``."""
    lane_m = npc_scripted_lane_mask(npc_policy, resolved_batch)
    if lane_m is None:
        return None
    return lane_m[:, None] & (jnp.arange(num_agents, dtype=jnp.int32) != jnp.int32(controlled_agent))[None, :]


def _finalize_l1_stride_obs(
    final_carry: _HierStrideCarry,
    active_orders: BotOrder,
    *,
    prev_tick: jax.Array,
    renew_key: PRNGKey,
    config: SimConfig,
    params: SimStaticTables,
    resolved_max_ticks: int,
    base_obs_dim: int,
    include_l2_order: bool,
    l2_order_dropout_prob: float,
    n_att: int | None,
    controlled_agent: int = 0,
) -> tuple[BotOrder, _HierStrideCarry]:
    """Build full post-stride L1 observation once from ``final_carry.state`` and renew L2 orders if enabled."""
    if n_att is not None:
        final_base_obs = build_obs_agents(
            final_carry.state,
            config,
            start_agent=0,
            stop_agent=n_att,
            max_ticks=resolved_max_ticks,
            tables=params,
        )
    else:
        final_base_obs = build_obs_single(
            final_carry.state,
            config,
            agent_idx=controlled_agent,
            max_ticks=resolved_max_ticks,
            tables=params,
        )
    if not include_l2_order:
        return active_orders, final_carry._replace(final_obs=final_base_obs)
    next_orders, refreshed_obs = _maybe_renew_l2_orders(
        renew_key,
        final_carry.state,
        active_orders,
        prev_tick=prev_tick,
        final_obs=final_base_obs,
        tables=params,
        base_obs_dim=base_obs_dim,
        dropout_prob=l2_order_dropout_prob,
        n_att=n_att,
        controlled_agent=controlled_agent,
    )
    return next_orders, final_carry._replace(final_obs=refreshed_obs)


def _init_l1_order_route_carry(
    sim_state: SimState,
    orders: BotOrder,
    params: SimStaticTables,
    *,
    include_l2_order: bool,
    resolved_batch: int,
    n_att: int | None,
    controlled_agent: int = 0,
) -> tuple[jax.Array | None, jax.Array, jax.Array]:
    """Initialize hoisted ``order_target_area`` and initial ``(dist, reach)`` carry for an L1 stride."""
    if include_l2_order:
        return _init_l2_order_route_state(
            sim_state,
            orders,
            params,
            n_att=n_att,
            controlled_agent=controlled_agent,
        )
    shape = (resolved_batch, n_att) if n_att is not None else (resolved_batch,)
    return None, jnp.zeros(shape, dtype=jnp.float32), jnp.zeros(shape, dtype=jnp.bool_)


def _step_l1_order_route_reward(
    prev_state: SimState,
    stepped_state: SimState,
    orders: BotOrder,
    *,
    include_l2_order: bool,
    params: SimStaticTables,
    n_att: int | None,
    controlled_agent: int = 0,
    order_target_area: jax.Array | None,
    prev_order_dist: jax.Array,
    prev_order_reach: jax.Array,
    was_done: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute per-tick L2 order reward and updated ``(dist, reach)`` carry with done-lane freezing."""
    if not include_l2_order:
        return jnp.zeros_like(prev_order_dist), prev_order_dist, prev_order_reach
    order_rew, next_d, next_r = _l2_order_progress_reward_with_next(
        prev_state,
        stepped_state,
        orders,
        tables=params,
        n_att=n_att,
        controlled_agent=controlled_agent,
        target_area=order_target_area,
        prev_route_dist=prev_order_dist,
        prev_route_reach=prev_order_reach,
    )
    done_mask = was_done[:, None] if n_att is not None else was_done
    return order_rew, jnp.where(done_mask, prev_order_dist, next_d), jnp.where(done_mask, prev_order_reach, next_r)


def _resolve_l1_team_tick_obs(
    carry_state: SimState,
    stride_start_tick: jax.Array,
    cached_tick0_obs: jax.Array | None,
    *,
    config: SimConfig,
    n_att: int,
    max_ticks: int,
    params: SimStaticTables,
    use_l0_only_obs: bool,
) -> jax.Array:
    """Return L0 attacker obs, reusing ``cached_tick0_obs`` on tick 0 of the stride."""
    if cached_tick0_obs is None:
        return build_obs_agents(
            carry_state,
            config,
            start_agent=0,
            stop_agent=n_att,
            max_ticks=max_ticks,
            tables=params,
            l0_only=use_l0_only_obs,
        )
    return jax.lax.cond(
        jnp.all(carry_state.tick == stride_start_tick),
        lambda _: cached_tick0_obs,
        lambda _: build_obs_agents(
            carry_state,
            config,
            start_agent=0,
            stop_agent=n_att,
            max_ticks=max_ticks,
            tables=params,
            l0_only=use_l0_only_obs,
        ),
        operand=None,
    )


def _resolve_l1_single_tick_obs(
    carry_state: SimState,
    stride_start_tick: jax.Array,
    cached_tick0_obs: jax.Array | None,
    *,
    config: SimConfig,
    controlled_agent: int,
    max_ticks: int,
    params: SimStaticTables,
    use_l0_only_obs: bool,
) -> jax.Array:
    """Return single-agent L0 obs, reusing ``cached_tick0_obs`` on tick 0 of the stride."""
    if cached_tick0_obs is None:
        return build_obs_single(
            carry_state,
            config,
            agent_idx=controlled_agent,
            max_ticks=max_ticks,
            tables=params,
            l0_only=use_l0_only_obs,
        )
    return jax.lax.cond(
        jnp.all(carry_state.tick == stride_start_tick),
        lambda _: cached_tick0_obs,
        lambda _: build_obs_single(
            carry_state,
            config,
            agent_idx=controlled_agent,
            max_ticks=max_ticks,
            tables=params,
            l0_only=use_l0_only_obs,
        ),
        operand=None,
    )


def _make_level1_hierarchical_team_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    lower_policy: LoadedCorePolicy,
    decision_stride: int,
    batch_size: int | None,
    rules: ObjectiveRules | None,
    max_ticks: int | None,
    auto_reset: bool,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
    reward_shaping: DenseRewardShaping | None,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    include_l2_order: bool = False,
    l2_order_dropout_prob: float = 0.25,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, SimStaticTables],
]:
    """Build a parameter-shared full-team Level-1 environment with frozen per-attacker Level-0."""
    num_agents, n_att = config.caps.agents, config.caps.agents // 2
    if n_att < 1:
        raise ValueError(f"control_full_team requires num_agents >= 2, got {num_agents}")
    validate_lower_policy_obs_dim(lower_policy, config.caps, role="lower policy")
    resolved_batch = _resolve_batch_size(tables, batch_size)
    policy_batch = resolved_batch * n_att
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    base_obs_dim = obs_dim(config.caps)
    step_obs_dim, use_l0_only_obs = (
        (l1_order_obs_dim(config.caps) if include_l2_order else base_obs_dim),
        can_use_l0_only_obs(lower_policy, config.caps),
    )
    lower_h_dim, lower_act_ver = (
        policy_hidden_dim(lower_policy),
        policy_action_layout_version(lower_policy, config.caps),
    )
    lower_raw_obs_dim, pad_slots = (l0_obs_dim(config.caps) if use_l0_only_obs else base_obs_dim), (num_agents - n_att)
    lane_m = npc_scripted_lane_mask(npc_policy, resolved_batch)

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(L1_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=policy_batch,
        num_agents=1,
        max_episode_steps=max(1, math.ceil(resolved_max_ticks / decision_stride)),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[HierarchicalEnvState, jax.Array]:
        return _build_l1_reset_state_and_obs(
            key,
            params,
            config,
            resolved_batch=resolved_batch,
            active_rules=active_rules,
            resolved_max_ticks=resolved_max_ticks,
            lower_h_dim=lower_h_dim,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            n_att=n_att,
            npc_policy=npc_policy,
            cached_obs_dim=lower_raw_obs_dim,
        )

    def _raw_step(
        key: PRNGKey,
        state: HierarchicalEnvState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[HierarchicalEnvState, StepOut]:
        l1_act_flat = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
        if l1_act_flat.shape != (policy_batch, L1_ACTION_DIM):
            raise ValueError(f"Expected action shape {(policy_batch, L1_ACTION_DIM)}, got {l1_act_flat.shape}")

        # Anchor L1 directives in world frame at the L1 stride tick.
        l1_full = jnp.pad(l1_act_flat.reshape((resolved_batch, n_att, L1_ACTION_DIM)), [(0, 0), (0, pad_slots), (0, 0)])
        anchored_directive = decode_l1_directive(l1_full, state.sim_state.agents)

        scan_key, renew_key = jax.random.split(key) if include_l2_order else (key, key)
        valid_mask = (state.sim_state.agents.active_mask[:, :n_att] & state.sim_state.agents.alive[:, :n_att]).reshape(
            (policy_batch,)
        )
        init_carry = _init_hier_team_stride_carry(
            state._replace(active_directive=anchored_directive, last_lower_action=l1_full),
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )
        order_target_area, init_order_dist, init_order_reach = _init_l1_order_route_carry(
            state.sim_state,
            state.active_orders,
            params,
            include_l2_order=include_l2_order,
            resolved_batch=resolved_batch,
            n_att=n_att,
        )

        def _body(
            scan_carry: tuple[_HierStrideCarry, jax.Array, jax.Array],
            tick_key: PRNGKey,
        ) -> tuple[tuple[_HierStrideCarry, jax.Array, jax.Array], None]:
            carry, prev_order_dist, prev_order_reach = scan_carry
            obs_att = _resolve_l1_team_tick_obs(
                carry.state,
                state.sim_state.tick,
                state.cached_l0_obs,
                config=config,
                n_att=n_att,
                max_ticks=resolved_max_ticks,
                params=params,
                use_l0_only_obs=use_l0_only_obs,
            )
            dir_obs_att = project_l1_directive_obs(anchored_directive, carry.state.agents, agent_slice=(0, n_att))
            l0_act_flat, next_att_h_flat = eval_frozen_policy_single(
                lower_policy,
                obs_att.reshape((policy_batch, lower_raw_obs_dim)),
                carry.lower_hidden[:, :n_att, :].reshape((policy_batch, lower_h_dim)),
                jnp.broadcast_to(carry.done[:, None], (resolved_batch, n_att)).reshape((policy_batch,)),
                suffix=dir_obs_att.reshape((policy_batch, L1_DIRECTIVE_DIM)),
                categorical_masks=(
                    ordnance_action_mask(
                        carry.state.agents, carry.state.pickups, carry.state.world, agent_slice=(0, n_att)
                    ).reshape((policy_batch, -1)),
                ),
            )
            next_lower_h = carry.lower_hidden.at[:, :n_att, :].set(
                next_att_h_flat.reshape((resolved_batch, n_att, lower_h_dim))
            )
            # Zero action blending: ONLY L0 outputs raw 10 Hz SimAction controls; L1 owns utility kind & C4 detonation.
            l0_att = slice_flat_action_for_layout(l0_act_flat, action_layout_version=lower_act_ver).reshape(
                (resolved_batch, n_att, -1)
            )
            ctrl_action = decode_per_agent_flat_actions_for_layout(
                jnp.pad(l0_att, [(0, 0), (0, pad_slots), (0, 0)]),
                action_layout_version=lower_act_ver,
                ordered_utility_kind=latch_ordered_utility_kind(
                    anchored_directive.utility_kind, carry.state.agents.cooking_kind
                ),
                detonate_c4=(anchored_directive.utility_kind == jnp.int8(ORD_DETONATE_C4)),
            )
            if carry.state.gear is None:
                ctrl_action = ctrl_action._replace(gear_toggles=None)
            att_mask = carry.state.agents.active_mask & (
                carry.state.agents.team == jnp.int8(active_rules.attacking_team)
            )
            step_key, tick_action = _resolve_tick_action(
                tick_key,
                carry.state,
                ctrl_action,
                params,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=0,
                controlled_mask=att_mask,
                npc_policy=npc_policy,
                throw_policy=throw_policy,
            )
            stepped_state, out = sim_step(
                step_key,
                carry.state,
                tick_action,
                params,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
                scripted_viewer_mask=None if lane_m is None else (lane_m[:, None] & (~att_mask)),
                skip_obs=True,
            )
            was_done = carry.done
            active = ~was_done
            step_reward = out.reward[:, :n_att].astype(jnp.float32)
            if reward_shaping is not None:
                step_reward = step_reward + compute_dense_step_shaping_per_agent(
                    carry.state,
                    stepped_state,
                    out.info,
                    attacking_team=active_rules.attacking_team,
                    shaping=reward_shaping,
                    tables=params,
                    max_ticks=resolved_max_ticks,
                    move_xy=tick_action.move.move_xy,
                    agent_slice=(0, n_att),
                )
            order_rew, next_order_dist, next_order_reach = _step_l1_order_route_reward(
                carry.state,
                stepped_state,
                state.active_orders,
                include_l2_order=include_l2_order,
                params=params,
                n_att=n_att,
                order_target_area=order_target_area,
                prev_order_dist=prev_order_dist,
                prev_order_reach=prev_order_reach,
                was_done=was_done,
            )
            step_reward = step_reward + order_rew
            next_carry = _HierStrideCarry(
                state=_select_lane_mask(was_done, carry.state, stepped_state),
                lower_hidden=jnp.where(was_done[:, None, None], carry.lower_hidden, next_lower_h),
                l0_hidden=carry.l0_hidden,
                last_lower_action=carry.last_lower_action,
                active_directive=carry.active_directive,
                final_obs=carry.final_obs,
                reward=jnp.where(was_done[:, None], carry.reward, carry.reward + step_reward),
                terminated=jnp.where(was_done, carry.terminated, out.terminated),
                truncated=jnp.where(was_done, carry.truncated, out.truncated),
                done=jnp.logical_or(was_done, jnp.logical_or(out.terminated, out.truncated)),
                stage_captured=carry.stage_captured | (active & out.info["stage_captured"]),
                kills=jnp.where(active[:, None], carry.kills + out.info["kills"], carry.kills),
                team_kills=jnp.where(active[:, None], carry.team_kills + out.info["team_kills"], carry.team_kills),
                deaths=jnp.where(active[:, None], carry.deaths + out.info["deaths"], carry.deaths),
                damage_dealt=jnp.where(
                    active[:, None], carry.damage_dealt + out.info["damage_dealt"], carry.damage_dealt
                ),
                team_damage=jnp.where(active[:, None], carry.team_damage + out.info["team_damage"], carry.team_damage),
                blast_damage=jnp.where(
                    active[:, None], carry.blast_damage + out.info["blast_damage"], carry.blast_damage
                ),
                cache_damage=jnp.where(active, carry.cache_damage + out.info["cache_damage"], carry.cache_damage),
            )
            return (next_carry, next_order_dist, next_order_reach), None

        (final_carry, _, _), _ = jax.lax.scan(
            _body, (init_carry, init_order_dist, init_order_reach), jax.random.split(scan_key, decision_stride)
        )
        next_orders, final_carry = _finalize_l1_stride_obs(
            final_carry,
            state.active_orders,
            prev_tick=state.sim_state.tick,
            renew_key=renew_key,
            config=config,
            params=params,
            resolved_max_ticks=resolved_max_ticks,
            base_obs_dim=base_obs_dim,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            n_att=n_att,
        )
        return _finalize_hier_team_step_out(
            final_carry,
            next_orders,
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            valid_mask=valid_mask,
            auto_reset=False,
            reset_key=key,
            reset_fn=reset_fn,
            params=params,
            cached_obs_dim=lower_raw_obs_dim,
        )

    step_fn: StepFn[HierarchicalEnvState, jax.Array, SimStaticTables] = (
        auto_reset_step(_raw_step, reset_fn, agents_per_env=n_att) if auto_reset else _raw_step
    )
    return spec, reset_fn, step_fn


def make_level1_hierarchical_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    lower_policy: LoadedCorePolicy,
    decision_stride: int = 6,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    control_full_team: bool = False,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    include_l2_order: bool = False,
    l2_order_dropout_prob: float = 0.25,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, SimStaticTables],
]:
    """Build a Level-1 environment that runs a frozen Level-0 policy at every inner 0.1 s tick."""
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    if control_full_team:
        return _make_level1_hierarchical_team_env(
            tables,
            config,
            lower_policy=lower_policy,
            decision_stride=decision_stride,
            batch_size=batch_size,
            rules=rules,
            max_ticks=max_ticks,
            auto_reset=auto_reset,
            npc_policy=npc_policy,
            throw_policy=throw_policy,
            reward_shaping=reward_shaping,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
        )
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)
    validate_lower_policy_obs_dim(lower_policy, config.caps, role="lower policy")
    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    base_obs_dim = obs_dim(config.caps)
    step_obs_dim = l1_order_obs_dim(config.caps) if include_l2_order else base_obs_dim
    lower_h_dim = policy_hidden_dim(lower_policy)
    use_l0_only_obs = can_use_l0_only_obs(lower_policy, config.caps)
    lower_raw_obs_dim = l0_obs_dim(config.caps) if use_l0_only_obs else base_obs_dim
    l1_single_scripted = _single_agent_scripted_mask(npc_policy, resolved_batch, num_agents, controlled_agent)
    max_decision_steps = max(1, math.ceil(resolved_max_ticks / decision_stride))

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(L1_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=resolved_batch,
        num_agents=1,
        max_episode_steps=max_decision_steps,
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[HierarchicalEnvState, jax.Array]:
        return _build_l1_reset_state_and_obs(
            key,
            params,
            config,
            resolved_batch=resolved_batch,
            active_rules=active_rules,
            resolved_max_ticks=resolved_max_ticks,
            lower_h_dim=lower_h_dim,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            n_att=None,
            controlled_agent=controlled_agent,
            npc_policy=npc_policy,
            cached_obs_dim=lower_raw_obs_dim,
        )

    def _raw_step(
        key: PRNGKey,
        state: HierarchicalEnvState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[HierarchicalEnvState, StepOut]:
        l1_act = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
        if l1_act.shape != (resolved_batch, L1_ACTION_DIM):
            raise ValueError(f"Expected action shape {(resolved_batch, L1_ACTION_DIM)}, got {l1_act.shape}")

        # Anchor L1 directive in world frame at the L1 stride tick.
        l1_full = (
            jnp.zeros((resolved_batch, num_agents, L1_ACTION_DIM), dtype=jnp.float32)
            .at[:, controlled_agent, :]
            .set(l1_act)
        )
        anchored_directive = decode_l1_directive(l1_full, state.sim_state.agents)

        scan_key, renew_key = jax.random.split(key) if include_l2_order else (key, key)
        sub_keys = jax.random.split(scan_key, decision_stride)
        init_carry = _init_hier_stride_carry(
            state._replace(active_directive=anchored_directive, last_lower_action=l1_full),
            resolved_batch=resolved_batch,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )
        order_target_area, init_order_dist, init_order_reach = _init_l1_order_route_carry(
            state.sim_state,
            state.active_orders,
            params,
            include_l2_order=include_l2_order,
            resolved_batch=resolved_batch,
            n_att=None,
            controlled_agent=controlled_agent,
        )

        def _body(
            scan_carry: tuple[_HierStrideCarry, jax.Array, jax.Array],
            tick_key: PRNGKey,
        ) -> tuple[tuple[_HierStrideCarry, jax.Array, jax.Array], None]:
            carry, prev_order_dist, prev_order_reach = scan_carry
            obs_ctrl = _resolve_l1_single_tick_obs(
                carry.state,
                state.sim_state.tick,
                state.cached_l0_obs,
                config=config,
                controlled_agent=controlled_agent,
                max_ticks=resolved_max_ticks,
                params=params,
                use_l0_only_obs=use_l0_only_obs,
            )
            dir_obs_ctrl = project_l1_directive_obs(
                anchored_directive,
                carry.state.agents,
                agent_slice=(controlled_agent, controlled_agent + 1),
            )[:, 0, :]
            l0_act, next_ctrl_h = eval_frozen_policy_single(
                lower_policy,
                obs_ctrl,
                carry.lower_hidden[:, controlled_agent, :],
                carry.done,
                suffix=dir_obs_ctrl,
                categorical_masks=(
                    ordnance_action_mask(
                        carry.state.agents,
                        carry.state.pickups,
                        carry.state.world,
                        agent_slice=(controlled_agent, controlled_agent + 1),
                    )[:, 0, :],
                ),
            )
            next_lower_h = carry.lower_hidden.at[:, controlled_agent, :].set(next_ctrl_h)
            # Zero action blending: ONLY L0 outputs raw 10 Hz SimAction controls; L1 owns utility kind & C4 detonation.
            ctrl_action = decode_flat_action_for_layout(
                l0_act,
                resolved_batch,
                num_agents,
                controlled_agent=controlled_agent,
                action_layout_version=policy_action_layout_version(lower_policy, config.caps),
                ordered_utility_kind=latch_ordered_utility_kind(
                    anchored_directive.utility_kind, carry.state.agents.cooking_kind
                ),
                detonate_c4=(anchored_directive.utility_kind == jnp.int8(ORD_DETONATE_C4)),
            )
            if carry.state.gear is None:
                ctrl_action = ctrl_action._replace(gear_toggles=None)
            step_key, tick_action = _resolve_tick_action(
                tick_key,
                carry.state,
                ctrl_action,
                params,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                controlled_mask=None,
                npc_policy=npc_policy,
                throw_policy=throw_policy,
            )
            stepped_state, out = sim_step(
                step_key,
                carry.state,
                tick_action,
                params,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
                scripted_viewer_mask=l1_single_scripted,
                skip_obs=True,
            )
            step_reward = _compute_hier_step_reward(
                carry.state,
                stepped_state,
                out,
                controlled_agent=controlled_agent,
                attacking_team=active_rules.attacking_team,
                reward_shaping=reward_shaping,
                controlled_mask=None,
                tables=params,
                move_xy=tick_action.move.move_xy,
            )
            order_rew, next_order_dist, next_order_reach = _step_l1_order_route_reward(
                carry.state,
                stepped_state,
                state.active_orders,
                include_l2_order=include_l2_order,
                params=params,
                n_att=None,
                controlled_agent=controlled_agent,
                order_target_area=order_target_area,
                prev_order_dist=prev_order_dist,
                prev_order_reach=prev_order_reach,
                was_done=carry.done,
            )
            step_reward = step_reward + order_rew
            next_carry = _update_hier_stride_carry(
                carry,
                stepped_state=stepped_state,
                next_lower_h=next_lower_h,
                next_l0_h=carry.l0_hidden,
                step_obs=carry.final_obs,
                step_reward=step_reward,
                out=out,
            )
            return (next_carry, next_order_dist, next_order_reach), None

        (final_carry, _, _), _ = jax.lax.scan(_body, (init_carry, init_order_dist, init_order_reach), sub_keys)
        next_orders, final_carry = _finalize_l1_stride_obs(
            final_carry,
            state.active_orders,
            prev_tick=state.sim_state.tick,
            renew_key=renew_key,
            config=config,
            params=params,
            resolved_max_ticks=resolved_max_ticks,
            base_obs_dim=base_obs_dim,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            n_att=None,
            controlled_agent=controlled_agent,
        )
        next_hier = HierarchicalEnvState(
            sim_state=final_carry.state,
            lower_hidden=final_carry.lower_hidden,
            l0_hidden=final_carry.l0_hidden,
            active_orders=next_orders,
            last_lower_action=final_carry.last_lower_action,
            active_directive=final_carry.active_directive,
            utility_fulfilled=jnp.zeros(final_carry.state.agents.alive.shape, dtype=jnp.bool_),
            cached_l0_obs=final_carry.final_obs[:, :lower_raw_obs_dim],
        )
        base_info: dict[str, Any] = {
            "outcome": final_carry.state.objectives.outcome,
            "tick": final_carry.state.tick,
            "stage_captured": final_carry.stage_captured,
            "kills": final_carry.kills,
            "team_kills": final_carry.team_kills,
            "deaths": final_carry.deaths,
            "damage_dealt": final_carry.damage_dealt,
            "team_damage": final_carry.team_damage,
            "blast_damage": final_carry.blast_damage,
            "cache_damage": final_carry.cache_damage,
            "episode_return": final_carry.state.episode_return,
            "terminal_timeout": final_carry.truncated,
        }
        info = _finalize_step_info(base_info, final_carry.final_obs, None)
        return next_hier, make_step_out(
            final_carry.final_obs,
            final_carry.reward,
            final_carry.terminated,
            final_carry.truncated,
            info=info,
        )

    step_fn: StepFn[HierarchicalEnvState, jax.Array, SimStaticTables] = (
        auto_reset_step(_raw_step, reset_fn) if auto_reset else _raw_step
    )
    return spec, reset_fn, step_fn
