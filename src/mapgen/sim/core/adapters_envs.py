"""Single-agent and full-team flat L0/L1/L2 environment factories for unified-core adapters.

Provides ``env_contract`` reset/step builders (:func:`_make_flat_env`,
:func:`_make_flat_team_env`) and tier entry points (:func:`make_level0_env`,
:func:`make_level1_env`, :func:`make_level2_env`, and their ``_from_map_spec``
convenience wrappers). This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from mapgen.sim.core.map_bridge import MapSpec
    from mapgen.sim.core.scripted_policy import ScriptedPolicyParams

from mapgen.sim.core.adapters_actions import (
    FLAT_ACTION_DIM,
    GEAR_TOGGLE_DIM,
    ControlledMaskFn,
    NpcPolicyFn,
    ThrowPolicyFn,
    _decode_step_action,
    _decode_team_step_action,
    _finalize_step_info,
    _resolve_static_control_mask,
    _resolve_step_control_mask,
    _resolve_tick_action,
    _select_lane_mask,
    _StrideCarry,
)
from mapgen.sim.core.adapters_obs import (
    DEFAULT_PICKUP_GRENADE_PROB,
    DEFAULT_PICKUP_REWARD,
    DEFAULT_PICKUP_SPAWN_RADIUS,
    GEAR_OBS_DIM,
    PICKUP_ORDER_OBS_DIM,
    _build_team_gear_obs,
    _build_team_pickup_order_obs,
    _extract_commander_obs,
    _resolve_controlled_mask_tensor,
    _sample_l0_pickup_state,
    _validate_controlled_agent,
    partial_control_obs_dim,
)
from mapgen.sim.core.adapters_shaping import (
    DEFAULT_DENSE_SHAPING,
    DenseRewardShaping,
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import npc_scripted_lane_mask
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    PICKUP_GRENADE,
    TEAM_NONE,
    SimConfig,
    SimState,
    SimStaticTables,
    init_gear_state,
)
from mapgen.sim.core.step import (
    _build_obs,
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    build_obs_single,
    l0_obs_dim,
    obs_dim,
    randomize_episode_round_clock,
    randomize_episode_stage,
    sim_reset,
    sim_step,
    slice_l0_obs,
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


def _validate_defender_range(
    min_defenders: int | None,
    max_defenders: int | None,
) -> bool:
    """Validate optional variable defender bounds and return True when randomization is enabled."""
    if min_defenders is None and max_defenders is None:
        return False
    if min_defenders is not None and min_defenders < 1:
        raise ValueError(f"min_defenders must be >= 1, got {min_defenders}")
    if max_defenders is not None and max_defenders < 1:
        raise ValueError(f"max_defenders must be >= 1, got {max_defenders}")
    if min_defenders is not None and max_defenders is not None and min_defenders > max_defenders:
        raise ValueError(f"min_defenders ({min_defenders}) must be <= max_defenders ({max_defenders})")
    return True


def _apply_variable_defenders(
    key: PRNGKey,
    state: SimState,
    *,
    attacking_team: int,
    min_defenders: int | None,
    max_defenders: int | None,
) -> SimState:
    """Randomize active defender count per lane by masking excess defender slots on reset.

    Keeps the fixed padded agent axis ``A`` unchanged so XLA never recompiles across counts.
    """
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    is_def = agents.active_mask & (agents.team != jnp.int8(attacking_team)) & (agents.team != jnp.int8(TEAM_NONE))
    def_rank = jnp.cumsum(is_def.astype(jnp.int32), axis=1) - jnp.int32(1)
    avail_def = jnp.sum(is_def.astype(jnp.int32), axis=1)

    lo_raw = jnp.int32(1) if min_defenders is None else jnp.int32(min_defenders)
    hi_raw = avail_def if max_defenders is None else jnp.minimum(jnp.int32(max_defenders), avail_def)
    hi = jnp.maximum(hi_raw, jnp.int32(1))
    lo = jnp.minimum(jnp.maximum(lo_raw, jnp.int32(1)), hi)
    span = jnp.maximum(hi - lo + jnp.int32(1), jnp.int32(1))
    u = jax.random.uniform(key, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
    sampled = lo + jnp.floor(u * span.astype(jnp.float32)).astype(jnp.int32)
    target_count = jnp.minimum(jnp.minimum(sampled, hi), avail_def)

    drop_def = is_def & (def_rank >= target_count[:, None])
    new_active = agents.active_mask & (~drop_def)
    new_alive = agents.alive & new_active
    return state._replace(agents=agents._replace(active_mask=new_active, alive=new_alive))


def _resolve_level1_npc_policy(
    npc_policy: NpcPolicyFn | None,
    opponent_mix: Sequence[ScriptedPolicyParams] | None,
    opponent_mix_weights: Sequence[float] | None,
) -> NpcPolicyFn | None:
    """Resolve an L1 ``npc_policy`` from an explicit callable or optional ``opponent_mix`` profiles."""
    if opponent_mix is None:
        return npc_policy
    if npc_policy is not None:
        raise ValueError("Provide at most one of npc_policy and opponent_mix")
    from mapgen.sim.core.scripted_policy import make_opponent_mix_npc_policy  # noqa: PLC0415

    return make_opponent_mix_npc_policy(opponent_mix, weights=opponent_mix_weights)


def _stage_rand_refreshes_perception(
    params: SimStaticTables,
    active_rules: ObjectiveRules,
    *,
    run_stage_rand: bool,
    cache_near_spawn_prob: float,
) -> bool:
    """Return True when ``randomize_episode_stage`` will refresh perception on reset."""
    if not run_stage_rand:
        return False
    zones = params.objective_zones
    eff_stages = (
        int(zones.shape[1] if zones.ndim == 3 else zones.shape[0])
        if zones is not None
        else int(active_rules.num_stages)
    )
    return eff_stages > 1 or cache_near_spawn_prob > 0.0


def _flat_scripted_viewer_mask(
    *,
    resolved_batch: int,
    num_agents: int,
    controlled_agent: int,
    active_mask: jax.Array | None,
    npc_policy: NpcPolicyFn | None,
) -> jax.Array | None:
    """Return explicit ``bool[B, A]`` scripted-viewer mask for flat adapters, or ``None`` when no lane is scripted."""
    lane_mask = npc_scripted_lane_mask(npc_policy, resolved_batch)
    if lane_mask is None:
        return None
    if active_mask is not None:
        uncontrolled = (~active_mask.astype(jnp.bool_)).astype(jnp.bool_)
    else:
        row = jnp.arange(num_agents, dtype=jnp.int32) != jnp.int32(controlled_agent)
        uncontrolled = jnp.broadcast_to(row[None, :], (resolved_batch, num_agents))
    return lane_mask[:, None] & uncontrolled


def _make_reset_fn(
    config: SimConfig,
    *,
    resolved_batch: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    num_agents: int,
    controlled_agent: int,
    static_mask: jax.Array | None,
    controlled_mask_fn: ControlledMaskFn | None,
    npc_policy: NpcPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    drop_macro_obs: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> ResetFn[SimState, jax.Array, SimStaticTables]:
    """Build the flat-adapter reset closure handling mask, pickup, gear, and defender-count setup."""
    enable_pickups = pickup_order_prob > 0.0
    var_defenders = _validate_defender_range(min_defenders, max_defenders)

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        k_reset, k_def, k_mask, k_pickup = jax.random.split(key, 4)
        run_stage_rand = randomize_stage and active_rules.num_stages > 1
        defer_perc = controlled_mask_fn is not None
        stage_refreshes_perc = (not defer_perc) and _stage_rand_refreshes_perception(
            params,
            active_rules,
            run_stage_rand=run_stage_rand,
            cache_near_spawn_prob=cache_near_spawn_prob,
        )
        reset_scripted_mask = (
            None
            if defer_perc
            else _flat_scripted_viewer_mask(
                resolved_batch=resolved_batch,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                active_mask=static_mask,
                npc_policy=npc_policy,
            )
        )
        state, _ = sim_reset(
            k_reset,
            params,
            config,
            batch_size=resolved_batch,
            rules=active_rules,
            skip_perception=defer_perc or stage_refreshes_perc,
            skip_obs=True,
            scripted_viewer_mask=reset_scripted_mask,
        )
        if run_stage_rand:
            k_stage = jax.random.fold_in(key, 7)
            state = randomize_episode_stage(
                k_stage,
                state,
                params,
                active_rules,
                cache_stage_prob=cache_stage_prob,
                cache_near_spawn_prob=cache_near_spawn_prob,
                config=None if defer_perc else config,
                scripted_viewer_mask=reset_scripted_mask,
            )
        if randomize_round_clock:
            k_clock = jax.random.fold_in(key, 8)
            state = randomize_episode_round_clock(k_clock, state, active_rules, max_ticks=resolved_max_ticks)
        if var_defenders:
            state = _apply_variable_defenders(
                k_def,
                state,
                attacking_team=active_rules.attacking_team,
                min_defenders=min_defenders,
                max_defenders=max_defenders,
            )
        if controlled_mask_fn is not None:
            sampled = _resolve_controlled_mask_tensor(
                controlled_mask_fn(k_mask, state, params, config),
                resolved_batch,
                num_agents,
            )
            mask: jax.Array | None = sampled & state.agents.active_mask
            eff_scripted = _flat_scripted_viewer_mask(
                resolved_batch=resolved_batch,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                active_mask=mask,
                npc_policy=npc_policy,
            )
            state_scripted = (
                jnp.zeros((resolved_batch, num_agents), dtype=jnp.bool_) if eff_scripted is None else eff_scripted
            )
            perc = step_perception(
                jax.random.fold_in(key, 9),
                state.agents,
                state.perception,
                state.world,
                params,
                config,
                tick=state.tick,
                ray_refresh_stride=1,
                gear=state.gear,
                scripted_viewer_mask=state_scripted,
            )
            state = state._replace(controlled_mask=mask, scripted_viewer_mask=state_scripted, perception=perc)
        else:
            mask = None if static_mask is None else (static_mask & state.agents.active_mask)
        if enable_pickups:
            pickups = _sample_l0_pickup_state(
                k_pickup,
                state,
                config.caps,
                controlled_agent=controlled_agent,
                pickup_order_prob=pickup_order_prob,
                pickup_grenade_prob=pickup_grenade_prob,
                pickup_spawn_radius=pickup_spawn_radius,
            )
            state = state._replace(pickups=pickups)
        if gear_toggles:
            state = state._replace(gear=init_gear_state(resolved_batch, config.caps))
        base_obs = build_obs_single(
            state,
            config,
            agent_idx=controlled_agent,
            max_ticks=resolved_max_ticks,
            tables=params,
            l0_only=drop_macro_obs,
        )
        obs = _extract_commander_obs(
            base_obs,
            state,
            controlled_agent=controlled_agent,
            controlled_mask=mask,
            include_pickup_obs=enable_pickups,
            include_gear_obs=gear_toggles,
        )
        return state, obs

    return reset_fn


def _validate_pickup_config(
    config: SimConfig,
    *,
    decision_stride: int,
    pickup_order_prob: float,
    pickup_grenade_prob: float,
    pickup_spawn_radius: float,
) -> bool:
    """Validate pickup-order arguments and return True when pickup orders are enabled."""
    if not (0.0 <= pickup_order_prob <= 1.0):
        raise ValueError(f"pickup_order_prob must be in [0.0, 1.0], got {pickup_order_prob}")
    if not (0.0 <= pickup_grenade_prob <= 1.0):
        raise ValueError(f"pickup_grenade_prob must be in [0.0, 1.0], got {pickup_grenade_prob}")
    if pickup_spawn_radius < 0.0:
        raise ValueError(f"pickup_spawn_radius must be >= 0.0, got {pickup_spawn_radius}")
    enabled = pickup_order_prob > 0.0
    if enabled and decision_stride != 1:
        raise ValueError(f"pickup_order_prob > 0 requires decision_stride=1, got {decision_stride}")
    if enabled and config.caps.pickups < 1:
        raise ValueError(f"pickup_order_prob > 0 requires caps.pickups >= 1, got {config.caps.pickups}")
    return enabled


def _attach_pickup_reward_and_info(
    ctrl_reward: jax.Array,
    info: dict[str, Any],
    *,
    step_info: dict[str, Any],
    pre_state: SimState,
    next_state: SimState,
    resolved_batch: int,
    pickup_reward: float,
) -> jax.Array:
    """Add outcome-only pickup completion reward and emit pickup metrics in ``info``."""
    pickup_ordered = step_info.get("pickup_ordered", jnp.zeros((resolved_batch,), dtype=jnp.bool_))
    pickup_completed = step_info.get("pickup_completed", jnp.zeros((resolved_batch,), dtype=jnp.bool_))
    updated_reward = ctrl_reward + jnp.where(pickup_completed, jnp.float32(pickup_reward), jnp.float32(0.0)).astype(
        jnp.float32
    )
    pre_pickups = pre_state.pickups
    is_grenade_order = (
        (pre_pickups.order_item_kind == jnp.int8(PICKUP_GRENADE))
        if pre_pickups is not None
        else jnp.zeros((resolved_batch,), dtype=jnp.bool_)
    )
    next_pickups = next_state.pickups
    pickup_active = (
        (next_pickups.order_active & (~next_pickups.order_completed))
        if next_pickups is not None
        else jnp.zeros((resolved_batch,), dtype=jnp.bool_)
    )
    info["pickup_ordered"] = pickup_ordered
    info["pickup_completed"] = pickup_completed
    info["pickup_active"] = pickup_active
    info["pickup_grenade_ordered"] = pickup_ordered & is_grenade_order
    info["pickup_grenade_completed"] = pickup_completed & is_grenade_order
    return updated_reward


def _make_single_step_fn(
    config: SimConfig,
    *,
    resolved_batch: int,
    step_action_dim: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    num_agents: int,
    controlled_agent: int,
    is_partial: bool,
    uses_mask_fn: bool,
    static_mask: jax.Array | None,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
    enable_pickups: bool,
    pickup_reward: float,
    enable_gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = None,
    drop_macro_obs: bool = False,
    immediate_ordered_utility: bool = False,
) -> StepFn[SimState, jax.Array, SimStaticTables]:
    """Build the single-tick flat step closure with optional pickup-order and gear-toggle tracking."""

    def _step_with_ordered_utility(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
        *,
        ordered_utility_kind: jax.Array | None = None,
    ) -> tuple[SimState, StepOut]:
        active_mask = _resolve_step_control_mask(
            state, is_partial=is_partial, uses_mask_fn=uses_mask_fn, static_mask=static_mask
        )
        ctrl_action = _decode_step_action(
            action,
            resolved_batch=resolved_batch,
            step_action_dim=step_action_dim,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            active_mask=active_mask,
            enable_pickups=enable_pickups,
            enable_gear_toggles=enable_gear_toggles,
            has_gear=state.gear is not None,
            ordered_utility_kind=ordered_utility_kind,
            immediate_ordered_utility=immediate_ordered_utility,
        )
        step_key, sim_action = _resolve_tick_action(
            key,
            state,
            ctrl_action,
            params,
            config=config,
            active_rules=active_rules,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            controlled_mask=active_mask,
            npc_policy=npc_policy,
            throw_policy=throw_policy,
        )
        scripted_viewers = _flat_scripted_viewer_mask(
            resolved_batch=resolved_batch,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            active_mask=active_mask,
            npc_policy=npc_policy,
        )
        next_state, out = sim_step(
            step_key,
            state,
            sim_action,
            params,
            config,
            rules=active_rules,
            max_ticks=resolved_max_ticks,
            scripted_viewer_mask=scripted_viewers,
            obs_agent_idx=controlled_agent,
            obs_l0_only=drop_macro_obs,
        )
        ctrl_obs = _extract_commander_obs(
            out.obs,
            next_state,
            controlled_agent=controlled_agent,
            controlled_mask=active_mask,
            include_pickup_obs=enable_pickups,
            include_gear_obs=enable_gear_toggles,
        )
        ctrl_reward = out.reward[:, controlled_agent].astype(jnp.float32)
        if reward_shaping is not None:
            ctrl_reward = ctrl_reward + compute_dense_step_shaping(
                state,
                next_state,
                out.info,
                controlled_agent=controlled_agent,
                attacking_team=active_rules.attacking_team,
                shaping=reward_shaping,
                controlled_mask=active_mask,
                tables=params,
                move_xy=sim_action.move.move_xy,
            )
        info = _finalize_step_info(out.info, ctrl_obs, active_mask)
        if enable_pickups:
            ctrl_reward = _attach_pickup_reward_and_info(
                ctrl_reward,
                info,
                step_info=out.info,
                pre_state=state,
                next_state=next_state,
                resolved_batch=resolved_batch,
                pickup_reward=pickup_reward,
            )
        return next_state, make_step_out(ctrl_obs, ctrl_reward, out.terminated, out.truncated, info=info)

    def _raw_single_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        return _step_with_ordered_utility(key, state, action, params, ordered_utility_kind=None)

    _raw_single_step._step_with_ordered_utility = _step_with_ordered_utility  # ty: ignore[missing-attribute]
    return _raw_single_step


def _make_flat_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int,
    batch_size: int | None,
    rules: ObjectiveRules | None,
    max_ticks: int | None,
    controlled_agent: int,
    auto_reset: bool,
    npc_policy: NpcPolicyFn | None = None,
    partial_control: bool = False,
    controlled_mask: jax.Array | None = None,
    controlled_mask_fn: ControlledMaskFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = None,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    drop_macro_obs: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
    immediate_ordered_utility: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a flat continuous-action ``env_contract`` wrapper with arbitrary tick stride."""
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    if controlled_mask is not None and controlled_mask_fn is not None:
        raise ValueError("Provide at most one of controlled_mask and controlled_mask_fn")
    _validate_defender_range(min_defenders, max_defenders)
    enable_pickups = _validate_pickup_config(
        config,
        decision_stride=decision_stride,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
    )
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)

    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    is_partial = partial_control or (controlled_mask is not None) or (controlled_mask_fn is not None)
    uses_mask_fn = controlled_mask_fn is not None
    static_mask = _resolve_static_control_mask(
        is_partial=is_partial,
        controlled_mask=controlled_mask,
        controlled_mask_fn=controlled_mask_fn,
        resolved_batch=resolved_batch,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
    )
    step_obs_dim = (
        (
            (l0_obs_dim(config.caps) + config.caps.agents * 5)
            if (is_partial and drop_macro_obs)
            else (
                partial_control_obs_dim(config.caps)
                if is_partial
                else (l0_obs_dim(config.caps) if drop_macro_obs else obs_dim(config.caps))
            )
        )
        + (PICKUP_ORDER_OBS_DIM if enable_pickups else 0)
        + (GEAR_OBS_DIM if gear_toggles else 0)
    )
    step_action_dim = FLAT_ACTION_DIM + (1 if enable_pickups else 0) + (GEAR_TOGGLE_DIM if gear_toggles else 0)
    max_decision_steps = max(1, math.ceil(resolved_max_ticks / decision_stride))

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(step_action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=resolved_batch,
        num_agents=1,
        max_episode_steps=max_decision_steps,
        feature_mask_dims=config.caps.feature_mask_dims(),
    )
    reset_fn = _make_reset_fn(
        config,
        resolved_batch=resolved_batch,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
        static_mask=static_mask,
        controlled_mask_fn=controlled_mask_fn,
        npc_policy=npc_policy,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
        gear_toggles=gear_toggles,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        drop_macro_obs=drop_macro_obs,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )

    _raw_single_step = _make_single_step_fn(
        config,
        resolved_batch=resolved_batch,
        step_action_dim=step_action_dim,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
        is_partial=is_partial,
        uses_mask_fn=uses_mask_fn,
        static_mask=static_mask,
        npc_policy=npc_policy,
        throw_policy=throw_policy,
        enable_pickups=enable_pickups,
        pickup_reward=pickup_reward,
        enable_gear_toggles=gear_toggles,
        reward_shaping=reward_shaping,
        drop_macro_obs=drop_macro_obs,
        immediate_ordered_utility=immediate_ordered_utility,
    )

    def _raw_strided_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        active_mask = _resolve_step_control_mask(
            state, is_partial=is_partial, uses_mask_fn=uses_mask_fn, static_mask=static_mask
        )
        ctrl_action = _decode_step_action(
            action,
            resolved_batch=resolved_batch,
            step_action_dim=step_action_dim,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            active_mask=active_mask,
            enable_pickups=enable_pickups,
            enable_gear_toggles=gear_toggles,
            has_gear=state.gear is not None,
        )
        sub_keys = jax.random.split(key, decision_stride)

        init_carry = _StrideCarry(
            state=state,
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

        def _body(carry: _StrideCarry, tick_key: PRNGKey) -> tuple[_StrideCarry, None]:
            step_key, tick_action = _resolve_tick_action(
                tick_key,
                carry.state,
                ctrl_action,
                params,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                controlled_mask=active_mask,
                npc_policy=npc_policy,
                throw_policy=throw_policy,
            )
            scripted_viewers = _flat_scripted_viewer_mask(
                resolved_batch=resolved_batch,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                active_mask=active_mask,
                npc_policy=npc_policy,
            )
            stepped_state, out = sim_step(
                step_key,
                carry.state,
                tick_action,
                params,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
                scripted_viewer_mask=scripted_viewers,
                obs_agent_idx=controlled_agent,
                obs_l0_only=drop_macro_obs,
            )
            was_done = carry.done
            active = ~was_done
            step_obs = _extract_commander_obs(
                out.obs,
                stepped_state,
                controlled_agent=controlled_agent,
                controlled_mask=active_mask,
                include_gear_obs=gear_toggles,
            )
            step_reward = out.reward[:, controlled_agent].astype(jnp.float32)
            if reward_shaping is not None:
                step_reward = step_reward + compute_dense_step_shaping(
                    carry.state,
                    stepped_state,
                    out.info,
                    controlled_agent=controlled_agent,
                    attacking_team=active_rules.attacking_team,
                    shaping=reward_shaping,
                    controlled_mask=active_mask,
                    tables=params,
                    move_xy=tick_action.move.move_xy,
                )
            next_state = _select_lane_mask(was_done, carry.state, stepped_state)
            next_obs = jnp.where(was_done[:, None], carry.final_obs, step_obs)
            next_reward = jnp.where(was_done, carry.reward, carry.reward + step_reward)
            next_term = jnp.where(was_done, carry.terminated, out.terminated)
            next_trunc = jnp.where(was_done, carry.truncated, out.truncated)
            next_done = jnp.logical_or(was_done, jnp.logical_or(out.terminated, out.truncated))
            next_carry = _StrideCarry(
                state=next_state,
                final_obs=next_obs,
                reward=next_reward,
                terminated=next_term,
                truncated=next_trunc,
                done=next_done,
                stage_captured=carry.stage_captured | (active & out.info["stage_captured"]),
                kills=jnp.where(active[:, None], carry.kills + out.info["kills"], carry.kills),
                team_kills=jnp.where(active[:, None], carry.team_kills + out.info["team_kills"], carry.team_kills),
                deaths=jnp.where(active[:, None], carry.deaths + out.info["deaths"], carry.deaths),
                damage_dealt=jnp.where(
                    active[:, None],
                    carry.damage_dealt + out.info["damage_dealt"],
                    carry.damage_dealt,
                ),
                team_damage=jnp.where(
                    active[:, None],
                    carry.team_damage + out.info["team_damage"],
                    carry.team_damage,
                ),
                blast_damage=jnp.where(
                    active[:, None],
                    carry.blast_damage + out.info["blast_damage"],
                    carry.blast_damage,
                ),
                cache_damage=jnp.where(active, carry.cache_damage + out.info["cache_damage"], carry.cache_damage),
            )
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, sub_keys)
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
        info = _finalize_step_info(base_info, final_carry.final_obs, active_mask)
        return final_carry.state, make_step_out(
            final_carry.final_obs,
            final_carry.reward,
            final_carry.terminated,
            final_carry.truncated,
            info=info,
        )

    raw_step_fn = _raw_single_step if decision_stride == 1 else _raw_strided_step
    step_fn: StepFn[SimState, jax.Array, SimStaticTables] = (
        auto_reset_step(raw_step_fn, reset_fn) if auto_reset else raw_step_fn
    )
    return spec, reset_fn, step_fn


def make_level0_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    gear_toggles: bool = False,
    include_l1_directive: bool = False,
    directive_renew_ticks: int = 0,
    directive_reward_scale: float = 1.0,
    no_vis_spin_penalty: float | None = None,
    no_vis_spin_penalty_free_err_deg: float | None = None,
    no_vis_transit_crouch_penalty: float | None = None,
    no_vis_crouch_penalty: float | None = None,
    directive_utility_throw_reward: float | None = None,
    directive_look_align_reward: float | None = None,
    uncommanded_utility_press_penalty: float | None = None,
    directive_utility_order_prob_scale: float = 1.0,
    directive_local_radius_u: float = 0.0,
    immediate_ordered_utility: bool = False,
    reward_shaping: DenseRewardShaping | None = None,
    control_full_team: bool = False,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[EnvSpec, ResetFn[Any, jax.Array, SimStaticTables], StepFn[Any, jax.Array, SimStaticTables]]:
    """Build a single-tick flat-action environment with local ray ring enabled."""
    if not config.enable_rays or config.caps.rays < 1:
        raise ValueError(
            f"make_level0_env requires enable_rays=True and caps.rays >= 1, "
            f"got enable_rays={config.enable_rays}, rays={config.caps.rays}"
        )
    if include_l1_directive:
        from mapgen.sim.core.hierarchy import wrap_level0_env_with_synthetic_directives  # noqa: PLC0415
        from mapgen.sim.core.hierarchy_directives import (  # noqa: PLC0415
            _DIRECTIVE_LOOK_ALIGN_REWARD,
            _DIRECTIVE_UTILITY_THROW_REWARD,
            _NO_VIS_CROUCH_PENALTY,
            _NO_VIS_SPIN_PENALTY,
            _NO_VIS_SPIN_PENALTY_FREE_ERR_DEG,
            _NO_VIS_TRANSIT_CROUCH_PENALTY,
            _UNCOMMANDED_UTILITY_PRESS_PENALTY,
        )

        if control_full_team:
            base_spec, base_reset, base_step = _make_flat_team_env(
                tables,
                config,
                decision_stride=1,
                batch_size=batch_size,
                rules=rules,
                max_ticks=max_ticks,
                auto_reset=False,
                npc_policy=npc_policy,
                pickup_order_prob=pickup_order_prob,
                pickup_grenade_prob=pickup_grenade_prob,
                pickup_spawn_radius=pickup_spawn_radius,
                pickup_reward=pickup_reward,
                gear_toggles=gear_toggles,
                reward_shaping=reward_shaping,
                randomize_stage=randomize_stage,
                randomize_round_clock=randomize_round_clock,
                drop_macro_obs=True,
                cache_stage_prob=cache_stage_prob,
                cache_near_spawn_prob=cache_near_spawn_prob,
                immediate_ordered_utility=immediate_ordered_utility,
            )
        else:
            base_spec, base_reset, base_step = _make_flat_env(
                tables,
                config,
                decision_stride=1,
                batch_size=batch_size,
                rules=rules,
                max_ticks=max_ticks,
                controlled_agent=controlled_agent,
                auto_reset=False,
                npc_policy=npc_policy,
                pickup_order_prob=pickup_order_prob,
                pickup_grenade_prob=pickup_grenade_prob,
                pickup_spawn_radius=pickup_spawn_radius,
                pickup_reward=pickup_reward,
                gear_toggles=gear_toggles,
                reward_shaping=reward_shaping,
                randomize_stage=randomize_stage,
                randomize_round_clock=randomize_round_clock,
                drop_macro_obs=True,
                cache_stage_prob=cache_stage_prob,
                cache_near_spawn_prob=cache_near_spawn_prob,
                immediate_ordered_utility=immediate_ordered_utility,
            )
        return wrap_level0_env_with_synthetic_directives(
            base_spec,
            base_reset,
            base_step,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
            auto_reset=auto_reset,
            directive_renew_ticks=directive_renew_ticks,
            directive_reward_scale=directive_reward_scale,
            no_vis_spin_penalty=_NO_VIS_SPIN_PENALTY if no_vis_spin_penalty is None else no_vis_spin_penalty,
            no_vis_spin_penalty_free_err_deg=(
                _NO_VIS_SPIN_PENALTY_FREE_ERR_DEG
                if no_vis_spin_penalty_free_err_deg is None
                else no_vis_spin_penalty_free_err_deg
            ),
            no_vis_transit_crouch_penalty=(
                _NO_VIS_TRANSIT_CROUCH_PENALTY
                if no_vis_transit_crouch_penalty is None
                else no_vis_transit_crouch_penalty
            ),
            no_vis_crouch_penalty=_NO_VIS_CROUCH_PENALTY if no_vis_crouch_penalty is None else no_vis_crouch_penalty,
            directive_utility_throw_reward=(
                _DIRECTIVE_UTILITY_THROW_REWARD
                if directive_utility_throw_reward is None
                else directive_utility_throw_reward
            ),
            directive_look_align_reward=(
                _DIRECTIVE_LOOK_ALIGN_REWARD if directive_look_align_reward is None else directive_look_align_reward
            ),
            uncommanded_utility_press_penalty=(
                _UNCOMMANDED_UTILITY_PRESS_PENALTY
                if uncommanded_utility_press_penalty is None
                else uncommanded_utility_press_penalty
            ),
            directive_utility_order_prob_scale=directive_utility_order_prob_scale,
            directive_local_radius_u=directive_local_radius_u,
        )
    if control_full_team:
        return _make_flat_team_env(
            tables,
            config,
            decision_stride=1,
            batch_size=batch_size,
            rules=rules,
            max_ticks=max_ticks,
            auto_reset=auto_reset,
            npc_policy=npc_policy,
            pickup_order_prob=pickup_order_prob,
            pickup_grenade_prob=pickup_grenade_prob,
            pickup_spawn_radius=pickup_spawn_radius,
            pickup_reward=pickup_reward,
            gear_toggles=gear_toggles,
            reward_shaping=reward_shaping,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            drop_macro_obs=True,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            immediate_ordered_utility=immediate_ordered_utility,
        )
    return _make_flat_env(
        tables,
        config,
        decision_stride=1,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
        pickup_reward=pickup_reward,
        gear_toggles=gear_toggles,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        drop_macro_obs=True,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )


def _init_team_stride_carry(
    state: SimState,
    *,
    resolved_batch: int,
    n_att: int,
    step_obs_dim: int,
    num_agents: int,
) -> _StrideCarry:
    """Create initial zeroed :class:`_StrideCarry` for a full-team decision stride."""
    return _StrideCarry(
        state=state,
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


def _finalize_team_step_out[StateT](
    final_carry: _StrideCarry,
    post_state: StateT,
    *,
    resolved_batch: int,
    n_att: int,
    step_obs_dim: int,
    valid_mask: jax.Array,
    auto_reset: bool,
    reset_key: PRNGKey,
    reset_fn: ResetFn[StateT, jax.Array, SimStaticTables],
    params: SimStaticTables,
) -> tuple[StateT, StepOut]:
    """Flatten full-team stride outputs to ``B * N_att`` lanes and apply optional auto-reset."""
    policy_batch = resolved_batch * n_att
    final_obs_flat = final_carry.final_obs.reshape((policy_batch, step_obs_dim))
    reward_flat = final_carry.reward.reshape((policy_batch,))
    term_flat = jnp.broadcast_to(final_carry.terminated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))
    trunc_flat = jnp.broadcast_to(final_carry.truncated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))

    if auto_reset:
        done_b = jnp.logical_or(final_carry.terminated, final_carry.truncated)
        done_flat = jnp.logical_or(term_flat, trunc_flat)
        reset_state, reset_obs_flat = reset_fn(reset_key, params)
        next_state = _select_lane_mask(done_b, reset_state, post_state)
        next_obs_flat = jnp.where(done_flat[:, None], reset_obs_flat, final_obs_flat)
    else:
        next_state = post_state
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
    return next_state, make_step_out(next_obs_flat, reward_flat, term_flat, trunc_flat, info=info)


def _attach_team_pickup_info(
    info: dict[str, Any],
    *,
    pre_state: SimState,
    post_state: SimState,
    resolved_batch: int,
) -> dict[str, Any]:
    """Attach per-lane pickup tracking flags to full-team step ``info``."""
    pre_pickups = pre_state.pickups
    post_pickups = post_state.pickups
    zeros_b = jnp.zeros((resolved_batch,), dtype=jnp.bool_)
    pickup_ordered = (pre_pickups.order_active & (~pre_pickups.order_completed)) if pre_pickups is not None else zeros_b
    pickup_completed = (pickup_ordered & post_pickups.order_completed) if post_pickups is not None else zeros_b
    is_grenade_order = (pre_pickups.order_item_kind == jnp.int8(PICKUP_GRENADE)) if pre_pickups is not None else zeros_b
    pickup_active = (
        (post_pickups.order_active & (~post_pickups.order_completed)) if post_pickups is not None else zeros_b
    )
    out_info = dict(info)
    out_info["pickup_ordered"] = pickup_ordered
    out_info["pickup_completed"] = pickup_completed
    out_info["pickup_active"] = pickup_active
    out_info["pickup_grenade_ordered"] = pickup_ordered & is_grenade_order
    out_info["pickup_grenade_completed"] = pickup_completed & is_grenade_order
    return out_info


def _make_flat_team_reset_fn(
    config: SimConfig,
    *,
    resolved_batch: int,
    n_att: int,
    num_agents: int,
    policy_batch: int,
    step_obs_dim: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    npc_policy: NpcPolicyFn | None,
    enable_pickups: bool,
    pickup_order_prob: float,
    pickup_grenade_prob: float,
    pickup_spawn_radius: float,
    gear_toggles: bool,
    randomize_stage: bool,
    randomize_round_clock: bool,
    cache_stage_prob: float,
    cache_near_spawn_prob: float,
    extract_team_obs: Any,
) -> ResetFn[SimState, jax.Array, SimStaticTables]:
    """Build the reset closure for :func:`_make_flat_team_env`."""

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        run_stage_rand = randomize_stage and active_rules.num_stages > 1
        stage_refreshes_perc = _stage_rand_refreshes_perception(
            params,
            active_rules,
            run_stage_rand=run_stage_rand,
            cache_near_spawn_prob=cache_near_spawn_prob,
        )
        obs_dirty = run_stage_rand or randomize_round_clock
        team_scripted_reset = (
            None
            if (team_lane_mask := npc_scripted_lane_mask(npc_policy, resolved_batch)) is None
            else (team_lane_mask[:, None] & (jnp.arange(num_agents, dtype=jnp.int32) >= jnp.int32(n_att))[None, :])
        )
        state, full_obs = sim_reset(
            key,
            params,
            config,
            batch_size=resolved_batch,
            rules=active_rules,
            skip_perception=stage_refreshes_perc,
            skip_obs=obs_dirty,
            scripted_viewer_mask=team_scripted_reset,
        )
        if run_stage_rand:
            state = randomize_episode_stage(
                jax.random.fold_in(key, 7),
                state,
                params,
                active_rules,
                cache_stage_prob=cache_stage_prob,
                cache_near_spawn_prob=cache_near_spawn_prob,
                config=config,
                scripted_viewer_mask=team_scripted_reset,
            )
        if randomize_round_clock:
            state = randomize_episode_round_clock(
                jax.random.fold_in(key, 8), state, active_rules, max_ticks=resolved_max_ticks
            )
        if obs_dirty:
            full_obs = _build_obs(state, config, max_ticks=resolved_max_ticks, tables=params)
        if enable_pickups:
            pickups = _sample_l0_pickup_state(
                jax.random.fold_in(key, 9),
                state,
                config.caps,
                controlled_agent=0,
                pickup_order_prob=pickup_order_prob,
                pickup_grenade_prob=pickup_grenade_prob,
                pickup_spawn_radius=pickup_spawn_radius,
            )
            state = state._replace(pickups=pickups)
        if gear_toggles:
            state = state._replace(gear=init_gear_state(resolved_batch, config.caps))
        return state, extract_team_obs(full_obs, state).reshape((policy_batch, step_obs_dim))

    return reset_fn


def _make_flat_team_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int,
    batch_size: int | None,
    rules: ObjectiveRules | None,
    max_ticks: int | None,
    auto_reset: bool,
    npc_policy: NpcPolicyFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = None,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    drop_macro_obs: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
    immediate_ordered_utility: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a parameter-shared full-team attacking-side flat-action environment.

    Exposes all ``N_att = A // 2`` attacking-team slots as ``B * N_att`` policy lanes so
    standard single-agent PPO trains one shared policy across the entire attacking team
    while ``npc_policy`` drives defending-team slots only.
    """
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    enable_pickups = _validate_pickup_config(
        config,
        decision_stride=decision_stride,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
    )
    num_agents = config.caps.agents
    n_att = num_agents // 2
    if n_att < 1:
        raise ValueError(f"control_full_team requires num_agents >= 2, got {num_agents}")

    resolved_batch = _resolve_batch_size(tables, batch_size)
    policy_batch = resolved_batch * n_att
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    base_obs_dim = l0_obs_dim(config.caps) if drop_macro_obs else obs_dim(config.caps)
    step_obs_dim = (
        base_obs_dim + (PICKUP_ORDER_OBS_DIM if enable_pickups else 0) + (GEAR_OBS_DIM if gear_toggles else 0)
    )
    step_action_dim = FLAT_ACTION_DIM + (1 if enable_pickups else 0) + (GEAR_TOGGLE_DIM if gear_toggles else 0)

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(step_action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=policy_batch,
        num_agents=1,
        max_episode_steps=max(1, math.ceil(resolved_max_ticks / decision_stride)),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def _extract_team_obs(full_obs: jax.Array, state: SimState) -> jax.Array:
        att_obs = (
            slice_l0_obs(full_obs[:, :n_att, :], config.caps)
            if (drop_macro_obs and int(full_obs.shape[-1]) != base_obs_dim)
            else full_obs[:, :n_att, :]
        )
        parts = [att_obs]
        if enable_pickups:
            parts.append(_build_team_pickup_order_obs(state, n_att))
        if gear_toggles:
            parts.append(_build_team_gear_obs(state, n_att))
        return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)

    reset_fn = _make_flat_team_reset_fn(
        config,
        resolved_batch=resolved_batch,
        n_att=n_att,
        num_agents=num_agents,
        policy_batch=policy_batch,
        step_obs_dim=step_obs_dim,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        npc_policy=npc_policy,
        enable_pickups=enable_pickups,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
        gear_toggles=gear_toggles,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
        extract_team_obs=_extract_team_obs,
    )

    def _step_with_ordered_utility(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
        *,
        ordered_utility_kind: jax.Array | None = None,
    ) -> tuple[SimState, StepOut]:
        scan_key, reset_key = jax.random.split(key) if auto_reset else (key, key)
        valid_mask = (state.agents.active_mask[:, :n_att] & state.agents.alive[:, :n_att]).reshape((policy_batch,))
        ctrl_action = _decode_team_step_action(
            action,
            resolved_batch=resolved_batch,
            n_att=n_att,
            num_agents=num_agents,
            step_action_dim=step_action_dim,
            enable_pickups=enable_pickups,
            enable_gear_toggles=gear_toggles,
            ordered_utility_kind=ordered_utility_kind,
            immediate_ordered_utility=immediate_ordered_utility,
        )
        if state.gear is None and not gear_toggles:
            ctrl_action = ctrl_action._replace(gear_toggles=None)
        init_carry = _init_team_stride_carry(
            state,
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )

        def _body(carry: _StrideCarry, tick_key: PRNGKey) -> tuple[_StrideCarry, None]:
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
                scripted_viewer_mask=(
                    None
                    if (lane_m := npc_scripted_lane_mask(npc_policy, resolved_batch)) is None
                    else (lane_m[:, None] & (~att_mask))
                ),
            )
            was_done = carry.done
            active = ~was_done
            step_obs = _extract_team_obs(out.obs, stepped_state)
            step_reward = out.reward[:, :n_att].astype(jnp.float32)
            if reward_shaping is not None:
                step_reward = (
                    step_reward
                    + compute_dense_step_shaping_per_agent(
                        carry.state,
                        stepped_state,
                        out.info,
                        attacking_team=active_rules.attacking_team,
                        shaping=reward_shaping,
                        tables=params,
                        move_xy=tick_action.move.move_xy,
                    )[:, :n_att]
                )
            if enable_pickups:
                step_reward = step_reward + jnp.where(
                    out.info.get("pickup_completed", jnp.zeros((resolved_batch,), dtype=jnp.bool_))[:, None],
                    jnp.float32(pickup_reward),
                    jnp.float32(0.0),
                ).astype(jnp.float32)
            next_carry = _StrideCarry(
                state=_select_lane_mask(was_done, carry.state, stepped_state),
                final_obs=jnp.where(was_done[:, None, None], carry.final_obs, step_obs),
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
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, jax.random.split(scan_key, decision_stride))
        next_state, step_out = _finalize_team_step_out(
            final_carry,
            final_carry.state,
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            valid_mask=valid_mask,
            auto_reset=auto_reset,
            reset_key=reset_key,
            reset_fn=reset_fn,
            params=params,
        )
        if enable_pickups:
            step_out = step_out._replace(
                info=_attach_team_pickup_info(
                    step_out.info,
                    pre_state=state,
                    post_state=final_carry.state,
                    resolved_batch=resolved_batch,
                )
            )
        return next_state, step_out

    def step_fn(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        return _step_with_ordered_utility(key, state, action, params, ordered_utility_kind=None)

    step_fn._step_with_ordered_utility = _step_with_ordered_utility  # ty: ignore[missing-attribute]
    return spec, reset_fn, step_fn


def make_level1_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int = 6,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    control_full_team: bool = False,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a multi-tick (default 6-tick stride, 0.6 s at dt=0.1 s) flat-action environment with inner ``lax.scan``."""
    resolved_npc = _resolve_level1_npc_policy(npc_policy, opponent_mix, opponent_mix_weights)
    if control_full_team:
        return _make_flat_team_env(
            tables,
            config,
            decision_stride=decision_stride,
            batch_size=batch_size,
            rules=rules,
            max_ticks=max_ticks,
            auto_reset=auto_reset,
            npc_policy=resolved_npc,
            throw_policy=throw_policy,
            gear_toggles=gear_toggles,
            reward_shaping=reward_shaping,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
        )
    return _make_flat_env(
        tables,
        config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=resolved_npc,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )


def make_level2_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int = 10,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    partial_control: bool = False,
    controlled_mask: jax.Array | None = None,
    controlled_mask_fn: ControlledMaskFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a multi-tick (default 10 ticks, 1.0 s at dt=0.1 s) flat-action environment with inner ``lax.scan``."""
    return _make_flat_env(
        tables,
        config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        partial_control=partial_control,
        controlled_mask=controlled_mask,
        controlled_mask_fn=controlled_mask_fn,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )


def make_level0_env_from_map_spec(
    spec: MapSpec,
    *,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    gear_toggles: bool = False,
    include_l1_directive: bool = False,
    directive_renew_ticks: int = 0,
    directive_reward_scale: float = 1.0,
    no_vis_spin_penalty: float | None = None,
    no_vis_spin_penalty_free_err_deg: float | None = None,
    no_vis_transit_crouch_penalty: float | None = None,
    no_vis_crouch_penalty: float | None = None,
    directive_utility_throw_reward: float | None = None,
    directive_look_align_reward: float | None = None,
    uncommanded_utility_press_penalty: float | None = None,
    directive_utility_order_prob_scale: float = 1.0,
    directive_local_radius_u: float = 0.0,
    immediate_ordered_utility: bool = False,
    reward_shaping: DenseRewardShaping | None = None,
    control_full_team: bool = False,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[EnvSpec, ResetFn[Any, jax.Array, SimStaticTables], StepFn[Any, jax.Array, SimStaticTables]]:
    """Build a level-0 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level0_env(
        spec.tables,
        replace(spec.config, enable_gear_toggles=True),
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
        pickup_reward=pickup_reward,
        gear_toggles=gear_toggles,
        include_l1_directive=include_l1_directive,
        directive_renew_ticks=directive_renew_ticks,
        directive_reward_scale=directive_reward_scale,
        no_vis_spin_penalty=no_vis_spin_penalty,
        no_vis_spin_penalty_free_err_deg=no_vis_spin_penalty_free_err_deg,
        no_vis_transit_crouch_penalty=no_vis_transit_crouch_penalty,
        no_vis_crouch_penalty=no_vis_crouch_penalty,
        directive_utility_throw_reward=directive_utility_throw_reward,
        directive_look_align_reward=directive_look_align_reward,
        uncommanded_utility_press_penalty=uncommanded_utility_press_penalty,
        directive_utility_order_prob_scale=directive_utility_order_prob_scale,
        directive_local_radius_u=directive_local_radius_u,
        immediate_ordered_utility=immediate_ordered_utility,
        reward_shaping=reward_shaping,
        control_full_team=control_full_team,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )


def make_level1_env_from_map_spec(
    spec: MapSpec,
    *,
    decision_stride: int = 6,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    control_full_team: bool = False,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a level-1 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level1_env(
        spec.tables,
        replace(spec.config, enable_gear_toggles=True),
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        opponent_mix=opponent_mix,
        opponent_mix_weights=opponent_mix_weights,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        reward_shaping=reward_shaping,
        control_full_team=control_full_team,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )


def make_level2_env_from_map_spec(
    spec: MapSpec,
    *,
    decision_stride: int = 10,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    partial_control: bool = False,
    controlled_mask: jax.Array | None = None,
    controlled_mask_fn: ControlledMaskFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a level-2 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level2_env(
        spec.tables,
        replace(spec.config, enable_gear_toggles=True),
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        partial_control=partial_control,
        controlled_mask=controlled_mask,
        controlled_mask_fn=controlled_mask_fn,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )
