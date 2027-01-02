"""Level-2 Team Commander orders, scripted order-following executor, and commander environment.

Provides composable multi-group commander order decoding (:func:`decode_commander_action`),
per-episode partial-control sampling (:func:`make_partial_control_mask_fn`), pure-JAX
order-following execution (:func:`order_following_sim_action`), and the Level-2 Team
Commander environment constructors (:func:`make_level2_commander_env` and
:func:`make_level2_commander_env_from_map_spec`).

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from mapgen.sim.core.map_bridge import MapSpec

from mapgen.sim.core._movement_constants import MoveAction, wrap_yaw
from mapgen.sim.core.adapters import (
    DEFAULT_DENSE_SHAPING,
    FLAT_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
    ControlledMaskFn,
    DenseRewardShaping,
    NpcPolicyFn,
    ThrowPolicyFn,
    _apply_variable_defenders,
    _finalize_step_info,
    _merge_controlled_action,
    _resolve_controlled_mask_tensor,
    _resolve_tick_action,
    _select_lane_mask,
    _validate_controlled_agent,
    _validate_defender_range,
    commander_obs_dim,
    decode_flat_action,
    extract_commander_obs,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.explosives import (
    DEFAULT_GRAVITY,
    ORD_DETONATE_C4,
    ORD_FRAG,
    ORD_NONE,
    OrdnanceAction,
    l1_utility_action_mask,
    latch_ordered_utility_kind,
    make_ordnance_action,
    ordnance_action_mask,
)
from mapgen.sim.core.hierarchy_directives import (
    COMMANDER_ACTION_DIM,
    COMMANDER_ASSIGN_SLOTS,
    COMMANDER_GROUP_ORDER_DIM,
    COMMANDER_KEEP_DIM,
    COMMANDER_TARGET_OFFSET_SCALE,
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    L1_ACTION_DIM,
    L2_ORDER_DIM,
    MAX_COMMANDER_GROUPS,
    BotOrder,
    HierarchicalEnvState,
    L1Directive,
    _bot_order_to_l1_directive,
    _HierStrideCarry,
    decode_l1_directive,
    empty_bot_order,
    empty_l1_directive,
    l1_order_obs_dim,
    project_l1_directive_obs,
    project_l2_order_obs,
)
from mapgen.sim.core.hierarchy_frozen import (
    _decode_per_agent_flat_actions,
    can_use_l0_only_obs,
    eval_frozen_policy_per_agent,
    policy_action_layout_version,
    policy_hidden_dim,
    validate_lower_policy_obs_dim,
)
from mapgen.sim.core.hierarchy_l1 import (
    _compute_hier_step_reward,
    _init_hier_stride_carry,
    _update_hier_stride_carry,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import (
    _cache_ordnance_action,
    _effective_aim_error_deg,
    _nearest_visible_enemy_aim,
    _normalize_xy,
    _pick_masked_argmin,
    _portal_hop_target,
    _ray_wall_avoid_dir,
    _stage_objective_xyz_and_cache,
    _weighted_d2_3d,
    default_scripted_params,
    npc_scripted_lane_mask,
)
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_STAND,
    TEAM_NONE,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    lookup_walk_next,
    valid_mask,
)
from mapgen.sim.core.step import (
    SimAction,
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    build_obs_agents,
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

_ORDER_MOVE_ARRIVE_RADIUS: Final = 64.0
_ORDER_TAKE_ARRIVE_RADIUS: Final = 32.0
_ORDER_HOLD_ARRIVE_RADIUS: Final = 96.0
_ORDER_THROW_RANGE: Final = 600.0
_ORDER_THROW_FLIGHT_S: Final = 0.65
_ORDER_THROW_HEIGHT: Final = 52.0
_ORDER_LEDGE_JUMP_DELTA_Z: Final = 14.0
_ORDER_WALL_AVOID_WEIGHT: Final = 0.45
_ORDER_STALL_SPEED_THRESHOLD: Final = 5.0
_ORDER_STALL_NUDGE_PERIOD: Final = 15

_DEFAULT_LEVEL1_STRIDE = 6


def make_partial_control_mask_fn(
    *,
    controlled_agent: int = 0,
    partial_control_prob: float = 0.0,
    min_controlled_bots: int = 1,
) -> ControlledMaskFn:
    """Create a pure-JAX per-episode control-mask sampler for Team Commander training.

    For each lane, with probability ``partial_control_prob`` selects a random subset of
    ``[min_controlled_bots, team_size - 1]`` active teammates on ``controlled_agent``'s team
    (leaving at least one teammate uncontrolled when ``team_size >= 2``); otherwise selects
    every active teammate on the commander's team.
    """
    if not (0.0 <= partial_control_prob <= 1.0):
        raise ValueError(f"partial_control_prob must be in [0.0, 1.0], got {partial_control_prob}")
    if min_controlled_bots < 1:
        raise ValueError(f"min_controlled_bots must be >= 1, got {min_controlled_bots}")

    def _sample_mask(
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
    ) -> jax.Array:
        del tables, config
        agents = state.agents
        batch_size, num_agents = agents.alive.shape
        cmd_team = agents.team[:, controlled_agent : controlled_agent + 1]
        is_team = agents.active_mask & (agents.team == cmd_team) & (agents.team != TEAM_NONE)
        team_size = jnp.sum(is_team.astype(jnp.int32), axis=-1)

        if partial_control_prob <= 0.0:
            return is_team

        k_prob, k_count, k_perm = jax.random.split(key, 3)
        use_partial = (
            jax.random.uniform(k_prob, (batch_size,), dtype=jnp.float32) < jnp.float32(partial_control_prob)
        ) & (team_size > jnp.int32(1))

        hi = jnp.maximum(team_size - jnp.int32(1), jnp.int32(1))
        lo = jnp.minimum(jnp.int32(min_controlled_bots), hi)
        span = jnp.maximum(hi - lo + jnp.int32(1), jnp.int32(1))
        u_cnt = jax.random.uniform(k_count, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
        k_ctrl = jnp.minimum(lo + jnp.floor(u_cnt * span.astype(jnp.float32)).astype(jnp.int32), hi)

        prio = jax.random.uniform(k_perm, (batch_size, num_agents), dtype=jnp.float32)
        slot_ids = jnp.arange(num_agents, dtype=jnp.int32)
        tie_break = (prio[:, None, :] == prio[:, :, None]) & (slot_ids[None, None, :] < slot_ids[None, :, None])
        strictly_before = (prio[:, None, :] < prio[:, :, None]) | tie_break
        rank = jnp.sum((is_team[:, None, :] & strictly_before).astype(jnp.int32), axis=-1)

        partial_mask = is_team & (rank < k_ctrl[:, None])
        return jnp.where(use_partial[:, None], partial_mask, is_team)

    return _sample_mask


def decode_commander_action(
    action: jax.Array,
    state: SimState,
    tables: SimStaticTables,
    *,
    prev_orders: BotOrder | None = None,
) -> BotOrder:
    """Decode ``float32[B, COMMANDER_ACTION_DIM]`` into per-agent :class:`BotOrder` arrays."""
    batch_size, num_agents = state.agents.alive.shape
    act = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.shape != (batch_size, COMMANDER_ACTION_DIM):
        raise ValueError(f"Expected commander action shape {(batch_size, COMMANDER_ACTION_DIM)}, got {act.shape}")

    keep_raw = act[:, 0]
    grp_end = COMMANDER_KEEP_DIM + MAX_COMMANDER_GROUPS * COMMANDER_GROUP_ORDER_DIM
    grp_raw = act[:, COMMANDER_KEEP_DIM:grp_end].reshape((batch_size, MAX_COMMANDER_GROUPS, COMMANDER_GROUP_ORDER_DIM))
    assign_raw = act[:, grp_end:]

    # Reference XY anchor: active stage objective center (or origin if map has no objectives).
    base_xy = jnp.zeros((batch_size, 2), dtype=jnp.float32)
    if tables.objective_zones is not None:
        zones = tables.objective_zones
        if zones.ndim == 3:
            num_stages = int(zones.shape[1])
            safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, num_stages - 1)
            base_xy = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :2].astype(jnp.float32)
        else:
            num_stages = int(zones.shape[0])
            safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, num_stages - 1)
            base_xy = zones[safe_stage, :2].astype(jnp.float32)

    gk_raw = grp_raw[..., 0]
    grp_goal_kind = jnp.where(
        gk_raw < jnp.float32(-0.5),
        jnp.int8(GOAL_LEAVE),
        jnp.where(
            gk_raw < jnp.float32(0.0),
            jnp.int8(GOAL_HOLD),
            jnp.where(gk_raw < jnp.float32(0.5), jnp.int8(GOAL_MOVE), jnp.int8(GOAL_TAKE)),
        ),
    )
    grp_target_xy = base_xy[:, None, :] + grp_raw[..., 1:3] * jnp.float32(COMMANDER_TARGET_OFFSET_SCALE)
    grp_urgency = jnp.clip(jnp.float32(0.5) * (grp_raw[..., 3] + jnp.float32(1.0)), jnp.float32(0.0), jnp.float32(1.0))
    grp_utility = grp_raw[..., 4] > jnp.float32(0.5)

    # Map each agent slot to one of [0, MAX_COMMANDER_GROUPS - 1].
    slot_map = jnp.arange(num_agents, dtype=jnp.int32) % jnp.int32(COMMANDER_ASSIGN_SLOTS)
    agent_assign_raw = assign_raw[:, slot_map]  # float32[B, A]
    assign_u = jnp.clip(
        jnp.float32(0.5) * (agent_assign_raw + jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(0.999999),
    )
    group_idx = jnp.floor(assign_u * jnp.float32(MAX_COMMANDER_GROUPS)).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]

    new_order = BotOrder(
        goal_kind=grp_goal_kind[b_idx, group_idx],
        target_xy=grp_target_xy[b_idx, group_idx, :],
        urgency=grp_urgency[b_idx, group_idx],
        utility_intent=grp_utility[b_idx, group_idx],
        has_order=jnp.ones((batch_size,), dtype=jnp.bool_),
    )
    if prev_orders is None:
        return new_order

    apply_new = (~prev_orders.has_order) | (keep_raw > jnp.float32(0.0))
    return _select_lane_mask(apply_new, new_order, prev_orders)


def _pick_reachable_goal_area(
    tables: SimStaticTables,
    *,
    centers: jax.Array,
    area_valid: jax.Array,
    cur_area: jax.Array,
    target_xyz: jax.Array,
    b_idx: jax.Array,
) -> jax.Array:
    """Select Z-weighted 3D-nearest nav area to ``target_xyz`` reachable from ``cur_area``."""
    batch_size, num_agents = cur_area.shape
    area_cap = int(centers.shape[-2])
    if centers.ndim == 3:
        d2 = _weighted_d2_3d(centers[:, None, :, :], target_xyz)
        valid_bc = area_valid[:, None, :]
    else:
        d2 = _weighted_d2_3d(centers[None, None, :, :], target_xyz)
        valid_bc = area_valid[None, None, :]
    if tables.walk_target_col is not None and tables.walk_target_areas is not None:
        wta = tables.walk_target_areas.astype(jnp.int32)
        col_areas = wta[:, None, :] if wta.ndim == 2 else wta[None, None, :]
        safe_col_areas = jnp.clip(col_areas, 0, area_cap - 1)
        col_centers = centers[b_idx[:, :, None], safe_col_areas, :] if centers.ndim == 3 else centers[safe_col_areas]
        col_area_ok = (
            area_valid[b_idx[:, :, None], safe_col_areas] if area_valid.ndim == 2 else area_valid[safe_col_areas]
        )
        col_valid = (col_areas >= 0) & (col_areas < area_cap) & col_area_ok
        wd_row = tables.walk_dist[b_idx, cur_area, :] if tables.walk_dist.ndim == 3 else tables.walk_dist[cur_area, :]
        col_reach = col_valid & jnp.isfinite(wd_row)
        d2_cols = _weighted_d2_3d(col_centers, target_xyz)
        best_k = _pick_masked_argmin(d2_cols, col_reach, col_valid)
        chosen_k = jnp.take_along_axis(
            jnp.broadcast_to(safe_col_areas, (batch_size, num_agents, int(wta.shape[-1]))),
            best_k[..., None],
            axis=-1,
        )[..., 0]
        return jnp.where(jnp.any(col_reach, axis=-1), chosen_k, _pick_masked_argmin(d2, valid_bc))
    if tables.walk_dist.ndim == 3:
        reachable = valid_bc & jnp.isfinite(tables.walk_dist[b_idx, cur_area, :])
    else:
        reachable = valid_bc & jnp.isfinite(tables.walk_dist[cur_area, :])
    return _pick_masked_argmin(d2, reachable, valid_bc)


def _resolve_order_nav_direction(
    state: SimState,
    tables: SimStaticTables,
    orders: BotOrder,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute per-agent ``(move_dir_xy, need_move, want_jump)`` following ``orders`` via ``walk_next``."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    target_xy = orders.target_xy.astype(jnp.float32)
    target_xyz = jnp.concatenate([target_xy, agents.pos[..., 2:3].astype(jnp.float32)], axis=-1)

    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    cur_area = jnp.clip(agents.area_idx, 0, area_cap - 1)
    area_valid = valid_mask(tables.num_areas.astype(jnp.int32), area_cap)
    goal_area = _pick_reachable_goal_area(
        tables,
        centers=centers,
        area_valid=area_valid,
        cur_area=cur_area,
        target_xyz=target_xyz,
        b_idx=b_idx,
    )

    safe_goal = jnp.clip(goal_area.astype(jnp.int32), 0, area_cap - 1)
    raw_next = lookup_walk_next(tables, cur_area, safe_goal, b_idx=b_idx)
    next_area = jnp.where((goal_area >= 0) & (goal_area < area_cap), raw_next, jnp.int32(NO_INDEX))
    safe_next = jnp.clip(next_area, 0, area_cap - 1)
    valid_hop = (agents.area_idx >= 0) & (next_area >= 0) & (next_area < area_cap) & (next_area != cur_area)
    if centers.ndim == 3:
        hop_xy = centers[b_idx, safe_next, :2]
        nxt_center_z = centers[b_idx, safe_next, 2]
    else:
        hop_xy = centers[safe_next, :2]
        nxt_center_z = centers[safe_next, 2]

    hop_target_xy = _portal_hop_target(
        pos_xy,
        hop_xy,
        rects=tables.area_rects.astype(jnp.float32),
        b_idx=b_idx,
        cur_area=cur_area,
        safe_next=safe_next,
        valid_hop=valid_hop,
    )
    nav_target_xy = jnp.where(valid_hop[..., None], hop_target_xy, target_xy)
    to_hop_dir, dist_to_hop = _normalize_xy(nav_target_xy - pos_xy)
    to_target_dir, dist_to_target = _normalize_xy(target_xy - pos_xy)

    is_leave = orders.goal_kind == jnp.int8(GOAL_LEAVE)
    is_hold = orders.goal_kind == jnp.int8(GOAL_HOLD)
    is_take = orders.goal_kind == jnp.int8(GOAL_TAKE)
    arrive_r = jnp.where(
        is_take,
        jnp.float32(_ORDER_TAKE_ARRIVE_RADIUS),
        jnp.where(is_hold, jnp.float32(_ORDER_HOLD_ARRIVE_RADIUS), jnp.float32(_ORDER_MOVE_ARRIVE_RADIUS)),
    )
    move_dir = jnp.where(is_leave[..., None], -to_target_dir, to_hop_dir)
    need_move = jnp.where(
        is_leave,
        jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        (dist_to_target > arrive_r) & (dist_to_hop > jnp.float32(1e-3)),
    )
    want_jump = (
        need_move
        & (~is_leave)
        & valid_hop
        & (next_area != cur_area)
        & agents.on_ground
        & ((nxt_center_z - agents.pos[..., 2]) > jnp.float32(_ORDER_LEDGE_JUMP_DELTA_Z))
    )
    return move_dir, need_move, want_jump


def _order_ordnance_action(
    state: SimState,
    orders: BotOrder,
    *,
    obj_xyz: jax.Array,
    has_obj: jax.Array,
    is_cache: jax.Array,
    live: jax.Array,
    attacking_team: int,
) -> OrdnanceAction:
    """Execute ordered utility throws toward ``orders.target_xy`` and cache C4 actions."""
    cache_ord = _cache_ordnance_action(
        state,
        obj_xyz=obj_xyz,
        has_obj=has_obj,
        is_cache=is_cache,
        live=live,
        attacking_team=attacking_team,
    )
    agents = state.agents
    _, num_agents = agents.alive.shape
    ord_active = state.world.ordnance_active
    ord_owner = state.world.ordnance_owner.astype(jnp.int32)
    agent_ids = jnp.arange(num_agents, dtype=jnp.int32)[None, :, None]
    has_live_ord = jnp.any(ord_active[:, None, :] & (ord_owner[:, None, :] == agent_ids), axis=-1)

    target_xyz = jnp.concatenate([orders.target_xy.astype(jnp.float32), agents.pos[..., 2:3]], axis=-1)
    dist = jnp.linalg.norm(target_xyz - agents.pos, axis=-1)
    can_throw = (
        live
        & orders.utility_intent
        & (~has_live_ord)
        & (cache_ord.throw_kind == jnp.int8(ORD_NONE))
        & (dist <= jnp.float32(_ORDER_THROW_RANGE))
        & (dist >= jnp.float32(32.0))
    )
    t_flight = jnp.float32(_ORDER_THROW_FLIGHT_S)
    launch_pos = agents.pos + jnp.asarray([0.0, 0.0, _ORDER_THROW_HEIGHT], dtype=jnp.float32)
    delta = target_xyz - launch_pos
    vx = delta[..., 0] / t_flight
    vy = delta[..., 1] / t_flight
    vz = delta[..., 2] / t_flight + jnp.float32(0.5 * DEFAULT_GRAVITY) * t_flight
    frag_vel = jnp.stack([vx, vy, vz], axis=-1).astype(jnp.float32)

    return make_ordnance_action(
        throw_kind=jnp.where(can_throw, jnp.int8(ORD_FRAG), cache_ord.throw_kind),
        throw_vel=jnp.where(can_throw[..., None], frag_vel, cache_ord.throw_vel),
        detonate_c4=cache_ord.detonate_c4,
    )


def _compute_order_aim(
    key: PRNGKey,
    state: SimState,
    cfg: Any,
    *,
    steer_dir: jax.Array,
    sees_enemy: jax.Array,
    aim_yaw_enemy: jax.Array,
    aim_pitch_enemy: jax.Array,
    enemy_dist: jax.Array,
    horiz_speed: jax.Array,
    live: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute clipped ``(yaw_err, yaw_delta, pitch_delta)`` for order-following bots."""
    agents = state.agents
    shape = agents.alive.shape
    k_yaw, k_pitch = jax.random.split(key)
    aim_err_deg = _effective_aim_error_deg(cfg.aim_error_deg, agents.stance, horiz_speed, enemy_dist)
    noisy_aim_yaw = wrap_yaw(aim_yaw_enemy + jax.random.normal(k_yaw, shape, dtype=jnp.float32) * aim_err_deg)
    noisy_aim_pitch = jnp.clip(
        aim_pitch_enemy + jax.random.normal(k_pitch, shape, dtype=jnp.float32) * aim_err_deg,
        jnp.float32(-89.0),
        jnp.float32(89.0),
    )
    move_yaw = jnp.rad2deg(jnp.arctan2(steer_dir[..., 1], steer_dir[..., 0]))
    yaw_err = wrap_yaw(jnp.where(sees_enemy, noisy_aim_yaw, move_yaw) - agents.yaw)
    pitch_err = jnp.where(sees_enemy, noisy_aim_pitch, jnp.float32(0.0)) - agents.pitch
    yaw_delta = jnp.where(
        live,
        jnp.clip(yaw_err, jnp.float32(-cfg.max_yaw_step_deg), jnp.float32(cfg.max_yaw_step_deg)),
        jnp.float32(0.0),
    )
    pitch_delta = jnp.where(
        live,
        jnp.clip(pitch_err, jnp.float32(-cfg.max_pitch_step_deg), jnp.float32(cfg.max_pitch_step_deg)),
        jnp.float32(0.0),
    )
    return yaw_err, yaw_delta, pitch_delta


def order_following_sim_action(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    config: SimConfig,
    orders: BotOrder,
    *,
    rules: ObjectiveRules | None = None,
) -> SimAction:
    """Pure-JAX lower-level executor carrying out per-agent :class:`BotOrder` directives."""
    cfg = default_scripted_params(tables, rules)
    agents = state.agents
    perc = state.perception
    batch_size, num_agents = agents.alive.shape
    live = agents.alive & agents.active_mask
    att_team = TEAM_NONE if rules is None else rules.attacking_team

    obj_xyz, has_obj, is_cache = _stage_objective_xyz_and_cache(state.objectives.stage, tables, cfg, batch_size)
    sees_enemy, aim_yaw_enemy, aim_pitch_enemy, enemy_dist = _nearest_visible_enemy_aim(state)
    to_goal_dir, need_advance, want_jump = _resolve_order_nav_direction(state, tables, orders)

    avoid_dir = _ray_wall_avoid_dir(perc.ray_ring, agents.yaw)
    blended_dir, _ = _normalize_xy(to_goal_dir + jnp.float32(_ORDER_WALL_AVOID_WEIGHT) * avoid_dir)
    has_avoid = jnp.linalg.norm(avoid_dir, axis=-1, keepdims=True) > jnp.float32(1e-4)
    steer_dir = jnp.where(has_avoid, blended_dir, to_goal_dir)

    horiz_speed = jnp.linalg.norm(agents.vel[..., :2].astype(jnp.float32), axis=-1)
    is_stalled = live & need_advance & (~sees_enemy) & (horiz_speed < jnp.float32(_ORDER_STALL_SPEED_THRESHOLD))
    tangent = jnp.stack([-steer_dir[..., 1], steer_dir[..., 0]], axis=-1)
    agent_ids = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    nudge_phase = state.tick[:, None].astype(jnp.int32) // _ORDER_STALL_NUDGE_PERIOD + agent_ids
    nudge_sign = ((nudge_phase % 2) * 2 - 1).astype(jnp.float32)
    nudged_dir, _ = _normalize_xy(steer_dir + tangent * nudge_sign[..., None])
    steer_dir = jnp.where(is_stalled[..., None], nudged_dir, steer_dir)

    ordnance = _order_ordnance_action(
        state,
        orders,
        obj_xyz=obj_xyz,
        has_obj=has_obj,
        is_cache=is_cache,
        live=live,
        attacking_team=att_team,
    )

    urgency = jnp.clip(orders.urgency.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    is_hold = orders.goal_kind == jnp.int8(GOAL_HOLD)
    is_leave = orders.goal_kind == jnp.int8(GOAL_LEAVE)
    reloading = agents.weapon.reload_kind > 0
    has_clip = agents.weapon.ammo_in_clip > 0
    has_res = agents.weapon.ammo_reserve > 0

    cover_hp = jnp.float32(55.0) - jnp.float32(30.0) * urgency
    cover_supp = jnp.float32(25.0) + jnp.float32(45.0) * urgency
    want_cover = (agents.health < cover_hp) | (perc.suppression > cover_supp) | reloading

    engage_scale = jnp.float32(0.2) + jnp.float32(0.6) * urgency
    move_scale = jnp.where(sees_enemy & (~want_cover), engage_scale, jnp.float32(1.0))
    raw_move_xy = jnp.where(need_advance[..., None], steer_dir * move_scale[..., None], jnp.zeros_like(steer_dir))
    move_xy = jnp.where(live[..., None], raw_move_xy, jnp.zeros_like(raw_move_xy))

    yaw_err, yaw_delta, pitch_delta = _compute_order_aim(
        key,
        state,
        cfg,
        steer_dir=steer_dir,
        sees_enemy=sees_enemy,
        aim_yaw_enemy=aim_yaw_enemy,
        aim_pitch_enemy=aim_pitch_enemy,
        enemy_dist=enemy_dist,
        horiz_speed=horiz_speed,
        live=live,
    )

    on_target = jnp.abs(yaw_err) <= jnp.float32(cfg.fire_angle_deg)
    fire_cmd = live & sees_enemy & on_target & has_clip & (~reloading) & (perc.blind_ticks <= 0)
    reload_cmd = (
        live & (~reloading) & has_res & ((~has_clip) | ((~sees_enemy) & (agents.weapon.ammo_in_clip < jnp.int16(6))))
    )
    crouch = want_cover | sees_enemy | (is_hold & (~need_advance))
    stance = jnp.where(crouch, jnp.int8(STANCE_CROUCH), jnp.int8(STANCE_STAND))
    sprint = live & need_advance & (~reloading) & ((urgency > jnp.float32(0.4)) | is_leave) & (~sees_enemy)
    sights_up = live & (sees_enemy | want_cover | (is_hold & (~need_advance))) & (~reloading)
    gear_toggles = None if state.gear is None else jnp.zeros((batch_size, num_agents, 3), dtype=jnp.bool_)
    del config

    return SimAction(
        move=MoveAction(
            move_xy=move_xy.astype(jnp.float32),
            yaw_delta=yaw_delta.astype(jnp.float32),
            pitch_delta=pitch_delta.astype(jnp.float32),
            want_stance=stance.astype(jnp.int8),
            want_sprint=sprint.astype(jnp.bool_),
            want_jump=(live & want_jump).astype(jnp.bool_),
            want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_lean=jnp.where(live & want_cover, jnp.int8(1), jnp.int8(0)),
        ),
        combat=CombatAction(
            fire=fire_cmd.astype(jnp.bool_),
            reload=reload_cmd.astype(jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
            sights_up=sights_up.astype(jnp.bool_),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        ordnance=ordnance,
        gear_toggles=gear_toggles,
    )


def _resolve_lower_policy_stride(lower_policy: LoadedCorePolicy | None, lower_stride: int | None) -> int:
    """Resolve inner tick stride for a frozen Level-1 policy inside Level-2 Team Commander."""
    if lower_stride is not None:
        if lower_stride < 1:
            raise ValueError(f"lower_stride must be >= 1, got {lower_stride}")
        return lower_stride
    if lower_policy is None:
        return 1
    meta = lower_policy.meta
    cfg = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    raw_stride = cfg.get("decision_stride")
    if isinstance(raw_stride, int) and raw_stride >= 1:
        return raw_stride
    if str(meta.get("level", "")) == "level0":
        return 1
    return _DEFAULT_LEVEL1_STRIDE


@dataclass(frozen=True, slots=True)
class _CommanderEnvCtx:
    """Immutable configuration context for Level-2 Team Commander reset/step closures."""

    config: SimConfig
    active_rules: ObjectiveRules
    resolved_max_ticks: int
    resolved_batch: int
    num_agents: int
    controlled_agent: int
    decision_stride: int
    lower_stride: int
    step_obs_dim: int
    lower_h_dim: int
    l0_h_dim: int
    mask_fn: ControlledMaskFn
    npc_policy: NpcPolicyFn | None
    throw_policy: ThrowPolicyFn | None
    lower_policy: LoadedCorePolicy | None
    l0_policy: LoadedCorePolicy | None
    min_defenders: int | None
    max_defenders: int | None
    ctrl_start: int = 0
    ctrl_stop: int = 0
    l0_use_l0_only_obs: bool = False


def _pad_ctrl_slots(arr: jax.Array, *, pad_left: int, pad_right: int) -> jax.Array:
    """Pad ``[B, K, D]`` controlled-slot tensor back to ``[B, A, D]`` with zeros on uncontrolled slots."""
    if pad_left == 0 and pad_right == 0:
        return arr
    return jnp.pad(arr, [(0, 0), (pad_left, pad_right), (0, 0)])


def _scatter_ctrl_slots(full: jax.Array, ctrl: jax.Array, *, s0: int, s1: int) -> jax.Array:
    """Write ``[B, K, D]`` controlled-slot values into ``full[:, s0:s1, :]``."""
    if s0 == 0 and s1 == int(full.shape[1]):
        return ctrl
    return full.at[:, s0:s1, :].set(ctrl)


def _resolve_ctrl_slot_bounds(
    controlled_mask_fn: ControlledMaskFn | None,
    num_agents: int,
    controlled_agent: int,
) -> tuple[int, int]:
    """Return ``(ctrl_start, ctrl_stop)`` agent slice bounds covering all possibly controlled slots."""
    if controlled_mask_fn is None and num_agents >= 2:
        n_att = num_agents // 2
        return (0, n_att) if controlled_agent < n_att else (n_att, num_agents)
    return 0, num_agents


def _eval_commander_l1_on_ctrl(
    ctx: _CommanderEnvCtx,
    lower_policy: LoadedCorePolicy,
    *,
    st: SimState,
    prev_h: jax.Array,
    done: jax.Array,
    orders: BotOrder,
    params: SimStaticTables,
    s0: int,
    s1: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate frozen L1 policy on controlled slots ``[s0, s1)`` and return padded outputs + full obs."""
    pad_left, pad_right = s0, ctx.num_agents - s1
    is_l1_act = int(lower_policy.meta.get("action_dim", 0)) == L1_ACTION_DIM
    obs_full_ctrl = build_obs_agents(
        st, ctx.config, start_agent=s0, stop_agent=s1, max_ticks=ctx.resolved_max_ticks, tables=params
    )
    l2_order_ctrl = project_l2_order_obs(orders, st.agents, tables=params)[:, s0:s1, :]
    l1_mask_ctrl = (
        l1_utility_action_mask(st.agents, st.pickups, st.world)[:, s0:s1, :]
        if is_l1_act
        else ordnance_action_mask(st.agents, st.pickups, st.world)[:, s0:s1, :]
    )
    cand_l1_ctrl, cand_h_ctrl = eval_frozen_policy_per_agent(
        lower_policy,
        obs_full_ctrl,
        prev_h[:, s0:s1, :],
        done,
        suffix_all=l2_order_ctrl,
        require_suffix=True,
        categorical_masks=(l1_mask_ctrl,),
    )
    return (
        _pad_ctrl_slots(cand_l1_ctrl, pad_left=pad_left, pad_right=pad_right),
        _scatter_ctrl_slots(prev_h, cand_h_ctrl, s0=s0, s1=s1),
        obs_full_ctrl,
    )


def _decode_commander_l0_ctrl(
    ctx: _CommanderEnvCtx,
    l0_policy: LoadedCorePolicy,
    carry: _HierStrideCarry,
    *,
    obs_l0_ctrl: jax.Array,
    directive: L1Directive,
    ord_mask_ctrl: jax.Array,
    params: SimStaticTables,
    s0: int,
    s1: int,
) -> tuple[SimAction, jax.Array]:
    """Evaluate frozen L0 on controlled slots ``[s0, s1)`` and decode into a full-team ``SimAction``."""
    l1_dir_obs_ctrl = project_l1_directive_obs(directive, carry.state.agents, tables=params)[:, s0:s1, :]
    l0_flat_ctrl, next_l0_h_ctrl = eval_frozen_policy_per_agent(
        l0_policy,
        obs_l0_ctrl,
        carry.l0_hidden[:, s0:s1, :],
        carry.done,
        suffix_all=l1_dir_obs_ctrl,
        categorical_masks=(ord_mask_ctrl,),
    )
    next_l0_h = _scatter_ctrl_slots(carry.l0_hidden, next_l0_h_ctrl, s0=s0, s1=s1)
    l0_flat = _pad_ctrl_slots(l0_flat_ctrl, pad_left=s0, pad_right=ctx.num_agents - s1)
    ctrl_act = _decode_per_agent_flat_actions(
        l0_flat,
        batch_size=ctx.resolved_batch,
        num_agents=ctx.num_agents,
        controlled_agent=ctx.controlled_agent,
        ordered_utility_kind=latch_ordered_utility_kind(directive.utility_kind, carry.state.agents.cooking_kind),
        detonate_c4=(directive.utility_kind == jnp.int8(ORD_DETONATE_C4)),
        action_layout_version=policy_action_layout_version(l0_policy, ctx.config.caps),
    )
    if carry.state.gear is None:
        ctrl_act = ctrl_act._replace(gear_toggles=None)
    return ctrl_act, next_l0_h


def _step_commander_l1_directive_and_obs(
    ctx: _CommanderEnvCtx,
    lower_policy: LoadedCorePolicy,
    carry: _HierStrideCarry,
    orders: BotOrder,
    params: SimStaticTables,
    *,
    s0: int,
    s1: int,
    inner_tick_idx: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, L1Directive, jax.Array]:
    """Update frozen L1 directive (gated by ``jax.lax.cond`` on stride boundaries) and return L0 obs."""
    if ctx.lower_stride <= 1:
        cand_l1_full, next_lower_h, obs_full_ctrl = _eval_commander_l1_on_ctrl(
            ctx,
            lower_policy,
            st=carry.state,
            prev_h=carry.lower_hidden,
            done=carry.done,
            orders=orders,
            params=params,
            s0=s0,
            s1=s1,
        )
        next_directive = decode_l1_directive(cand_l1_full[..., :L1_ACTION_DIM], carry.state.agents)
        obs_l0_ctrl = slice_l0_obs(obs_full_ctrl, ctx.config.caps) if ctx.l0_use_l0_only_obs else obs_full_ctrl
        return cand_l1_full, next_lower_h, next_directive, obs_l0_ctrl

    def _skip_l1(
        operands: tuple[SimState, jax.Array, jax.Array, L1Directive],
    ) -> tuple[jax.Array, jax.Array, L1Directive, jax.Array]:
        st, prev_h, prev_act, prev_dir = operands
        obs_for_l0 = build_obs_agents(
            st,
            ctx.config,
            start_agent=s0,
            stop_agent=s1,
            max_ticks=ctx.resolved_max_ticks,
            tables=params,
            l0_only=ctx.l0_use_l0_only_obs,
        )
        return prev_act, prev_h, prev_dir, obs_for_l0

    if inner_tick_idx is not None:
        run_l1_tick = (inner_tick_idx % jnp.int32(ctx.lower_stride)) == jnp.int32(0)

        def _run_l1_locked(
            operands: tuple[SimState, jax.Array, jax.Array, L1Directive],
        ) -> tuple[jax.Array, jax.Array, L1Directive, jax.Array]:
            st, prev_h, _prev_act, _prev_dir = operands
            cand_l1_full, cand_h_full, obs_full_ctrl = _eval_commander_l1_on_ctrl(
                ctx, lower_policy, st=st, prev_h=prev_h, done=carry.done, orders=orders, params=params, s0=s0, s1=s1
            )
            cand_dir = decode_l1_directive(cand_l1_full[..., :L1_ACTION_DIM], st.agents)
            obs_for_l0 = slice_l0_obs(obs_full_ctrl, ctx.config.caps) if ctx.l0_use_l0_only_obs else obs_full_ctrl
            return cand_l1_full, cand_h_full, cand_dir, obs_for_l0

        return jax.lax.cond(
            run_l1_tick,
            _run_l1_locked,
            _skip_l1,
            (carry.state, carry.lower_hidden, carry.last_lower_action, carry.active_directive),
        )

    update_lower = (carry.state.tick % jnp.int32(ctx.lower_stride)) == jnp.int32(0)

    def _run_l1(
        operands: tuple[SimState, jax.Array, jax.Array, L1Directive],
    ) -> tuple[jax.Array, jax.Array, L1Directive, jax.Array]:
        st, prev_h, prev_act, prev_dir = operands
        cand_l1_full, cand_h_full, obs_full_ctrl = _eval_commander_l1_on_ctrl(
            ctx, lower_policy, st=st, prev_h=prev_h, done=carry.done, orders=orders, params=params, s0=s0, s1=s1
        )
        cand_dir = decode_l1_directive(cand_l1_full[..., :L1_ACTION_DIM], st.agents)
        obs_for_l0 = slice_l0_obs(obs_full_ctrl, ctx.config.caps) if ctx.l0_use_l0_only_obs else obs_full_ctrl
        return (
            jnp.where(update_lower[:, None, None], cand_l1_full, prev_act),
            jnp.where(update_lower[:, None, None], cand_h_full, prev_h),
            _select_lane_mask(update_lower, cand_dir, prev_dir),
            obs_for_l0,
        )

    return jax.lax.cond(
        jnp.any(update_lower),
        _run_l1,
        _skip_l1,
        (carry.state, carry.lower_hidden, carry.last_lower_action, carry.active_directive),
    )


def _commander_tick_ctrl_action(
    ctx: _CommanderEnvCtx,
    key: PRNGKey,
    carry: _HierStrideCarry,
    orders: BotOrder,
    params: SimStaticTables,
    *,
    inner_tick_idx: jax.Array | None = None,
) -> tuple[SimAction, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute per-agent controlled actions for one inner tick from orders and optional frozen lower policies.

    When frozen lower policies are present, orders are projected into 10-dim body-relative observations
    for L1 -> 8-dim body-relative directives for L0, and ONLY L0 outputs raw 10 Hz ``SimAction``
    controls (zero scripted-nav action blending). Frozen lower policies run only on the controlled
    slot range ``[ctx.ctrl_start, ctx.ctrl_stop)``, and frozen L1 inference is phase-locked to
    ``(inner_tick_idx % lower_stride) == 0`` via ``jax.lax.cond`` so auto-reset phase desync
    across lanes never inflates L1 duty cycle.
    """
    if ctx.lower_policy is None and ctx.l0_policy is None:
        order_act = order_following_sim_action(key, carry.state, params, ctx.config, orders, rules=ctx.active_rules)
        return order_act, carry.lower_hidden, carry.l0_hidden, carry.last_lower_action, carry.active_directive

    s0 = ctx.ctrl_start
    s1 = ctx.ctrl_stop if ctx.ctrl_stop > ctx.ctrl_start else ctx.num_agents
    ord_mask_ctrl = ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world)[:, s0:s1, :]

    if ctx.lower_policy is not None:
        lower_policy = ctx.lower_policy
        if ctx.l0_policy is not None:
            next_last_lower, next_lower_h, next_directive, obs_l0_ctrl = _step_commander_l1_directive_and_obs(
                ctx, lower_policy, carry, orders, params, s0=s0, s1=s1, inner_tick_idx=inner_tick_idx
            )
            ctrl_act, next_l0_h = _decode_commander_l0_ctrl(
                ctx,
                ctx.l0_policy,
                carry,
                obs_l0_ctrl=obs_l0_ctrl,
                directive=next_directive,
                ord_mask_ctrl=ord_mask_ctrl,
                params=params,
                s0=s0,
                s1=s1,
            )
            return ctrl_act, next_lower_h, next_l0_h, next_last_lower, next_directive

        if ctx.lower_stride > 1:

            def _skip_l1_flat(operands: tuple[SimState, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                _, prev_h, prev_act = operands
                return prev_act, prev_h

            if inner_tick_idx is not None:
                run_l1_tick = (inner_tick_idx % jnp.int32(ctx.lower_stride)) == jnp.int32(0)

                def _run_l1_flat_locked(
                    operands: tuple[SimState, jax.Array, jax.Array],
                ) -> tuple[jax.Array, jax.Array]:
                    st, prev_h, _prev_act = operands
                    cand_l1_full, cand_h_full, _ = _eval_commander_l1_on_ctrl(
                        ctx,
                        lower_policy,
                        st=st,
                        prev_h=prev_h,
                        done=carry.done,
                        orders=orders,
                        params=params,
                        s0=s0,
                        s1=s1,
                    )
                    return cand_l1_full, cand_h_full

                l1_flat, next_lower_h = jax.lax.cond(
                    run_l1_tick,
                    _run_l1_flat_locked,
                    _skip_l1_flat,
                    (carry.state, carry.lower_hidden, carry.last_lower_action),
                )
            else:
                update_lower = (carry.state.tick % jnp.int32(ctx.lower_stride)) == jnp.int32(0)

                def _run_l1_flat(operands: tuple[SimState, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
                    st, prev_h, prev_act = operands
                    cand_l1_full, cand_h_full, _ = _eval_commander_l1_on_ctrl(
                        ctx,
                        lower_policy,
                        st=st,
                        prev_h=prev_h,
                        done=carry.done,
                        orders=orders,
                        params=params,
                        s0=s0,
                        s1=s1,
                    )
                    return (
                        jnp.where(update_lower[:, None, None], cand_l1_full, prev_act),
                        jnp.where(update_lower[:, None, None], cand_h_full, prev_h),
                    )

                l1_flat, next_lower_h = jax.lax.cond(
                    jnp.any(update_lower),
                    _run_l1_flat,
                    _skip_l1_flat,
                    (carry.state, carry.lower_hidden, carry.last_lower_action),
                )
        else:
            l1_flat, next_lower_h, _ = _eval_commander_l1_on_ctrl(
                ctx,
                lower_policy,
                st=carry.state,
                prev_h=carry.lower_hidden,
                done=carry.done,
                orders=orders,
                params=params,
                s0=s0,
                s1=s1,
            )
        ctrl_act = _decode_per_agent_flat_actions(
            l1_flat,
            batch_size=ctx.resolved_batch,
            num_agents=ctx.num_agents,
            controlled_agent=ctx.controlled_agent,
            action_layout_version=policy_action_layout_version(lower_policy, ctx.config.caps),
        )
        if carry.state.gear is None:
            ctrl_act = ctrl_act._replace(gear_toggles=None)
        return ctrl_act, next_lower_h, carry.l0_hidden, l1_flat, carry.active_directive

    assert ctx.l0_policy is not None
    obs_l0_ctrl = build_obs_agents(
        carry.state,
        ctx.config,
        start_agent=s0,
        stop_agent=s1,
        max_ticks=ctx.resolved_max_ticks,
        tables=params,
        l0_only=ctx.l0_use_l0_only_obs,
    )
    next_directive = _bot_order_to_l1_directive(orders, carry.state.agents)
    l0_act, next_l0_h = _decode_commander_l0_ctrl(
        ctx,
        ctx.l0_policy,
        carry,
        obs_l0_ctrl=obs_l0_ctrl,
        directive=next_directive,
        ord_mask_ctrl=ord_mask_ctrl,
        params=params,
        s0=s0,
        s1=s1,
    )
    return l0_act, carry.lower_hidden, next_l0_h, carry.last_lower_action, next_directive


def _validate_commander_lower_policies(
    caps: BucketCaps,
    *,
    controlled_agent: int,
    lower_policy: LoadedCorePolicy | None,
    l0_policy: LoadedCorePolicy | None,
) -> None:
    """Validate controlled agent index and optional frozen lower policies for Level-2 Team Commander."""
    _validate_controlled_agent(controlled_agent, caps.agents)
    if lower_policy is not None:
        raw_dim = validate_lower_policy_obs_dim(lower_policy, caps, role="lower policy")
        expected_l1_ord_dim = l1_order_obs_dim(caps)
        valid_l2_lower_dims = (expected_l1_ord_dim, expected_l1_ord_dim + PICKUP_ORDER_OBS_DIM)
        if raw_dim not in valid_l2_lower_dims:
            raise ValueError(
                f"lower_policy has obs_dim={raw_dim}, which does not include the {L2_ORDER_DIM}-dim L2 order suffix "
                f"(expected obs_dim={expected_l1_ord_dim}). Level-2 commander orders would be silently dropped. "
                "Train Level-1 with --include-l2-order (include_l2_order=True) or pass lower_policy=None "
                "(omit --l1-checkpoint) for direct L2 -> L0 execution."
            )
        lower_act_dim = int(lower_policy.meta.get("action_dim", FLAT_ACTION_DIM))
        if l0_policy is None and lower_act_dim == L1_ACTION_DIM:
            raise ValueError(
                f"lower_policy outputs {L1_ACTION_DIM}-dim L1 directives and requires l0_policy "
                "in make_level2_commander_env"
            )
    if l0_policy is not None:
        validate_lower_policy_obs_dim(l0_policy, caps, role="l0 policy")


def _reset_commander_sim_state(
    key: PRNGKey,
    params: SimStaticTables,
    ctx: _CommanderEnvCtx,
    *,
    var_defenders: bool,
    randomize_stage: bool,
    randomize_round_clock: bool = False,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[SimState, jax.Array]:
    """Reset the underlying simulator state for the Level-2 commander environment."""
    k_reset, k_def, k_mask, k_perc = jax.random.split(key, 4)
    run_stage_rand = randomize_stage and ctx.active_rules.num_stages > 1
    sim_state, _ = sim_reset(
        k_reset,
        params,
        ctx.config,
        batch_size=ctx.resolved_batch,
        rules=ctx.active_rules,
        skip_perception=True,
        skip_obs=True,
    )
    if run_stage_rand:
        k_stage = jax.random.fold_in(key, 7)
        sim_state = randomize_episode_stage(
            k_stage,
            sim_state,
            params,
            ctx.active_rules,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            config=None,
        )
    if randomize_round_clock:
        k_clock = jax.random.fold_in(key, 8)
        sim_state = randomize_episode_round_clock(
            k_clock, sim_state, ctx.active_rules, max_ticks=ctx.resolved_max_ticks
        )
    if var_defenders:
        sim_state = _apply_variable_defenders(
            k_def,
            sim_state,
            attacking_team=ctx.active_rules.attacking_team,
            min_defenders=ctx.min_defenders,
            max_defenders=ctx.max_defenders,
        )
    sampled_mask = _resolve_controlled_mask_tensor(
        ctx.mask_fn(k_mask, sim_state, params, ctx.config),
        ctx.resolved_batch,
        ctx.num_agents,
    )
    ctrl_mask = sampled_mask & sim_state.agents.active_mask
    l2_lane_mask = npc_scripted_lane_mask(ctx.npc_policy, ctx.resolved_batch)
    scripted_mask = (
        jnp.zeros((ctx.resolved_batch, ctx.num_agents), dtype=jnp.bool_)
        if l2_lane_mask is None
        else (l2_lane_mask[:, None] & (~ctrl_mask))
    )
    perc = step_perception(
        k_perc,
        sim_state.agents,
        sim_state.perception,
        sim_state.world,
        params,
        ctx.config,
        tick=sim_state.tick,
        ray_refresh_stride=1,
        gear=sim_state.gear,
        scripted_viewer_mask=scripted_mask,
    )
    sim_state = sim_state._replace(controlled_mask=ctrl_mask, scripted_viewer_mask=scripted_mask, perception=perc)
    obs = extract_commander_obs(
        jnp.zeros((ctx.resolved_batch, 0), dtype=jnp.float32),
        sim_state,
        controlled_agent=ctx.controlled_agent,
        controlled_mask=ctrl_mask,
        team_commander=True,
        max_ticks=ctx.resolved_max_ticks,
        attacking_team=ctx.active_rules.attacking_team,
        tables=params,
        round_time_ticks=ctx.active_rules.round_time_ticks,
        counterattack_duration_ticks=ctx.active_rules.counterattack_duration_ticks,
    )
    return sim_state, obs


def _apply_order_hold_gate(
    cand_orders: BotOrder,
    prev_orders: BotOrder,
    tick: jax.Array,
    min_order_hold_ticks: int,
) -> BotOrder:
    """Enforce minimum order hold duration while allowing the initial tick-0 order immediately."""
    if min_order_hold_ticks <= 0:
        return cand_orders
    can_replace = (~prev_orders.has_order) | ((tick % jnp.int32(min_order_hold_ticks)) == jnp.int32(0))
    return _select_lane_mask(can_replace, cand_orders, prev_orders)


def make_level2_commander_env(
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
    partial_control_prob: float = 0.0,
    min_controlled_bots: int = 1,
    controlled_mask_fn: ControlledMaskFn | None = None,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    lower_stride: int | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    min_order_hold_ticks: int = 50,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, SimStaticTables],
]:
    """Build a Level-2 Team Commander environment with multi-bot order execution and partial control."""
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    if min_order_hold_ticks < 0:
        raise ValueError(f"min_order_hold_ticks must be >= 0, got {min_order_hold_ticks}")
    resolved_lower_stride = _resolve_lower_policy_stride(lower_policy, lower_stride)
    var_defenders = _validate_defender_range(min_defenders, max_defenders)
    num_agents = config.caps.agents
    _validate_commander_lower_policies(
        config.caps,
        controlled_agent=controlled_agent,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
    )
    resolved_batch, num_agents = _resolve_batch_size(tables, batch_size), config.caps.agents
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    step_obs_dim, max_decision_steps = (
        commander_obs_dim(config.caps),
        max(1, math.ceil(resolved_max_ticks / decision_stride)),
    )
    mask_fn = (
        controlled_mask_fn
        if controlled_mask_fn is not None
        else make_partial_control_mask_fn(
            controlled_agent=controlled_agent,
            partial_control_prob=partial_control_prob,
            min_controlled_bots=min_controlled_bots,
        )
    )
    ctrl_start, ctrl_stop = _resolve_ctrl_slot_bounds(controlled_mask_fn, num_agents, controlled_agent)
    ctx = _CommanderEnvCtx(
        config=config,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        resolved_batch=resolved_batch,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
        decision_stride=decision_stride,
        lower_stride=resolved_lower_stride,
        step_obs_dim=step_obs_dim,
        lower_h_dim=policy_hidden_dim(lower_policy),
        l0_h_dim=policy_hidden_dim(l0_policy),
        mask_fn=mask_fn,
        npc_policy=npc_policy,
        throw_policy=throw_policy,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        ctrl_start=ctrl_start,
        ctrl_stop=ctrl_stop,
        l0_use_l0_only_obs=l0_policy is not None and can_use_l0_only_obs(l0_policy, config.caps),
    )

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(COMMANDER_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=resolved_batch,
        num_agents=1,
        max_episode_steps=max_decision_steps,
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    lower_act_dim = (
        int(lower_policy.meta.get("action_dim", FLAT_ACTION_DIM)) if lower_policy is not None else FLAT_ACTION_DIM
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[HierarchicalEnvState, jax.Array]:
        sim_state, obs = _reset_commander_sim_state(
            key,
            params,
            ctx,
            var_defenders=var_defenders,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
        )
        hier_state = HierarchicalEnvState(
            sim_state=sim_state,
            lower_hidden=jnp.zeros((resolved_batch, num_agents, ctx.lower_h_dim), dtype=jnp.float32),
            l0_hidden=jnp.zeros((resolved_batch, num_agents, ctx.l0_h_dim), dtype=jnp.float32),
            active_orders=empty_bot_order(resolved_batch, num_agents),
            last_lower_action=jnp.zeros((resolved_batch, num_agents, lower_act_dim), dtype=jnp.float32),
            active_directive=empty_l1_directive(resolved_batch, num_agents),
        )
        return hier_state, obs

    def _raw_step(
        key: PRNGKey,
        state: HierarchicalEnvState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[HierarchicalEnvState, StepOut]:
        sim_state = state.sim_state
        if sim_state.controlled_mask is None:
            raise ValueError("sim_state.controlled_mask is None; reset via reset_fn before stepping")
        active_mask = sim_state.controlled_mask & sim_state.agents.active_mask
        cand_orders = decode_commander_action(action, sim_state, params, prev_orders=state.active_orders)
        orders = _apply_order_hold_gate(cand_orders, state.active_orders, sim_state.tick, min_order_hold_ticks)
        sub_keys = jax.random.split(key, decision_stride)
        init_carry = _init_hier_stride_carry(
            state,
            resolved_batch=resolved_batch,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )
        l2_scripted_viewers = (
            None
            if (l2_lane_m := npc_scripted_lane_mask(npc_policy, resolved_batch)) is None
            else (l2_lane_m[:, None] & (~active_mask))
        )

        def _body(carry: _HierStrideCarry, tick_inputs: tuple[PRNGKey, jax.Array]) -> tuple[_HierStrideCarry, None]:
            k_ord, k_tick = jax.random.split(tick_inputs[0])
            ctrl_action, next_lower_h, next_l0_h, next_last_lower, next_directive = _commander_tick_ctrl_action(
                ctx,
                k_ord,
                carry,
                orders,
                params,
                inner_tick_idx=tick_inputs[1] if decision_stride >= ctx.lower_stride else None,
            )
            if npc_policy is None:
                idle_mask = jnp.zeros((resolved_batch, num_agents), dtype=jnp.bool_)
                zero_act = decode_flat_action(
                    jnp.zeros((resolved_batch, FLAT_ACTION_DIM), dtype=jnp.float32),
                    resolved_batch,
                    num_agents,
                    controlled_agent=controlled_agent,
                    controlled_mask=idle_mask,
                )
                if carry.state.gear is None:
                    zero_act = zero_act._replace(gear_toggles=None)
                masked_ctrl = _merge_controlled_action(
                    ctrl_action, zero_act, num_agents, controlled_agent, controlled_mask=active_mask
                )
                step_key, tick_action = _resolve_tick_action(
                    k_tick,
                    carry.state,
                    masked_ctrl,
                    params,
                    config=config,
                    active_rules=active_rules,
                    num_agents=num_agents,
                    controlled_agent=controlled_agent,
                    controlled_mask=active_mask,
                    npc_policy=None,
                    throw_policy=throw_policy,
                )
            else:
                step_key, tick_action = _resolve_tick_action(
                    k_tick,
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
            stepped_state, out = sim_step(
                step_key,
                carry.state,
                tick_action,
                params,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
                scripted_viewer_mask=l2_scripted_viewers,
                skip_obs=True,
            )
            next_carry = _update_hier_stride_carry(
                carry,
                stepped_state=stepped_state,
                next_lower_h=next_lower_h,
                next_l0_h=next_l0_h,
                next_last_lower_action=next_last_lower,
                next_active_directive=next_directive,
                step_obs=carry.final_obs,
                step_reward=_compute_hier_step_reward(
                    carry.state,
                    stepped_state,
                    out,
                    controlled_agent=controlled_agent,
                    attacking_team=active_rules.attacking_team,
                    reward_shaping=reward_shaping,
                    controlled_mask=active_mask,
                    tables=params,
                    move_xy=tick_action.move.move_xy,
                ),
                out=out,
            )
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, (sub_keys, jnp.arange(decision_stride, dtype=jnp.int32)))
        final_carry = final_carry._replace(
            final_obs=extract_commander_obs(
                jnp.zeros((resolved_batch, 0), dtype=jnp.float32),
                final_carry.state,
                controlled_agent=controlled_agent,
                controlled_mask=active_mask,
                team_commander=True,
                max_ticks=resolved_max_ticks,
                attacking_team=active_rules.attacking_team,
                tables=params,
                round_time_ticks=active_rules.round_time_ticks,
                counterattack_duration_ticks=active_rules.counterattack_duration_ticks,
            )
        )
        next_hier = HierarchicalEnvState(
            sim_state=final_carry.state,
            lower_hidden=final_carry.lower_hidden,
            l0_hidden=final_carry.l0_hidden,
            active_orders=orders,
            last_lower_action=final_carry.last_lower_action,
            active_directive=final_carry.active_directive,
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
        info = _finalize_step_info(base_info, final_carry.final_obs, active_mask)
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


def make_level2_commander_env_from_map_spec(
    spec: MapSpec,
    *,
    decision_stride: int = 10,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    partial_control_prob: float = 0.0,
    min_controlled_bots: int = 1,
    controlled_mask_fn: ControlledMaskFn | None = None,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    lower_stride: int | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    min_order_hold_ticks: int = 50,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, SimStaticTables],
]:
    """Build a Level-2 Team Commander environment directly from a :class:`MapSpec`."""
    return make_level2_commander_env(
        spec.tables,
        spec.config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        partial_control_prob=partial_control_prob,
        min_controlled_bots=min_controlled_bots,
        controlled_mask_fn=controlled_mask_fn,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
        lower_stride=lower_stride,
        throw_policy=throw_policy,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        min_order_hold_ticks=min_order_hold_ticks,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
    )
