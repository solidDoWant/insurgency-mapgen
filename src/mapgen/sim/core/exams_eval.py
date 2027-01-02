"""Full-round and hierarchical policy evaluation rollouts for core exams.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.atomic import write_text_atomic
from mapgen.sim.core._movement_constants import wrap_yaw
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    FLAT_ACTION_DIM,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V2_FLAT_ACTION_DIM,
    LEGACY_V2_PICKUP_ACTION_DIM,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    LEGACY_V3_FLAT_ACTION_DIM,
    LEGACY_V3_PICKUP_ACTION_DIM,
    PICKUP_ORDER_OBS_DIM,
    _apply_variable_defenders,
    _merge_controlled_action,
    _select_lane_mask,
    _validate_controlled_agent,
    _validate_defender_range,
    action_layout_version_from_meta,
    commander_obs_dim,
    decode_flat_action,
    decode_per_agent_flat_actions_for_layout,
    extract_commander_obs,
    flat_action_dim_for_layout,
)
from mapgen.sim.core.checkpoint import (
    LoadedCorePolicy,
    action_dist_from_meta,
    binary_action_indices_from_meta,
    categorical_action_slices_from_meta,
    encoder_rmsnorm_silu_from_meta,
    enemy_qk_norm_gate_from_meta,
    enemy_set_spec_from_meta,
    enemy_ste_top1_from_meta,
    load_core_policy,
    mup_base_width_from_meta,
    scale_enemy_slot_features_from_meta,
)
from mapgen.sim.core.exams_metrics import (
    _AIM_VISIBLE_MIN_SECONDS,
    _ANGLE_HIST_BINS,
    _DEFAULT_LEVEL1_STRIDE,
    _EXTREME_PITCH_DEG,
    _PITCH_HIST_BINS,
    _SPEED_HIST_BINS,
    _VALID_EXAM_MODES,
    DEFAULT_EXAM_CONFIG,
    CoreExamConfig,
    CoreExamMetrics,
    ExamMode,
    _aggregate_exam_metrics,
    _angle_hist_increment,
    _ExamBatchOut,
    _median_angle_from_hist,
    _metrics_from_batch_out,
    _sees_any_enemy,
    _tick_aim_and_reload_diagnostics,
    _tick_fire_reload_pitch_diagnostics,
    _tick_no_vis_crouch_and_speed,
    _tick_stuck_walk_counts,
    _tick_weapon_slot_counts,
)
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_DETONATE_C4,
    l1_utility_action_mask,
    latch_ordered_utility_kind,
    ordnance_action_mask,
)
from mapgen.sim.core.hierarchy import (
    COMMANDER_ACTION_DIM,
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    LEGACY_L1_ACTION_DIM,
    LEGACY_V2_L1_ACTION_DIM,
    BotOrder,
    L1Directive,
    _align_lower_obs,
    _bot_order_to_l1_directive,
    _resolve_synth_objective_and_nav_xy,
    _validate_commander_lower_policies,
    decode_commander_action,
    decode_l1_directive,
    detect_deployed_ordnance_kind,
    empty_bot_order,
    empty_l1_directive,
    order_following_sim_action,
    project_l1_directive_obs,
    project_l2_order_obs,
)
from mapgen.sim.core.hierarchy_frozen import policy_obs_layout_version
from mapgen.sim.core.map_bridge import (
    CommonMapPadTarget,
    MapSpec,
    compute_common_map_pad_target,
    stage_map_spec_for_device,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import scripted_sim_action
from mapgen.sim.core.state import (
    OUTCOME_ATTACK_WIN,
    OUTCOME_ONGOING,
    STANCE_CROUCH,
    TEAM_NONE,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    lookup_walk_next,
)
from mapgen.sim.core.step import (
    OBS_LAYOUT_VERSION,
    SimAction,
    build_obs_agents,
    build_obs_single,
    l0_obs_dim,
    obs_dim,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.step_waypoints import _resolve_stage_goal_area
from mapgen.sim.env_contract import PRNGKey
from mapgen.sim.rl_dist import (
    beta_sample,
    hybrid_bernoulli_mode,
    hybrid_bernoulli_sample_with_raw,
    tanh_gaussian_mode,
    tanh_gaussian_sample,
)
from mapgen.sim.rl_norm import ObsMinStd, RunningStats, obs_min_std_from_meta
from mapgen.sim.rl_ppo import cast_bf16
from mapgen.sim.rl_rnn import fused_gru_step
from mapgen.sim.rl_trainer_core import (
    ActorCriticParams,
    cast_params_for_bf16_forward,
    encode_actor_critic_obs,
    mup_readout_scale,
    normalize_actor_critic_obs,
)


@dataclass(frozen=True, slots=True)
class _PolicyStaticMeta:
    """Hashable non-array policy metadata passed as static args to the compiled rollout."""

    obs_dim: int
    action_dim: int
    hidden_dim: int
    use_obs_norm: bool
    obs_clip: float
    action_dist: str
    level: str
    decision_stride: int
    obs_min_std: ObsMinStd = 0.0
    binary_action_indices: tuple[int, ...] = ()
    categorical_action_slices: tuple[tuple[int, int], ...] = ()
    allow_pickup_pad: bool = False
    obs_layout_version: int = OBS_LAYOUT_VERSION
    action_layout_version: int = ACTION_LAYOUT_VERSION
    enemy_set_k: int = 0
    enemy_slot_dim: int = 0
    enemy_set_start: int | None = None
    scale_enemy_slot_features: bool = False
    use_enemy_qk_norm_gate: bool = False
    use_enemy_ste_top1: bool = False
    use_encoder_rmsnorm_silu: bool = False
    mup_base_width: int | None = None


class _ExamCarry(NamedTuple):
    """Pure-JAX ``jax.lax.scan`` carry for a batched hold-out exam rollout."""

    state: SimState
    policy_hidden: jax.Array  # float32[B, H_pol] or float32[B, A, H_pol]
    lower_hidden: jax.Array  # float32[B, H_low] or float32[B, A, H_low]
    last_policy_action: jax.Array  # float32[B, D_pol] or float32[B, A, D_pol]
    active_directive: L1Directive
    total_reward: jax.Array  # float32[B]
    kills: jax.Array  # float32[B]
    team_kills: jax.Array  # float32[B]
    deaths: jax.Array  # float32[B]
    objectives: jax.Array  # float32[B]
    damage_dealt: jax.Array  # float32[B]
    cache_damage: jax.Array  # float32[B]
    frags_thrown: jax.Array  # float32[B]
    ordnance_thrown: jax.Array  # float32[B, 8] per-kind throws for ORD_FRAG..ORD_GL_40MM_SMOKE
    extreme_pitch_ticks: jax.Array  # float32[B]
    alive_ticks: jax.Array  # float32[B]
    no_vis_extreme_pitch_ticks: jax.Array  # float32[B]
    no_vis_alive_ticks: jax.Array  # float32[B]
    visible_enemy_streak: jax.Array  # int32[B, A]
    aim_yaw_error_sum: jax.Array  # float32[B]
    aim_pitch_error_sum: jax.Array  # float32[B]
    aim_visible_ticks: jax.Array  # float32[B]
    empty_mag_reload_ticks: jax.Array  # float32[B]
    empty_mag_ticks: jax.Array  # float32[B]
    stuck_walk_ticks: jax.Array  # float32[B]
    walk_cmd_ticks: jax.Array  # float32[B]
    fire_order_ticks: jax.Array  # float32[B]
    no_vis_fire_ticks: jax.Array  # float32[B]
    loaded_reload_ticks: jax.Array  # float32[B]
    no_vis_pitch_hist: jax.Array  # int32[B, 181]
    crouch_ticks: jax.Array  # float32[B]
    no_vis_crouch_ticks: jax.Array  # float32[B]
    no_vis_speed_hist: jax.Array  # int32[B, 301]
    target_route_angle_hist: jax.Array  # int32[B, 181]
    pistol_ticks: jax.Array  # float32[B]
    knife_ticks: jax.Array  # float32[B]
    fire_aim_yaw_error_sum: jax.Array  # float32[B]
    fire_aim_pitch_error_sum: jax.Array  # float32[B]
    fire_aim_ticks: jax.Array  # float32[B]


def _tick_target_route_angle_hist(
    state: SimState,
    active_directive: L1Directive,
    tables: SimStaticTables,
    *,
    alive_ctrl: jax.Array,
) -> jax.Array:
    """Return ``int32[B, 181]`` histogram of angles between ``target_xy - pos_xy`` and the next route hop."""
    agents = state.agents
    batch_size, _num_agents = agents.alive.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_rows = int(tables.walk_next.shape[-2])
    walk_cols = int(tables.walk_next.shape[-1])
    if (
        tables.objective_zones is None
        or int(tables.objective_zones.shape[-2]) == 0
        or area_cap == 0
        or walk_rows == 0
        or walk_cols == 0
    ):
        return jnp.zeros((batch_size, _ANGLE_HIST_BINS), dtype=jnp.int32)

    zones = tables.objective_zones
    stage_idx = state.objectives.stage.astype(jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[1]) - 1)
        obj_xyz = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :3].astype(jnp.float32)
    else:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[0]) - 1)
        obj_xyz = zones[safe_stage, :3].astype(jnp.float32)
    has_obj = jnp.all(jnp.isfinite(obj_xyz), axis=-1)
    safe_obj_xyz = jnp.where(has_obj[:, None], obj_xyz, jnp.float32(0.0))
    goal_area = _resolve_stage_goal_area(tables, safe_stage, safe_obj_xyz, batch_size)

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    cur_area = agents.area_idx.astype(jnp.int32)
    goal_limit = area_cap if tables.walk_target_col is not None else walk_cols
    cur_valid = (cur_area >= 0) & (cur_area < walk_rows)
    goal_valid = (goal_area[:, None] >= 0) & (goal_area[:, None] < goal_limit)
    safe_cur = jnp.clip(cur_area, 0, walk_rows - 1)
    safe_goal = jnp.clip(goal_area[:, None], 0, goal_limit - 1)

    direct_next = lookup_walk_next(tables, safe_cur, safe_goal, b_idx=b_idx)

    held_wp = agents.waypoint_area_idx.astype(jnp.int32)
    held_valid = (held_wp >= 0) & (held_wp < area_cap)
    raw_next = jnp.where(held_valid, held_wp, direct_next)
    next_valid = (raw_next >= 0) & (raw_next < area_cap)
    safe_next = jnp.clip(raw_next, 0, area_cap - 1)
    at_goal = safe_cur == safe_goal
    wp_center_xy = centers[b_idx, safe_next, :2] if centers.ndim == 3 else centers[safe_next, :2]
    hop_xy = jnp.where(at_goal[..., None], safe_obj_xyz[:, None, :2], wp_center_xy)
    has_wp = has_obj[:, None] & cur_valid & goal_valid & (next_valid | at_goal)

    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    route_vec = hop_xy - pos_xy
    route_dist = jnp.hypot(route_vec[..., 0], route_vec[..., 1])
    order_vec = active_directive.target_xy.astype(jnp.float32) - pos_xy
    order_dist = jnp.hypot(order_vec[..., 0], order_vec[..., 1])
    dot = route_vec[..., 0] * order_vec[..., 0] + route_vec[..., 1] * order_vec[..., 1]
    cos_ang = jnp.clip(
        dot / jnp.maximum(route_dist * order_dist, jnp.float32(1e-6)),
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    angles_deg = jnp.rad2deg(jnp.arccos(cos_ang)).astype(jnp.float32)
    valid = (
        alive_ctrl
        & active_directive.has_directive.astype(jnp.bool_)
        & has_wp
        & (route_dist >= jnp.float32(1.0))
        & (order_dist >= jnp.float32(1.0))
    )
    return _angle_hist_increment(angles_deg, valid)


def _tick_ordnance_thrown_by_kind(
    prev_state: SimState,
    next_state: SimState,
    *,
    was_ongoing: jax.Array,
    ctrl_mask: jax.Array,
) -> jax.Array:
    """Count per-kind ordnance deployments ``float32[B, 8]`` for alive controlled agents on this tick."""
    dep_kind = detect_deployed_ordnance_kind(prev_state, next_state)
    dep_valid = was_ongoing[:, None] & prev_state.agents.alive & ctrl_mask & (dep_kind > jnp.int8(0))
    dep_oh = jax.nn.one_hot(jnp.maximum(dep_kind.astype(jnp.int32) - 1, 0), NUM_ORD_KINDS - 1, dtype=jnp.float32)
    return jnp.sum(jnp.where(dep_valid[..., None], dep_oh, jnp.float32(0.0)), axis=1)


def _fixed_objective_l1_directive(state: SimState, tables: SimStaticTables) -> L1Directive:
    """Build a world-anchored :class:`L1Directive` pointing every agent at the active objective."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    if tables.objective_zones is None:
        target_xy = pos_xy
    else:
        zones = tables.objective_zones
        if zones.ndim == 3:
            safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
            obj_xy_b = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :2].astype(jnp.float32)
        else:
            safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[0]) - 1)
            obj_xy_b = zones[safe_stage, :2].astype(jnp.float32)
        target_xy = jnp.broadcast_to(obj_xy_b[:, None, :], (batch_size, num_agents, 2))
    diff = target_xy - pos_xy
    watch_yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(diff[..., 1], diff[..., 0]))).astype(jnp.float32)
    shape = (batch_size, num_agents)
    return L1Directive(
        has_directive=jnp.ones(shape, dtype=jnp.bool_),
        target_xy=target_xy.astype(jnp.float32),
        watch_yaw=watch_yaw,
        urgency=jnp.ones(shape, dtype=jnp.float32),
        utility_intent=jnp.zeros(shape, dtype=jnp.bool_),
        utility_kind=jnp.zeros(shape, dtype=jnp.int8),
    )


def _mean_objective_dist_xy(state: SimState, tables: SimStaticTables, ctrl_mask: jax.Array) -> jax.Array:
    """Return per-lane mean XY distance from controlled agents to the active objective."""
    obj_dir = _fixed_objective_l1_directive(state, tables)
    pos_xy = state.agents.pos[..., :2].astype(jnp.float32)
    diff = obj_dir.target_xy - pos_xy
    dist = jnp.hypot(diff[..., 0], diff[..., 1])
    mask_f = ctrl_mask.astype(jnp.float32)
    return jnp.sum(dist * mask_f, axis=-1) / jnp.maximum(jnp.sum(mask_f, axis=-1), jnp.float32(1.0))


def _extract_policy_meta(policy: LoadedCorePolicy) -> _PolicyStaticMeta:
    """Extract static, hashable inference metadata from a :class:`LoadedCorePolicy`."""
    meta = policy.meta
    cfg = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    level = str(meta.get("level", "level0"))
    raw_stride = cfg.get("decision_stride")
    if isinstance(raw_stride, int) and raw_stride >= 1:
        stride = raw_stride
    elif level == "level2":
        stride = 10
    elif level == "level1":
        stride = _DEFAULT_LEVEL1_STRIDE
    else:
        stride = 1
    obs_ver = policy_obs_layout_version(policy)
    act_dim = int(meta.get("action_dim", FLAT_ACTION_DIM))
    act_ver = action_layout_version_from_meta(meta, obs_layout_version=obs_ver)
    enemy_set_k, enemy_slot_dim, enemy_set_start = enemy_set_spec_from_meta(meta)
    return _PolicyStaticMeta(
        obs_dim=int(meta["obs_dim"]),
        action_dim=act_dim,
        hidden_dim=int(policy.params.enc_b1.shape[0]),
        use_obs_norm=bool(cfg.get("use_obs_norm", True)),
        obs_clip=float(cfg.get("obs_clip", 10.0)),
        action_dist=action_dist_from_meta(meta),
        level=level,
        decision_stride=stride,
        obs_min_std=obs_min_std_from_meta(meta),
        binary_action_indices=binary_action_indices_from_meta(meta),
        categorical_action_slices=categorical_action_slices_from_meta(meta),
        allow_pickup_pad=float(cfg.get("pickup_order_prob", 0.0)) > 0.0,
        obs_layout_version=obs_ver,
        action_layout_version=act_ver,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
        enemy_set_start=enemy_set_start,
        scale_enemy_slot_features=scale_enemy_slot_features_from_meta(meta),
        use_enemy_qk_norm_gate=enemy_qk_norm_gate_from_meta(meta),
        use_enemy_ste_top1=enemy_ste_top1_from_meta(meta),
        use_encoder_rmsnorm_silu=encoder_rmsnorm_silu_from_meta(meta),
        mup_base_width=mup_base_width_from_meta(meta),
    )


def _can_use_l0_only_obs(
    policy_meta: _PolicyStaticMeta,
    lower_meta: _PolicyStaticMeta | None,
    caps: BucketCaps,
) -> bool:
    """Return True when only L0-prefix observations are required (skips L1 tactical/macro obs)."""
    if lower_meta is not None or policy_meta.level != "level0":
        return False
    if policy_meta.obs_layout_version != OBS_LAYOUT_VERSION:
        return False
    l0_dim = l0_obs_dim(caps)
    return policy_meta.obs_dim in (
        l0_dim,
        l0_dim + PICKUP_ORDER_OBS_DIM,
        l0_dim + L1_DIRECTIVE_DIM,
        l0_dim + PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM,
    )


def _policy_expects_l1_directive(
    meta: _PolicyStaticMeta | None,
    caps: BucketCaps,
) -> bool:
    """Return True when a standalone L0 policy includes the L1 directive observation suffix."""
    if meta is None or meta.level != "level0":
        return False
    l0_dim = l0_obs_dim(caps)
    full_dim = obs_dim(caps)
    return meta.obs_dim in (
        l0_dim + L1_DIRECTIVE_DIM,
        l0_dim + PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM,
        full_dim + L1_DIRECTIVE_DIM,
        full_dim + PICKUP_ORDER_OBS_DIM + L1_DIRECTIVE_DIM,
    )


def _resolve_exam_ordered_utility(
    *,
    has_dir: bool,
    fixed_objective_directive: bool,
    policy_meta: _PolicyStaticMeta | None,
    act_ver: int,
    next_dir: L1Directive,
    cooking_kind: jax.Array,
    caps: BucketCaps,
) -> tuple[jax.Array | None, jax.Array | None]:
    """Return ``(ordered_utility_kind, detonate_c4)`` for decoding L0 flat actions in exams."""
    if act_ver < LEGACY_V3_ACTION_LAYOUT_VERSION:
        return None, None
    if has_dir:
        return (
            latch_ordered_utility_kind(next_dir.utility_kind, cooking_kind),
            next_dir.utility_kind == jnp.int8(ORD_DETONATE_C4),
        )
    if fixed_objective_directive or _policy_expects_l1_directive(policy_meta, caps):
        return jnp.zeros_like(next_dir.utility_kind, dtype=jnp.int8), None
    return None, None


def _prepare_eval_params(
    params: ActorCriticParams,
    *,
    use_bf16: bool | None = None,
) -> ActorCriticParams:
    """Stop-gradient and optionally pre-cast frozen policy params to BF16 once outside ``while_loop``."""
    bf16 = (jax.default_backend() != "cpu") if use_bf16 is None else bool(use_bf16)
    p = jax.lax.stop_gradient(params)
    if bf16 and p.enc_w1.dtype != jnp.bfloat16:
        return cast_params_for_bf16_forward(p)
    return p


def _prepare_eval_params_opt(
    params: ActorCriticParams | None,
    *,
    use_bf16: bool | None = None,
) -> ActorCriticParams | None:
    """Optional variant of :func:`_prepare_eval_params`."""
    return None if params is None else _prepare_eval_params(params, use_bf16=use_bf16)


def _eval_policy_step(
    params: ActorCriticParams,
    obs_norm: RunningStats,
    obs_b: jax.Array,
    hidden_b: jax.Array,
    *,
    done_b: jax.Array,
    p_meta: _PolicyStaticMeta,
    suffix_b: jax.Array | None = None,
    require_suffix: bool = False,
    clip_to_flat: bool = True,
    deterministic: bool = True,
    key: PRNGKey | None = None,
    categorical_masks: tuple[jax.Array | None, ...] = (),
    use_bf16: bool | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run one deterministic or sampled forward step of a frozen policy with ``stop_gradient``."""
    bf16 = (jax.default_backend() != "cpu") if use_bf16 is None else bool(use_bf16)
    p = jax.lax.stop_gradient(params)
    norm_stats = jax.lax.stop_gradient(obs_norm)
    flat_obs = _align_lower_obs(
        obs_b,
        p_meta.obs_dim,
        suffix=suffix_b,
        allow_pickup_pad=p_meta.allow_pickup_pad,
        require_suffix=require_suffix,
        obs_layout_version=p_meta.obs_layout_version,
    )
    normed = normalize_actor_critic_obs(
        flat_obs,
        norm_stats,
        use_obs_norm=p_meta.use_obs_norm,
        obs_clip=p_meta.obs_clip,
        obs_min_std=p_meta.obs_min_std,
        enemy_set_k=p_meta.enemy_set_k,
        enemy_slot_dim=p_meta.enemy_slot_dim,
        enemy_set_start=p_meta.enemy_set_start,
    )
    if bf16:
        fwd_params = p if p.enc_w1.dtype == jnp.bfloat16 else cast_params_for_bf16_forward(p)
        enc_in = cast_bf16(normed)
        h_in = hidden_b.astype(jnp.bfloat16)
    else:
        fwd_params = p
        enc_in = normed
        h_in = hidden_b.astype(jnp.float32)
    enc = encode_actor_critic_obs(
        fwd_params,
        enc_in,
        enemy_set_k=p_meta.enemy_set_k,
        enemy_slot_dim=p_meta.enemy_slot_dim,
        enemy_set_start=p_meta.enemy_set_start,
        use_enemy_qk_norm_gate=p_meta.use_enemy_qk_norm_gate,
        use_encoder_rmsnorm_silu=p_meta.use_encoder_rmsnorm_silu,
        scale_enemy_slot_features=p_meta.scale_enemy_slot_features,
        use_enemy_ste_top1=p_meta.use_enemy_ste_top1,
    )
    next_hidden_raw, feat = fused_gru_step(fwd_params.gru, h_in, enc, done_b)
    next_hidden = next_hidden_raw.astype(jnp.float32)
    pi_proj = feat.astype(fwd_params.pi_w.dtype) @ fwd_params.pi_w
    if p_meta.mup_base_width is not None:
        pi_proj = pi_proj * jnp.asarray(
            mup_readout_scale(p_meta.hidden_dim, p_meta.mup_base_width),
            dtype=pi_proj.dtype,
        )
    pi_raw = (pi_proj + fwd_params.pi_b).astype(jnp.float32)
    if p_meta.action_dist == "hybrid_bernoulli":
        if deterministic or key is None or fwd_params.pi_log_std is None:
            act = hybrid_bernoulli_mode(
                pi_raw,
                p_meta.binary_action_indices,
                categorical_slices=p_meta.categorical_action_slices,
                categorical_masks=categorical_masks,
            )
        else:
            act, _, _ = hybrid_bernoulli_sample_with_raw(
                key,
                pi_raw,
                fwd_params.pi_log_std.astype(jnp.float32),
                p_meta.binary_action_indices,
                categorical_slices=p_meta.categorical_action_slices,
                categorical_masks=categorical_masks,
            )
    elif p_meta.action_dist == "beta":
        a_raw, b_raw = jnp.split(pi_raw, 2, axis=-1)
        alpha = jax.nn.softplus(a_raw) + jnp.float32(1.0)
        beta = jax.nn.softplus(b_raw) + jnp.float32(1.0)
        if deterministic or key is None:
            act = jnp.float32(2.0) * (alpha / (alpha + beta)) - jnp.float32(1.0)
        else:
            act = jnp.float32(2.0) * beta_sample(key, alpha, beta) - jnp.float32(1.0)
    elif deterministic or key is None or fwd_params.pi_log_std is None:
        act = tanh_gaussian_mode(pi_raw)
    else:
        ls = jnp.broadcast_to(fwd_params.pi_log_std.astype(jnp.float32), pi_raw.shape)
        act, _ = tanh_gaussian_sample(key, pi_raw, ls)
    flat_cap = flat_action_dim_for_layout(p_meta.action_layout_version)
    if clip_to_flat and int(act.shape[-1]) > flat_cap:
        act = act[..., :flat_cap]
    return (
        jax.lax.stop_gradient(act.astype(jnp.float32)),
        jax.lax.stop_gradient(next_hidden),
    )


def _pad_legacy_flat_action(flat_actions: jax.Array) -> jax.Array:
    """Normalize flat actions, keeping v4 19-dim, v3/v1 16-dim, or v2 25-dim intact (clipping pickup suffix)."""
    act = jnp.asarray(flat_actions, dtype=jnp.float32)
    cur_dim = int(act.shape[-1])
    if cur_dim in (FLAT_ACTION_DIM, LEGACY_V3_FLAT_ACTION_DIM, LEGACY_V2_FLAT_ACTION_DIM):
        return act
    if cur_dim == LEGACY_V2_PICKUP_ACTION_DIM:
        return act[..., :LEGACY_V2_FLAT_ACTION_DIM]
    if cur_dim == LEGACY_V3_PICKUP_ACTION_DIM:
        return act[..., :LEGACY_V3_FLAT_ACTION_DIM]
    return act[..., :FLAT_ACTION_DIM]


def _resolve_action_layout_version(meta: _PolicyStaticMeta | None, *, flat_dim: int) -> int:
    """Resolve action layout version (1, 2, 3, or 4) from static policy metadata or flat action width."""
    if flat_dim in (LEGACY_V2_FLAT_ACTION_DIM, LEGACY_V2_PICKUP_ACTION_DIM):
        return LEGACY_V2_ACTION_LAYOUT_VERSION
    if meta is not None:
        return meta.action_layout_version
    if flat_dim in (LEGACY_V3_FLAT_ACTION_DIM, LEGACY_V3_PICKUP_ACTION_DIM):
        return LEGACY_V3_ACTION_LAYOUT_VERSION
    return ACTION_LAYOUT_VERSION


def _flat_act_cap(meta: _PolicyStaticMeta | None) -> int:
    """Return flat action width cap for ``meta`` (25 for v2, 16 for v1/v3, 19 for v4)."""
    if meta is None:
        return FLAT_ACTION_DIM
    return flat_action_dim_for_layout(meta.action_layout_version)


def _flat_ord_cat_masks(
    meta: _PolicyStaticMeta,
    ord_mask: jax.Array | None,
    *,
    l1_mask: jax.Array | None = None,
) -> tuple[jax.Array | None, ...]:
    """Return categorical masks matching ``meta`` (L1 10-way or legacy v2 9-way only; v4 4-way slot is unmasked)."""
    if not meta.categorical_action_slices:
        return ()
    if meta.action_dim == L1_ACTION_DIM and l1_mask is not None:
        return (l1_mask,)
    if meta.action_layout_version == LEGACY_V2_ACTION_LAYOUT_VERSION:
        return (ord_mask,)
    return ()


def _normalize_l1_action(l1_act: jax.Array) -> jax.Array:
    """Return L1 directive actions (preserving legacy 6/13-dim intact for ``decode_l1_directive``)."""
    act = jnp.asarray(l1_act, dtype=jnp.float32)
    if int(act.shape[-1]) in (LEGACY_L1_ACTION_DIM, LEGACY_V2_L1_ACTION_DIM):
        return act
    return act[..., :L1_ACTION_DIM]


def _decode_per_agent_flat_actions(
    flat_actions: jax.Array,
    *,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
) -> SimAction:
    """Decode ``float32[B, A, D]`` (v4 19-dim, v3/v1 16-dim, or v2 25-dim) into a batched ``SimAction``."""
    return decode_per_agent_flat_actions_for_layout(
        flat_actions,
        action_layout_version=action_layout_version,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
    )


_BASELINE_SCRIPTED: Final[int] = 0
_BASELINE_RANDOM: Final[int] = 1
_BASELINE_IDLE: Final[int] = 2
_BASELINE_KIND_MAP: Final[dict[str, int]] = {
    "scripted": _BASELINE_SCRIPTED,
    "random": _BASELINE_RANDOM,
    "idle": _BASELINE_IDLE,
}
_EXAM_WHILE_CHUNK_SIZE: Final[int] = 128


def _chunked_while_loop[CarryT](
    has_ongoing: Callable[[CarryT], jax.Array],
    body: Callable[[jax.Array, CarryT], CarryT],
    init_carry: CarryT,
    *,
    max_ticks: jax.Array | int,
    chunk_size: int = _EXAM_WHILE_CHUNK_SIZE,
    exact_chunk_multiple: bool = False,
) -> CarryT:
    """Run ``body(t, carry)`` until ``t >= max_ticks`` or ``~has_ongoing(carry)``, checking every ``chunk_size`` ticks.

    Traces ``body`` exactly once inside a single ``jax.lax.while_loop`` whose inner body runs a
    fixed-length ``jax.lax.fori_loop(0, chunk_size, ...)``. When ``max_ticks`` is known to be an
    exact multiple of ``chunk_size`` (via ``exact_chunk_multiple=True`` or static Python ``int``),
    skips per-tick ``jnp.where(t < max_ticks, ...)`` masking over all carry leaves; otherwise
    masks out-of-bounds tail ticks so non-multiple ``max_ticks`` remain bit-exact with
    ``chunk_size == 1`` without duplicating HLO.
    """
    if chunk_size <= 1:

        def _single_cond(loop_state: tuple[jax.Array, CarryT]) -> jax.Array:
            t, carry = loop_state
            return (t < max_ticks) & has_ongoing(carry)

        def _single_step(loop_state: tuple[jax.Array, CarryT]) -> tuple[jax.Array, CarryT]:
            t, carry = loop_state
            return t + jnp.int32(1), body(t, carry)

        _, final_carry = jax.lax.while_loop(_single_cond, _single_step, (jnp.int32(0), init_carry))
        return final_carry

    chunk_i32 = jnp.int32(chunk_size)
    skip_in_bounds = exact_chunk_multiple or (
        isinstance(max_ticks, int) and not isinstance(max_ticks, bool) and (max_ticks % chunk_size == 0)
    )

    def _chunk_cond(loop_state: tuple[jax.Array, CarryT]) -> jax.Array:
        t, carry = loop_state
        return (t < max_ticks) & has_ongoing(carry)

    def _chunk_step(loop_state: tuple[jax.Array, CarryT]) -> tuple[jax.Array, CarryT]:
        t0, carry0 = loop_state

        if skip_in_bounds:

            def _inner_exact(i: jax.Array, carry: CarryT) -> CarryT:
                return body(t0 + i, carry)

            next_carry = jax.lax.fori_loop(0, chunk_size, _inner_exact, carry0)
        else:

            def _inner(i: jax.Array, carry: CarryT) -> CarryT:
                t = t0 + i
                in_bounds = t < max_ticks
                cand = body(t, carry)
                return jax.tree.map(lambda prev, nxt: jnp.where(in_bounds, nxt, prev), carry, cand)

            next_carry = jax.lax.fori_loop(0, chunk_size, _inner, carry0)
        return t0 + chunk_i32, next_carry

    _, final_carry = jax.lax.while_loop(_chunk_cond, _chunk_step, (jnp.int32(0), init_carry))
    return final_carry


def _team_control_mask(
    state: SimState,
    *,
    controlled_agent: int | jax.Array,
    control_full_team: bool | jax.Array,
) -> jax.Array:
    """Return ``bool[B, A]`` mask of agent slots steered by the tested mode."""
    batch_size, num_agents = state.agents.alive.shape
    slot = jnp.broadcast_to(
        (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :],
        (batch_size, num_agents),
    )
    if isinstance(control_full_team, bool) and not control_full_team:
        return slot
    ctrl_team = state.agents.team[:, controlled_agent][:, None]
    team_mask = state.agents.active_mask & (state.agents.team == ctrl_team) & (state.agents.team != jnp.int8(TEAM_NONE))
    if isinstance(control_full_team, bool):
        return team_mask
    return jnp.where(jnp.asarray(control_full_team, dtype=jnp.bool_), team_mask, slot)


def _resolve_obs_max_ticks(policy: LoadedCorePolicy | None, rules: ObjectiveRules) -> int:
    """Resolve the observation clock normalization denominator from policy metadata or round length."""
    if policy is not None:
        extra_meta = policy.meta.get("extra_meta")
        if isinstance(extra_meta, Mapping):
            raw_max_ticks = extra_meta.get("max_ticks")
            if isinstance(raw_max_ticks, int) and not isinstance(raw_max_ticks, bool) and raw_max_ticks >= 1:
                return int(raw_max_ticks)
    return max(1, int(rules.round_time_ticks))


def _half_team_ctrl_slice(num_agents: int, controlled_agent: int) -> tuple[int, int]:
    """Return the static ``(start, end)`` slot slice owned by ``controlled_agent``'s team in ``sim_reset``."""
    half = num_agents // 2
    if half <= 0:
        return (0, num_agents)
    if controlled_agent < half:
        return (0, half)
    return (half, num_agents)


def _slice_ctrl_agents(arr: jax.Array, ctrl_start: int, ctrl_end: int, *, use_slice: bool) -> jax.Array:
    """Slice ``arr[:, ctrl_start:ctrl_end, ...]`` when evaluating a team sub-slice."""
    return arr[:, ctrl_start:ctrl_end, ...] if use_slice else arr


def _scatter_ctrl_agents(
    base: jax.Array,
    ctrl_vals: jax.Array,
    ctrl_start: int,
    ctrl_end: int,
    *,
    use_slice: bool,
) -> jax.Array:
    """Scatter ``ctrl_vals`` into ``base[:, ctrl_start:ctrl_end, ...]`` when evaluating a team sub-slice."""
    return base.at[:, ctrl_start:ctrl_end, ...].set(ctrl_vals) if use_slice else ctrl_vals


def _pad_ctrl_agents(
    ctrl_vals: jax.Array,
    num_agents: int,
    ctrl_start: int,
    ctrl_end: int,
    *,
    use_slice: bool,
) -> jax.Array:
    """Zero-pad ``ctrl_vals[B, num_ctrl, D]`` back to ``float32[B, num_agents, D]`` when sliced."""
    if not use_slice:
        return ctrl_vals
    batch_size = int(ctrl_vals.shape[0])
    feat_dim = int(ctrl_vals.shape[-1])
    return jnp.zeros((batch_size, num_agents, feat_dim), dtype=jnp.float32).at[:, ctrl_start:ctrl_end, :].set(ctrl_vals)


def _eval_strided_l1_with_l0_obs(
    *,
    tick: jax.Array,
    is_ongoing: jax.Array,
    stride: int,
    prev_act: jax.Array,
    prev_h: jax.Array,
    prev_dir: L1Directive,
    agents: Any,
    num_agents: int,
    ctrl_start: int,
    ctrl_end: int,
    use_slice: bool,
    can_l0_only: bool,
    l0_dim: int,
    build_obs_fn: Callable[[bool], jax.Array],
    eval_l1_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
) -> tuple[jax.Array, jax.Array, L1Directive, jax.Array]:
    """Evaluate strided L1 -> ``L1Directive`` with ``jax.lax.cond`` gating and L0-only obs on skipped ticks."""
    if stride > 1:
        update_l1 = (tick % jnp.int32(stride)) == jnp.int32(0)
        need_eval = jnp.any(update_l1 & is_ongoing)

        def _run(_: None) -> tuple[jax.Array, jax.Array, L1Directive, jax.Array]:
            obs_full = build_obs_fn(False)
            cand_act, cand_h = eval_l1_fn(obs_full)
            act_out = jnp.where(update_l1[:, None, None], cand_act, prev_act)
            h_out = jnp.where(update_l1[:, None, None], cand_h, prev_h)
            cand_full = _pad_ctrl_agents(cand_act, num_agents, ctrl_start, ctrl_end, use_slice=use_slice)
            cand_dir = decode_l1_directive(_normalize_l1_action(cand_full), agents)
            dir_out = _select_lane_mask(update_l1, cand_dir, prev_dir)
            low_obs = obs_full[:, :l0_dim] if can_l0_only else obs_full
            return act_out, h_out, dir_out, low_obs

        def _skip(_: None) -> tuple[jax.Array, jax.Array, L1Directive, jax.Array]:
            return prev_act, prev_h, prev_dir, build_obs_fn(can_l0_only)

        return jax.lax.cond(need_eval, _run, _skip, None)

    obs_full = build_obs_fn(False)
    act_out, h_out = eval_l1_fn(obs_full)
    cand_full = _pad_ctrl_agents(act_out, num_agents, ctrl_start, ctrl_end, use_slice=use_slice)
    dir_out = decode_l1_directive(_normalize_l1_action(cand_full), agents)
    low_obs = obs_full[:, :l0_dim] if can_l0_only else obs_full
    return act_out, h_out, dir_out, low_obs


def _eval_strided_policy_only(
    *,
    tick: jax.Array,
    is_ongoing: jax.Array,
    stride: int,
    prev_act: jax.Array,
    prev_h: jax.Array,
    build_obs_fn: Callable[[], jax.Array],
    eval_fn: Callable[[jax.Array], tuple[jax.Array, jax.Array]],
) -> tuple[jax.Array, jax.Array]:
    """Evaluate a standalone strided policy with ``jax.lax.cond`` gating (skipping obs on held ticks)."""
    if stride > 1:
        update_pol = (tick % jnp.int32(stride)) == jnp.int32(0)
        need_eval = jnp.any(update_pol & is_ongoing)

        def _run(_: None) -> tuple[jax.Array, jax.Array]:
            cand_act, cand_h = eval_fn(build_obs_fn())
            return (
                jnp.where(update_pol[:, None, None], cand_act, prev_act),
                jnp.where(update_pol[:, None, None], cand_h, prev_h),
            )

        def _skip(_: None) -> tuple[jax.Array, jax.Array]:
            return prev_act, prev_h

        return jax.lax.cond(need_eval, _run, _skip, None)

    return eval_fn(build_obs_fn())


def _select_full_team_flat_actions(
    carry: _ExamCarry,
    act_key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    mode: ExamMode,
    obs_max_ticks: int | jax.Array,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    policy_meta: _PolicyStaticMeta | None,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    lower_meta: _PolicyStaticMeta | None,
    fixed_objective_directive: bool = False,
    deterministic: bool = True,
    ctrl_slice: tuple[int, int] | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute ``(flat_ctrl[B, A, D], next_pol_h, next_low_h, next_last_pol, next_dir)`` for full-team mode."""
    batch_size = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    next_pol_h, next_low_h, next_last_pol, next_dir = (
        carry.policy_hidden,
        carry.lower_hidden,
        carry.last_policy_action,
        carry.active_directive,
    )

    if mode == "random":
        flat_ctrl_ba = jax.random.uniform(
            act_key, (batch_size, num_agents, FLAT_ACTION_DIM), dtype=jnp.float32, minval=-1.0, maxval=1.0
        )
        return flat_ctrl_ba, next_pol_h, next_low_h, next_last_pol, next_dir
    if mode == "idle":
        return (
            jnp.zeros((batch_size, num_agents, FLAT_ACTION_DIM), dtype=jnp.float32),
            next_pol_h,
            next_low_h,
            next_last_pol,
            next_dir,
        )

    assert policy_params is not None
    assert policy_obs_norm is not None
    assert policy_meta is not None
    ctrl_start, ctrl_end = (0, num_agents) if ctrl_slice is None else ctrl_slice
    num_ctrl = ctrl_end - ctrl_start
    use_slice = (ctrl_start != 0) or (ctrl_end != num_agents)
    done_b = carry.state.objectives.outcome != jnp.int8(0)
    is_ongoing = ~done_b
    done_flat = jnp.broadcast_to(done_b[:, None], (batch_size, num_ctrl)).reshape(batch_size * num_ctrl)
    pol_key, low_key = jax.random.split(act_key)
    stride = max(1, policy_meta.decision_stride)
    pol_h_ctrl = _slice_ctrl_agents(carry.policy_hidden, ctrl_start, ctrl_end, use_slice=use_slice)
    need_ord = bool(policy_meta.categorical_action_slices) or (
        lower_meta is not None and bool(lower_meta.categorical_action_slices)
    )
    ord_mask_flat = (
        _slice_ctrl_agents(
            ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world),
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        ).reshape(batch_size * num_ctrl, -1)
        if need_ord
        else None
    )

    def _build_ctrl_obs(*, l0_only: bool) -> jax.Array:
        return build_obs_agents(
            carry.state,
            config,
            start_agent=ctrl_start,
            stop_agent=ctrl_end,
            max_ticks=obs_max_ticks,
            tables=tables,
            l0_only=l0_only,
        ).reshape(batch_size * num_ctrl, -1)

    def _eval_top_policy(obs_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        l1_mask_flat = (
            _slice_ctrl_agents(
                l1_utility_action_mask(carry.state.agents, carry.state.pickups, carry.state.world),
                ctrl_start,
                ctrl_end,
                use_slice=use_slice,
            ).reshape(batch_size * num_ctrl, -1)
            if (policy_meta.categorical_action_slices and policy_meta.action_dim == L1_ACTION_DIM)
            else None
        )
        pol_cat_masks = _flat_ord_cat_masks(policy_meta, ord_mask_flat, l1_mask=l1_mask_flat)
        fixed_suffix_flat: jax.Array | None = None
        if fixed_objective_directive and lower_params is None:
            obj_dir = _fixed_objective_l1_directive(carry.state, tables)
            fixed_suffix_flat = _slice_ctrl_agents(
                project_l1_directive_obs(obj_dir, carry.state.agents), ctrl_start, ctrl_end, use_slice=use_slice
            ).reshape(batch_size * num_ctrl, -1)
        cand_act_flat, cand_h_flat = _eval_policy_step(
            policy_params,
            policy_obs_norm,
            obs_in,
            pol_h_ctrl.reshape(batch_size * num_ctrl, -1),
            done_b=done_flat,
            p_meta=policy_meta,
            suffix_b=fixed_suffix_flat,
            deterministic=deterministic,
            key=pol_key,
            categorical_masks=pol_cat_masks,
        )
        return (
            cand_act_flat.reshape(batch_size, num_ctrl, int(cand_act_flat.shape[-1])),
            cand_h_flat.reshape(batch_size, num_ctrl, -1),
        )

    prev_last_pol = _slice_ctrl_agents(carry.last_policy_action, ctrl_start, ctrl_end, use_slice=use_slice)

    if lower_params is not None and lower_obs_norm is not None and lower_meta is not None:
        pol_act_ctrl, next_pol_h_ctrl, next_dir, low_obs_flat = _eval_strided_l1_with_l0_obs(
            tick=carry.state.tick,
            is_ongoing=is_ongoing,
            stride=stride,
            prev_act=prev_last_pol,
            prev_h=pol_h_ctrl,
            prev_dir=carry.active_directive,
            agents=carry.state.agents,
            num_agents=num_agents,
            ctrl_start=ctrl_start,
            ctrl_end=ctrl_end,
            use_slice=use_slice,
            can_l0_only=_can_use_l0_only_obs(lower_meta, None, config.caps),
            l0_dim=l0_obs_dim(config.caps),
            build_obs_fn=lambda l0_only: _build_ctrl_obs(l0_only=l0_only),
            eval_l1_fn=_eval_top_policy,
        )
        next_pol_h = _scatter_ctrl_agents(
            carry.policy_hidden, next_pol_h_ctrl, ctrl_start, ctrl_end, use_slice=use_slice
        )
        next_last_pol = _scatter_ctrl_agents(
            carry.last_policy_action, pol_act_ctrl, ctrl_start, ctrl_end, use_slice=use_slice
        )
        dir_obs_flat = _slice_ctrl_agents(
            project_l1_directive_obs(next_dir, carry.state.agents), ctrl_start, ctrl_end, use_slice=use_slice
        ).reshape(batch_size * num_ctrl, -1)
        low_h_flat = _slice_ctrl_agents(carry.lower_hidden, ctrl_start, ctrl_end, use_slice=use_slice).reshape(
            batch_size * num_ctrl, -1
        )
        l0_act_flat, next_low_h_flat = _eval_policy_step(
            lower_params,
            lower_obs_norm,
            low_obs_flat,
            low_h_flat,
            done_b=done_flat,
            p_meta=lower_meta,
            suffix_b=dir_obs_flat,
            deterministic=deterministic,
            key=low_key,
            categorical_masks=_flat_ord_cat_masks(lower_meta, ord_mask_flat),
        )
        flat_ctrl_ba = _pad_ctrl_agents(
            _pad_legacy_flat_action(l0_act_flat).reshape(batch_size, num_ctrl, -1),
            num_agents,
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        )
        next_low_h = _scatter_ctrl_agents(
            carry.lower_hidden,
            next_low_h_flat.reshape(batch_size, num_ctrl, -1),
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        )
    else:
        use_l0_only = _can_use_l0_only_obs(policy_meta, lower_meta, config.caps)
        pol_act_ctrl, next_pol_h_ctrl = _eval_strided_policy_only(
            tick=carry.state.tick,
            is_ongoing=is_ongoing,
            stride=stride,
            prev_act=prev_last_pol,
            prev_h=pol_h_ctrl,
            build_obs_fn=lambda: _build_ctrl_obs(l0_only=use_l0_only),
            eval_fn=_eval_top_policy,
        )
        next_pol_h = _scatter_ctrl_agents(
            carry.policy_hidden, next_pol_h_ctrl, ctrl_start, ctrl_end, use_slice=use_slice
        )
        next_last_pol = _scatter_ctrl_agents(
            carry.last_policy_action, pol_act_ctrl, ctrl_start, ctrl_end, use_slice=use_slice
        )
        flat_ctrl_ba = _pad_ctrl_agents(
            _pad_legacy_flat_action(pol_act_ctrl), num_agents, ctrl_start, ctrl_end, use_slice=use_slice
        )
    return flat_ctrl_ba, next_pol_h, next_low_h, next_last_pol, next_dir


def _select_single_agent_flat_actions(
    carry: _ExamCarry,
    act_key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    mode: ExamMode,
    obs_max_ticks: int,
    controlled_agent: int,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    policy_meta: _PolicyStaticMeta | None,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    lower_meta: _PolicyStaticMeta | None,
    fixed_objective_directive: bool = False,
    deterministic: bool = True,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute ``(flat_ctrl[B, D], next_pol_h, next_low_h, next_last_pol, next_dir)`` for single-agent mode."""
    batch_size = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    next_pol_h = carry.policy_hidden
    next_low_h = carry.lower_hidden
    next_last_pol = carry.last_policy_action
    next_dir = carry.active_directive

    if mode == "random":
        flat_ctrl = jax.random.uniform(
            act_key,
            (batch_size, FLAT_ACTION_DIM),
            dtype=jnp.float32,
            minval=-1.0,
            maxval=1.0,
        )
        return flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir
    if mode == "idle":
        flat_ctrl = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
        return flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir

    assert policy_params is not None
    assert policy_obs_norm is not None
    assert policy_meta is not None
    use_l0_only = _can_use_l0_only_obs(policy_meta, lower_meta, config.caps)
    ctrl_obs = build_obs_single(
        carry.state,
        config,
        agent_idx=controlled_agent,
        max_ticks=obs_max_ticks,
        tables=tables,
        l0_only=use_l0_only,
    )
    need_ord_mask = bool(policy_meta.categorical_action_slices) or (
        lower_meta is not None and bool(lower_meta.categorical_action_slices)
    )
    ord_mask_ctrl = (
        ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world)[:, controlled_agent, :]
        if need_ord_mask
        else None
    )
    l1_mask_ctrl = (
        l1_utility_action_mask(carry.state.agents, carry.state.pickups, carry.state.world)[:, controlled_agent, :]
        if (policy_meta.categorical_action_slices and policy_meta.action_dim == L1_ACTION_DIM)
        else None
    )
    pol_cat_masks = _flat_ord_cat_masks(policy_meta, ord_mask_ctrl, l1_mask=l1_mask_ctrl)
    done_b = carry.state.objectives.outcome != jnp.int8(0)
    fixed_suffix_ctrl: jax.Array | None = None
    if fixed_objective_directive and lower_params is None:
        obj_dir = _fixed_objective_l1_directive(carry.state, tables)
        fixed_suffix_ctrl = project_l1_directive_obs(obj_dir, carry.state.agents)[:, controlled_agent, :]
    pol_key, low_key = jax.random.split(act_key)
    cand_pol_act, cand_pol_h = _eval_policy_step(
        policy_params,
        policy_obs_norm,
        ctrl_obs,
        carry.policy_hidden,
        done_b=done_b,
        p_meta=policy_meta,
        suffix_b=fixed_suffix_ctrl,
        deterministic=deterministic,
        key=pol_key,
        categorical_masks=pol_cat_masks,
    )
    stride = max(1, policy_meta.decision_stride)
    update_pol = (
        (carry.state.tick % jnp.int32(stride)) == jnp.int32(0)
        if stride > 1
        else jnp.ones((batch_size,), dtype=jnp.bool_)
    )
    if stride > 1:
        pol_act = jnp.where(update_pol[:, None], cand_pol_act, carry.last_policy_action)
        next_pol_h = jnp.where(update_pol[:, None], cand_pol_h, carry.policy_hidden)
    else:
        pol_act = cand_pol_act
        next_pol_h = cand_pol_h
    next_last_pol = pol_act

    if lower_params is not None and lower_obs_norm is not None and lower_meta is not None:
        l1_norm = _normalize_l1_action(cand_pol_act)
        l1_dim = int(l1_norm.shape[-1])
        l1_full = jnp.zeros((batch_size, num_agents, l1_dim), dtype=jnp.float32).at[:, controlled_agent, :].set(l1_norm)
        cand_dir = decode_l1_directive(l1_full, carry.state.agents)
        next_dir = (
            jax.tree.map(
                lambda a, b: jnp.where(update_pol.reshape((batch_size,) + (1,) * (a.ndim - 1)), a, b),
                cand_dir,
                carry.active_directive,
            )
            if stride > 1
            else cand_dir
        )
        ctrl_dir_obs = project_l1_directive_obs(next_dir, carry.state.agents)[:, controlled_agent, :]
        low_cat_masks = _flat_ord_cat_masks(lower_meta, ord_mask_ctrl)
        l0_act, next_low_h = _eval_policy_step(
            lower_params,
            lower_obs_norm,
            ctrl_obs,
            carry.lower_hidden,
            done_b=done_b,
            p_meta=lower_meta,
            suffix_b=ctrl_dir_obs,
            deterministic=deterministic,
            key=low_key,
            categorical_masks=low_cat_masks,
        )
        flat_ctrl = _pad_legacy_flat_action(l0_act)
    else:
        flat_ctrl = _pad_legacy_flat_action(pol_act)
    return flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir


def _select_exam_policy_action(
    carry: _ExamCarry,
    tick_key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    *,
    mode: str,
    obs_max_ticks: int | jax.Array,
    controlled_agent: int | jax.Array,
    control_full_team: bool | jax.Array = True,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    policy_meta: _PolicyStaticMeta | None,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    lower_meta: _PolicyStaticMeta | None,
    fixed_objective_directive: bool = False,
    deterministic: bool = True,
    baseline_kind: jax.Array | None = None,
) -> tuple[PRNGKey, Any, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute merged multi-agent action and updated policy carries for one exam tick."""
    batch_size = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    if mode == "baseline":
        b_kind = jnp.int32(_BASELINE_SCRIPTED) if baseline_kind is None else baseline_kind
        npc_key, act_key, step_key = jax.random.split(tick_key, 3)
        npc_action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)
        flat_rand = jax.random.uniform(
            act_key,
            (batch_size, num_agents, FLAT_ACTION_DIM),
            dtype=jnp.float32,
            minval=-1.0,
            maxval=1.0,
        )
        flat_idle = jnp.zeros((batch_size, num_agents, FLAT_ACTION_DIM), dtype=jnp.float32)
        flat_ctrl_ba = jnp.where(b_kind == jnp.int32(_BASELINE_RANDOM), flat_rand, flat_idle)
        ctrl_action = _decode_per_agent_flat_actions(flat_ctrl_ba)
        if carry.state.gear is None:
            ctrl_action = ctrl_action._replace(gear_toggles=None)
        ctrl_mask = _team_control_mask(
            carry.state,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
        )
        merged_non_scripted = _merge_controlled_action(
            ctrl_action, npc_action, num_agents, 0, controlled_mask=ctrl_mask
        )
        is_scripted = b_kind == jnp.int32(_BASELINE_SCRIPTED)
        merged = jax.tree.map(lambda s, m: jnp.where(is_scripted, s, m), npc_action, merged_non_scripted)
        return (
            step_key,
            merged,
            carry.policy_hidden,
            carry.lower_hidden,
            carry.last_policy_action,
            carry.active_directive,
        )

    if mode == "scripted":
        npc_key, step_key = jax.random.split(tick_key)
        action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)
        return (
            step_key,
            action,
            carry.policy_hidden,
            carry.lower_hidden,
            carry.last_policy_action,
            carry.active_directive,
        )

    npc_key, act_key, step_key = jax.random.split(tick_key, 3)
    npc_action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)
    assert isinstance(controlled_agent, int)
    assert isinstance(control_full_team, bool)

    if control_full_team:
        ctrl_mask = _team_control_mask(carry.state, controlled_agent=controlled_agent, control_full_team=True)
        flat_ctrl_ba, next_pol_h, next_low_h, next_last_pol, next_dir = _select_full_team_flat_actions(
            carry,
            act_key,
            tables,
            config,
            mode=mode,  # ty: ignore[invalid-argument-type]
            obs_max_ticks=obs_max_ticks,
            policy_params=policy_params,
            policy_obs_norm=policy_obs_norm,
            policy_meta=policy_meta,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            lower_meta=lower_meta,
            fixed_objective_directive=fixed_objective_directive,
            deterministic=deterministic,
            ctrl_slice=_half_team_ctrl_slice(num_agents, controlled_agent),
        )
        has_dir = lower_params is not None
        leaf_meta = lower_meta if has_dir else policy_meta
        act_ver = _resolve_action_layout_version(leaf_meta, flat_dim=int(flat_ctrl_ba.shape[-1]))
        ord_util_kind, det_c4 = _resolve_exam_ordered_utility(
            has_dir=has_dir,
            fixed_objective_directive=fixed_objective_directive,
            policy_meta=policy_meta,
            act_ver=act_ver,
            next_dir=next_dir,
            cooking_kind=carry.state.agents.cooking_kind,
            caps=config.caps,
        )
        ctrl_action = _decode_per_agent_flat_actions(
            flat_ctrl_ba,
            ordered_utility_kind=ord_util_kind,
            detonate_c4=det_c4,
            action_layout_version=act_ver,
        )
        if carry.state.gear is None:
            ctrl_action = ctrl_action._replace(gear_toggles=None)
        merged = _merge_controlled_action(
            ctrl_action, npc_action, num_agents, controlled_agent, controlled_mask=ctrl_mask
        )
        return step_key, merged, next_pol_h, next_low_h, next_last_pol, next_dir

    flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir = _select_single_agent_flat_actions(
        carry,
        act_key,
        tables,
        config,
        mode=mode,  # ty: ignore[invalid-argument-type]
        obs_max_ticks=obs_max_ticks,  # ty: ignore[invalid-argument-type]
        controlled_agent=controlled_agent,
        policy_params=policy_params,
        policy_obs_norm=policy_obs_norm,
        policy_meta=policy_meta,
        lower_params=lower_params,
        lower_obs_norm=lower_obs_norm,
        lower_meta=lower_meta,
        fixed_objective_directive=fixed_objective_directive,
        deterministic=deterministic,
    )
    has_dir = lower_params is not None
    leaf_meta = lower_meta if has_dir else policy_meta
    act_ver = _resolve_action_layout_version(leaf_meta, flat_dim=int(flat_ctrl.shape[-1]))
    ord_util_kind, det_c4 = _resolve_exam_ordered_utility(
        has_dir=has_dir,
        fixed_objective_directive=fixed_objective_directive,
        policy_meta=policy_meta,
        act_ver=act_ver,
        next_dir=next_dir,
        cooking_kind=carry.state.agents.cooking_kind,
        caps=config.caps,
    )
    ctrl_action = decode_flat_action(
        flat_ctrl,
        batch_size,
        num_agents,
        controlled_agent=controlled_agent,
        ordered_utility_kind=ord_util_kind,
        detonate_c4=det_c4,
        action_layout_version=act_ver,
    )
    if carry.state.gear is None:
        ctrl_action = ctrl_action._replace(gear_toggles=None)
    merged = _merge_controlled_action(ctrl_action, npc_action, num_agents, controlled_agent)
    return step_key, merged, next_pol_h, next_low_h, next_last_pol, next_dir


def _exam_reset_scripted_mask(
    batch_size: int,
    num_agents: int,
    *,
    controlled_agent: int | jax.Array,
    control_full_team: bool | jax.Array,
    all_scripted: bool | jax.Array = False,
) -> jax.Array:
    """Build explicit tick-0 ``bool[B, A]`` scripted-viewer mask for exam rollouts."""
    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    half_agents = num_agents // 2
    ctrl_is_att = jnp.asarray(controlled_agent, dtype=jnp.int32) < jnp.int32(half_agents)
    ctrl_row = jnp.where(
        jnp.asarray(control_full_team, dtype=jnp.bool_),
        jnp.where(ctrl_is_att, agent_idx < jnp.int32(half_agents), agent_idx >= jnp.int32(half_agents)),
        agent_idx == jnp.asarray(controlled_agent, dtype=jnp.int32),
    )
    default_mask = jnp.broadcast_to((~ctrl_row)[None, :], (batch_size, num_agents))
    return jnp.where(jnp.asarray(all_scripted, dtype=jnp.bool_), jnp.ones_like(default_mask), default_mask)


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "mode",
        "episodes_per_map",
        "controlled_agent",
        "control_full_team",
        "fixed_objective_directive",
        "deterministic",
        "policy_meta",
        "lower_meta",
        "while_chunk_size",
        "exact_chunk_multiple",
    ),
)
def _eval_exam_rollout_jit(
    key: PRNGKey,
    tables: SimStaticTables,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    *,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    config: SimConfig,
    rules: ObjectiveRules,
    mode: str,
    episodes_per_map: int,
    max_ticks: jax.Array,
    obs_max_ticks: jax.Array,
    controlled_agent: int,
    control_full_team: bool = True,
    fixed_objective_directive: bool = False,
    deterministic: bool = True,
    policy_meta: _PolicyStaticMeta | None,
    lower_meta: _PolicyStaticMeta | None,
    baseline_kind: jax.Array | None = None,
    baseline_controlled_agent: jax.Array | None = None,
    baseline_full_team: jax.Array | None = None,
    while_chunk_size: int = _EXAM_WHILE_CHUNK_SIZE,
    exact_chunk_multiple: bool = False,
) -> _ExamBatchOut:
    """Module-level compiled batched exam rollout (zero nested ``jax.jit``)."""
    policy_params = _prepare_eval_params_opt(policy_params)
    lower_params = _prepare_eval_params_opt(lower_params)
    eff_ctrl_agent: int | jax.Array = (
        baseline_controlled_agent
        if (mode == "baseline" and baseline_controlled_agent is not None)
        else controlled_agent
    )
    eff_full_team: bool | jax.Array = (
        baseline_full_team if (mode == "baseline" and baseline_full_team is not None) else control_full_team
    )
    k_reset, k_scan = jax.random.split(key)
    num_agents = config.caps.agents
    init_state, _ = sim_reset(
        k_reset,
        tables,
        config,
        batch_size=episodes_per_map,
        rules=rules,
        skip_obs=True,
        scripted_viewer_mask=_exam_reset_scripted_mask(
            episodes_per_map,
            num_agents,
            controlled_agent=eff_ctrl_agent,
            control_full_team=eff_full_team,
            all_scripted=(
                (jnp.bool_(True) if baseline_kind is None else (baseline_kind == jnp.int32(_BASELINE_SCRIPTED)))
                if mode == "baseline"
                else jnp.bool_(False)
            ),
        ),
    )
    ctrl_team = init_state.agents.team[:, eff_ctrl_agent]
    ctrl_mask = _team_control_mask(init_state, controlled_agent=eff_ctrl_agent, control_full_team=eff_full_team)
    exam_scripted_mask = jnp.where(
        (jnp.bool_(True) if baseline_kind is None else (baseline_kind == jnp.int32(_BASELINE_SCRIPTED)))
        if mode == "baseline"
        else jnp.bool_(False),
        jnp.ones((episodes_per_map, num_agents), dtype=jnp.bool_),
        ~ctrl_mask,
    )
    ctrl_mask_f = ctrl_mask.astype(jnp.float32)
    ctrl_count = jnp.maximum(jnp.sum(ctrl_mask_f, axis=-1), jnp.float32(1.0))
    pol_h_dim = 1 if policy_meta is None else policy_meta.hidden_dim
    low_h_dim = 1 if lower_meta is None else lower_meta.hidden_dim
    h_prefix = (episodes_per_map, num_agents) if control_full_team else (episodes_per_map,)
    pol_act_dim = FLAT_ACTION_DIM if policy_meta is None else min(policy_meta.action_dim, _flat_act_cap(policy_meta))
    min_visible_ticks = max(1, round(_AIM_VISIBLE_MIN_SECONDS / float(config.dt)))
    init_obj_dist = _mean_objective_dist_xy(init_state, tables, ctrl_mask)

    init_carry = _ExamCarry(
        state=init_state,
        policy_hidden=jnp.zeros((*h_prefix, pol_h_dim), dtype=jnp.float32),
        lower_hidden=jnp.zeros((*h_prefix, low_h_dim), dtype=jnp.float32),
        last_policy_action=jnp.zeros((*h_prefix, pol_act_dim), dtype=jnp.float32),
        active_directive=empty_l1_directive(episodes_per_map, num_agents),
        total_reward=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        kills=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        team_kills=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        deaths=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        objectives=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        damage_dealt=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        cache_damage=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        frags_thrown=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        ordnance_thrown=jnp.zeros((episodes_per_map, NUM_ORD_KINDS - 1), dtype=jnp.float32),
        extreme_pitch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        alive_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_alive_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        visible_enemy_streak=jnp.zeros((episodes_per_map, num_agents), dtype=jnp.int32),
        aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_visible_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_reload_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        stuck_walk_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        walk_cmd_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_order_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_fire_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        loaded_reload_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_pitch_hist=jnp.zeros((episodes_per_map, _PITCH_HIST_BINS), dtype=jnp.int32),
        crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_speed_hist=jnp.zeros((episodes_per_map, _SPEED_HIST_BINS), dtype=jnp.int32),
        target_route_angle_hist=jnp.zeros((episodes_per_map, _ANGLE_HIST_BINS), dtype=jnp.int32),
        pistol_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        knife_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
    )

    def _body(t: jax.Array, carry: _ExamCarry) -> _ExamCarry:
        tick_key = jax.random.fold_in(k_scan, t)
        step_key, action, next_pol_h, next_low_h, next_last_pol, next_dir = _select_exam_policy_action(
            carry,
            tick_key,
            tables,
            config,
            rules,
            mode=mode,
            obs_max_ticks=obs_max_ticks,
            controlled_agent=eff_ctrl_agent,
            control_full_team=eff_full_team,
            policy_params=policy_params,
            policy_obs_norm=policy_obs_norm,
            policy_meta=policy_meta,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            lower_meta=lower_meta,
            fixed_objective_directive=fixed_objective_directive,
            deterministic=deterministic,
            baseline_kind=baseline_kind,
        )
        next_state, out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
            scripted_viewer_mask=exam_scripted_mask,
            skip_obs=True,
        )
        was_ongoing = carry.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)
        died_any = (
            was_ongoing[:, None]
            & carry.state.agents.active_mask
            & carry.state.agents.alive
            & (~next_state.agents.alive)
        )
        tick_deaths_all = jnp.maximum(
            out.info["deaths"].astype(jnp.int32),
            died_any.astype(jnp.int32),
        ).astype(jnp.float32)
        alive_ctrl = was_ongoing[:, None] & ctrl_mask & next_state.agents.alive
        extreme_ctrl = alive_ctrl & (jnp.abs(next_state.agents.pitch) > jnp.float32(_EXTREME_PITCH_DEG))
        tick_alive = jnp.sum(alive_ctrl.astype(jnp.float32), axis=-1)
        tick_extreme = jnp.sum(extreme_ctrl.astype(jnp.float32), axis=-1)
        (
            next_streak,
            tick_aim_yaw,
            tick_aim_pitch,
            tick_aim_vis,
            tick_empty_rel,
            tick_empty,
            tick_no_vis_extreme,
            tick_no_vis_alive,
            tick_fire_aim_yaw,
            tick_fire_aim_pitch,
            tick_fire_aim_ticks,
        ) = _tick_aim_and_reload_diagnostics(
            carry.state,
            next_state,
            action,
            carry.visible_enemy_streak,
            active_ctrl=was_ongoing[:, None] & ctrl_mask,
            alive_ctrl=alive_ctrl,
            min_visible_ticks=min_visible_ticks,
        )
        tick_pistol, tick_knife = _tick_weapon_slot_counts(next_state, alive_ctrl=alive_ctrl)
        tick_stuck, tick_walk_cmd = _tick_stuck_walk_counts(next_state, action, alive_ctrl=alive_ctrl)
        no_vis_alive_ctrl = alive_ctrl & (~_sees_any_enemy(next_state))
        tick_fire, tick_no_vis_fire, tick_loaded_reload, tick_no_vis_pitch_hist = _tick_fire_reload_pitch_diagnostics(
            carry.state, next_state, action, alive_ctrl=alive_ctrl, no_vis_alive_ctrl=no_vis_alive_ctrl
        )
        tick_crouch = jnp.sum(
            (alive_ctrl & (next_state.agents.stance == jnp.int8(STANCE_CROUCH))).astype(jnp.float32),
            axis=-1,
        )
        tick_no_vis_crouch, tick_no_vis_speed_hist = _tick_no_vis_crouch_and_speed(
            next_state, no_vis_alive_ctrl=no_vis_alive_ctrl
        )
        tick_route_angle_hist = (
            _tick_target_route_angle_hist(
                carry.state, next_dir, tables, alive_ctrl=was_ongoing[:, None] & ctrl_mask & carry.state.agents.alive
            )
            if lower_params is not None
            else None
        )
        tick_reward, tick_kills, tick_team_kills, tick_deaths, tick_damage = (
            jnp.sum(out.reward.astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(out.info["kills"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(out.info["team_kills"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(tick_deaths_all * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(out.info["damage_dealt"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
        )
        tick_cache_damage = jnp.where(
            was_ongoing,
            jnp.minimum(
                jnp.maximum(out.info["cache_damage"].astype(jnp.float32), jnp.float32(0.0)),
                jnp.maximum(carry.state.objectives.cache_health.astype(jnp.float32), jnp.float32(0.0)),
            ),
            jnp.float32(0.0),
        )
        tick_frags_thrown = jnp.sum(
            jnp.where(
                was_ongoing[:, None] & carry.state.agents.alive & ctrl_mask,
                jnp.maximum(
                    carry.state.agents.frag_stock.astype(jnp.int32) - next_state.agents.frag_stock.astype(jnp.int32),
                    jnp.int32(0),
                ),
                jnp.int32(0),
            ).astype(jnp.float32),
            axis=-1,
        )
        tick_ord_thrown = _tick_ordnance_thrown_by_kind(
            carry.state, next_state, was_ongoing=was_ongoing, ctrl_mask=ctrl_mask
        )
        next_carry = _ExamCarry(
            state=next_state,
            policy_hidden=next_pol_h,
            lower_hidden=next_low_h,
            last_policy_action=next_last_pol,
            active_directive=next_dir,
            total_reward=carry.total_reward + tick_reward,
            kills=carry.kills + tick_kills,
            team_kills=carry.team_kills + tick_team_kills,
            deaths=carry.deaths + tick_deaths,
            objectives=carry.objectives + out.info["stage_captured"].astype(jnp.float32),
            damage_dealt=carry.damage_dealt + tick_damage,
            cache_damage=carry.cache_damage + tick_cache_damage,
            frags_thrown=carry.frags_thrown + tick_frags_thrown,
            ordnance_thrown=carry.ordnance_thrown + tick_ord_thrown,
            extreme_pitch_ticks=carry.extreme_pitch_ticks + tick_extreme,
            alive_ticks=carry.alive_ticks + tick_alive,
            no_vis_extreme_pitch_ticks=carry.no_vis_extreme_pitch_ticks + tick_no_vis_extreme,
            no_vis_alive_ticks=carry.no_vis_alive_ticks + tick_no_vis_alive,
            visible_enemy_streak=next_streak,
            aim_yaw_error_sum=carry.aim_yaw_error_sum + tick_aim_yaw,
            aim_pitch_error_sum=carry.aim_pitch_error_sum + tick_aim_pitch,
            aim_visible_ticks=carry.aim_visible_ticks + tick_aim_vis,
            empty_mag_reload_ticks=carry.empty_mag_reload_ticks + tick_empty_rel,
            empty_mag_ticks=carry.empty_mag_ticks + tick_empty,
            stuck_walk_ticks=carry.stuck_walk_ticks + tick_stuck,
            walk_cmd_ticks=carry.walk_cmd_ticks + tick_walk_cmd,
            fire_order_ticks=carry.fire_order_ticks + tick_fire,
            no_vis_fire_ticks=carry.no_vis_fire_ticks + tick_no_vis_fire,
            loaded_reload_ticks=carry.loaded_reload_ticks + tick_loaded_reload,
            no_vis_pitch_hist=carry.no_vis_pitch_hist + tick_no_vis_pitch_hist,
            crouch_ticks=carry.crouch_ticks + tick_crouch,
            no_vis_crouch_ticks=carry.no_vis_crouch_ticks + tick_no_vis_crouch,
            no_vis_speed_hist=carry.no_vis_speed_hist + tick_no_vis_speed_hist,
            target_route_angle_hist=(
                carry.target_route_angle_hist + tick_route_angle_hist
                if tick_route_angle_hist is not None
                else carry.target_route_angle_hist
            ),
            pistol_ticks=carry.pistol_ticks + tick_pistol,
            knife_ticks=carry.knife_ticks + tick_knife,
            fire_aim_yaw_error_sum=carry.fire_aim_yaw_error_sum + tick_fire_aim_yaw,
            fire_aim_pitch_error_sum=carry.fire_aim_pitch_error_sum + tick_fire_aim_pitch,
            fire_aim_ticks=carry.fire_aim_ticks + tick_fire_aim_ticks,
        )
        return next_carry

    final_carry = _chunked_while_loop(
        lambda c: jnp.any(c.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)),
        _body,
        init_carry,
        max_ticks=max_ticks,
        chunk_size=while_chunk_size,
        exact_chunk_multiple=exact_chunk_multiple,
    )
    outcome = final_carry.state.objectives.outcome
    is_att = ctrl_team == jnp.int8(rules.attacking_team)
    is_def = (ctrl_team != jnp.int8(rules.attacking_team)) & (ctrl_team != jnp.int8(TEAM_NONE))
    won = (is_att & (outcome == jnp.int8(OUTCOME_ATTACK_WIN))) | (is_def & (outcome != jnp.int8(OUTCOME_ATTACK_WIN)))
    final_obj_dist = _mean_objective_dist_xy(final_carry.state, tables, ctrl_mask)
    return _ExamBatchOut(
        won=won.astype(jnp.float32),
        total_reward=final_carry.total_reward,
        kills=final_carry.kills,
        team_kills=final_carry.team_kills,
        deaths=final_carry.deaths,
        objectives=final_carry.objectives,
        damage_dealt=final_carry.damage_dealt,
        extreme_pitch_ticks=final_carry.extreme_pitch_ticks,
        alive_ticks=final_carry.alive_ticks,
        no_vis_extreme_pitch_ticks=final_carry.no_vis_extreme_pitch_ticks,
        no_vis_alive_ticks=final_carry.no_vis_alive_ticks,
        aim_yaw_error_sum=final_carry.aim_yaw_error_sum,
        aim_pitch_error_sum=final_carry.aim_pitch_error_sum,
        aim_visible_ticks=final_carry.aim_visible_ticks,
        empty_mag_reload_ticks=final_carry.empty_mag_reload_ticks,
        empty_mag_ticks=final_carry.empty_mag_ticks,
        stuck_walk_ticks=final_carry.stuck_walk_ticks,
        walk_cmd_ticks=final_carry.walk_cmd_ticks,
        directive_progress_u=(init_obj_dist - final_obj_dist).astype(jnp.float32),
        fire_order_ticks=final_carry.fire_order_ticks,
        no_vis_fire_ticks=final_carry.no_vis_fire_ticks,
        loaded_reload_ticks=final_carry.loaded_reload_ticks,
        no_vis_pitch_hist=final_carry.no_vis_pitch_hist,
        crouch_ticks=final_carry.crouch_ticks,
        no_vis_crouch_ticks=final_carry.no_vis_crouch_ticks,
        no_vis_speed_hist=final_carry.no_vis_speed_hist,
        target_route_angle_hist=final_carry.target_route_angle_hist,
        cache_damage=final_carry.cache_damage,
        frags_thrown=final_carry.frags_thrown,
        ordnance_thrown=final_carry.ordnance_thrown,
        pistol_ticks=final_carry.pistol_ticks,
        knife_ticks=final_carry.knife_ticks,
        fire_aim_yaw_error_sum=final_carry.fire_aim_yaw_error_sum,
        fire_aim_pitch_error_sum=final_carry.fire_aim_pitch_error_sum,
        fire_aim_ticks=final_carry.fire_aim_ticks,
    )


def _dispatch_policy_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy | None,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    lower_policy: LoadedCorePolicy | None = None,
    mode: ExamMode = "policy",
    controlled_agent: int = 0,
    control_full_team: bool = True,
    fixed_objective_directive: bool = False,
    pad_target: CommonMapPadTarget | None = None,
) -> _ExamBatchOut:
    """Enqueue one policy/baseline exam rollout asynchronously on device without blocking on D2H."""
    if mode not in _VALID_EXAM_MODES:
        raise ValueError(f"Unsupported exam mode {mode!r}; expected one of {sorted(_VALID_EXAM_MODES)}")
    _validate_controlled_agent(controlled_agent, map_spec.config.caps.agents)

    if mode == "policy":
        if policy is None:
            raise ValueError("policy must be provided when mode='policy'")
        policy_params: ActorCriticParams | None = policy.params
        policy_obs_norm: RunningStats | None = policy.obs_norm
        policy_meta: _PolicyStaticMeta | None = _extract_policy_meta(policy)
        if lower_policy is not None:
            lower_params: ActorCriticParams | None = lower_policy.params
            lower_obs_norm: RunningStats | None = lower_policy.obs_norm
            lower_meta: _PolicyStaticMeta | None = _extract_policy_meta(lower_policy)
        else:
            lower_params = None
            lower_obs_norm = None
            lower_meta = None
    else:
        policy_params = None
        policy_obs_norm = None
        policy_meta = None
        lower_params = None
        lower_obs_norm = None
        lower_meta = None

    obs_max_ticks = _resolve_obs_max_ticks(policy if mode == "policy" else None, map_spec.rules)
    key = jax.random.PRNGKey(int(cfg.seed))
    is_baseline = mode != "policy"
    staged_spec = stage_map_spec_for_device(map_spec, pad_target)
    try:
        return _eval_exam_rollout_jit(
            key,
            staged_spec.tables,
            policy_params,
            policy_obs_norm,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            config=staged_spec.config,
            rules=staged_spec.rules,
            mode="baseline" if is_baseline else mode,
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=jnp.int32(cfg.max_ticks),
            obs_max_ticks=jnp.int32(obs_max_ticks),
            controlled_agent=0 if is_baseline else controlled_agent,
            control_full_team=True if is_baseline else control_full_team,
            fixed_objective_directive=False if is_baseline else fixed_objective_directive,
            deterministic=True if is_baseline else cfg.deterministic,
            policy_meta=policy_meta,
            lower_meta=lower_meta,
            baseline_kind=jnp.int32(_BASELINE_KIND_MAP[mode]) if is_baseline else None,
            baseline_controlled_agent=jnp.int32(controlled_agent) if is_baseline else None,
            baseline_full_team=jnp.bool_(control_full_team) if is_baseline else None,
            exact_chunk_multiple=(int(cfg.max_ticks) % _EXAM_WHILE_CHUNK_SIZE == 0),
        )
    finally:
        del staged_spec


def evaluate_policy_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy | None,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    lower_policy: LoadedCorePolicy | None = None,
    mode: ExamMode = "policy",
    controlled_agent: int = 0,
    control_full_team: bool = True,
    fixed_objective_directive: bool = False,
    pad_target: CommonMapPadTarget | None = None,
) -> CoreExamMetrics:
    """Evaluate a policy, scripted benchmark, or random baseline on one ``MapSpec``."""
    batch_out = _dispatch_policy_on_map(
        map_spec,
        policy,
        cfg=cfg,
        lower_policy=lower_policy,
        mode=mode,
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        fixed_objective_directive=fixed_objective_directive,
        pad_target=pad_target,
    )
    return _metrics_from_batch_out(batch_out, cfg.episodes_per_map)


class _L2ExamCarry(NamedTuple):
    """Pure-JAX ``jax.lax.scan`` carry for a batched Level-2 Team Commander exam rollout."""

    state: SimState
    l2_hidden: jax.Array  # float32[B, H_l2]
    l1_hidden: jax.Array  # float32[B, A, H_l1]
    l0_hidden: jax.Array  # float32[B, A, H_l0]
    active_orders: BotOrder
    last_l1_action: jax.Array  # float32[B, A, D_l1]
    active_directive: L1Directive
    total_reward: jax.Array  # float32[B]
    kills: jax.Array  # float32[B]
    team_kills: jax.Array  # float32[B]
    deaths: jax.Array  # float32[B]
    objectives: jax.Array  # float32[B]
    damage_dealt: jax.Array  # float32[B]
    cache_damage: jax.Array  # float32[B]
    frags_thrown: jax.Array  # float32[B]
    ordnance_thrown: jax.Array  # float32[B, 8] per-kind throws for ORD_FRAG..ORD_GL_40MM_SMOKE
    extreme_pitch_ticks: jax.Array  # float32[B]
    alive_ticks: jax.Array  # float32[B]
    no_vis_extreme_pitch_ticks: jax.Array  # float32[B]
    no_vis_alive_ticks: jax.Array  # float32[B]
    visible_enemy_streak: jax.Array  # int32[B, A]
    aim_yaw_error_sum: jax.Array  # float32[B]
    aim_pitch_error_sum: jax.Array  # float32[B]
    aim_visible_ticks: jax.Array  # float32[B]
    empty_mag_reload_ticks: jax.Array  # float32[B]
    empty_mag_ticks: jax.Array  # float32[B]
    stuck_walk_ticks: jax.Array  # float32[B]
    walk_cmd_ticks: jax.Array  # float32[B]
    fire_order_ticks: jax.Array  # float32[B]
    no_vis_fire_ticks: jax.Array  # float32[B]
    loaded_reload_ticks: jax.Array  # float32[B]
    no_vis_pitch_hist: jax.Array  # int32[B, 181]
    crouch_ticks: jax.Array  # float32[B]
    no_vis_crouch_ticks: jax.Array  # float32[B]
    no_vis_speed_hist: jax.Array  # int32[B, 301]
    target_route_angle_hist: jax.Array  # int32[B, 181]
    pistol_ticks: jax.Array  # float32[B]
    knife_ticks: jax.Array  # float32[B]
    fire_aim_yaw_error_sum: jax.Array  # float32[B]
    fire_aim_pitch_error_sum: jax.Array  # float32[B]
    fire_aim_ticks: jax.Array  # float32[B]


def _eval_l2_lower_stack(
    carry: _L2ExamCarry,
    next_orders: BotOrder,
    obs_flat: jax.Array | None,
    done_flat: jax.Array,
    *,
    batch_size: int,
    num_agents: int,
    k_l1: PRNGKey,
    k_l0: PRNGKey,
    l1_params: ActorCriticParams | None,
    l1_obs_norm: RunningStats | None,
    l1_meta: _PolicyStaticMeta | None,
    l0_params: ActorCriticParams | None,
    l0_obs_norm: RunningStats | None,
    l0_meta: _PolicyStaticMeta | None,
    deterministic: bool,
    ctrl_slice: tuple[int, int] | None = None,
    tables: SimStaticTables | None = None,
    config: SimConfig | None = None,
    obs_max_ticks: int | jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Evaluate frozen L1 -> L0 (or direct L0) lower policies for one Level-2 exam tick."""
    next_l1_h = carry.l1_hidden
    next_l0_h = carry.l0_hidden
    next_last_l1 = carry.last_l1_action
    next_dir = carry.active_directive
    ctrl_start, ctrl_end = (0, num_agents) if ctrl_slice is None else ctrl_slice
    num_ctrl = ctrl_end - ctrl_start
    use_slice = (ctrl_start != 0) or (ctrl_end != num_agents)
    is_ongoing = carry.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)

    def _build_ctrl_obs(*, l0_only: bool) -> jax.Array:
        if obs_flat is not None:
            return obs_flat
        assert config is not None
        assert tables is not None
        assert obs_max_ticks is not None
        return build_obs_agents(
            carry.state,
            config,
            start_agent=ctrl_start,
            stop_agent=ctrl_end,
            max_ticks=obs_max_ticks,
            tables=tables,
            l0_only=l0_only,
        ).reshape(batch_size * num_ctrl, -1)

    need_ord_mask = (l1_meta is not None and bool(l1_meta.categorical_action_slices)) or (
        l0_meta is not None and bool(l0_meta.categorical_action_slices)
    )
    ord_mask_flat = (
        _slice_ctrl_agents(
            ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world),
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        ).reshape(batch_size * num_ctrl, -1)
        if need_ord_mask
        else None
    )

    l0_obs_flat: jax.Array
    if l1_params is not None and l1_obs_norm is not None and l1_meta is not None:
        l1_h_ctrl = _slice_ctrl_agents(carry.l1_hidden, ctrl_start, ctrl_end, use_slice=use_slice)
        prev_last_l1 = _slice_ctrl_agents(carry.last_l1_action, ctrl_start, ctrl_end, use_slice=use_slice)
        l1_stride = max(1, l1_meta.decision_stride)

        def _eval_l1_net(obs_in: jax.Array) -> tuple[jax.Array, jax.Array]:
            l2_order_obs = _slice_ctrl_agents(
                project_l2_order_obs(next_orders, carry.state.agents),
                ctrl_start,
                ctrl_end,
                use_slice=use_slice,
            ).reshape(batch_size * num_ctrl, -1)
            l1_mask_flat = (
                _slice_ctrl_agents(
                    l1_utility_action_mask(carry.state.agents, carry.state.pickups, carry.state.world),
                    ctrl_start,
                    ctrl_end,
                    use_slice=use_slice,
                ).reshape(batch_size * num_ctrl, -1)
                if l1_meta.action_dim == L1_ACTION_DIM
                else ord_mask_flat
            )
            l1_cat_masks = _flat_ord_cat_masks(l1_meta, ord_mask_flat, l1_mask=l1_mask_flat)
            cand_l1_flat, cand_l1_h_flat = _eval_policy_step(
                l1_params,
                l1_obs_norm,
                obs_in,
                l1_h_ctrl.reshape(batch_size * num_ctrl, -1),
                done_b=done_flat,
                p_meta=l1_meta,
                suffix_b=l2_order_obs,
                require_suffix=True,
                deterministic=deterministic,
                key=k_l1,
                categorical_masks=l1_cat_masks,
            )
            return (
                cand_l1_flat.reshape(batch_size, num_ctrl, int(cand_l1_flat.shape[-1])),
                cand_l1_h_flat.reshape(batch_size, num_ctrl, -1),
            )

        if l0_params is None or l0_obs_norm is None or l0_meta is None:
            l1_act_ctrl, next_l1_h_ctrl = _eval_strided_policy_only(
                tick=carry.state.tick,
                is_ongoing=is_ongoing,
                stride=l1_stride,
                prev_act=prev_last_l1,
                prev_h=l1_h_ctrl,
                build_obs_fn=lambda: _build_ctrl_obs(l0_only=False),
                eval_fn=_eval_l1_net,
            )
            next_l1_h = _scatter_ctrl_agents(carry.l1_hidden, next_l1_h_ctrl, ctrl_start, ctrl_end, use_slice=use_slice)
            next_last_l1 = _scatter_ctrl_agents(
                carry.last_l1_action, l1_act_ctrl, ctrl_start, ctrl_end, use_slice=use_slice
            )
            flat_ctrl = _pad_ctrl_agents(
                _pad_legacy_flat_action(l1_act_ctrl), num_agents, ctrl_start, ctrl_end, use_slice=use_slice
            )
            return flat_ctrl, next_l1_h, next_l0_h, next_last_l1, next_dir

        l1_act_ctrl, next_l1_h_ctrl, next_dir, l0_obs_flat = _eval_strided_l1_with_l0_obs(
            tick=carry.state.tick,
            is_ongoing=is_ongoing,
            stride=l1_stride,
            prev_act=prev_last_l1,
            prev_h=l1_h_ctrl,
            prev_dir=carry.active_directive,
            agents=carry.state.agents,
            num_agents=num_agents,
            ctrl_start=ctrl_start,
            ctrl_end=ctrl_end,
            use_slice=use_slice,
            can_l0_only=(obs_flat is None and config is not None and _can_use_l0_only_obs(l0_meta, None, config.caps)),
            l0_dim=l0_obs_dim(config.caps) if config is not None else 0,
            build_obs_fn=lambda l0_only: _build_ctrl_obs(l0_only=l0_only),
            eval_l1_fn=_eval_l1_net,
        )
        next_l1_h = _scatter_ctrl_agents(carry.l1_hidden, next_l1_h_ctrl, ctrl_start, ctrl_end, use_slice=use_slice)
        next_last_l1 = _scatter_ctrl_agents(
            carry.last_l1_action, l1_act_ctrl, ctrl_start, ctrl_end, use_slice=use_slice
        )
    else:
        assert l0_params is not None
        assert l0_obs_norm is not None
        assert l0_meta is not None
        use_l0_only = obs_flat is None and config is not None and _can_use_l0_only_obs(l0_meta, None, config.caps)
        l0_obs_flat = _build_ctrl_obs(l0_only=use_l0_only)
        next_dir = _bot_order_to_l1_directive(next_orders, carry.state.agents)

    dir_obs_flat = _slice_ctrl_agents(
        project_l1_directive_obs(next_dir, carry.state.agents),
        ctrl_start,
        ctrl_end,
        use_slice=use_slice,
    ).reshape(batch_size * num_ctrl, -1)
    l0_cat_masks = _flat_ord_cat_masks(l0_meta, ord_mask_flat)
    l0_h_ctrl = _slice_ctrl_agents(carry.l0_hidden, ctrl_start, ctrl_end, use_slice=use_slice)
    l0_flat, next_l0_h_flat = _eval_policy_step(
        l0_params,
        l0_obs_norm,
        l0_obs_flat,
        l0_h_ctrl.reshape(batch_size * num_ctrl, -1),
        done_b=done_flat,
        p_meta=l0_meta,
        suffix_b=dir_obs_flat,
        deterministic=deterministic,
        key=k_l0,
        categorical_masks=l0_cat_masks,
    )
    next_l0_h = _scatter_ctrl_agents(
        carry.l0_hidden,
        next_l0_h_flat.reshape(batch_size, num_ctrl, -1),
        ctrl_start,
        ctrl_end,
        use_slice=use_slice,
    )
    flat_ctrl = _pad_ctrl_agents(
        _pad_legacy_flat_action(l0_flat).reshape(batch_size, num_ctrl, -1),
        num_agents,
        ctrl_start,
        ctrl_end,
        use_slice=use_slice,
    )
    return flat_ctrl, next_l1_h, next_l0_h, next_last_l1, next_dir


def _select_l2_exam_ctrl_action(
    carry: _L2ExamCarry,
    act_key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    *,
    obs_max_ticks: int | jax.Array,
    controlled_agent: int,
    ctrl_mask: jax.Array,
    l2_params: ActorCriticParams,
    l2_obs_norm: RunningStats,
    l2_meta: _PolicyStaticMeta,
    l1_params: ActorCriticParams | None,
    l1_obs_norm: RunningStats | None,
    l1_meta: _PolicyStaticMeta | None,
    l0_params: ActorCriticParams | None,
    l0_obs_norm: RunningStats | None,
    l0_meta: _PolicyStaticMeta | None,
    deterministic: bool,
    disable_l2_orders: bool | jax.Array = False,
    min_order_hold_ticks: int = 50,
) -> tuple[SimAction, jax.Array, jax.Array, jax.Array, BotOrder, jax.Array, L1Directive]:
    """Compute one tick's controlled ``SimAction`` and updated carries for the L2 -> (L1 ->) L0 stack."""
    batch_size = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    done_b = carry.state.objectives.outcome != jnp.int8(0)
    is_ongoing = ~done_b
    k_l2, k_l1, k_l0, k_ord = jax.random.split(act_key, 4)

    if isinstance(disable_l2_orders, bool) and disable_l2_orders:
        next_l2_h = carry.l2_hidden
        next_orders = empty_bot_order(batch_size, num_agents)
    else:
        disable_l2 = jnp.asarray(disable_l2_orders, dtype=jnp.bool_)
        l2_stride = max(1, l2_meta.decision_stride)
        update_l2 = (
            (carry.state.tick % jnp.int32(l2_stride)) == jnp.int32(0)
            if l2_stride > 1
            else jnp.ones((batch_size,), dtype=jnp.bool_)
        )
        need_l2_eval = (~disable_l2) & jnp.any(update_l2 & is_ongoing)

        def _run_l2_step(_: None) -> tuple[jax.Array, BotOrder]:
            cmd_obs = extract_commander_obs(
                jnp.zeros((batch_size, 0), dtype=jnp.float32),
                carry.state,
                controlled_agent=controlled_agent,
                controlled_mask=ctrl_mask,
                team_commander=True,
                max_ticks=obs_max_ticks,
                attacking_team=rules.attacking_team,
                tables=tables,
                round_time_ticks=rules.round_time_ticks,
                counterattack_duration_ticks=rules.counterattack_duration_ticks,
            )
            cand_l2_act, cand_l2_h = _eval_policy_step(
                l2_params,
                l2_obs_norm,
                cmd_obs,
                carry.l2_hidden,
                done_b=done_b,
                p_meta=l2_meta,
                clip_to_flat=False,
                deterministic=deterministic,
                key=k_l2,
            )
            cand_orders = decode_commander_action(
                cand_l2_act[:, :COMMANDER_ACTION_DIM], carry.state, tables, prev_orders=carry.active_orders
            )
            next_h = jnp.where(update_l2[:, None], cand_l2_h, carry.l2_hidden)
            if min_order_hold_ticks > 0:
                can_replace = (~carry.active_orders.has_order) | (
                    (carry.state.tick % jnp.int32(min_order_hold_ticks)) == jnp.int32(0)
                )
                update_orders = update_l2 & can_replace
            else:
                update_orders = update_l2
            next_ord = _select_lane_mask(update_orders, cand_orders, carry.active_orders)
            return next_h, next_ord

        def _skip_l2_step(_: None) -> tuple[jax.Array, BotOrder]:
            next_ord = _select_lane_mask(
                jnp.broadcast_to(disable_l2, (batch_size,)),
                empty_bot_order(batch_size, num_agents),
                carry.active_orders,
            )
            return carry.l2_hidden, next_ord

        next_l2_h, next_orders = jax.lax.cond(need_l2_eval, _run_l2_step, _skip_l2_step, None)

    if l1_params is None and l0_params is None:
        ctrl_action = order_following_sim_action(k_ord, carry.state, tables, config, next_orders, rules=rules)
        return (
            ctrl_action,
            next_l2_h,
            carry.l1_hidden,
            carry.l0_hidden,
            next_orders,
            carry.last_l1_action,
            carry.active_directive,
        )

    ctrl_slice = _half_team_ctrl_slice(num_agents, controlled_agent)
    ctrl_start, ctrl_end = ctrl_slice
    num_ctrl = ctrl_end - ctrl_start
    done_flat = jnp.broadcast_to(done_b[:, None], (batch_size, num_ctrl)).reshape(batch_size * num_ctrl)
    flat_ctrl, next_l1_h, next_l0_h, next_last_l1, next_dir = _eval_l2_lower_stack(
        carry,
        next_orders,
        None,
        done_flat,
        batch_size=batch_size,
        num_agents=num_agents,
        k_l1=k_l1,
        k_l0=k_l0,
        l1_params=l1_params,
        l1_obs_norm=l1_obs_norm,
        l1_meta=l1_meta,
        l0_params=l0_params,
        l0_obs_norm=l0_obs_norm,
        l0_meta=l0_meta,
        deterministic=deterministic,
        ctrl_slice=ctrl_slice,
        tables=tables,
        config=config,
        obs_max_ticks=obs_max_ticks,
    )
    leaf_meta = l0_meta if l0_params is not None else l1_meta
    act_ver = _resolve_action_layout_version(leaf_meta, flat_dim=int(flat_ctrl.shape[-1]))
    use_l1_util = l0_params is not None and act_ver >= LEGACY_V3_ACTION_LAYOUT_VERSION
    ctrl_action = _decode_per_agent_flat_actions(
        flat_ctrl,
        ordered_utility_kind=(
            latch_ordered_utility_kind(next_dir.utility_kind, carry.state.agents.cooking_kind) if use_l1_util else None
        ),
        detonate_c4=(next_dir.utility_kind == jnp.int8(ORD_DETONATE_C4)) if use_l1_util else None,
        action_layout_version=act_ver,
    )
    if carry.state.gear is None:
        ctrl_action = ctrl_action._replace(gear_toggles=None)
    return ctrl_action, next_l2_h, next_l1_h, next_l0_h, next_orders, next_last_l1, next_dir


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "episodes_per_map",
        "controlled_agent",
        "min_defenders",
        "max_defenders",
        "deterministic",
        "min_order_hold_ticks",
        "l2_meta",
        "l1_meta",
        "l0_meta",
        "while_chunk_size",
        "exact_chunk_multiple",
    ),
)
def _eval_l2_exam_rollout_jit(
    key: PRNGKey,
    tables: SimStaticTables,
    l2_params: ActorCriticParams,
    l2_obs_norm: RunningStats,
    *,
    l1_params: ActorCriticParams | None,
    l1_obs_norm: RunningStats | None,
    l0_params: ActorCriticParams | None,
    l0_obs_norm: RunningStats | None,
    config: SimConfig,
    rules: ObjectiveRules,
    episodes_per_map: int,
    max_ticks: jax.Array,
    obs_max_ticks: jax.Array,
    controlled_agent: int,
    min_defenders: int | None,
    max_defenders: int | None,
    deterministic: bool,
    disable_l2_orders: jax.Array,
    min_order_hold_ticks: int,
    l2_meta: _PolicyStaticMeta,
    l1_meta: _PolicyStaticMeta | None,
    l0_meta: _PolicyStaticMeta | None,
    while_chunk_size: int = _EXAM_WHILE_CHUNK_SIZE,
    exact_chunk_multiple: bool = False,
) -> _ExamBatchOut:
    """Module-level compiled Level-2 Team Commander hold-out exam rollout (zero nested ``jax.jit``)."""
    l2_params, l1_params, l0_params = (
        _prepare_eval_params(l2_params),
        _prepare_eval_params_opt(l1_params),
        _prepare_eval_params_opt(l0_params),
    )
    k_reset, k_def, k_scan = jax.random.split(key, 3)
    num_agents = config.caps.agents
    init_state, _ = sim_reset(
        k_reset,
        tables,
        config,
        batch_size=episodes_per_map,
        rules=rules,
        skip_obs=True,
        scripted_viewer_mask=_exam_reset_scripted_mask(
            episodes_per_map, num_agents, controlled_agent=controlled_agent, control_full_team=True
        ),
    )
    if min_defenders is not None or max_defenders is not None:
        init_state = _apply_variable_defenders(
            k_def,
            init_state,
            attacking_team=rules.attacking_team,
            min_defenders=min_defenders,
            max_defenders=max_defenders,
        )
    ctrl_team = init_state.agents.team[:, controlled_agent]
    ctrl_mask = _team_control_mask(init_state, controlled_agent=controlled_agent, control_full_team=True)
    init_state = init_state._replace(controlled_mask=ctrl_mask)
    ctrl_mask_f = ctrl_mask.astype(jnp.float32)
    ctrl_count = jnp.maximum(jnp.sum(ctrl_mask_f, axis=-1), jnp.float32(1.0))
    l1_h_dim = 1 if l1_meta is None else l1_meta.hidden_dim
    l0_h_dim = 1 if l0_meta is None else l0_meta.hidden_dim
    l1_act_dim = FLAT_ACTION_DIM if l1_meta is None else min(l1_meta.action_dim, FLAT_ACTION_DIM)
    min_visible_ticks = max(1, round(_AIM_VISIBLE_MIN_SECONDS / float(config.dt)))
    init_obj_dist = _mean_objective_dist_xy(init_state, tables, ctrl_mask)

    init_carry = _L2ExamCarry(
        state=init_state,
        l2_hidden=jnp.zeros((episodes_per_map, l2_meta.hidden_dim), dtype=jnp.float32),
        l1_hidden=jnp.zeros((episodes_per_map, num_agents, l1_h_dim), dtype=jnp.float32),
        l0_hidden=jnp.zeros((episodes_per_map, num_agents, l0_h_dim), dtype=jnp.float32),
        active_orders=empty_bot_order(episodes_per_map, num_agents),
        last_l1_action=jnp.zeros((episodes_per_map, num_agents, l1_act_dim), dtype=jnp.float32),
        active_directive=empty_l1_directive(episodes_per_map, num_agents),
        total_reward=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        kills=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        team_kills=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        deaths=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        objectives=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        damage_dealt=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        cache_damage=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        frags_thrown=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        ordnance_thrown=jnp.zeros((episodes_per_map, NUM_ORD_KINDS - 1), dtype=jnp.float32),
        extreme_pitch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        alive_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_alive_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        visible_enemy_streak=jnp.zeros((episodes_per_map, num_agents), dtype=jnp.int32),
        aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_visible_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_reload_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        stuck_walk_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        walk_cmd_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_order_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_fire_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        loaded_reload_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_pitch_hist=jnp.zeros((episodes_per_map, _PITCH_HIST_BINS), dtype=jnp.int32),
        crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_speed_hist=jnp.zeros((episodes_per_map, _SPEED_HIST_BINS), dtype=jnp.int32),
        target_route_angle_hist=jnp.zeros((episodes_per_map, _ANGLE_HIST_BINS), dtype=jnp.int32),
        pistol_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        knife_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
    )

    def _body(t: jax.Array, carry: _L2ExamCarry) -> _L2ExamCarry:
        npc_key, act_key, step_key = jax.random.split(jax.random.fold_in(k_scan, t), 3)
        npc_action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)
        ctrl_action, next_l2_h, next_l1_h, next_l0_h, next_orders, next_last_l1, next_dir = _select_l2_exam_ctrl_action(
            carry,
            act_key,
            tables,
            config,
            rules,
            obs_max_ticks=obs_max_ticks,
            controlled_agent=controlled_agent,
            ctrl_mask=ctrl_mask,
            l2_params=l2_params,
            l2_obs_norm=l2_obs_norm,
            l2_meta=l2_meta,
            l1_params=l1_params,
            l1_obs_norm=l1_obs_norm,
            l1_meta=l1_meta,
            l0_params=l0_params,
            l0_obs_norm=l0_obs_norm,
            l0_meta=l0_meta,
            deterministic=deterministic,
            disable_l2_orders=disable_l2_orders,
            min_order_hold_ticks=min_order_hold_ticks,
        )
        action = _merge_controlled_action(
            ctrl_action, npc_action, num_agents, controlled_agent, controlled_mask=ctrl_mask
        )
        next_state, out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
            scripted_viewer_mask=~ctrl_mask,
            skip_obs=True,
        )
        was_ongoing = carry.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)
        died_any = (
            was_ongoing[:, None]
            & carry.state.agents.active_mask
            & carry.state.agents.alive
            & (~next_state.agents.alive)
        )
        tick_deaths_all = jnp.maximum(out.info["deaths"].astype(jnp.int32), died_any.astype(jnp.int32)).astype(
            jnp.float32
        )
        alive_ctrl = was_ongoing[:, None] & ctrl_mask & next_state.agents.alive
        extreme_ctrl = alive_ctrl & (jnp.abs(next_state.agents.pitch) > jnp.float32(_EXTREME_PITCH_DEG))
        tick_alive = jnp.sum(alive_ctrl.astype(jnp.float32), axis=-1)
        tick_extreme = jnp.sum(extreme_ctrl.astype(jnp.float32), axis=-1)
        (
            next_streak,
            tick_aim_yaw,
            tick_aim_pitch,
            tick_aim_vis,
            tick_empty_rel,
            tick_empty,
            tick_no_vis_extreme,
            tick_no_vis_alive,
            tick_fire_aim_yaw,
            tick_fire_aim_pitch,
            tick_fire_aim_ticks,
        ) = _tick_aim_and_reload_diagnostics(
            carry.state,
            next_state,
            action,
            carry.visible_enemy_streak,
            active_ctrl=was_ongoing[:, None] & ctrl_mask,
            alive_ctrl=alive_ctrl,
            min_visible_ticks=min_visible_ticks,
        )
        tick_pistol, tick_knife = _tick_weapon_slot_counts(next_state, alive_ctrl=alive_ctrl)
        tick_stuck, tick_walk_cmd = _tick_stuck_walk_counts(next_state, action, alive_ctrl=alive_ctrl)
        no_vis_alive_ctrl = alive_ctrl & (~_sees_any_enemy(next_state))
        tick_fire, tick_no_vis_fire, tick_loaded_reload, tick_no_vis_pitch_hist = _tick_fire_reload_pitch_diagnostics(
            carry.state, next_state, action, alive_ctrl=alive_ctrl, no_vis_alive_ctrl=no_vis_alive_ctrl
        )
        tick_crouch = jnp.sum(
            (alive_ctrl & (next_state.agents.stance == jnp.int8(STANCE_CROUCH))).astype(jnp.float32),
            axis=-1,
        )
        tick_no_vis_crouch, tick_no_vis_speed_hist = _tick_no_vis_crouch_and_speed(
            next_state, no_vis_alive_ctrl=no_vis_alive_ctrl
        )
        tick_reward, tick_kills, tick_team_kills, tick_deaths, tick_damage = (
            jnp.sum(out.reward.astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(out.info["kills"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(out.info["team_kills"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(tick_deaths_all * ctrl_mask_f, axis=-1) / ctrl_count,
            jnp.sum(out.info["damage_dealt"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count,
        )

        tick_cache_damage = jnp.where(
            was_ongoing,
            jnp.minimum(
                jnp.maximum(out.info["cache_damage"].astype(jnp.float32), jnp.float32(0.0)),
                jnp.maximum(carry.state.objectives.cache_health.astype(jnp.float32), jnp.float32(0.0)),
            ),
            jnp.float32(0.0),
        )
        tick_frags_thrown = jnp.sum(
            jnp.where(
                was_ongoing[:, None] & carry.state.agents.alive & ctrl_mask,
                jnp.maximum(
                    carry.state.agents.frag_stock.astype(jnp.int32) - next_state.agents.frag_stock.astype(jnp.int32),
                    jnp.int32(0),
                ),
                jnp.int32(0),
            ).astype(jnp.float32),
            axis=-1,
        )
        tick_ord_thrown = _tick_ordnance_thrown_by_kind(
            carry.state, next_state, was_ongoing=was_ongoing, ctrl_mask=ctrl_mask
        )
        next_carry = _L2ExamCarry(
            state=next_state,
            l2_hidden=next_l2_h,
            l1_hidden=next_l1_h,
            l0_hidden=next_l0_h,
            active_orders=next_orders,
            last_l1_action=next_last_l1,
            active_directive=next_dir,
            total_reward=carry.total_reward + tick_reward,
            kills=carry.kills + tick_kills,
            team_kills=carry.team_kills + tick_team_kills,
            deaths=carry.deaths + tick_deaths,
            objectives=carry.objectives + out.info["stage_captured"].astype(jnp.float32),
            damage_dealt=carry.damage_dealt + tick_damage,
            cache_damage=carry.cache_damage + tick_cache_damage,
            frags_thrown=carry.frags_thrown + tick_frags_thrown,
            ordnance_thrown=carry.ordnance_thrown + tick_ord_thrown,
            extreme_pitch_ticks=carry.extreme_pitch_ticks + tick_extreme,
            alive_ticks=carry.alive_ticks + tick_alive,
            no_vis_extreme_pitch_ticks=carry.no_vis_extreme_pitch_ticks + tick_no_vis_extreme,
            no_vis_alive_ticks=carry.no_vis_alive_ticks + tick_no_vis_alive,
            visible_enemy_streak=next_streak,
            aim_yaw_error_sum=carry.aim_yaw_error_sum + tick_aim_yaw,
            aim_pitch_error_sum=carry.aim_pitch_error_sum + tick_aim_pitch,
            aim_visible_ticks=carry.aim_visible_ticks + tick_aim_vis,
            empty_mag_reload_ticks=carry.empty_mag_reload_ticks + tick_empty_rel,
            empty_mag_ticks=carry.empty_mag_ticks + tick_empty,
            stuck_walk_ticks=carry.stuck_walk_ticks + tick_stuck,
            walk_cmd_ticks=carry.walk_cmd_ticks + tick_walk_cmd,
            fire_order_ticks=carry.fire_order_ticks + tick_fire,
            no_vis_fire_ticks=carry.no_vis_fire_ticks + tick_no_vis_fire,
            loaded_reload_ticks=carry.loaded_reload_ticks + tick_loaded_reload,
            no_vis_pitch_hist=carry.no_vis_pitch_hist + tick_no_vis_pitch_hist,
            crouch_ticks=carry.crouch_ticks + tick_crouch,
            no_vis_crouch_ticks=carry.no_vis_crouch_ticks + tick_no_vis_crouch,
            no_vis_speed_hist=carry.no_vis_speed_hist + tick_no_vis_speed_hist,
            target_route_angle_hist=carry.target_route_angle_hist
            + _tick_target_route_angle_hist(
                carry.state, next_dir, tables, alive_ctrl=was_ongoing[:, None] & ctrl_mask & carry.state.agents.alive
            ),
            pistol_ticks=carry.pistol_ticks + tick_pistol,
            knife_ticks=carry.knife_ticks + tick_knife,
            fire_aim_yaw_error_sum=carry.fire_aim_yaw_error_sum + tick_fire_aim_yaw,
            fire_aim_pitch_error_sum=carry.fire_aim_pitch_error_sum + tick_fire_aim_pitch,
            fire_aim_ticks=carry.fire_aim_ticks + tick_fire_aim_ticks,
        )
        return next_carry

    final_carry = _chunked_while_loop(
        lambda c: jnp.any(c.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)),
        _body,
        init_carry,
        max_ticks=max_ticks,
        chunk_size=while_chunk_size,
        exact_chunk_multiple=exact_chunk_multiple,
    )
    outcome = final_carry.state.objectives.outcome
    is_att = ctrl_team == jnp.int8(rules.attacking_team)
    is_def = (ctrl_team != jnp.int8(rules.attacking_team)) & (ctrl_team != jnp.int8(TEAM_NONE))
    won = (is_att & (outcome == jnp.int8(OUTCOME_ATTACK_WIN))) | (is_def & (outcome != jnp.int8(OUTCOME_ATTACK_WIN)))
    final_obj_dist = _mean_objective_dist_xy(final_carry.state, tables, ctrl_mask)
    return _ExamBatchOut(
        won=won.astype(jnp.float32),
        total_reward=final_carry.total_reward,
        kills=final_carry.kills,
        team_kills=final_carry.team_kills,
        deaths=final_carry.deaths,
        objectives=final_carry.objectives,
        damage_dealt=final_carry.damage_dealt,
        extreme_pitch_ticks=final_carry.extreme_pitch_ticks,
        alive_ticks=final_carry.alive_ticks,
        no_vis_extreme_pitch_ticks=final_carry.no_vis_extreme_pitch_ticks,
        no_vis_alive_ticks=final_carry.no_vis_alive_ticks,
        aim_yaw_error_sum=final_carry.aim_yaw_error_sum,
        aim_pitch_error_sum=final_carry.aim_pitch_error_sum,
        aim_visible_ticks=final_carry.aim_visible_ticks,
        empty_mag_reload_ticks=final_carry.empty_mag_reload_ticks,
        empty_mag_ticks=final_carry.empty_mag_ticks,
        stuck_walk_ticks=final_carry.stuck_walk_ticks,
        walk_cmd_ticks=final_carry.walk_cmd_ticks,
        directive_progress_u=(init_obj_dist - final_obj_dist).astype(jnp.float32),
        fire_order_ticks=final_carry.fire_order_ticks,
        no_vis_fire_ticks=final_carry.no_vis_fire_ticks,
        loaded_reload_ticks=final_carry.loaded_reload_ticks,
        no_vis_pitch_hist=final_carry.no_vis_pitch_hist,
        crouch_ticks=final_carry.crouch_ticks,
        no_vis_crouch_ticks=final_carry.no_vis_crouch_ticks,
        no_vis_speed_hist=final_carry.no_vis_speed_hist,
        target_route_angle_hist=final_carry.target_route_angle_hist,
        cache_damage=final_carry.cache_damage,
        frags_thrown=final_carry.frags_thrown,
        ordnance_thrown=final_carry.ordnance_thrown,
        pistol_ticks=final_carry.pistol_ticks,
        knife_ticks=final_carry.knife_ticks,
        fire_aim_yaw_error_sum=final_carry.fire_aim_yaw_error_sum,
        fire_aim_pitch_error_sum=final_carry.fire_aim_pitch_error_sum,
        fire_aim_ticks=final_carry.fire_aim_ticks,
    )


def _dispatch_l2_commander_on_map(
    map_spec: MapSpec,
    l2_policy: LoadedCorePolicy,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    l1_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    controlled_agent: int = 0,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    disable_l2_orders: bool = False,
    min_order_hold_ticks: int | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> _ExamBatchOut:
    """Enqueue one Level-2 Team Commander exam rollout asynchronously on device without blocking on D2H."""
    _validate_defender_range(min_defenders, max_defenders)
    _validate_commander_lower_policies(
        map_spec.config.caps,
        controlled_agent=controlled_agent,
        lower_policy=l1_policy,
        l0_policy=l0_policy,
    )
    l2_meta = _extract_policy_meta(l2_policy)
    expected_cmd_obs = commander_obs_dim(map_spec.config.caps)
    if l2_meta.obs_dim != expected_cmd_obs:
        raise ValueError(
            f"Incompatible L2 commander obs_dim={l2_meta.obs_dim}; expected commander_obs_dim={expected_cmd_obs}"
        )
    if l2_meta.action_dim != COMMANDER_ACTION_DIM:
        raise ValueError(f"Incompatible L2 commander action_dim={l2_meta.action_dim}; expected {COMMANDER_ACTION_DIM}")
    if min_order_hold_ticks is None:
        raw_extra = l2_policy.meta.get("extra_meta")
        raw_cfg = l2_policy.meta.get("config")
        raw_hold: Any = None
        if isinstance(raw_extra, Mapping) and "min_order_hold_ticks" in raw_extra:
            raw_hold = raw_extra["min_order_hold_ticks"]
        elif isinstance(raw_cfg, Mapping) and "min_order_hold_ticks" in raw_cfg:
            raw_hold = raw_cfg["min_order_hold_ticks"]
        resolved_hold_ticks = int(raw_hold) if isinstance(raw_hold, int) and not isinstance(raw_hold, bool) else 50
    else:
        resolved_hold_ticks = int(min_order_hold_ticks)
    if resolved_hold_ticks < 0:
        raise ValueError(f"min_order_hold_ticks must be >= 0, got {resolved_hold_ticks}")
    l1_meta = _extract_policy_meta(l1_policy) if l1_policy is not None else None
    l0_meta = _extract_policy_meta(l0_policy) if l0_policy is not None else None
    # Scale round-clock observations against the exam's max_ticks so long full-round exams
    # (e.g. 9000 ticks vs 6000-tick training) do not clamp remaining time to 0.0 mid-round.
    obs_max_ticks = max(1, int(cfg.max_ticks))
    key = jax.random.PRNGKey(int(cfg.seed))
    staged_spec = stage_map_spec_for_device(map_spec, pad_target)
    try:
        return _eval_l2_exam_rollout_jit(
            key,
            staged_spec.tables,
            l2_policy.params,
            l2_policy.obs_norm,
            l1_params=None if l1_policy is None else l1_policy.params,
            l1_obs_norm=None if l1_policy is None else l1_policy.obs_norm,
            l0_params=None if l0_policy is None else l0_policy.params,
            l0_obs_norm=None if l0_policy is None else l0_policy.obs_norm,
            config=staged_spec.config,
            rules=staged_spec.rules,
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=jnp.int32(cfg.max_ticks),
            obs_max_ticks=jnp.int32(obs_max_ticks),
            controlled_agent=controlled_agent,
            min_defenders=min_defenders,
            max_defenders=max_defenders,
            deterministic=cfg.deterministic,
            disable_l2_orders=jnp.bool_(disable_l2_orders),
            min_order_hold_ticks=resolved_hold_ticks,
            l2_meta=l2_meta,
            l1_meta=l1_meta,
            l0_meta=l0_meta,
            exact_chunk_multiple=(int(cfg.max_ticks) % _EXAM_WHILE_CHUNK_SIZE == 0),
        )
    finally:
        del staged_spec


def evaluate_level2_commander_on_map(
    map_spec: MapSpec,
    l2_policy: LoadedCorePolicy,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    l1_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    controlled_agent: int = 0,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    disable_l2_orders: bool = False,
    min_order_hold_ticks: int | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> CoreExamMetrics:
    """Evaluate a Level-2 Team Commander policy over the full L2 -> (L1 ->) L0 stack on one ``MapSpec``."""
    batch_out = _dispatch_l2_commander_on_map(
        map_spec,
        l2_policy,
        cfg=cfg,
        l1_policy=l1_policy,
        l0_policy=l0_policy,
        controlled_agent=controlled_agent,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        disable_l2_orders=disable_l2_orders,
        min_order_hold_ticks=min_order_hold_ticks,
        pad_target=pad_target,
    )
    return _metrics_from_batch_out(batch_out, cfg.episodes_per_map)


_POLICY_DIGEST_CACHE_MAX_SIZE: Final[int] = 16
_POLICY_DIGEST_CACHE: OrderedDict[int, tuple[LoadedCorePolicy, bytes, str]] = OrderedDict()


def _hash_policy_for_cache(policy: LoadedCorePolicy | None) -> str | None:
    """Compute a deterministic SHA-256 digest of a resolved :class:`LoadedCorePolicy`.

    Memoized by object identity (bounded LRU) so repeated cache key lookups for frozen
    ``l0_policy`` / ``l1_policy`` skip redundant D2H ``jax.device_get`` transfers.
    """
    if policy is None:
        return None
    meta_bytes = json.dumps(policy.meta, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    cache_id = id(policy)
    cached = _POLICY_DIGEST_CACHE.get(cache_id)
    if cached is not None and cached[0] is policy and cached[1] == meta_bytes:
        _POLICY_DIGEST_CACHE.move_to_end(cache_id)
        return cached[2]

    hasher = hashlib.sha256()
    hasher.update(meta_bytes)
    host_params, host_obs_norm = jax.device_get((policy.params, policy.obs_norm))
    for label, tree in (("params", host_params), ("obs_norm", host_obs_norm)):
        hasher.update(label.encode("utf-8"))
        for path, leaf in jax.tree_util.tree_leaves_with_path(tree):
            hasher.update(jax.tree_util.keystr(path).encode("utf-8"))
            if isinstance(leaf, (jax.Array, np.ndarray)):
                arr = np.ascontiguousarray(np.asarray(leaf))
                hasher.update(f"{arr.dtype}:{arr.shape}".encode())
                hasher.update(memoryview(arr))
            else:
                hasher.update(repr(leaf).encode("utf-8"))
    digest = hasher.hexdigest()
    _POLICY_DIGEST_CACHE[cache_id] = (policy, meta_bytes, digest)
    _POLICY_DIGEST_CACHE.move_to_end(cache_id)
    while len(_POLICY_DIGEST_CACHE) > _POLICY_DIGEST_CACHE_MAX_SIZE:
        _POLICY_DIGEST_CACHE.popitem(last=False)
    return digest


def _hash_map_spec_for_cache(spec: MapSpec) -> dict[str, Any]:
    """Build a deterministic JSON-serializable descriptor for ``spec`` geometry, config, and rules."""
    if spec.source_digest is not None:
        map_digest = spec.source_digest
    else:
        hasher = hashlib.sha256()
        hasher.update(spec.map_name.encode("utf-8"))
        for path, leaf in jax.tree_util.tree_leaves_with_path(spec.tables._replace(nav_progress_scale=None)):
            hasher.update(jax.tree_util.keystr(path).encode("utf-8"))
            if isinstance(leaf, (jax.Array, np.ndarray)):
                arr = np.ascontiguousarray(np.asarray(jax.device_get(leaf)))
                hasher.update(f"{arr.dtype}:{arr.shape}".encode())
                hasher.update(memoryview(arr))
            else:
                hasher.update(repr(leaf).encode("utf-8"))
        map_digest = hasher.hexdigest()
    return {
        "map_name": spec.map_name,
        "map_digest": map_digest,
        "config": asdict(spec.config),
        "rules": asdict(spec.rules),
    }


class L2NoOrderBaselineCache:
    """In-memory and optional on-disk cache for ``disable_l2_orders=True`` L2 exam baselines.

    When ``disable_l2_orders=True``, ``l2_policy`` is ignored and the rollout depends only on
    frozen ``l1_policy``, frozen ``l0_policy``, ``map_specs`` (geometry, config, rules),
    ``cfg`` (episodes, max_ticks, seed, deterministic), ``controlled_agent``, and defender bounds.
    Caching the aggregated :class:`CoreExamMetrics` in memory and optionally on disk avoids
    re-running the 4-map no-order baseline across training passes and subsequent runs.
    """

    def __init__(self, cache_path: Path | None = None) -> None:
        self._cache_path = cache_path
        self._memory: dict[str, CoreExamMetrics] = {}
        self._disk_raw: dict[str, dict[str, Any]] = {}
        if cache_path is not None and cache_path.is_file():
            try:
                loaded = json.loads(cache_path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    self._disk_raw = {str(k): v for k, v in loaded.items() if isinstance(v, dict)}
            except (OSError, json.JSONDecodeError):
                self._disk_raw = {}

    @staticmethod
    def make_key(
        map_specs: Sequence[MapSpec],
        *,
        cfg: CoreExamConfig,
        l1_policy: LoadedCorePolicy | None,
        l0_policy: LoadedCorePolicy | None,
        controlled_agent: int = 0,
        min_defenders: int | None = None,
        max_defenders: int | None = None,
    ) -> str:
        """Build a stable SHA-256 key for the no-order L2 exam baseline."""
        payload: dict[str, Any] = {
            "kind": "l2_no_order_baseline",
            "schema_version": 1,
            "l1_digest": _hash_policy_for_cache(l1_policy),
            "l0_digest": _hash_policy_for_cache(l0_policy),
            "maps": [_hash_map_spec_for_cache(spec) for spec in map_specs],
            "episodes_per_map": int(cfg.episodes_per_map),
            "max_ticks": int(cfg.max_ticks),
            "seed": int(cfg.seed),
            "deterministic": bool(cfg.deterministic),
            "controlled_agent": int(controlled_agent),
            "min_defenders": None if min_defenders is None else int(min_defenders),
            "max_defenders": None if max_defenders is None else int(max_defenders),
        }
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def get(self, key: str) -> CoreExamMetrics | None:
        """Look up a cached no-order :class:`CoreExamMetrics` in memory or on disk."""
        cached = self._memory.get(key)
        if cached is not None:
            return cached
        raw = self._disk_raw.get(key)
        if raw is None:
            return None
        valid_fields = {f.name for f in fields(CoreExamMetrics)}
        try:
            metrics = CoreExamMetrics(**{k: v for k, v in raw.items() if k in valid_fields})
        except (TypeError, ValueError):
            return None
        self._memory[key] = metrics
        return metrics

    def put(self, key: str, metrics: CoreExamMetrics) -> None:
        """Store a computed no-order :class:`CoreExamMetrics` in memory and persist to disk if configured."""
        self._memory[key] = metrics
        if self._cache_path is not None:
            self._disk_raw[key] = asdict(metrics)
            self._cache_path.parent.mkdir(parents=True, exist_ok=True)
            write_text_atomic(self._cache_path, json.dumps(self._disk_raw, indent=2, sort_keys=True) + "\n")

    def get_or_compute(
        self,
        map_specs: Sequence[MapSpec],
        *,
        cfg: CoreExamConfig,
        l1_policy: LoadedCorePolicy | None,
        l0_policy: LoadedCorePolicy | None,
        compute_fn: Callable[[], CoreExamMetrics],
        controlled_agent: int = 0,
        min_defenders: int | None = None,
        max_defenders: int | None = None,
    ) -> CoreExamMetrics:
        """Return cached no-order baseline metrics or compute, store, and return them."""
        key = self.make_key(
            map_specs,
            cfg=cfg,
            l1_policy=l1_policy,
            l0_policy=l0_policy,
            controlled_agent=controlled_agent,
            min_defenders=min_defenders,
            max_defenders=max_defenders,
        )
        cached = self.get(key)
        if cached is not None:
            return cached
        computed = compute_fn()
        self.put(key, computed)
        return computed


def evaluate_level2_commander_exam(
    l2_policy: LoadedCorePolicy | Path,
    map_specs: Sequence[MapSpec],
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    l1_policy: LoadedCorePolicy | Path | None = None,
    l0_policy: LoadedCorePolicy | Path | None = None,
    controlled_agent: int = 0,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    include_no_order_comparison: bool = True,
    min_order_hold_ticks: int | None = None,
    no_order_baseline_cache: L2NoOrderBaselineCache | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> CoreExamMetrics:
    """Run a pure-JAX held-out Level-2 Team Commander exam across ``map_specs`` and aggregate metrics.

    When ``include_no_order_comparison=True``, also runs the exact same seeds, map specs,
    defender bounds, and tick cap with L2 orders disabled (``has_order=False``) and populates
    ``no_order_win_rate``, ``no_order_objectives_per_round``, ``order_win_rate_delta``, and
    ``order_obj_delta``. When ``no_order_baseline_cache`` is supplied, the no-order baseline
    is computed once per unique ``(l1_policy, l0_policy, map_specs, cfg, defender bounds)``
    and reused in memory across subsequent passes.
    """
    if len(map_specs) == 0:
        raise ValueError("map_specs must be non-empty")
    resolved_l2 = load_core_policy(l2_policy) if isinstance(l2_policy, Path) else l2_policy
    resolved_l1 = load_core_policy(l1_policy) if isinstance(l1_policy, Path) else l1_policy
    resolved_l0 = load_core_policy(l0_policy) if isinstance(l0_policy, Path) else l0_policy

    resolved_pad_target = (
        pad_target
        if pad_target is not None
        else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
    )
    map_cfgs = [
        CoreExamConfig(
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=cfg.max_ticks,
            seed=cfg.seed + idx,
            pass_win_margin=cfg.pass_win_margin,
            pass_reward_margin=cfg.pass_reward_margin,
            min_kill_margin=cfg.min_kill_margin,
            min_objective_margin=cfg.min_objective_margin,
            deterministic=cfg.deterministic,
        )
        for idx in range(len(map_specs))
    ]

    no_order_cache_key: str | None = None
    cached_no_order: CoreExamMetrics | None = None
    if include_no_order_comparison and no_order_baseline_cache is not None:
        no_order_cache_key = no_order_baseline_cache.make_key(
            map_specs,
            cfg=cfg,
            l1_policy=resolved_l1,
            l0_policy=resolved_l0,
            controlled_agent=controlled_agent,
            min_defenders=min_defenders,
            max_defenders=max_defenders,
        )
        cached_no_order = no_order_baseline_cache.get(no_order_cache_key)

    order_device_outs = [
        _dispatch_l2_commander_on_map(
            map_spec,
            resolved_l2,
            cfg=map_cfg,
            l1_policy=resolved_l1,
            l0_policy=resolved_l0,
            controlled_agent=controlled_agent,
            min_defenders=min_defenders,
            max_defenders=max_defenders,
            disable_l2_orders=False,
            min_order_hold_ticks=min_order_hold_ticks,
            pad_target=resolved_pad_target,
        )
        for map_spec, map_cfg in zip(map_specs, map_cfgs, strict=True)
    ]

    if not include_no_order_comparison:
        order_host_outs: list[_ExamBatchOut] = jax.device_get(order_device_outs)
        per_map = [_metrics_from_batch_out(host_out, cfg.episodes_per_map) for host_out in order_host_outs]
        return _aggregate_exam_metrics(per_map)

    if cached_no_order is not None:
        order_host_outs = jax.device_get(order_device_outs)
        agg = _aggregate_exam_metrics(
            [_metrics_from_batch_out(host_out, cfg.episodes_per_map) for host_out in order_host_outs]
        )
        no_order_agg = cached_no_order
    else:
        no_order_device_outs = [
            _dispatch_l2_commander_on_map(
                map_spec,
                resolved_l2,
                cfg=map_cfg,
                l1_policy=resolved_l1,
                l0_policy=resolved_l0,
                controlled_agent=controlled_agent,
                min_defenders=min_defenders,
                max_defenders=max_defenders,
                disable_l2_orders=True,
                min_order_hold_ticks=min_order_hold_ticks,
                pad_target=resolved_pad_target,
            )
            for map_spec, map_cfg in zip(map_specs, map_cfgs, strict=True)
        ]
        order_host_outs, no_order_host_outs = jax.device_get((order_device_outs, no_order_device_outs))
        agg = _aggregate_exam_metrics(
            [_metrics_from_batch_out(host_out, cfg.episodes_per_map) for host_out in order_host_outs]
        )
        no_order_agg = _aggregate_exam_metrics(
            [_metrics_from_batch_out(host_out, cfg.episodes_per_map) for host_out in no_order_host_outs]
        )
        if no_order_baseline_cache is not None and no_order_cache_key is not None:
            no_order_baseline_cache.put(no_order_cache_key, no_order_agg)

    return replace(
        agg,
        no_order_win_rate=float(no_order_agg.win_rate),
        no_order_objectives_per_round=float(no_order_agg.objectives_per_round),
        order_win_rate_delta=float(agg.win_rate - no_order_agg.win_rate),
        order_obj_delta=float(agg.objectives_per_round - no_order_agg.objectives_per_round),
    )


@dataclass(frozen=True, slots=True)
class L1ObedienceMetrics:
    """Aggregated L1 obedience metrics to synthetic L2 :class:`BotOrder` commands."""

    l2_order_target_angle_deg: float
    l2_order_hold_within_200u_frac: float
    l2_order_leave_progress_u: float
    episodes: int
    move_take_samples: int = 0
    hold_alive_ticks: int = 0
    leave_windows: int = 0


class _L1ObedienceCarry(NamedTuple):
    """Pure-JAX ``jax.lax.scan`` carry for a batched L1 obedience exam rollout."""

    state: SimState
    l1_hidden: jax.Array  # float32[B, A, H_l1]
    l0_hidden: jax.Array  # float32[B, A, H_l0]
    active_orders: BotOrder
    last_l1_action: jax.Array  # float32[B, A, D_l1]
    active_directive: L1Directive
    target_angle_hist: jax.Array  # int32[B, 181]
    hold_within_ticks: jax.Array  # float32[B]
    hold_alive_ticks: jax.Array  # float32[B]
    leave_progress_u: jax.Array  # float32[B]
    leave_windows: jax.Array  # float32[B]


class _L1ObedienceBatchOut(NamedTuple):
    """Per-lane raw rollout summaries returned by :func:`_eval_l1_obedience_rollout_jit`."""

    target_angle_hist: jax.Array  # int32[B, 181]
    hold_within_ticks: jax.Array  # float32[B]
    hold_alive_ticks: jax.Array  # float32[B]
    leave_progress_u: jax.Array  # float32[B]
    leave_windows: jax.Array  # float32[B]


def _sample_balanced_exam_l2_orders(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
) -> BotOrder:
    """Sample balanced synthetic L2 :class:`BotOrder`s covering MOVE, TAKE, HOLD, and LEAVE equally."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    shape = (batch_size, num_agents)
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    k_shift, k_nav, k_hold, k_urg, k_util = jax.random.split(key, 5)

    shift = jax.random.randint(k_shift, (), 0, 4, dtype=jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    a_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    goal_kind = ((b_idx + a_idx + shift) % jnp.int32(4)).astype(jnp.int8)

    obj_xy, nav_xy = _resolve_synth_objective_and_nav_xy(k_nav, state, tables)
    hold_offset = jax.random.uniform(
        k_hold, (batch_size, num_agents, 2), dtype=jnp.float32, minval=-192.0, maxval=192.0
    )
    hold_xy = pos_xy + hold_offset
    is_move = goal_kind == jnp.int8(GOAL_MOVE)
    is_hold = goal_kind == jnp.int8(GOAL_HOLD)
    target_xy = jnp.where(
        is_move[..., None],
        nav_xy,
        jnp.where(is_hold[..., None], hold_xy, obj_xy),
    ).astype(jnp.float32)
    urgency = jax.random.uniform(k_urg, shape, dtype=jnp.float32, minval=0.3, maxval=1.0)
    utility_intent = jax.random.uniform(k_util, shape, dtype=jnp.float32) < jnp.float32(0.15)
    return BotOrder(
        goal_kind=goal_kind,
        target_xy=target_xy,
        urgency=urgency,
        utility_intent=utility_intent,
        has_order=jnp.ones((batch_size,), dtype=jnp.bool_),
    )


def _build_ctrl_obs_flat(
    state: SimState,
    config: SimConfig,
    tables: SimStaticTables,
    *,
    obs_max_ticks: int | jax.Array,
    controlled_agent: int,
    control_full_team: bool,
    l0_only: bool = False,
) -> tuple[jax.Array, int, int, int, bool]:
    """Build flattened observations for the controlled slice, using ``build_obs_single`` when single-agent."""
    batch_size = int(state.tick.shape[0])
    num_agents = config.caps.agents
    if control_full_team:
        ctrl_start, ctrl_end = _half_team_ctrl_slice(num_agents, controlled_agent)
        num_ctrl = ctrl_end - ctrl_start
        use_slice = (ctrl_start != 0) or (ctrl_end != num_agents)
        obs_flat = build_obs_agents(
            state,
            config,
            start_agent=ctrl_start,
            stop_agent=ctrl_end,
            max_ticks=obs_max_ticks,
            tables=tables,
            l0_only=l0_only,
        ).reshape(batch_size * num_ctrl, -1)
        return obs_flat, ctrl_start, ctrl_end, num_ctrl, use_slice
    obs_flat = build_obs_single(
        state, config, agent_idx=controlled_agent, max_ticks=obs_max_ticks, tables=tables, l0_only=l0_only
    )
    return obs_flat, controlled_agent, controlled_agent + 1, 1, num_agents != 1


def _l1_obedience_select_action(
    carry: _L1ObedienceCarry,
    k_l1: PRNGKey,
    k_l0: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    obs_max_ticks: int | jax.Array,
    l1_params: ActorCriticParams,
    l1_obs_norm: RunningStats,
    l1_meta: _PolicyStaticMeta,
    l0_params: ActorCriticParams | None,
    l0_obs_norm: RunningStats | None,
    l0_meta: _PolicyStaticMeta | None,
    deterministic: bool,
    controlled_agent: int = 0,
    control_full_team: bool = True,
) -> tuple[SimAction, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Run one tick of L1 (+ optional L0) forward inference conditioned on ``carry.active_orders``."""
    episodes_per_map = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    if control_full_team:
        ctrl_start, ctrl_end = _half_team_ctrl_slice(num_agents, controlled_agent)
        num_ctrl = ctrl_end - ctrl_start
        use_slice = (ctrl_start != 0) or (ctrl_end != num_agents)
    else:
        ctrl_start, ctrl_end, num_ctrl, use_slice = controlled_agent, controlled_agent + 1, 1, num_agents != 1

    done_b = carry.state.objectives.outcome != jnp.int8(OUTCOME_ONGOING)
    is_ongoing = ~done_b
    done_flat = jnp.broadcast_to(done_b[:, None], (episodes_per_map, num_ctrl)).reshape(episodes_per_map * num_ctrl)
    ord_mask_flat = _slice_ctrl_agents(
        ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world),
        ctrl_start,
        ctrl_end,
        use_slice=use_slice,
    ).reshape(episodes_per_map * num_ctrl, -1)
    l1_h_ctrl = _slice_ctrl_agents(carry.l1_hidden, ctrl_start, ctrl_end, use_slice=use_slice)
    prev_last_l1 = _slice_ctrl_agents(carry.last_l1_action, ctrl_start, ctrl_end, use_slice=use_slice)
    l1_stride = max(1, l1_meta.decision_stride)

    def _eval_l1_net(obs_in: jax.Array) -> tuple[jax.Array, jax.Array]:
        l1_mask_flat = (
            _slice_ctrl_agents(
                l1_utility_action_mask(carry.state.agents, carry.state.pickups, carry.state.world),
                ctrl_start,
                ctrl_end,
                use_slice=use_slice,
            ).reshape(episodes_per_map * num_ctrl, -1)
            if l1_meta.action_dim == L1_ACTION_DIM
            else ord_mask_flat
        )
        l2_order_obs = _slice_ctrl_agents(
            project_l2_order_obs(carry.active_orders, carry.state.agents),
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        ).reshape(episodes_per_map * num_ctrl, -1)
        l1_cat_masks = _flat_ord_cat_masks(l1_meta, ord_mask_flat, l1_mask=l1_mask_flat)
        cand_l1_flat, cand_l1_h_flat = _eval_policy_step(
            l1_params,
            l1_obs_norm,
            obs_in,
            l1_h_ctrl.reshape(episodes_per_map * num_ctrl, -1),
            done_b=done_flat,
            p_meta=l1_meta,
            suffix_b=l2_order_obs,
            require_suffix=True,
            deterministic=deterministic,
            key=k_l1,
            categorical_masks=l1_cat_masks,
        )
        return (
            cand_l1_flat.reshape(episodes_per_map, num_ctrl, int(cand_l1_flat.shape[-1])),
            cand_l1_h_flat.reshape(episodes_per_map, num_ctrl, -1),
        )

    def _build_obed_obs(l0_only: bool) -> jax.Array:
        return _build_ctrl_obs_flat(
            carry.state,
            config,
            tables,
            obs_max_ticks=obs_max_ticks,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
            l0_only=l0_only,
        )[0]

    has_l0 = l0_params is not None and l0_obs_norm is not None and l0_meta is not None
    can_l0_only = has_l0 and l0_meta is not None and _can_use_l0_only_obs(l0_meta, None, config.caps)
    l1_act_ctrl, next_l1_h_ctrl, next_dir, l0_obs_flat = _eval_strided_l1_with_l0_obs(
        tick=carry.state.tick,
        is_ongoing=is_ongoing,
        stride=l1_stride,
        prev_act=prev_last_l1,
        prev_h=l1_h_ctrl,
        prev_dir=carry.active_directive,
        agents=carry.state.agents,
        num_agents=num_agents,
        ctrl_start=ctrl_start,
        ctrl_end=ctrl_end,
        use_slice=use_slice,
        can_l0_only=can_l0_only,
        l0_dim=l0_obs_dim(config.caps),
        build_obs_fn=_build_obed_obs,
        eval_l1_fn=_eval_l1_net,
    )
    next_l1_h = _scatter_ctrl_agents(carry.l1_hidden, next_l1_h_ctrl, ctrl_start, ctrl_end, use_slice=use_slice)
    l1_act = _scatter_ctrl_agents(carry.last_l1_action, l1_act_ctrl, ctrl_start, ctrl_end, use_slice=use_slice)

    if l0_params is not None and l0_obs_norm is not None and l0_meta is not None:
        dir_obs_flat = _slice_ctrl_agents(
            project_l1_directive_obs(next_dir, carry.state.agents),
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        ).reshape(episodes_per_map * num_ctrl, -1)
        l0_cat_masks = _flat_ord_cat_masks(l0_meta, ord_mask_flat)
        l0_h_ctrl = _slice_ctrl_agents(carry.l0_hidden, ctrl_start, ctrl_end, use_slice=use_slice)
        l0_flat, next_l0_h_flat = _eval_policy_step(
            l0_params,
            l0_obs_norm,
            l0_obs_flat,
            l0_h_ctrl.reshape(episodes_per_map * num_ctrl, -1),
            done_b=done_flat,
            p_meta=l0_meta,
            suffix_b=dir_obs_flat,
            deterministic=deterministic,
            key=k_l0,
            categorical_masks=l0_cat_masks,
        )
        next_l0_h = _scatter_ctrl_agents(
            carry.l0_hidden,
            next_l0_h_flat.reshape(episodes_per_map, num_ctrl, -1),
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        )
        flat_ctrl = _pad_ctrl_agents(
            _pad_legacy_flat_action(l0_flat).reshape(episodes_per_map, num_ctrl, -1),
            num_agents,
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        )
    else:
        next_l0_h = carry.l0_hidden
        flat_ctrl = _pad_ctrl_agents(
            _pad_legacy_flat_action(l1_act_ctrl),
            num_agents,
            ctrl_start,
            ctrl_end,
            use_slice=use_slice,
        )

    leaf_meta = l0_meta if l0_params is not None else l1_meta
    act_ver = _resolve_action_layout_version(leaf_meta, flat_dim=int(flat_ctrl.shape[-1]))
    use_l1_util = l0_params is not None and act_ver >= LEGACY_V3_ACTION_LAYOUT_VERSION
    ctrl_action = _decode_per_agent_flat_actions(
        flat_ctrl,
        ordered_utility_kind=(
            latch_ordered_utility_kind(next_dir.utility_kind, carry.state.agents.cooking_kind) if use_l1_util else None
        ),
        detonate_c4=(next_dir.utility_kind == jnp.int8(ORD_DETONATE_C4)) if use_l1_util else None,
        action_layout_version=act_ver,
    )
    if carry.state.gear is None:
        ctrl_action = ctrl_action._replace(gear_toggles=None)
    return ctrl_action, next_l1_h, next_l0_h, l1_act, next_dir


def _l1_obedience_tick_metrics(
    prev_state: SimState,
    next_state: SimState,
    orders: BotOrder,
    next_dir: L1Directive,
    ctrl_mask: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(angle_hist[B, 181], hold_within[B], hold_alive[B], leave_prog[B])`` for one tick."""
    was_ongoing = prev_state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)
    prev_alive_ctrl = was_ongoing[:, None] & ctrl_mask & prev_state.agents.alive
    next_alive_ctrl = was_ongoing[:, None] & ctrl_mask & next_state.agents.alive
    has_order = orders.has_order[:, None]
    gk = orders.goal_kind

    prev_xy = prev_state.agents.pos[..., :2].astype(jnp.float32)
    next_xy = next_state.agents.pos[..., :2].astype(jnp.float32)
    l1_vec = next_dir.target_xy.astype(jnp.float32) - prev_xy
    l2_vec = orders.target_xy.astype(jnp.float32) - prev_xy
    l1_dist = jnp.hypot(l1_vec[..., 0], l1_vec[..., 1])
    l2_dist = jnp.hypot(l2_vec[..., 0], l2_vec[..., 1])
    dot = l1_vec[..., 0] * l2_vec[..., 0] + l1_vec[..., 1] * l2_vec[..., 1]
    cos_ang = jnp.clip(
        dot / jnp.maximum(l1_dist * l2_dist, jnp.float32(1e-6)),
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    angle_deg = jnp.rad2deg(jnp.arccos(cos_ang)).astype(jnp.float32)
    is_move_take = (gk == jnp.int8(GOAL_MOVE)) | (gk == jnp.int8(GOAL_TAKE))
    angle_valid = (
        prev_alive_ctrl
        & has_order
        & is_move_take
        & next_dir.has_directive.astype(jnp.bool_)
        & (l1_dist >= jnp.float32(1.0))
        & (l2_dist >= jnp.float32(1.0))
    )
    tick_angle_hist = _angle_hist_increment(angle_deg, angle_valid)

    hold_alive = next_alive_ctrl & has_order & (gk == jnp.int8(GOAL_HOLD))
    next_order_dist = jnp.hypot(
        next_xy[..., 0] - orders.target_xy[..., 0],
        next_xy[..., 1] - orders.target_xy[..., 1],
    )
    tick_hold_within = jnp.sum((hold_alive & (next_order_dist <= jnp.float32(200.0))).astype(jnp.float32), axis=-1)
    tick_hold_alive = jnp.sum(hold_alive.astype(jnp.float32), axis=-1)

    leave_alive = prev_alive_ctrl & next_alive_ctrl & has_order & (gk == jnp.int8(GOAL_LEAVE))
    prev_order_dist = jnp.hypot(
        prev_xy[..., 0] - orders.target_xy[..., 0],
        prev_xy[..., 1] - orders.target_xy[..., 1],
    )
    tick_leave_prog = jnp.sum(
        jnp.where(leave_alive, next_order_dist - prev_order_dist, jnp.float32(0.0)),
        axis=-1,
    )
    return tick_angle_hist, tick_hold_within, tick_hold_alive, tick_leave_prog


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "episodes_per_map",
        "controlled_agent",
        "control_full_team",
        "deterministic",
        "l1_meta",
        "l0_meta",
        "while_chunk_size",
        "exact_chunk_multiple",
    ),
)
def _eval_l1_obedience_rollout_jit(
    key: PRNGKey,
    tables: SimStaticTables,
    l1_params: ActorCriticParams,
    l1_obs_norm: RunningStats,
    *,
    l0_params: ActorCriticParams | None,
    l0_obs_norm: RunningStats | None,
    config: SimConfig,
    rules: ObjectiveRules,
    episodes_per_map: int,
    max_ticks: jax.Array,
    obs_max_ticks: jax.Array,
    order_renew_ticks: jax.Array,
    controlled_agent: int,
    control_full_team: bool,
    deterministic: bool,
    l1_meta: _PolicyStaticMeta,
    l0_meta: _PolicyStaticMeta | None,
    while_chunk_size: int = _EXAM_WHILE_CHUNK_SIZE,
    exact_chunk_multiple: bool = False,
) -> _L1ObedienceBatchOut:
    """Module-level compiled L1 obedience rollout against synthetic L2 ``BotOrder``s (zero nested ``jax.jit``)."""
    l1_params = _prepare_eval_params(l1_params)
    l0_params = _prepare_eval_params_opt(l0_params)
    k_reset, k_ord0, k_scan = jax.random.split(key, 3)
    num_agents = config.caps.agents
    obed_agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    obed_half = num_agents // 2
    obed_ctrl_row = (
        (
            obed_agent_idx < jnp.int32(obed_half)
            if controlled_agent < obed_half
            else obed_agent_idx >= jnp.int32(obed_half)
        )
        if control_full_team
        else (obed_agent_idx == jnp.int32(controlled_agent))
    )
    obed_reset_scripted = jnp.broadcast_to((~obed_ctrl_row)[None, :], (episodes_per_map, num_agents))
    init_state, _ = sim_reset(
        k_reset,
        tables,
        config,
        batch_size=episodes_per_map,
        rules=rules,
        skip_obs=True,
        scripted_viewer_mask=obed_reset_scripted,
    )
    ctrl_mask = _team_control_mask(init_state, controlled_agent=controlled_agent, control_full_team=control_full_team)
    init_orders = _sample_balanced_exam_l2_orders(k_ord0, init_state, tables)
    l0_h_dim = 1 if l0_meta is None else l0_meta.hidden_dim
    l1_act_dim = min(l1_meta.action_dim, FLAT_ACTION_DIM)
    init_leave_win = jnp.sum(
        (ctrl_mask & init_state.agents.alive & (init_orders.goal_kind == jnp.int8(GOAL_LEAVE))).astype(jnp.float32),
        axis=-1,
    )

    init_carry = _L1ObedienceCarry(
        state=init_state,
        l1_hidden=jnp.zeros((episodes_per_map, num_agents, l1_meta.hidden_dim), dtype=jnp.float32),
        l0_hidden=jnp.zeros((episodes_per_map, num_agents, l0_h_dim), dtype=jnp.float32),
        active_orders=init_orders,
        last_l1_action=jnp.zeros((episodes_per_map, num_agents, l1_act_dim), dtype=jnp.float32),
        active_directive=empty_l1_directive(episodes_per_map, num_agents),
        target_angle_hist=jnp.zeros((episodes_per_map, _ANGLE_HIST_BINS), dtype=jnp.int32),
        hold_within_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        hold_alive_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        leave_progress_u=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        leave_windows=init_leave_win,
    )

    def _body(t: jax.Array, carry: _L1ObedienceCarry) -> _L1ObedienceCarry:
        tick_key = jax.random.fold_in(k_scan, t)
        npc_key, k_l1, k_l0, step_key, renew_key = jax.random.split(tick_key, 5)
        npc_action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)
        ctrl_action, next_l1_h, next_l0_h, l1_act, next_dir = _l1_obedience_select_action(
            carry,
            k_l1,
            k_l0,
            tables,
            config,
            obs_max_ticks=obs_max_ticks,
            l1_params=l1_params,
            l1_obs_norm=l1_obs_norm,
            l1_meta=l1_meta,
            l0_params=l0_params,
            l0_obs_norm=l0_obs_norm,
            l0_meta=l0_meta,
            deterministic=deterministic,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
        )
        action = _merge_controlled_action(
            ctrl_action, npc_action, num_agents, controlled_agent, controlled_mask=ctrl_mask
        )
        next_state, _out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
            scripted_viewer_mask=~ctrl_mask,
            skip_obs=True,
        )
        tick_angle_hist, tick_hold_within, tick_hold_alive, tick_leave_prog = _l1_obedience_tick_metrics(
            carry.state, next_state, carry.active_orders, next_dir, ctrl_mask
        )
        renew_ticks = jnp.asarray(order_renew_ticks, dtype=jnp.int32)
        safe_renew_ticks = jnp.maximum(renew_ticks, jnp.int32(1))
        renew = (
            (renew_ticks > jnp.int32(0))
            & (next_state.objectives.outcome == jnp.int8(OUTCOME_ONGOING))
            & (next_state.tick > jnp.int32(0))
            & ((next_state.tick % safe_renew_ticks) == jnp.int32(0))
        )

        def _do_renew(_: None) -> tuple[BotOrder, jax.Array]:
            fresh_orders = _sample_balanced_exam_l2_orders(renew_key, next_state, tables)
            updated_orders = _select_lane_mask(renew, fresh_orders, carry.active_orders)
            added = jnp.where(
                renew,
                jnp.sum(
                    (ctrl_mask & next_state.agents.alive & (fresh_orders.goal_kind == jnp.int8(GOAL_LEAVE))).astype(
                        jnp.float32
                    ),
                    axis=-1,
                ),
                jnp.float32(0.0),
            )
            return updated_orders, added

        def _skip_renew(_: None) -> tuple[BotOrder, jax.Array]:
            return carry.active_orders, jnp.zeros((episodes_per_map,), dtype=jnp.float32)

        next_orders, added_leave_win = jax.lax.cond(jnp.any(renew), _do_renew, _skip_renew, operand=None)

        next_carry = _L1ObedienceCarry(
            state=next_state,
            l1_hidden=next_l1_h,
            l0_hidden=next_l0_h,
            active_orders=next_orders,
            last_l1_action=l1_act,
            active_directive=next_dir,
            target_angle_hist=carry.target_angle_hist + tick_angle_hist,
            hold_within_ticks=carry.hold_within_ticks + tick_hold_within,
            hold_alive_ticks=carry.hold_alive_ticks + tick_hold_alive,
            leave_progress_u=carry.leave_progress_u + tick_leave_prog,
            leave_windows=carry.leave_windows + added_leave_win,
        )
        return next_carry

    final_carry = _chunked_while_loop(
        lambda c: jnp.any(c.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)),
        _body,
        init_carry,
        max_ticks=max_ticks,
        chunk_size=while_chunk_size,
        exact_chunk_multiple=exact_chunk_multiple,
    )
    return _L1ObedienceBatchOut(
        target_angle_hist=final_carry.target_angle_hist,
        hold_within_ticks=final_carry.hold_within_ticks,
        hold_alive_ticks=final_carry.hold_alive_ticks,
        leave_progress_u=final_carry.leave_progress_u,
        leave_windows=final_carry.leave_windows,
    )


def _dispatch_l1_obedience_on_map(
    map_spec: MapSpec,
    l1_policy: LoadedCorePolicy,
    *,
    l0_policy: LoadedCorePolicy | None = None,
    cfg: CoreExamConfig | None = None,
    episodes_per_map: int = 16,
    max_ticks: int = 360,
    order_renew_ticks: int = 120,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    seed: int = 42,
    deterministic: bool = True,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[_L1ObedienceBatchOut, int]:
    """Enqueue one L1 obedience rollout asynchronously on device without blocking on D2H."""
    _validate_controlled_agent(controlled_agent, map_spec.config.caps.agents)
    resolved_ep = cfg.episodes_per_map if cfg is not None else int(episodes_per_map)
    resolved_ticks = cfg.max_ticks if cfg is not None else int(max_ticks)
    resolved_seed = cfg.seed if cfg is not None else int(seed)
    resolved_det = cfg.deterministic if cfg is not None else bool(deterministic)
    l1_meta = _extract_policy_meta(l1_policy)
    l0_meta = _extract_policy_meta(l0_policy) if l0_policy is not None else None
    obs_max_ticks = _resolve_obs_max_ticks(l1_policy, map_spec.rules)
    staged_spec = stage_map_spec_for_device(map_spec, pad_target)
    try:
        batch_out = _eval_l1_obedience_rollout_jit(
            jax.random.PRNGKey(resolved_seed),
            staged_spec.tables,
            l1_policy.params,
            l1_policy.obs_norm,
            l0_params=None if l0_policy is None else l0_policy.params,
            l0_obs_norm=None if l0_policy is None else l0_policy.obs_norm,
            config=staged_spec.config,
            rules=staged_spec.rules,
            episodes_per_map=resolved_ep,
            max_ticks=jnp.int32(resolved_ticks),
            obs_max_ticks=jnp.int32(obs_max_ticks),
            order_renew_ticks=jnp.int32(order_renew_ticks),
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
            deterministic=resolved_det,
            l1_meta=l1_meta,
            l0_meta=l0_meta,
            exact_chunk_multiple=(int(resolved_ticks) % _EXAM_WHILE_CHUNK_SIZE == 0),
        )
        return batch_out, resolved_ep
    finally:
        del staged_spec


def _l1_obedience_metrics_from_host_out(
    host_out: _L1ObedienceBatchOut,
    *,
    episodes: int,
) -> L1ObedienceMetrics:
    """Summarize one host-transferred ``_L1ObedienceBatchOut`` into :class:`L1ObedienceMetrics`."""
    angle_hist = np.asarray(host_out.target_angle_hist, dtype=np.int32)
    hold_within = float(np.sum(np.asarray(host_out.hold_within_ticks, dtype=np.float32)))
    hold_alive = float(np.sum(np.asarray(host_out.hold_alive_ticks, dtype=np.float32)))
    leave_prog = float(np.sum(np.asarray(host_out.leave_progress_u, dtype=np.float32)))
    leave_win = float(np.sum(np.asarray(host_out.leave_windows, dtype=np.float32)))
    return L1ObedienceMetrics(
        l2_order_target_angle_deg=_median_angle_from_hist(angle_hist),
        l2_order_hold_within_200u_frac=hold_within / hold_alive if hold_alive > 0.0 else 0.0,
        l2_order_leave_progress_u=leave_prog / leave_win if leave_win > 0.0 else 0.0,
        episodes=int(episodes),
        move_take_samples=int(np.sum(angle_hist)),
        hold_alive_ticks=round(hold_alive),
        leave_windows=round(leave_win),
    )


def _aggregate_l1_obedience_metrics(per_map: Sequence[L1ObedienceMetrics]) -> L1ObedienceMetrics:
    """Aggregate per-map :class:`L1ObedienceMetrics` across held-out exam maps."""
    total_ep = sum(m.episodes for m in per_map)
    total_mt = sum(m.move_take_samples for m in per_map)
    total_hold = sum(m.hold_alive_ticks for m in per_map)
    total_leave = sum(m.leave_windows for m in per_map)
    angle = sum(m.l2_order_target_angle_deg * m.move_take_samples for m in per_map) / total_mt if total_mt > 0 else 0.0
    hold_frac = (
        sum(m.l2_order_hold_within_200u_frac * m.hold_alive_ticks for m in per_map) / total_hold
        if total_hold > 0
        else 0.0
    )
    leave_prog = (
        sum(m.l2_order_leave_progress_u * m.leave_windows for m in per_map) / total_leave if total_leave > 0 else 0.0
    )
    return L1ObedienceMetrics(
        l2_order_target_angle_deg=float(angle),
        l2_order_hold_within_200u_frac=float(hold_frac),
        l2_order_leave_progress_u=float(leave_prog),
        episodes=int(total_ep),
        move_take_samples=int(total_mt),
        hold_alive_ticks=int(total_hold),
        leave_windows=int(total_leave),
    )


def evaluate_l1_obedience_on_map(
    map_spec: MapSpec,
    l1_policy: LoadedCorePolicy,
    *,
    l0_policy: LoadedCorePolicy | None = None,
    cfg: CoreExamConfig | None = None,
    episodes_per_map: int = 16,
    max_ticks: int = 360,
    order_renew_ticks: int = 120,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    seed: int = 42,
    deterministic: bool = True,
    pad_target: CommonMapPadTarget | None = None,
) -> L1ObedienceMetrics:
    """Evaluate L1 obedience to synthetic L2 ``BotOrder``s on one ``MapSpec``."""
    batch_out, resolved_ep = _dispatch_l1_obedience_on_map(
        map_spec,
        l1_policy,
        l0_policy=l0_policy,
        cfg=cfg,
        episodes_per_map=episodes_per_map,
        max_ticks=max_ticks,
        order_renew_ticks=order_renew_ticks,
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        seed=seed,
        deterministic=deterministic,
        pad_target=pad_target,
    )
    host_out: _L1ObedienceBatchOut = jax.device_get(batch_out)
    return _l1_obedience_metrics_from_host_out(host_out, episodes=resolved_ep)


def evaluate_l1_obedience_exam(
    l1_policy: LoadedCorePolicy | Path,
    map_specs: Sequence[MapSpec],
    *,
    l0_policy: LoadedCorePolicy | Path | None = None,
    episodes_per_map: int = 16,
    max_ticks: int = 360,
    order_renew_ticks: int = 120,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    seed: int = 42,
    deterministic: bool = True,
    pad_target: CommonMapPadTarget | None = None,
) -> L1ObedienceMetrics:
    """Run a deterministic L1 obedience exam across ``map_specs`` and aggregate metrics."""
    if len(map_specs) == 0:
        raise ValueError("map_specs must be non-empty")
    resolved_l1 = load_core_policy(l1_policy) if isinstance(l1_policy, Path) else l1_policy
    resolved_l0 = load_core_policy(l0_policy) if isinstance(l0_policy, Path) else l0_policy
    resolved_pad_target = (
        pad_target
        if pad_target is not None
        else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
    )
    dispatched = [
        _dispatch_l1_obedience_on_map(
            map_spec,
            resolved_l1,
            l0_policy=resolved_l0,
            episodes_per_map=episodes_per_map,
            max_ticks=max_ticks,
            order_renew_ticks=order_renew_ticks,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
            seed=seed + idx,
            deterministic=deterministic,
            pad_target=resolved_pad_target,
        )
        for idx, map_spec in enumerate(map_specs)
    ]
    host_outs: list[_L1ObedienceBatchOut] = jax.device_get([batch_out for batch_out, _ in dispatched])
    per_map = [
        _l1_obedience_metrics_from_host_out(host_out, episodes=ep)
        for host_out, (_, ep) in zip(host_outs, dispatched, strict=True)
    ]
    return _aggregate_l1_obedience_metrics(per_map)
