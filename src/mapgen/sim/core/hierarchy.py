"""Hierarchical L0 -> L1 -> L2 execution and Team Commander adapters for the unified JAX core.

Provides pure-JAX, branchless, 32-bit-only goal-conditioned hierarchical policy execution with zero
nested ``jax.jit`` calls, zero action blending, and zero legacy simulator imports:

- Frozen lower-level policy evaluation (:func:`eval_frozen_policy_single` and
  :func:`eval_frozen_policy_per_agent`) wrapped in ``jax.lax.stop_gradient`` so lower-level
  weights are never updated by higher-level optimizers while their recurrent carry is threaded
  through the environment state PyTree and reset on episode completion.
- World-anchored Level-1 -> Level-0 tactical directives (:class:`L1Directive`,
  :func:`decode_l1_directive`, :func:`project_l1_directive_obs`) re-projected into each agent's
  body frame at every 0.1 s tick, plus synthetic directive sampling
  (:func:`sample_synthetic_l1_directives`) for standalone goal-conditioned Level-0 training.
- Level-1 hierarchical wrapper (:func:`make_level1_hierarchical_env`) that outputs 6-dim directives
  at the L1 stride and passes the 8-dim body-relative directive observation to a frozen Level-0
  policy at every inner 0.1 s tick so only Level-0 outputs raw 10 Hz controls.
- Level-2 Team Commander environment (:func:`make_level2_commander_env` and
  :func:`make_level2_commander_env_from_map_spec`) with composable multi-group orders
  (:data:`COMMANDER_ACTION_DIM`), leak-free team observations via
  :func:`~mapgen.sim.core.adapters.extract_commander_obs`, 10-dim body-relative order projection
  (:func:`project_l2_order_obs`) into Level-1 -> Level-0 execution, and per-episode partial control
  (:func:`make_partial_control_mask_fn`).
- Optional differential-LR optimizer (:func:`build_differential_lr_optimizer`) for low-LR
  lower-layer unfreezing.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

if TYPE_CHECKING:
    from mapgen.sim.core.map_bridge import MapSpec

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
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
    decode_flat_action,
    decode_per_agent_flat_actions,
    extract_commander_obs,
    pickup_order_obs_dim,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.checkpoint import LoadedCorePolicy
from mapgen.sim.core.explosives import DEFAULT_GRAVITY, ORD_FRAG, ORD_NONE, OrdnanceAction
from mapgen.sim.core.movement import MoveAction, wrap_yaw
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
)
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_STAND,
    TEAM_NONE,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
    valid_mask,
)
from mapgen.sim.core.step import (
    OBS_LAYOUT_VERSION,
    SimAction,
    _build_obs,
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    mask_obs_indices,
    obs_dim,
    obs_zero_mask_from_meta,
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
from mapgen.sim.rl_dist import tanh_gaussian_mode
from mapgen.sim.rl_norm import normalize_obs
from mapgen.sim.rl_rnn import GRUCellBlock

# Goal-conditioned hierarchy version and directive/order dimensions.
HIERARCHY_VERSION: Final[int] = 2
L1_ACTION_DIM: Final[int] = 6
L1_DIRECTIVE_DIM: Final[int] = 8
L1_TARGET_SCALE: Final[float] = 1024.0
L2_ORDER_DIM: Final[int] = 10
L2_ORDER_DIST_SCALE: Final[float] = 2048.0

# Synthetic L1 directive sampling proportions for standalone L0 goal-conditioned training.
_SYNTH_NO_DIRECTIVE_PROB: Final[float] = 0.30
_SYNTH_TACTICAL_DIRECTIVE_PROB: Final[float] = 0.35

# Composable Team Commander action space layout in [-1.0, 1.0]:
#   [0]                                 : keep_or_change (> 0.0 applies new orders, <= 0.0 keeps active orders)
#   [1 : 1 + G * 5]                     : per-group [goal_kind_scalar, target_x_offset, target_y_offset,
#                                                    urgency, utility_intent]
#   [1 + G * 5 : 1 + G * 5 + S]         : per-teammate group assignment scalar in [-1.0, 1.0]
MAX_COMMANDER_GROUPS: Final = 4
COMMANDER_GROUP_ORDER_DIM: Final = 5
COMMANDER_KEEP_DIM: Final = 1
COMMANDER_ASSIGN_SLOTS: Final = 16
COMMANDER_ACTION_DIM: Final = (
    COMMANDER_KEEP_DIM + MAX_COMMANDER_GROUPS * COMMANDER_GROUP_ORDER_DIM + COMMANDER_ASSIGN_SLOTS
)
COMMANDER_TARGET_OFFSET_SCALE: Final = 1024.0

# Goal kind codes for per-bot commander orders.
GOAL_MOVE: Final = 0
GOAL_TAKE: Final = 1
GOAL_HOLD: Final = 2
GOAL_LEAVE: Final = 3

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


class L1Directive(NamedTuple):
    """World-anchored per-agent tactical directive issued by Level-1 to Level-0."""

    has_directive: jax.Array  # bool[B, A] (or bool[...])
    target_xy: jax.Array  # float32[B, A, 2] (or float32[..., 2])
    watch_yaw: jax.Array  # float32[B, A] (or float32[...]) in degrees
    urgency: jax.Array  # float32[B, A] (or float32[...]) in [0.0, 1.0]
    utility_intent: jax.Array  # bool[B, A] (or bool[...])


class BotOrder(NamedTuple):
    """Per-agent tactical order decoded from a Team Commander action."""

    goal_kind: jax.Array  # int8[B, A]
    target_xy: jax.Array  # float32[B, A, 2]
    urgency: jax.Array  # float32[B, A] in [0.0, 1.0]
    utility_intent: jax.Array  # bool[B, A]
    has_order: jax.Array  # bool[B]


class HierarchicalEnvState(NamedTuple):
    """Environment state carrying simulator state, frozen lower-policy hidden carries, and active directives/orders."""

    sim_state: SimState
    lower_hidden: jax.Array  # float32[B, A, H_lower]
    l0_hidden: jax.Array  # float32[B, A, H_l0]
    active_orders: BotOrder
    last_lower_action: jax.Array  # float32[B, A, D_lower]
    active_directive: L1Directive


class _HierStrideCarry(NamedTuple):
    """Inner ``jax.lax.scan`` carry for hierarchical multi-tick strides."""

    state: SimState
    lower_hidden: jax.Array
    l0_hidden: jax.Array
    last_lower_action: jax.Array
    active_directive: L1Directive
    final_obs: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    done: jax.Array
    stage_captured: jax.Array
    kills: jax.Array
    team_kills: jax.Array
    deaths: jax.Array
    damage_dealt: jax.Array
    team_damage: jax.Array
    blast_damage: jax.Array
    cache_damage: jax.Array


def l0_directive_obs_dim(caps: BucketCaps) -> int:
    """Return L0 observation width with the 8-dim projected L1 directive suffix appended."""
    return obs_dim(caps) + L1_DIRECTIVE_DIM


def l1_order_obs_dim(caps: BucketCaps) -> int:
    """Return L1 observation width with the 10-dim projected L2 order suffix appended."""
    return obs_dim(caps) + L2_ORDER_DIM


def empty_l1_directive(batch_size: int, num_agents: int) -> L1Directive:
    """Create a zeroed inactive :class:`L1Directive` PyTree."""
    return L1Directive(
        has_directive=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        target_xy=jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
        watch_yaw=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        urgency=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
        utility_intent=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )


def decode_l1_directive_xy_yaw(
    action: jax.Array,
    pos_xy: jax.Array,
    yaw: jax.Array,
) -> L1Directive:
    """Decode L1 continuous directive ``[..., 6]`` into a world-anchored :class:`L1Directive`."""
    act = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.shape[-1] != L1_ACTION_DIM:
        raise ValueError(f"Expected trailing L1 action dim {L1_ACTION_DIM}, got shape {act.shape}")
    pos = jnp.asarray(pos_xy, dtype=jnp.float32)
    yaw_f = jnp.asarray(yaw, dtype=jnp.float32)
    yaw_rad = jnp.deg2rad(yaw_f)
    cos_y = jnp.cos(yaw_rad)
    sin_y = jnp.sin(yaw_rad)
    fwd_xy = jnp.stack([cos_y, sin_y], axis=-1)
    right_xy = jnp.stack([sin_y, -cos_y], axis=-1)

    has_directive = act[..., 0] > jnp.float32(0.0)
    move_fwd_rel = act[..., 1]
    move_right_rel = act[..., 2]
    offset_xy = (move_fwd_rel[..., None] * fwd_xy + move_right_rel[..., None] * right_xy) * jnp.float32(L1_TARGET_SCALE)
    target_xy = (pos + offset_xy).astype(jnp.float32)
    watch_yaw = wrap_yaw(yaw_f + act[..., 3] * jnp.float32(180.0)).astype(jnp.float32)
    urgency = jnp.clip(jnp.float32(0.5) * (act[..., 4] + jnp.float32(1.0)), jnp.float32(0.0), jnp.float32(1.0))
    utility_intent = act[..., 5] > jnp.float32(0.0)
    return L1Directive(
        has_directive=has_directive,
        target_xy=target_xy,
        watch_yaw=watch_yaw,
        urgency=urgency.astype(jnp.float32),
        utility_intent=utility_intent,
    )


def decode_l1_directive(action: jax.Array, agents: Any) -> L1Directive:
    """Anchor L1 continuous action ``[..., 6]`` into world-frame :class:`L1Directive` using ``agents``."""
    return decode_l1_directive_xy_yaw(action, agents.pos[..., :2], agents.yaw)


def project_l1_directive_obs_xy_yaw(
    directive: L1Directive,
    pos_xy: jax.Array,
    yaw: jax.Array,
) -> jax.Array:
    """Re-project a world-anchored :class:`L1Directive` into each agent's current body frame ``[..., 8]``."""
    pos = jnp.asarray(pos_xy, dtype=jnp.float32)
    yaw_f = jnp.asarray(yaw, dtype=jnp.float32)
    yaw_rad = jnp.deg2rad(yaw_f)
    cos_y = jnp.cos(yaw_rad)
    sin_y = jnp.sin(yaw_rad)
    fwd_xy = jnp.stack([cos_y, sin_y], axis=-1)
    right_xy = jnp.stack([sin_y, -cos_y], axis=-1)

    active = directive.has_directive.astype(jnp.bool_)
    active_f = active.astype(jnp.float32)

    diff_xy = directive.target_xy.astype(jnp.float32) - pos
    dist = jnp.linalg.norm(diff_xy, axis=-1)
    has_dist = dist >= jnp.float32(1e-3)
    safe_dist = jnp.where(has_dist, dist, jnp.float32(1.0))
    unit_xy = jnp.where(has_dist[..., None], diff_xy / safe_dist[..., None], jnp.zeros_like(diff_xy))

    move_dir_fwd = jnp.where(active & has_dist, jnp.sum(unit_xy * fwd_xy, axis=-1), jnp.float32(0.0))
    move_dir_right = jnp.where(active & has_dist, jnp.sum(unit_xy * right_xy, axis=-1), jnp.float32(0.0))
    move_dist_norm = jnp.where(
        active,
        jnp.clip(dist / jnp.float32(L1_TARGET_SCALE), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )

    watch_delta_rad = jnp.deg2rad(directive.watch_yaw.astype(jnp.float32) - yaw_f)
    watch_dir_fwd = jnp.where(active, jnp.cos(watch_delta_rad), jnp.float32(0.0))
    watch_dir_right = jnp.where(active, -jnp.sin(watch_delta_rad), jnp.float32(0.0))

    urgency = jnp.where(
        active,
        jnp.clip(directive.urgency.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    utility_intent = jnp.where(active, directive.utility_intent.astype(jnp.float32), jnp.float32(0.0))

    return jnp.stack(
        [
            active_f,
            move_dir_fwd,
            move_dir_right,
            move_dist_norm,
            watch_dir_fwd,
            watch_dir_right,
            urgency,
            utility_intent,
        ],
        axis=-1,
    ).astype(jnp.float32)


def project_l1_directive_obs(directive: L1Directive, agents: Any) -> jax.Array:
    """Re-project a world-anchored :class:`L1Directive` into ``agents`` body frame ``float32[B, A, 8]``."""
    return project_l1_directive_obs_xy_yaw(directive, agents.pos[..., :2], agents.yaw)


def project_l2_order_obs(order: BotOrder, agents: Any) -> jax.Array:
    """Re-project a world-anchored :class:`BotOrder` into ``agents`` body frame ``float32[B, A, 10]``."""
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    yaw_f = agents.yaw.astype(jnp.float32)
    yaw_rad = jnp.deg2rad(yaw_f)
    cos_y = jnp.cos(yaw_rad)
    sin_y = jnp.sin(yaw_rad)
    fwd_xy = jnp.stack([cos_y, sin_y], axis=-1)
    right_xy = jnp.stack([sin_y, -cos_y], axis=-1)

    has_order_raw = order.has_order.astype(jnp.bool_)
    active = jnp.broadcast_to(has_order_raw[:, None], yaw_f.shape) if has_order_raw.ndim == 1 else has_order_raw
    active_f = active.astype(jnp.float32)

    gk = order.goal_kind.astype(jnp.int32)
    gk_move = jnp.where(active, (gk == jnp.int32(GOAL_MOVE)).astype(jnp.float32), jnp.float32(0.0))
    gk_take = jnp.where(active, (gk == jnp.int32(GOAL_TAKE)).astype(jnp.float32), jnp.float32(0.0))
    gk_hold = jnp.where(active, (gk == jnp.int32(GOAL_HOLD)).astype(jnp.float32), jnp.float32(0.0))
    gk_leave = jnp.where(active, (gk == jnp.int32(GOAL_LEAVE)).astype(jnp.float32), jnp.float32(0.0))

    diff_xy = order.target_xy.astype(jnp.float32) - pos_xy
    dist = jnp.linalg.norm(diff_xy, axis=-1)
    has_dist = dist >= jnp.float32(1e-3)
    safe_dist = jnp.where(has_dist, dist, jnp.float32(1.0))
    unit_xy = jnp.where(has_dist[..., None], diff_xy / safe_dist[..., None], jnp.zeros_like(diff_xy))

    target_fwd = jnp.where(active & has_dist, jnp.sum(unit_xy * fwd_xy, axis=-1), jnp.float32(0.0))
    target_right = jnp.where(active & has_dist, jnp.sum(unit_xy * right_xy, axis=-1), jnp.float32(0.0))
    target_dist_norm = jnp.where(
        active,
        jnp.clip(dist / jnp.float32(L2_ORDER_DIST_SCALE), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    urgency = jnp.where(
        active,
        jnp.clip(order.urgency.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    utility_intent = jnp.where(active, order.utility_intent.astype(jnp.float32), jnp.float32(0.0))

    return jnp.stack(
        [
            active_f,
            gk_move,
            gk_take,
            gk_hold,
            gk_leave,
            target_fwd,
            target_right,
            target_dist_norm,
            urgency,
            utility_intent,
        ],
        axis=-1,
    ).astype(jnp.float32)


def _bot_order_to_l1_directive(order: BotOrder, agents: Any) -> L1Directive:
    """Convert a :class:`BotOrder` directly into a world-anchored :class:`L1Directive` for L0-only mode."""
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    diff_xy = order.target_xy.astype(jnp.float32) - pos_xy
    dist = jnp.linalg.norm(diff_xy, axis=-1)
    to_yaw = jnp.rad2deg(jnp.arctan2(diff_xy[..., 1], diff_xy[..., 0]))
    watch_yaw = wrap_yaw(jnp.where(dist >= jnp.float32(1e-3), to_yaw, agents.yaw.astype(jnp.float32)))
    has_order_raw = order.has_order.astype(jnp.bool_)
    has_dir = jnp.broadcast_to(has_order_raw[:, None], agents.yaw.shape) if has_order_raw.ndim == 1 else has_order_raw
    return L1Directive(
        has_directive=has_dir,
        target_xy=order.target_xy.astype(jnp.float32),
        watch_yaw=watch_yaw.astype(jnp.float32),
        urgency=jnp.clip(order.urgency.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
        utility_intent=order.utility_intent.astype(jnp.bool_),
    )


def _resolve_synth_objective_and_nav_xy(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(obj_xy[B, A, 2], nav_xy[B, A, 2])`` for synthetic L1 tactical directive sampling."""
    batch_size, num_agents = state.agents.alive.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    num_areas = jnp.maximum(tables.num_areas.astype(jnp.int32), jnp.int32(1))
    u_area = jax.random.uniform(key, (batch_size, num_agents), dtype=jnp.float32, minval=0.0, maxval=1.0)
    scale = num_areas.astype(jnp.float32) if num_areas.ndim == 0 else num_areas[:, None].astype(jnp.float32)
    rand_area_idx = jnp.minimum(jnp.floor(u_area * scale).astype(jnp.int32), area_cap - 1)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    nav_xy = centers[b_idx, rand_area_idx, :2] if centers.ndim == 3 else centers[rand_area_idx, :2]
    if tables.objective_zones is None:
        return nav_xy, nav_xy
    zones = tables.objective_zones
    if zones.ndim == 3:
        safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
        obj_xy_b = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :2].astype(jnp.float32)
    else:
        safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[0]) - 1)
        obj_xy_b = zones[safe_stage, :2].astype(jnp.float32)
    return jnp.broadcast_to(obj_xy_b[:, None, :], (batch_size, num_agents, 2)), nav_xy


def sample_synthetic_l1_directives(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
) -> L1Directive:
    """Sample world-anchored synthetic :class:`L1Directive`s for standalone goal-conditioned L0 training.

    Distribution per agent:
    - 30% no directive (``has_directive = False``, all zeros) so standalone L0 stays playable.
    - 50% tactical directives (move toward active objective / nav waypoint or hold an angle).
    - 20% noisy/random directives (random world offset, watch yaw, and urgency) for robustness.

    Directives specify the goal only and persist even when enemies appear.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    shape = (batch_size, num_agents)
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    k_mode, k_tac, k_area, k_hold_yaw, k_tac_urg, k_tac_util, k_rand_off, k_rand_yaw, k_rand_urg, k_rand_util = (
        jax.random.split(key, 10)
    )

    u_mode = jax.random.uniform(k_mode, shape, dtype=jnp.float32)
    no_dir = u_mode < jnp.float32(_SYNTH_NO_DIRECTIVE_PROB)
    is_tactical = (~no_dir) & (u_mode < jnp.float32(_SYNTH_NO_DIRECTIVE_PROB + _SYNTH_TACTICAL_DIRECTIVE_PROB))
    has_directive = ~no_dir
    obj_xy, nav_xy = _resolve_synth_objective_and_nav_xy(k_area, state, tables)

    # Tactical sub-modes: 40% active objective, 35% nav waypoint, 25% hold current position & watch angle.
    u_tac = jax.random.uniform(k_tac, shape, dtype=jnp.float32)
    tac_is_obj = u_tac < jnp.float32(0.40)
    tac_is_nav = (~tac_is_obj) & (u_tac < jnp.float32(0.75))
    tac_target_xy = jnp.where(tac_is_obj[..., None], obj_xy, jnp.where(tac_is_nav[..., None], nav_xy, pos_xy))
    to_obj_diff = obj_xy - pos_xy
    to_tac_diff = tac_target_xy - pos_xy
    tac_move_yaw = jnp.rad2deg(jnp.arctan2(to_tac_diff[..., 1], to_tac_diff[..., 0]))
    hold_angle_yaw = wrap_yaw(
        jnp.rad2deg(jnp.arctan2(to_obj_diff[..., 1], to_obj_diff[..., 0]))
        + jax.random.uniform(k_hold_yaw, shape, dtype=jnp.float32, minval=-60.0, maxval=60.0)
    )
    tac_watch_yaw = wrap_yaw(jnp.where(tac_is_obj | tac_is_nav, tac_move_yaw, hold_angle_yaw))
    tac_urgency = jax.random.uniform(k_tac_urg, shape, dtype=jnp.float32, minval=0.3, maxval=1.0)
    tac_utility = jax.random.uniform(k_tac_util, shape, dtype=jnp.float32) < jnp.float32(0.15)

    # Noisy/random directives for robustness to early untrained L1 outputs.
    rand_target_xy = pos_xy + jax.random.uniform(
        k_rand_off, (batch_size, num_agents, 2), dtype=jnp.float32, minval=-L1_TARGET_SCALE, maxval=L1_TARGET_SCALE
    )
    rand_watch_yaw = jax.random.uniform(k_rand_yaw, shape, dtype=jnp.float32, minval=-180.0, maxval=180.0)
    rand_urgency = jax.random.uniform(k_rand_urg, shape, dtype=jnp.float32, minval=0.0, maxval=1.0)
    rand_utility = jax.random.uniform(k_rand_util, shape, dtype=jnp.float32) < jnp.float32(0.30)

    return L1Directive(
        has_directive=has_directive,
        target_xy=jnp.where(
            has_directive[..., None],
            jnp.where(is_tactical[..., None], tac_target_xy, rand_target_xy),
            jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
        ).astype(jnp.float32),
        watch_yaw=jnp.where(
            has_directive, jnp.where(is_tactical, tac_watch_yaw, rand_watch_yaw), jnp.zeros(shape, dtype=jnp.float32)
        ).astype(jnp.float32),
        urgency=jnp.where(
            has_directive, jnp.where(is_tactical, tac_urgency, rand_urgency), jnp.zeros(shape, dtype=jnp.float32)
        ).astype(jnp.float32),
        utility_intent=has_directive & jnp.where(is_tactical, tac_utility, rand_utility),
    )


class L0DirectiveEnvState(NamedTuple):
    """Environment state for standalone goal-conditioned Level-0 training with synthetic L1 directives."""

    sim_state: SimState
    directive: L1Directive


_DIRECTIVE_MOVE_PROGRESS_SCALE: Final[float] = 0.0036
_DIRECTIVE_MOVE_DELTA_CLIP: Final[float] = 35.0
_DIRECTIVE_LOOK_ALIGN_REWARD: Final[float] = 0.002
_NO_VIS_EXTREME_PITCH_PENALTY: Final[float] = -0.004
_NO_VIS_PITCH_LIMIT_DEG: Final[float] = 45.0
_STUCK_WALK_CMD_THRESHOLD: Final[float] = 0.25
_STUCK_WALK_SPEED_FRAC: Final[float] = 0.25
_STUCK_WALK_BASE_SPEED: Final[float] = 145.0
_STUCK_WALK_MIN_SPEED: Final[float] = 20.0
_STUCK_WALK_PENALTY: Final[float] = -0.003


def _directive_obedience_shaping(
    prev_state: SimState,
    next_state: SimState,
    directive: L1Directive,
    action: jax.Array,
    *,
    controlled_agent: int,
    scale: float,
) -> jax.Array:
    """Compute per-lane dense obedience shaping for standalone goal-conditioned L0 training.

    Rewards world-XY progress toward ``directive.target_xy`` and watch-yaw / level-pitch
    alignment when no enemy is visible, while penalizing extreme pitch without visible
    enemies and commanding movement while stuck below 5 u/s.
    """
    prev_ag = prev_state.agents
    next_ag = next_state.agents
    alive = prev_ag.alive[:, controlled_agent] & next_ag.alive[:, controlled_agent]
    has_dir = directive.has_directive[:, controlled_agent]
    target_xy = directive.target_xy[:, controlled_agent, :].astype(jnp.float32)
    prev_xy = prev_ag.pos[:, controlled_agent, :2].astype(jnp.float32)
    next_xy = next_ag.pos[:, controlled_agent, :2].astype(jnp.float32)
    prev_dist = jnp.hypot(prev_xy[:, 0] - target_xy[:, 0], prev_xy[:, 1] - target_xy[:, 1])
    next_dist = jnp.hypot(next_xy[:, 0] - target_xy[:, 0], next_xy[:, 1] - target_xy[:, 1])
    dist_delta = jnp.clip(
        prev_dist - next_dist,
        jnp.float32(-_DIRECTIVE_MOVE_DELTA_CLIP),
        jnp.float32(_DIRECTIVE_MOVE_DELTA_CLIP),
    )
    urgency = jnp.clip(directive.urgency[:, controlled_agent].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    move_rew = jnp.where(
        has_dir,
        jnp.float32(_DIRECTIVE_MOVE_PROGRESS_SCALE) * dist_delta * (jnp.float32(0.5) + jnp.float32(0.5) * urgency),
        jnp.float32(0.0),
    )

    ctrl_team = next_ag.team[:, controlled_agent]
    enemy_vis = (
        next_state.perception.sight_matrix[:, controlled_agent, :]
        & next_ag.active_mask
        & next_ag.alive
        & (next_ag.team != ctrl_team[:, None])
        & (next_ag.team != jnp.int8(TEAM_NONE))
    )
    no_enemy_vis = ~jnp.any(enemy_vis, axis=-1)

    yaw_rad = jnp.deg2rad(
        wrap_yaw(next_ag.yaw[:, controlled_agent].astype(jnp.float32) - directive.watch_yaw[:, controlled_agent])
    )
    pitch_deg = next_ag.pitch[:, controlled_agent].astype(jnp.float32)
    pitch_rad = jnp.deg2rad(pitch_deg)
    look_rew = jnp.where(
        has_dir & no_enemy_vis,
        jnp.float32(_DIRECTIVE_LOOK_ALIGN_REWARD) * jnp.cos(yaw_rad) * jnp.cos(pitch_rad),
        jnp.float32(0.0),
    )
    pitch_pen = jnp.where(
        no_enemy_vis & (jnp.abs(pitch_deg) > jnp.float32(_NO_VIS_PITCH_LIMIT_DEG)),
        jnp.float32(_NO_VIS_EXTREME_PITCH_PENALTY),
        jnp.float32(0.0),
    )

    act_f = jnp.asarray(action, dtype=jnp.float32)
    cmd_speed = jnp.hypot(act_f[:, 0], act_f[:, 1])
    vel_xy = next_ag.vel[:, controlled_agent, :2].astype(jnp.float32)
    actual_speed = jnp.hypot(vel_xy[:, 0], vel_xy[:, 1])
    ordered_speed = jnp.minimum(cmd_speed, jnp.float32(1.0)) * jnp.float32(_STUCK_WALK_BASE_SPEED)
    stuck_limit = jnp.maximum(
        ordered_speed * jnp.float32(_STUCK_WALK_SPEED_FRAC),
        jnp.float32(_STUCK_WALK_MIN_SPEED),
    )
    stuck_pen = jnp.where(
        (cmd_speed > jnp.float32(_STUCK_WALK_CMD_THRESHOLD)) & (actual_speed < stuck_limit),
        jnp.float32(_STUCK_WALK_PENALTY),
        jnp.float32(0.0),
    )
    total = (move_rew + look_rew + pitch_pen + stuck_pen) * jnp.float32(scale)
    return jnp.where(alive, total, jnp.float32(0.0)).astype(jnp.float32)


def wrap_level0_env_with_synthetic_directives(
    base_spec: EnvSpec,
    base_reset: ResetFn[SimState, jax.Array, SimStaticTables],
    base_step: StepFn[SimState, jax.Array, SimStaticTables],
    *,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    directive_renew_ticks: int = 0,
    directive_reward_scale: float = 1.0,
) -> tuple[
    EnvSpec,
    ResetFn[L0DirectiveEnvState, jax.Array, SimStaticTables],
    StepFn[L0DirectiveEnvState, jax.Array, SimStaticTables],
]:
    """Append synthetic world-anchored L1 directives (projected into body frame each tick) to an L0 env."""
    if directive_renew_ticks < 0:
        raise ValueError(f"directive_renew_ticks must be >= 0, got {directive_renew_ticks}")
    if directive_reward_scale < 0.0:
        raise ValueError(f"directive_reward_scale must be >= 0.0, got {directive_reward_scale}")
    base_obs_spec = cast(ArraySpec, base_spec.obs_spec)
    new_obs_dim = int(base_obs_spec.shape[0]) + L1_DIRECTIVE_DIM
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(new_obs_dim,), dtype=jnp.float32),
        action_spec=base_spec.action_spec,
        batch_size=base_spec.batch_size,
        num_agents=base_spec.num_agents,
        max_episode_steps=base_spec.max_episode_steps,
        feature_mask_dims=base_spec.feature_mask_dims,
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[L0DirectiveEnvState, jax.Array]:
        k_env, k_dir = jax.random.split(key)
        sim_state, base_obs = base_reset(k_env, params)
        directive = sample_synthetic_l1_directives(k_dir, sim_state, params)
        dir_obs = project_l1_directive_obs(directive, sim_state.agents)[:, controlled_agent, :]
        obs = jnp.concatenate([base_obs.astype(jnp.float32), dir_obs], axis=-1)
        return L0DirectiveEnvState(sim_state=sim_state, directive=directive), obs

    def _raw_step(
        key: PRNGKey,
        state: L0DirectiveEnvState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[L0DirectiveEnvState, StepOut]:
        k_env, k_dir = jax.random.split(key)
        next_sim_state, out = base_step(k_env, state.sim_state, action, params)
        reward = out.reward.astype(jnp.float32)
        if directive_reward_scale > 0.0:
            done_mask = out.terminated | out.truncated
            dir_shaping = _directive_obedience_shaping(
                state.sim_state,
                next_sim_state,
                state.directive,
                action,
                controlled_agent=controlled_agent,
                scale=directive_reward_scale,
            )
            reward = reward + jnp.where(done_mask, jnp.float32(0.0), dir_shaping)
        if directive_renew_ticks > 0:
            renew = (next_sim_state.tick > jnp.int32(0)) & (
                (next_sim_state.tick % jnp.int32(directive_renew_ticks)) == jnp.int32(0)
            )
            fresh_dir = sample_synthetic_l1_directives(k_dir, next_sim_state, params)
            next_directive = _select_lane_mask(renew, fresh_dir, state.directive)
        else:
            next_directive = state.directive
        dir_obs = project_l1_directive_obs(next_directive, next_sim_state.agents)[:, controlled_agent, :]
        obs = jnp.concatenate([out.obs.astype(jnp.float32), dir_obs], axis=-1)
        info = dict(out.info)
        if "final_obs" in info:
            info["final_obs"] = obs
        return L0DirectiveEnvState(sim_state=next_sim_state, directive=next_directive), make_step_out(
            obs, reward, out.terminated, out.truncated, info=info
        )

    step_fn: StepFn[L0DirectiveEnvState, jax.Array, SimStaticTables] = (
        auto_reset_step(_raw_step, reset_fn) if auto_reset else _raw_step
    )
    return spec, reset_fn, step_fn


def build_differential_lr_optimizer(
    base_lr: float,
    max_grad_norm: float,
    lower_lr_scale: float = 0.0,
    *,
    eps: float = 1e-5,
) -> optax.GradientTransformation:
    """Build an ``optax.multi_transform`` Adam optimizer with differential learning rates.

    Top-level mapping keys ``"lower"``, ``"l1"``, and ``"l0"`` receive ``base_lr * lower_lr_scale``
    (or are frozen via ``optax.set_to_zero()`` when ``lower_lr_scale == 0.0``). All other keys
    (including ``"upper"`` and ``"l2"``) receive ``base_lr``.
    """
    if base_lr < 0.0:
        raise ValueError(f"base_lr must be >= 0.0, got {base_lr}")
    if max_grad_norm <= 0.0:
        raise ValueError(f"max_grad_norm must be > 0.0, got {max_grad_norm}")
    if lower_lr_scale < 0.0:
        raise ValueError(f"lower_lr_scale must be >= 0.0, got {lower_lr_scale}")

    upper_tx = optax.chain(
        optax.clip_by_global_norm(max_grad_norm),
        optax.adam(base_lr, eps=eps),
    )
    lower_tx: optax.GradientTransformation = (
        optax.set_to_zero()
        if lower_lr_scale == 0.0
        else optax.chain(
            optax.clip_by_global_norm(max_grad_norm),
            optax.adam(base_lr * lower_lr_scale, eps=eps),
        )
    )

    def _label_params(params: Any) -> Any:
        if isinstance(params, Mapping):
            labels: dict[Any, Any] = {}
            for k, v in params.items():
                label = "lower" if k in ("lower", "l1", "l0") else "upper"
                labels[k] = jax.tree.map(lambda _leaf, lbl=label: lbl, v)
            return labels
        return jax.tree.map(lambda _leaf: "upper", params)

    return optax.multi_transform({"upper": upper_tx, "lower": lower_tx}, _label_params)


def empty_bot_order(batch_size: int, num_agents: int) -> BotOrder:
    """Create a zeroed inactive :class:`BotOrder` PyTree."""
    return BotOrder(
        goal_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        target_xy=jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
        urgency=jnp.full((batch_size, num_agents), 0.5, dtype=jnp.float32),
        utility_intent=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        has_order=jnp.zeros((batch_size,), dtype=jnp.bool_),
    )


def validate_lower_policy_obs_dim(
    policy: LoadedCorePolicy,
    caps: BucketCaps,
    *,
    role: str = "lower policy",
    expected_hierarchy_version: int = HIERARCHY_VERSION,
) -> int:
    """Validate that a frozen lower-level checkpoint matches ``caps``, obs layout, and hierarchy version.

    Allows an exact match to ``obs_dim(caps)``, ``l0_directive_obs_dim(caps)``,
    ``l1_order_obs_dim(caps)``, or ``pickup_order_obs_dim(caps)``. Refuses mismatched
    ``obs_layout_version`` or ``hierarchy_version`` (e.g. blended v1 checkpoints).
    """
    extra = policy.meta.get("extra_meta")
    if isinstance(extra, dict) and "obs_layout_version" in extra:
        ckpt_layout = extra["obs_layout_version"]
        if ckpt_layout != OBS_LAYOUT_VERSION:
            raise ValueError(
                f"Incompatible {role} checkpoint obs_layout_version: checkpoint has {ckpt_layout!r}, "
                f"but environment expects {OBS_LAYOUT_VERSION!r}"
            )
    if isinstance(extra, dict) and "hierarchy_version" in extra:
        ckpt_hier = extra["hierarchy_version"]
        if ckpt_hier != expected_hierarchy_version:
            raise ValueError(
                f"Incompatible {role} checkpoint hierarchy_version: checkpoint has {ckpt_hier!r}, "
                f"but environment expects {expected_hierarchy_version!r}"
            )
    base_dim = obs_dim(caps)
    pickup_dim = pickup_order_obs_dim(caps)
    l0_dir_dim = l0_directive_obs_dim(caps)
    l1_ord_dim = l1_order_obs_dim(caps)
    valid_dims = (base_dim, pickup_dim, l0_dir_dim, l1_ord_dim, l0_dir_dim + PICKUP_ORDER_OBS_DIM)
    raw_dim = policy.meta.get("obs_dim")
    if raw_dim is None or isinstance(raw_dim, bool) or not isinstance(raw_dim, int):
        raise ValueError(f"Invalid {role} checkpoint obs_dim {raw_dim!r} (expected one of {valid_dims})")
    if raw_dim not in valid_dims:
        raise ValueError(
            f"Incompatible {role} checkpoint obs_dim: checkpoint has obs_dim={raw_dim}, "
            f"but environment expects obs_dim={base_dim} (or {l0_dir_dim} with L1 directive, "
            f"{l1_ord_dim} with L2 order, or {pickup_dim} with pickup orders; "
            f"agents={caps.agents}, rays={caps.rays})"
        )
    return raw_dim


def _align_lower_obs(obs: jax.Array, target_dim: int, *, suffix: jax.Array | None = None) -> jax.Array:
    """Align environment observations (and optional directive/order suffix) to ``target_dim``.

    Zero-pads only recognized trailing suffixes (pickup orders, L1 directives, or L2 orders) when
    the checkpoint expects them and none were supplied.
    """
    obs_f = obs.astype(jnp.float32)
    cur_dim = int(obs_f.shape[-1])
    if suffix is not None:
        suf_f = suffix.astype(jnp.float32)
        suf_dim = int(suf_f.shape[-1])
        if cur_dim + suf_dim == target_dim:
            return jnp.concatenate([obs_f, suf_f], axis=-1)
        if cur_dim + suf_dim + PICKUP_ORDER_OBS_DIM == target_dim:
            combined = jnp.concatenate([obs_f, suf_f], axis=-1)
            return jnp.pad(combined, [(0, 0)] * (combined.ndim - 1) + [(0, PICKUP_ORDER_OBS_DIM)])
    if cur_dim == target_dim:
        return obs_f
    pad_needed = target_dim - cur_dim
    if pad_needed in (PICKUP_ORDER_OBS_DIM, L1_DIRECTIVE_DIM, L2_ORDER_DIM, L1_DIRECTIVE_DIM + PICKUP_ORDER_OBS_DIM):
        return jnp.pad(obs_f, [(0, 0)] * (obs_f.ndim - 1) + [(0, pad_needed)])
    raise ValueError(
        f"Incompatible lower policy observation width: checkpoint expects obs_dim={target_dim}, "
        f"but environment produced obs_dim={cur_dim} (expected exact match or recognized suffix)"
    )


def policy_hidden_dim(policy: LoadedCorePolicy | None) -> int:
    """Return the GRU hidden width of ``policy``, or ``1`` placeholder width when ``None``."""
    if policy is None:
        return 1
    return int(policy.params.enc_b1.shape[0])


def _eval_frozen_forward(
    policy: LoadedCorePolicy,
    obs_b: jax.Array,
    hidden_b: jax.Array,
    done_b: jax.Array,
    *,
    suffix_b: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run one deterministic forward step of a frozen policy with ``stop_gradient``."""
    cfg = policy.meta.get("config", {}) if isinstance(policy.meta.get("config"), dict) else {}
    target_obs_dim = int(policy.meta["obs_dim"])
    hidden_dim = int(policy.params.enc_b1.shape[0])
    use_obs_norm = bool(cfg.get("use_obs_norm", True))
    obs_clip = float(cfg.get("obs_clip", 10.0))
    action_dist = str(cfg.get("action_dist", "tanh_gaussian"))

    params = jax.lax.stop_gradient(policy.params)
    obs_norm = jax.lax.stop_gradient(policy.obs_norm)
    gru = GRUCellBlock(hidden_size=hidden_dim)

    obs_zero_mask = obs_zero_mask_from_meta(policy.meta)
    obs_in = mask_obs_indices(obs_b, obs_zero_mask) if obs_zero_mask else obs_b
    flat_obs = _align_lower_obs(obs_in, target_obs_dim, suffix=suffix_b)
    normed = normalize_obs(flat_obs, obs_norm, clip=obs_clip) if use_obs_norm else flat_obs
    enc = jnp.tanh(jnp.tanh(normed @ params.enc_w1 + params.enc_b1) @ params.enc_w2 + params.enc_b2)
    next_hidden, feat = cast(tuple[jax.Array, jax.Array], gru.apply(params.gru, hidden_b, enc, done_b))
    pi_raw = (feat @ params.pi_w + params.pi_b).astype(jnp.float32)
    if action_dist == "beta":
        a_raw, b_raw = jnp.split(pi_raw, 2, axis=-1)
        alpha = jax.nn.softplus(a_raw) + jnp.float32(1.0)
        beta = jax.nn.softplus(b_raw) + jnp.float32(1.0)
        act = jnp.float32(2.0) * (alpha / (alpha + beta)) - jnp.float32(1.0)
    else:
        act = tanh_gaussian_mode(pi_raw)
    return jax.lax.stop_gradient(act.astype(jnp.float32)), jax.lax.stop_gradient(next_hidden.astype(jnp.float32))


def eval_frozen_policy_single(
    policy: LoadedCorePolicy,
    obs: jax.Array,
    hidden: jax.Array,
    prev_done: jax.Array,
    *,
    suffix: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate a frozen policy on a single controlled agent ``obs[B, obs_dim]``."""
    return _eval_frozen_forward(policy, obs, hidden, prev_done.astype(jnp.bool_), suffix_b=suffix)


def eval_frozen_policy_per_agent(
    policy: LoadedCorePolicy,
    obs_all: jax.Array,
    hidden_all: jax.Array,
    prev_done: jax.Array,
    *,
    suffix_all: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate a frozen policy across all agent slots ``obs_all[B, A, obs_dim]`` via ``vmap``."""
    done_b = prev_done.astype(jnp.bool_)

    if suffix_all is None:

        def _one_agent(obs_a: jax.Array, hidden_a: jax.Array) -> tuple[jax.Array, jax.Array]:
            return _eval_frozen_forward(policy, obs_a, hidden_a, done_b)

        obs_ab = jnp.swapaxes(obs_all, 0, 1)
        hidden_ab = jnp.swapaxes(hidden_all, 0, 1)
        act_ab, next_h_ab = jax.vmap(_one_agent)(obs_ab, hidden_ab)
        return jnp.swapaxes(act_ab, 0, 1), jnp.swapaxes(next_h_ab, 0, 1)

    def _one_agent_with_suffix(obs_a: jax.Array, hidden_a: jax.Array, suf_a: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _eval_frozen_forward(policy, obs_a, hidden_a, done_b, suffix_b=suf_a)

    obs_ab = jnp.swapaxes(obs_all, 0, 1)
    hidden_ab = jnp.swapaxes(hidden_all, 0, 1)
    suf_ab = jnp.swapaxes(suffix_all, 0, 1)
    act_ab, next_h_ab = jax.vmap(_one_agent_with_suffix)(obs_ab, hidden_ab, suf_ab)
    return jnp.swapaxes(act_ab, 0, 1), jnp.swapaxes(next_h_ab, 0, 1)


def modulate_l0_action_with_l1(l0_flat: jax.Array, l1_directive: jax.Array) -> jax.Array:
    """Modulate frozen L0 flat action ``[B, 14]`` using L1 tactical directive ``[B, 14]``.

    Preserves L0's high-frequency fine aiming and reactive combat while letting L1 steer
    movement direction, tactical posture, sprint urgency, and utility/throw intent.
    """
    l0 = jnp.clip(l0_flat[:, :FLAT_ACTION_DIM].astype(jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    l1 = jnp.clip(l1_directive[:, :FLAT_ACTION_DIM].astype(jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))

    move_xy = jnp.clip(jnp.float32(0.5) * l0[:, 0:2] + jnp.float32(0.5) * l1[:, 0:2], -1.0, 1.0)
    aim_yp = jnp.clip(jnp.float32(0.75) * l0[:, 2:4] + jnp.float32(0.25) * l1[:, 2:4], -1.0, 1.0)
    posture = jnp.clip(jnp.float32(0.5) * l0[:, 4:6] + jnp.float32(0.5) * l1[:, 4:6], -1.0, 1.0)
    mobility = jnp.clip(jnp.float32(0.4) * l0[:, 6:9] + jnp.float32(0.6) * l1[:, 6:9], -1.0, 1.0)
    combat = jnp.clip(jnp.float32(0.65) * l0[:, 9:12] + jnp.float32(0.35) * l1[:, 9:12], -1.0, 1.0)
    utility = jnp.maximum(l0[:, 12:14], l1[:, 12:14])
    aux = jnp.clip(jnp.float32(0.5) * l0[:, 14:16] + jnp.float32(0.5) * l1[:, 14:16], -1.0, 1.0)
    return jnp.concatenate([move_xy, aim_yp, posture, mobility, combat, utility, aux], axis=-1).astype(jnp.float32)


def _decode_per_agent_flat_actions(
    flat_all: jax.Array,
    *,
    batch_size: int,
    num_agents: int,
    controlled_agent: int,
) -> SimAction:
    """Decode ``float32[B, A, >=FLAT_ACTION_DIM]`` into a batched multi-agent :class:`SimAction`."""
    flat_14 = flat_all[..., :FLAT_ACTION_DIM].astype(jnp.float32)
    all_mask = jnp.ones((batch_size, num_agents), dtype=jnp.bool_)
    per_agent = jax.vmap(
        lambda flat_a: decode_flat_action(
            flat_a,
            batch_size=batch_size,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            controlled_mask=all_mask,
        ),
        in_axes=1,
        out_axes=0,
    )(flat_14)
    idx = jnp.arange(num_agents, dtype=jnp.int32)
    return jax.tree.map(lambda leaf: jnp.swapaxes(leaf[idx, :, idx], 0, 1), per_agent)


def blend_order_and_lower_action(order_act: SimAction, lower_act: SimAction) -> SimAction:
    """Blend order-following navigation/utility with a frozen lower-level policy's motor/combat."""
    move = MoveAction(
        move_xy=jnp.clip(
            jnp.float32(0.5) * order_act.move.move_xy + jnp.float32(0.5) * lower_act.move.move_xy,
            jnp.float32(-1.0),
            jnp.float32(1.0),
        ),
        yaw_delta=jnp.float32(0.5) * order_act.move.yaw_delta + jnp.float32(0.5) * lower_act.move.yaw_delta,
        pitch_delta=jnp.float32(0.5) * order_act.move.pitch_delta + jnp.float32(0.5) * lower_act.move.pitch_delta,
        want_stance=lower_act.move.want_stance,
        want_sprint=order_act.move.want_sprint | lower_act.move.want_sprint,
        want_jump=order_act.move.want_jump | lower_act.move.want_jump,
        want_slide=lower_act.move.want_slide,
        want_lean=lower_act.move.want_lean,
    )
    combat = CombatAction(
        fire=order_act.combat.fire | lower_act.combat.fire,
        reload=order_act.combat.reload | lower_act.combat.reload,
        switch_slot=order_act.combat.switch_slot,
        sights_up=order_act.combat.sights_up | lower_act.combat.sights_up,
        aim_group=lower_act.combat.aim_group,
    )
    order_throws = order_act.ordnance.throw_kind > jnp.int8(ORD_NONE)
    ordnance = OrdnanceAction(
        throw_kind=jnp.where(order_throws, order_act.ordnance.throw_kind, lower_act.ordnance.throw_kind),
        throw_vel=jnp.where(order_throws[..., None], order_act.ordnance.throw_vel, lower_act.ordnance.throw_vel),
        detonate_c4=order_act.ordnance.detonate_c4 | lower_act.ordnance.detonate_c4,
    )
    return SimAction(move=move, combat=combat, ordnance=ordnance)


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
    if centers.ndim == 3:
        d2 = _weighted_d2_3d(centers[:, None, :, :], target_xyz)
        valid_bc = area_valid[:, None, :]
    else:
        d2 = _weighted_d2_3d(centers[None, None, :, :], target_xyz)
        valid_bc = area_valid[None, None, :]
    if tables.walk_dist.ndim == 3:
        reachable = valid_bc & jnp.isfinite(tables.walk_dist[b_idx, cur_area, :])
    else:
        reachable = valid_bc & jnp.isfinite(tables.walk_dist[cur_area, :])
    goal_area = _pick_masked_argmin(d2, reachable, valid_bc)

    safe_goal = jnp.clip(goal_area.astype(jnp.int32), 0, area_cap - 1)
    raw_next = (
        tables.walk_next[b_idx, cur_area, safe_goal]
        if tables.walk_next.ndim == 3
        else tables.walk_next[cur_area, safe_goal]
    )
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

    return OrdnanceAction(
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
) -> tuple[HierarchicalEnvState, StepOut]:
    """Flatten hierarchical full-team stride outputs to ``B * N_att`` lanes with optional auto-reset."""
    policy_batch = resolved_batch * n_att
    post_hier = HierarchicalEnvState(
        sim_state=final_carry.state,
        lower_hidden=final_carry.lower_hidden,
        l0_hidden=final_carry.l0_hidden,
        active_orders=active_orders,
        last_lower_action=final_carry.last_lower_action,
        active_directive=final_carry.active_directive,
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
) -> tuple[SimState, jax.Array]:
    """Reset the underlying simulator state for Level-1 hierarchical environments."""
    sim_state, full_obs = sim_reset(key, params, config, batch_size=resolved_batch, rules=active_rules)
    obs_dirty = False
    if randomize_stage and active_rules.num_stages > 1:
        k_stage = jax.random.fold_in(key, 7)
        sim_state = randomize_episode_stage(k_stage, sim_state, params, active_rules, config=config)
        obs_dirty = True
    if randomize_round_clock:
        k_clock = jax.random.fold_in(key, 8)
        sim_state = randomize_episode_round_clock(k_clock, sim_state, active_rules, max_ticks=resolved_max_ticks)
        obs_dirty = True
    if obs_dirty:
        full_obs = _build_obs(sim_state, config, max_ticks=resolved_max_ticks, tables=params)
    return sim_state, full_obs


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
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, SimStaticTables],
]:
    """Build a parameter-shared full-team Level-1 environment with frozen per-attacker Level-0."""
    num_agents = config.caps.agents
    n_att = num_agents // 2
    if n_att < 1:
        raise ValueError(f"control_full_team requires num_agents >= 2, got {num_agents}")
    validate_lower_policy_obs_dim(lower_policy, config.caps, role="lower policy")
    resolved_batch = _resolve_batch_size(tables, batch_size)
    policy_batch = resolved_batch * n_att
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    step_obs_dim = obs_dim(config.caps)
    lower_h_dim = policy_hidden_dim(lower_policy)
    pad_slots = num_agents - n_att

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(L1_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=policy_batch,
        num_agents=1,
        max_episode_steps=max(1, math.ceil(resolved_max_ticks / decision_stride)),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[HierarchicalEnvState, jax.Array]:
        sim_state, full_obs = _reset_level1_sim_state(
            key,
            params,
            config,
            resolved_batch=resolved_batch,
            active_rules=active_rules,
            resolved_max_ticks=resolved_max_ticks,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
        )
        hier_state = HierarchicalEnvState(
            sim_state=sim_state,
            lower_hidden=jnp.zeros((resolved_batch, num_agents, lower_h_dim), dtype=jnp.float32),
            l0_hidden=jnp.zeros((resolved_batch, num_agents, 1), dtype=jnp.float32),
            active_orders=empty_bot_order(resolved_batch, num_agents),
            last_lower_action=jnp.zeros((resolved_batch, num_agents, L1_ACTION_DIM), dtype=jnp.float32),
            active_directive=empty_l1_directive(resolved_batch, num_agents),
        )
        return hier_state, full_obs[:, :n_att, :].reshape((policy_batch, step_obs_dim))

    def step_fn(
        key: PRNGKey,
        state: HierarchicalEnvState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[HierarchicalEnvState, StepOut]:
        l1_act_flat = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
        if l1_act_flat.shape != (policy_batch, L1_ACTION_DIM):
            raise ValueError(f"Expected action shape {(policy_batch, L1_ACTION_DIM)}, got {l1_act_flat.shape}")

        # Anchor L1 directives in world frame at the L1 stride tick.
        l1_att = l1_act_flat.reshape((resolved_batch, n_att, L1_ACTION_DIM))
        l1_full = jnp.pad(l1_att, [(0, 0), (0, pad_slots), (0, 0)])
        anchored_directive = decode_l1_directive(l1_full, state.sim_state.agents)

        scan_key, reset_key = jax.random.split(key) if auto_reset else (key, key)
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

        def _body(carry: _HierStrideCarry, tick_key: PRNGKey) -> tuple[_HierStrideCarry, None]:
            obs_all = _build_obs(carry.state, config, max_ticks=resolved_max_ticks, tables=params)
            dir_obs_all = project_l1_directive_obs(anchored_directive, carry.state.agents)
            l0_act_flat, next_att_h_flat = eval_frozen_policy_single(
                lower_policy,
                obs_all[:, :n_att, :].reshape((policy_batch, step_obs_dim)),
                carry.lower_hidden[:, :n_att, :].reshape((policy_batch, lower_h_dim)),
                jnp.broadcast_to(carry.done[:, None], (resolved_batch, n_att)).reshape((policy_batch,)),
                suffix=dir_obs_all[:, :n_att, :].reshape((policy_batch, L1_DIRECTIVE_DIM)),
            )
            next_lower_h = carry.lower_hidden.at[:, :n_att, :].set(
                next_att_h_flat.reshape((resolved_batch, n_att, lower_h_dim))
            )
            # Zero action blending: ONLY L0 outputs raw 10 Hz SimAction controls.
            l0_att = l0_act_flat[:, :FLAT_ACTION_DIM].reshape((resolved_batch, n_att, FLAT_ACTION_DIM))
            ctrl_action = decode_per_agent_flat_actions(jnp.pad(l0_att, [(0, 0), (0, pad_slots), (0, 0)]))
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
                step_key, carry.state, tick_action, params, config, rules=active_rules, max_ticks=resolved_max_ticks
            )
            was_done = carry.done
            active = ~was_done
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
                        max_ticks=resolved_max_ticks,
                    )[:, :n_att]
                )
            next_carry = _HierStrideCarry(
                state=_select_lane_mask(was_done, carry.state, stepped_state),
                lower_hidden=jnp.where(was_done[:, None, None], carry.lower_hidden, next_lower_h),
                l0_hidden=carry.l0_hidden,
                last_lower_action=carry.last_lower_action,
                active_directive=carry.active_directive,
                final_obs=jnp.where(was_done[:, None, None], carry.final_obs, out.obs[:, :n_att, :]),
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
        return _finalize_hier_team_step_out(
            final_carry,
            state.active_orders,
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            valid_mask=valid_mask,
            auto_reset=auto_reset,
            reset_key=reset_key,
            reset_fn=reset_fn,
            params=params,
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
        )
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)
    validate_lower_policy_obs_dim(lower_policy, config.caps, role="lower policy")
    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    step_obs_dim = obs_dim(config.caps)
    lower_h_dim = policy_hidden_dim(lower_policy)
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
        sim_state, full_obs = _reset_level1_sim_state(
            key,
            params,
            config,
            resolved_batch=resolved_batch,
            active_rules=active_rules,
            resolved_max_ticks=resolved_max_ticks,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
        )
        obs = extract_commander_obs(full_obs, sim_state, controlled_agent=controlled_agent, controlled_mask=None)
        hier_state = HierarchicalEnvState(
            sim_state=sim_state,
            lower_hidden=jnp.zeros((resolved_batch, num_agents, lower_h_dim), dtype=jnp.float32),
            l0_hidden=jnp.zeros((resolved_batch, num_agents, 1), dtype=jnp.float32),
            active_orders=empty_bot_order(resolved_batch, num_agents),
            last_lower_action=jnp.zeros((resolved_batch, num_agents, L1_ACTION_DIM), dtype=jnp.float32),
            active_directive=empty_l1_directive(resolved_batch, num_agents),
        )
        return hier_state, obs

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

        sub_keys = jax.random.split(key, decision_stride)
        init_carry = _init_hier_stride_carry(
            state._replace(active_directive=anchored_directive, last_lower_action=l1_full),
            resolved_batch=resolved_batch,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )

        def _body(carry: _HierStrideCarry, tick_key: PRNGKey) -> tuple[_HierStrideCarry, None]:
            obs_all = _build_obs(carry.state, config, max_ticks=resolved_max_ticks, tables=params)
            dir_obs_all = project_l1_directive_obs(anchored_directive, carry.state.agents)
            ctrl_obs_in = obs_all[:, controlled_agent, :]
            ctrl_dir_in = dir_obs_all[:, controlled_agent, :]
            cur_h = carry.lower_hidden[:, controlled_agent, :]
            l0_act, next_ctrl_h = eval_frozen_policy_single(
                lower_policy, ctrl_obs_in, cur_h, carry.done, suffix=ctrl_dir_in
            )
            next_lower_h = carry.lower_hidden.at[:, controlled_agent, :].set(next_ctrl_h)
            # Zero action blending: ONLY L0 outputs raw 10 Hz SimAction controls.
            ctrl_action = decode_flat_action(
                l0_act[:, :FLAT_ACTION_DIM],
                resolved_batch,
                num_agents,
                controlled_agent=controlled_agent,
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
            )
            step_obs = extract_commander_obs(
                out.obs, stepped_state, controlled_agent=controlled_agent, controlled_mask=None
            )
            step_reward = _compute_hier_step_reward(
                carry.state,
                stepped_state,
                out,
                controlled_agent=controlled_agent,
                attacking_team=active_rules.attacking_team,
                reward_shaping=reward_shaping,
                controlled_mask=None,
            )
            next_carry = _update_hier_stride_carry(
                carry,
                stepped_state=stepped_state,
                next_lower_h=next_lower_h,
                next_l0_h=carry.l0_hidden,
                step_obs=step_obs,
                step_reward=step_reward,
                out=out,
            )
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, sub_keys)
        next_hier = HierarchicalEnvState(
            sim_state=final_carry.state,
            lower_hidden=final_carry.lower_hidden,
            l0_hidden=final_carry.l0_hidden,
            active_orders=state.active_orders,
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


_DEFAULT_LEVEL1_STRIDE = 6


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


def _commander_tick_ctrl_action(
    ctx: _CommanderEnvCtx,
    key: PRNGKey,
    carry: _HierStrideCarry,
    orders: BotOrder,
    params: SimStaticTables,
) -> tuple[SimAction, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute per-agent controlled actions for one inner tick from orders and optional frozen lower policies.

    When frozen lower policies are present, orders are projected into 10-dim body-relative observations
    for L1 -> 8-dim body-relative directives for L0, and ONLY L0 outputs raw 10 Hz ``SimAction``
    controls (zero scripted-nav action blending).
    """
    if ctx.lower_policy is None and ctx.l0_policy is None:
        order_act = order_following_sim_action(key, carry.state, params, ctx.config, orders, rules=ctx.active_rules)
        return order_act, carry.lower_hidden, carry.l0_hidden, carry.last_lower_action, carry.active_directive

    obs_all = _build_obs(carry.state, ctx.config, max_ticks=ctx.resolved_max_ticks, tables=params)
    next_lower_h = carry.lower_hidden
    next_l0_h = carry.l0_hidden
    next_last_lower = carry.last_lower_action
    next_directive = carry.active_directive

    if ctx.lower_policy is not None:
        l2_order_obs = project_l2_order_obs(orders, carry.state.agents)
        cand_l1_act, cand_lower_h = eval_frozen_policy_per_agent(
            ctx.lower_policy, obs_all, carry.lower_hidden, carry.done, suffix_all=l2_order_obs
        )
        if ctx.l0_policy is not None:
            cand_directive = decode_l1_directive(cand_l1_act[..., :L1_ACTION_DIM], carry.state.agents)
            if ctx.lower_stride > 1:
                update_lower = (carry.state.tick % jnp.int32(ctx.lower_stride)) == jnp.int32(0)
                l1_act = jnp.where(update_lower[:, None, None], cand_l1_act, carry.last_lower_action)
                next_lower_h = jnp.where(update_lower[:, None, None], cand_lower_h, carry.lower_hidden)
                next_directive = _select_lane_mask(update_lower, cand_directive, carry.active_directive)
            else:
                l1_act = cand_l1_act
                next_lower_h = cand_lower_h
                next_directive = cand_directive
            next_last_lower = l1_act

            l1_dir_obs = project_l1_directive_obs(next_directive, carry.state.agents)
            l0_flat, next_l0_h = eval_frozen_policy_per_agent(
                ctx.l0_policy, obs_all, carry.l0_hidden, carry.done, suffix_all=l1_dir_obs
            )
            ctrl_act = _decode_per_agent_flat_actions(
                l0_flat,
                batch_size=ctx.resolved_batch,
                num_agents=ctx.num_agents,
                controlled_agent=ctx.controlled_agent,
            )
            if carry.state.gear is None:
                ctrl_act = ctrl_act._replace(gear_toggles=None)
            return ctrl_act, next_lower_h, next_l0_h, next_last_lower, next_directive

        if ctx.lower_stride > 1:
            update_lower = (carry.state.tick % jnp.int32(ctx.lower_stride)) == jnp.int32(0)
            l1_flat = jnp.where(update_lower[:, None, None], cand_l1_act, carry.last_lower_action)
            next_lower_h = jnp.where(update_lower[:, None, None], cand_lower_h, carry.lower_hidden)
        else:
            l1_flat = cand_l1_act
            next_lower_h = cand_lower_h
        next_last_lower = l1_flat
        ctrl_act = _decode_per_agent_flat_actions(
            l1_flat,
            batch_size=ctx.resolved_batch,
            num_agents=ctx.num_agents,
            controlled_agent=ctx.controlled_agent,
        )
        if carry.state.gear is None:
            ctrl_act = ctrl_act._replace(gear_toggles=None)
        return ctrl_act, next_lower_h, next_l0_h, next_last_lower, next_directive

    assert ctx.l0_policy is not None
    next_directive = _bot_order_to_l1_directive(orders, carry.state.agents)
    l1_dir_obs = project_l1_directive_obs(next_directive, carry.state.agents)
    l0_flat, next_l0_h = eval_frozen_policy_per_agent(
        ctx.l0_policy, obs_all, carry.l0_hidden, carry.done, suffix_all=l1_dir_obs
    )
    l0_act = _decode_per_agent_flat_actions(
        l0_flat,
        batch_size=ctx.resolved_batch,
        num_agents=ctx.num_agents,
        controlled_agent=ctx.controlled_agent,
    )
    if carry.state.gear is None:
        l0_act = l0_act._replace(gear_toggles=None)
    return l0_act, next_lower_h, next_l0_h, next_last_lower, next_directive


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
        validate_lower_policy_obs_dim(lower_policy, caps, role="lower policy")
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
) -> tuple[SimState, jax.Array]:
    """Reset the underlying simulator state for the Level-2 commander environment."""
    k_reset, k_def, k_mask = jax.random.split(key, 3)
    sim_state, full_obs = sim_reset(k_reset, params, ctx.config, batch_size=ctx.resolved_batch, rules=ctx.active_rules)
    obs_dirty = False
    if randomize_stage and ctx.active_rules.num_stages > 1:
        k_stage = jax.random.fold_in(key, 7)
        sim_state = randomize_episode_stage(k_stage, sim_state, params, ctx.active_rules, config=ctx.config)
        obs_dirty = True
    if randomize_round_clock:
        k_clock = jax.random.fold_in(key, 8)
        sim_state = randomize_episode_round_clock(
            k_clock, sim_state, ctx.active_rules, max_ticks=ctx.resolved_max_ticks
        )
        obs_dirty = True
    if var_defenders:
        sim_state = _apply_variable_defenders(
            k_def,
            sim_state,
            attacking_team=ctx.active_rules.attacking_team,
            min_defenders=ctx.min_defenders,
            max_defenders=ctx.max_defenders,
        )
        obs_dirty = True
    if obs_dirty:
        full_obs = _build_obs(sim_state, ctx.config, max_ticks=ctx.resolved_max_ticks, tables=params)
    sampled_mask = _resolve_controlled_mask_tensor(
        ctx.mask_fn(k_mask, sim_state, params, ctx.config),
        ctx.resolved_batch,
        ctx.num_agents,
    )
    ctrl_mask = sampled_mask & sim_state.agents.active_mask
    sim_state = sim_state._replace(controlled_mask=ctrl_mask)
    obs = extract_commander_obs(
        full_obs,
        sim_state,
        controlled_agent=ctx.controlled_agent,
        controlled_mask=ctrl_mask,
        team_commander=True,
        max_ticks=ctx.resolved_max_ticks,
        attacking_team=ctx.active_rules.attacking_team,
        tables=params,
    )
    return sim_state, obs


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
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, SimStaticTables],
]:
    """Build a Level-2 Team Commander environment with multi-bot order execution and partial control."""
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    resolved_lower_stride = _resolve_lower_policy_stride(lower_policy, lower_stride)
    var_defenders = _validate_defender_range(min_defenders, max_defenders)
    num_agents = config.caps.agents
    _validate_commander_lower_policies(
        config.caps,
        controlled_agent=controlled_agent,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
    )
    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    step_obs_dim = commander_obs_dim(config.caps)
    max_decision_steps = max(1, math.ceil(resolved_max_ticks / decision_stride))
    mask_fn = (
        controlled_mask_fn
        if controlled_mask_fn is not None
        else make_partial_control_mask_fn(
            controlled_agent=controlled_agent,
            partial_control_prob=partial_control_prob,
            min_controlled_bots=min_controlled_bots,
        )
    )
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
        orders = decode_commander_action(action, sim_state, params, prev_orders=state.active_orders)
        sub_keys = jax.random.split(key, decision_stride)
        init_carry = _init_hier_stride_carry(
            state,
            resolved_batch=resolved_batch,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )

        def _body(carry: _HierStrideCarry, tick_key: PRNGKey) -> tuple[_HierStrideCarry, None]:
            k_ord, k_tick = jax.random.split(tick_key)
            ctrl_action, next_lower_h, next_l0_h, next_last_lower, next_directive = _commander_tick_ctrl_action(
                ctx, k_ord, carry, orders, params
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
            )
            step_obs = extract_commander_obs(
                out.obs,
                stepped_state,
                controlled_agent=controlled_agent,
                controlled_mask=active_mask,
                team_commander=True,
                max_ticks=resolved_max_ticks,
                attacking_team=active_rules.attacking_team,
                tables=params,
            )
            next_carry = _update_hier_stride_carry(
                carry,
                stepped_state=stepped_state,
                next_lower_h=next_lower_h,
                next_l0_h=next_l0_h,
                next_last_lower_action=next_last_lower,
                next_active_directive=next_directive,
                step_obs=step_obs,
                step_reward=_compute_hier_step_reward(
                    carry.state,
                    stepped_state,
                    out,
                    controlled_agent=controlled_agent,
                    attacking_team=active_rules.attacking_team,
                    reward_shaping=reward_shaping,
                    controlled_mask=active_mask,
                ),
                out=out,
            )
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, sub_keys)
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
    )


__all__ = [
    "COMMANDER_ACTION_DIM",
    "COMMANDER_ASSIGN_SLOTS",
    "COMMANDER_GROUP_ORDER_DIM",
    "COMMANDER_KEEP_DIM",
    "COMMANDER_TARGET_OFFSET_SCALE",
    "GOAL_HOLD",
    "GOAL_LEAVE",
    "GOAL_MOVE",
    "GOAL_TAKE",
    "HIERARCHY_VERSION",
    "L1_ACTION_DIM",
    "L1_DIRECTIVE_DIM",
    "L1_TARGET_SCALE",
    "L2_ORDER_DIM",
    "L2_ORDER_DIST_SCALE",
    "MAX_COMMANDER_GROUPS",
    "BotOrder",
    "HierarchicalEnvState",
    "L0DirectiveEnvState",
    "L1Directive",
    "blend_order_and_lower_action",
    "build_differential_lr_optimizer",
    "decode_commander_action",
    "decode_l1_directive",
    "decode_l1_directive_xy_yaw",
    "empty_bot_order",
    "empty_l1_directive",
    "eval_frozen_policy_per_agent",
    "eval_frozen_policy_single",
    "l0_directive_obs_dim",
    "l1_order_obs_dim",
    "make_level1_hierarchical_env",
    "make_level2_commander_env",
    "make_level2_commander_env_from_map_spec",
    "make_partial_control_mask_fn",
    "modulate_l0_action_with_l1",
    "order_following_sim_action",
    "policy_hidden_dim",
    "project_l1_directive_obs",
    "project_l1_directive_obs_xy_yaw",
    "project_l2_order_obs",
    "sample_synthetic_l1_directives",
    "validate_lower_policy_obs_dim",
    "wrap_level0_env_with_synthetic_directives",
]
