"""Goal-conditioned hierarchy types, directive/order projections, and synthetic L0 wrapper.

Defines the shared PyTree containers (:class:`L1Directive`, :class:`BotOrder`,
:class:`HierarchicalEnvState`, :class:`L0DirectiveEnvState`), action/observation dimension
constants, world-anchored directive and order encoding/projection helpers, and standalone
synthetic directive sampling for goal-conditioned Level-0 training.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from typing import Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core.adapters import _select_lane_mask, decode_flat_ordnance_kind
from mapgen.sim.core.adapters_actions import FLAT_DEPLOY_UTILITY_IDX, MAX_YAW_DELTA_DEG
from mapgen.sim.core.explosives import (
    NUM_L1_UTILITY_CHOICES,
    NUM_ORD_KINDS,
    ORD_FRAG,
    ORD_NONE,
    agent_ordnance_stock,
    latch_ordered_utility_kind,
    underbarrel_ordnance_kind,
)
from mapgen.sim.core.movement import _lookup_area_grid_candidates, wrap_yaw
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_STAND,
    TEAM_NONE,
    BucketCaps,
    SimState,
    SimStaticTables,
    init_empty_state,
    lookup_walk_dist,
    lookup_walk_next,
    valid_mask,
)
from mapgen.sim.core.step_obs import l0_obs_dim, obs_dim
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
from mapgen.sim.hullfield import CELL

# Goal-conditioned hierarchy version and directive/order dimensions.
HIERARCHY_VERSION: Final[int] = 2
L1_UTILITY_SLICE: Final[tuple[int, int]] = (4, 4 + NUM_L1_UTILITY_CHOICES)
L1_ACTION_DIM: Final[int] = 4 + NUM_L1_UTILITY_CHOICES
LEGACY_V2_L1_ACTION_DIM: Final[int] = 4 + NUM_ORD_KINDS
LEGACY_L1_ACTION_DIM: Final[int] = 6
L1_BINARY_ACTION_INDICES: Final[tuple[int, ...]] = ()
L1_CATEGORICAL_ACTION_SLICES: Final[tuple[tuple[int, int], ...]] = (L1_UTILITY_SLICE,)
L1_DIRECTIVE_DIM: Final[int] = 6 + (NUM_ORD_KINDS - 1)
LEGACY_L1_DIRECTIVE_DIM: Final[int] = 8
L1_TARGET_SCALE: Final[float] = 1024.0
L2_ORDER_DIM: Final[int] = 10
L2_ORDER_DIST_SCALE: Final[float] = 2048.0

# Synthetic L1 directive sampling proportions for standalone L0 goal-conditioned training.
_SYNTH_NO_DIRECTIVE_PROB: Final[float] = 0.0
_SYNTH_TACTICAL_DIRECTIVE_PROB: Final[float] = 0.55
_SYNTH_UTILITY_SAFE_DIST_U: Final[float] = 250.0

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

_DIRECTIVE_MOVE_PROGRESS_SCALE: Final[float] = 0.0036
_DIRECTIVE_MOVE_DELTA_CLIP: Final[float] = 500.0
_DIRECTIVE_LOOK_ALIGN_REWARD: Final[float] = 0.002
_DIRECTIVE_UTILITY_THROW_REWARD: Final[float] = 0.25
_DIRECTIVE_WRONG_UTILITY_PENALTY: Final[float] = -0.08
_DIRECTIVE_UNCOMMANDED_THROW_PENALTY: Final[float] = -0.05
_UNCOMMANDED_UTILITY_PRESS_PENALTY: Final[float] = 0.0
_NO_VIS_EXTREME_PITCH_PENALTY: Final[float] = -0.008
_NO_VIS_PITCH_LIMIT_DEG: Final[float] = 15.0
_NO_VIS_SPIN_PENALTY: Final[float] = 0.002
_NO_VIS_SPIN_PENALTY_FREE_ERR_DEG: Final[float] = 20.0
_NO_VIS_TRANSIT_CROUCH_PENALTY: Final[float] = 0.003
_NO_VIS_CROUCH_PENALTY: Final[float] = 0.0
_NO_VIS_TRANSIT_DIST_U: Final[float] = 150.0
_STUCK_WALK_CMD_THRESHOLD: Final[float] = 0.25
_STUCK_WALK_SPEED_FRAC: Final[float] = 0.25
_STUCK_WALK_BASE_SPEED: Final[float] = 145.0
_STUCK_WALK_MIN_SPEED: Final[float] = 20.0
_STUCK_WALK_PENALTY: Final[float] = -0.003

# Synthetic L2 order sampling and outcome-based order-progress shaping for L1 training.
_L2_ORDER_PROGRESS_SCALE: Final[float] = 0.002
_L2_ORDER_DELTA_CLIP: Final[float] = 500.0
_L2_ORDER_HOLD_BONUS: Final[float] = 0.002
_L2_ORDER_ARRIVE_RADIUS: Final[float] = 128.0
_L2_ORDER_LEAVE_MAX_DIST: Final[float] = 1024.0
_L2_ORDER_RENEW_TICKS: Final[int] = 180
_NAV_DIST_FINITE_LIMIT: Final[float] = 1e8
_STRAIGHT_LINE_FREE_STEPS: Final[int] = 32
_STRAIGHT_LINE_FREE_MAX_DIST_U: Final[float] = 512.0
_STRAIGHT_LINE_FREE_MAX_Z_DIFF_U: Final[float] = 96.0
MIN_ORDER_ROUTE_COVERAGE: Final[float] = 0.95
MAX_COMPACT_ROUTED_TARGETS: Final[int] = 512
_COMPACT_PROBE_ROWS: Final[int] = 64


class L1Directive(NamedTuple):
    """World-anchored per-agent tactical directive issued by Level-1 to Level-0."""

    has_directive: jax.Array  # bool[B, A] (or bool[...])
    target_xy: jax.Array  # float32[B, A, 2] (or float32[..., 2])
    watch_yaw: jax.Array  # float32[B, A] (or float32[...]) in degrees
    urgency: jax.Array  # float32[B, A] (or float32[...]) in [0.0, 1.0]
    utility_intent: jax.Array  # bool[B, A] (or bool[...]); True iff utility_kind > ORD_NONE
    utility_kind: jax.Array  # int8[B, A] (or int8[...]) in 0..8 (ORD_NONE..ORD_GL_40MM_SMOKE)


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
    utility_fulfilled: jax.Array | None = None  # bool[B, A]  persisted while L1 repeats same utility_kind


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


class L0DirectiveEnvState(NamedTuple):
    """Environment state for standalone goal-conditioned Level-0 training with synthetic L1 directives."""

    sim_state: SimState
    directive: L1Directive
    utility_fulfilled: jax.Array  # bool[B, A]  True once ordered utility_kind was rewarded for current directive
    cooking_order_eligible: jax.Array | None = None  # bool[B, A]  latched (~utility_fulfilled) at cook start
    cooking_from_current_order: jax.Array | None = None  # bool[B, A]  False if order renewed mid-cook


def l0_directive_obs_dim(caps: BucketCaps) -> int:
    """Return L0 observation width with the 8-dim projected L1 directive suffix appended."""
    return l0_obs_dim(caps) + L1_DIRECTIVE_DIM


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
        utility_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def empty_bot_order(batch_size: int, num_agents: int) -> BotOrder:
    """Create a zeroed inactive :class:`BotOrder` PyTree."""
    return BotOrder(
        goal_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        target_xy=jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
        urgency=jnp.full((batch_size, num_agents), 0.5, dtype=jnp.float32),
        utility_intent=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        has_order=jnp.zeros((batch_size,), dtype=jnp.bool_),
    )


def decode_l1_directive_xy_yaw(
    action: jax.Array,
    pos_xy: jax.Array,
    yaw: jax.Array,
) -> L1Directive:
    """Decode L1 directive (14-dim current, 13-dim legacy v2, or 6-dim legacy v1) into :class:`L1Directive`."""
    act = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    act_dim = int(act.shape[-1])
    if act_dim not in (L1_ACTION_DIM, LEGACY_V2_L1_ACTION_DIM, LEGACY_L1_ACTION_DIM):
        raise ValueError(
            f"Expected trailing L1 action dim {L1_ACTION_DIM}, {LEGACY_V2_L1_ACTION_DIM}, or "
            f"{LEGACY_L1_ACTION_DIM}, got shape {act.shape}"
        )
    pos = jnp.asarray(pos_xy, dtype=jnp.float32)
    yaw_f = jnp.asarray(yaw, dtype=jnp.float32)
    yaw_rad = jnp.deg2rad(yaw_f)
    cos_y = jnp.cos(yaw_rad)
    sin_y = jnp.sin(yaw_rad)
    fwd_xy = jnp.stack([cos_y, sin_y], axis=-1)
    right_xy = jnp.stack([sin_y, -cos_y], axis=-1)

    if act_dim == LEGACY_L1_ACTION_DIM:
        has_directive = act[..., 0] > jnp.float32(0.0)
        move_fwd_rel = act[..., 1]
        move_right_rel = act[..., 2]
        watch_delta = act[..., 3]
        urgency_raw = act[..., 4]
        wants_frag = has_directive & (act[..., 5] > jnp.float32(0.0))
        utility_kind = jnp.where(wants_frag, jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE))
    else:
        has_directive = jnp.ones(act.shape[:-1], dtype=jnp.bool_)
        move_fwd_rel = act[..., 0]
        move_right_rel = act[..., 1]
        watch_delta = act[..., 2]
        urgency_raw = act[..., 3]
        utility_kind = jnp.argmax(act[..., 4:act_dim], axis=-1).astype(jnp.int8)

    offset_xy = (move_fwd_rel[..., None] * fwd_xy + move_right_rel[..., None] * right_xy) * jnp.float32(L1_TARGET_SCALE)
    target_xy = (pos + offset_xy).astype(jnp.float32)
    watch_yaw = wrap_yaw(yaw_f + watch_delta * jnp.float32(180.0)).astype(jnp.float32)
    urgency = jnp.clip(jnp.float32(0.5) * (urgency_raw + jnp.float32(1.0)), jnp.float32(0.0), jnp.float32(1.0))
    utility_intent = (utility_kind > jnp.int8(ORD_NONE)) & (utility_kind < jnp.int8(NUM_ORD_KINDS))
    return L1Directive(
        has_directive=has_directive,
        target_xy=target_xy,
        watch_yaw=watch_yaw,
        urgency=urgency.astype(jnp.float32),
        utility_intent=utility_intent,
        utility_kind=utility_kind,
    )


def decode_l1_directive(action: jax.Array, agents: Any) -> L1Directive:
    """Anchor L1 continuous action ``[..., 6]`` into world-frame :class:`L1Directive` using ``agents``."""
    return decode_l1_directive_xy_yaw(action, agents.pos[..., :2], agents.yaw)


def _route_project_target_xy_dist(
    pos_xy: jax.Array,
    target_xy: jax.Array,
    *,
    cur_area: jax.Array | None = None,
    target_area: jax.Array | None = None,
    tables: SimStaticTables | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(steer_diff_xy, eff_dist)`` using navmesh ``walk_next`` when ``tables`` is provided.

    When ``tables is None``, returns direct Euclidean ``(target_xy - pos_xy, norm(target_xy - pos_xy))``.
    When ``tables`` is provided, routes through ``area_centers[walk_next[cur_area, target_area], :2]``
    with smooth route distance whenever ``~(same_area | straight_free)`` and a valid nav route exists;
    otherwise keeps the direct Euclidean vector and distance.
    """
    pos = pos_xy.astype(jnp.float32)
    tgt = target_xy.astype(jnp.float32)
    direct_diff = tgt - pos
    direct_dist = jnp.linalg.norm(direct_diff, axis=-1)
    if tables is None:
        return direct_diff, direct_dist

    squeeze_m = pos.ndim == 2
    p_bm = pos[:, None, :] if squeeze_m else pos
    t_bm = tgt[:, None, :] if squeeze_m else tgt
    if cur_area is None:
        c_bm = _resolve_target_area_xy(p_bm, tables)
    else:
        c_bm = (cur_area[:, None] if squeeze_m and cur_area.ndim == 1 else cur_area).astype(jnp.int32)
    if target_area is None:
        ta_bm = _resolve_target_area_xy(t_bm, tables)
    else:
        ta_bm = (target_area[:, None] if squeeze_m and target_area.ndim == 1 else target_area).astype(jnp.int32)

    route_dist, _reachable, same_area, walk_ok, straight_free, next_center_xy, next_area = _classify_route_with_next_bm(
        p_bm, c_bm, t_bm, ta_bm, tables
    )
    use_route = (~same_area) & (~straight_free) & walk_ok & (next_area != c_bm)
    route_diff_bm = next_center_xy - p_bm
    route_dir_ok = jnp.linalg.norm(route_diff_bm, axis=-1) >= jnp.float32(1e-3)
    direct_diff_bm = t_bm - p_bm
    direct_dist_bm = jnp.linalg.norm(direct_diff_bm, axis=-1)
    steer_diff_bm = jnp.where((use_route & route_dir_ok)[..., None], route_diff_bm, direct_diff_bm)
    eff_dist_bm = jnp.where(use_route, route_dist, direct_dist_bm)
    if squeeze_m:
        return steer_diff_bm[:, 0, :].astype(jnp.float32), eff_dist_bm[:, 0].astype(jnp.float32)
    return steer_diff_bm.astype(jnp.float32), eff_dist_bm.astype(jnp.float32)


def project_l1_directive_obs_xy_yaw(
    directive: L1Directive,
    pos_xy: jax.Array,
    yaw: jax.Array,
    *,
    cur_area: jax.Array | None = None,
    tables: SimStaticTables | None = None,
    target_area: jax.Array | None = None,
) -> jax.Array:
    """Re-project a world-anchored :class:`L1Directive` into each agent's current body frame ``[..., 14]``."""
    pos = jnp.asarray(pos_xy, dtype=jnp.float32)
    yaw_f = jnp.asarray(yaw, dtype=jnp.float32)
    yaw_rad = jnp.deg2rad(yaw_f)
    cos_y = jnp.cos(yaw_rad)
    sin_y = jnp.sin(yaw_rad)
    fwd_xy = jnp.stack([cos_y, sin_y], axis=-1)
    right_xy = jnp.stack([sin_y, -cos_y], axis=-1)

    active = directive.has_directive.astype(jnp.bool_)

    diff_xy, eff_dist = _route_project_target_xy_dist(
        pos,
        directive.target_xy.astype(jnp.float32),
        cur_area=cur_area,
        target_area=target_area,
        tables=tables,
    )
    dir_dist = jnp.linalg.norm(diff_xy, axis=-1)
    has_dist = dir_dist >= jnp.float32(1e-3)
    safe_dist = jnp.where(has_dist, dir_dist, jnp.float32(1.0))
    unit_xy = jnp.where(has_dist[..., None], diff_xy / safe_dist[..., None], jnp.zeros_like(diff_xy))

    move_dir_fwd = jnp.where(active & has_dist, jnp.sum(unit_xy * fwd_xy, axis=-1), jnp.float32(0.0))
    move_dir_right = jnp.where(active & has_dist, jnp.sum(unit_xy * right_xy, axis=-1), jnp.float32(0.0))
    move_dist_norm = jnp.where(
        active,
        jnp.clip(eff_dist / jnp.float32(L1_TARGET_SCALE), jnp.float32(0.0), jnp.float32(1.0)),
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
    uk = directive.utility_kind.astype(jnp.int32)
    ord_codes = jnp.arange(1, NUM_ORD_KINDS, dtype=jnp.int32)
    util_one_hot = jnp.where(
        active[..., None],
        (uk[..., None] == ord_codes).astype(jnp.float32),
        jnp.float32(0.0),
    )

    scalars = jnp.stack(
        [
            move_dir_fwd,
            move_dir_right,
            move_dist_norm,
            watch_dir_fwd,
            watch_dir_right,
            urgency,
        ],
        axis=-1,
    ).astype(jnp.float32)
    return jnp.concatenate([scalars, util_one_hot], axis=-1).astype(jnp.float32)


def project_l1_directive_obs_xy_yaw_v5(
    directive: L1Directive,
    pos_xy: jax.Array,
    yaw: jax.Array,
    *,
    cur_area: jax.Array | None = None,
    tables: SimStaticTables | None = None,
    target_area: jax.Array | None = None,
) -> jax.Array:
    """Project a world-anchored :class:`L1Directive` into legacy v5 8-dim body-frame observation."""
    v6 = project_l1_directive_obs_xy_yaw(
        directive,
        pos_xy,
        yaw,
        cur_area=cur_area,
        tables=tables,
        target_area=target_area,
    )
    active_f = directive.has_directive.astype(jnp.float32)[..., None]
    util_any = jnp.where(
        directive.has_directive.astype(jnp.bool_),
        (directive.utility_kind > jnp.int8(ORD_NONE)).astype(jnp.float32),
        jnp.float32(0.0),
    )[..., None]
    return jnp.concatenate([active_f, v6[..., :6], util_any], axis=-1).astype(jnp.float32)


def slice_l1_directive_agent(directive: L1Directive, agent_idx: int) -> L1Directive:
    """Slice a batched ``[B, A, ...]`` :class:`L1Directive` down to one agent ``[B, ...]``."""
    return L1Directive(
        has_directive=directive.has_directive[:, agent_idx],
        target_xy=directive.target_xy[:, agent_idx, :],
        watch_yaw=directive.watch_yaw[:, agent_idx],
        urgency=directive.urgency[:, agent_idx],
        utility_intent=directive.utility_intent[:, agent_idx],
        utility_kind=directive.utility_kind[:, agent_idx],
    )


def _slice_l1_directive_team(directive: L1Directive, n_att: int) -> L1Directive:
    """Slice a batched ``[B, A, ...]`` :class:`L1Directive` down to attacking team ``[B, n_att, ...]``."""
    return L1Directive(
        has_directive=directive.has_directive[:, :n_att],
        target_xy=directive.target_xy[:, :n_att, :],
        watch_yaw=directive.watch_yaw[:, :n_att],
        urgency=directive.urgency[:, :n_att],
        utility_intent=directive.utility_intent[:, :n_att],
        utility_kind=directive.utility_kind[:, :n_att],
    )


def _slice_and_resolve_team_directive(
    directive: L1Directive,
    n_att: int,
    tables: SimStaticTables,
) -> tuple[L1Directive, jax.Array]:
    """Slice ``directive`` to the first ``n_att`` agents and pre-resolve their target nav areas."""
    sliced = _slice_l1_directive_team(directive, n_att)
    return sliced, _resolve_target_area_xy(sliced.target_xy, tables)


def project_l1_directive_obs(
    directive: L1Directive,
    agents: Any,
    *,
    tables: SimStaticTables | None = None,
    target_area: jax.Array | None = None,
) -> jax.Array:
    """Re-project a world-anchored :class:`L1Directive` into ``agents`` body frame ``float32[B, A, 14]``."""
    return project_l1_directive_obs_xy_yaw(
        directive,
        agents.pos[..., :2],
        agents.yaw,
        cur_area=getattr(agents, "area_idx", None),
        tables=tables,
        target_area=target_area,
    )


def project_l1_directive_obs_agent(
    directive: L1Directive,
    agents: Any,
    agent_idx: int,
    *,
    tables: SimStaticTables | None = None,
    target_area: jax.Array | None = None,
) -> jax.Array:
    """Re-project a world-anchored :class:`L1Directive` for one agent ``agent_idx`` into ``float32[B, 14]``."""
    area_idx = getattr(agents, "area_idx", None)
    cur_area = None if area_idx is None else area_idx[:, agent_idx]
    return project_l1_directive_obs_xy_yaw(
        slice_l1_directive_agent(directive, agent_idx),
        agents.pos[:, agent_idx, :2],
        agents.yaw[:, agent_idx],
        cur_area=cur_area,
        tables=tables,
        target_area=target_area,
    )


def project_l1_directive_obs_v5(
    directive: L1Directive,
    agents: Any,
    *,
    tables: SimStaticTables | None = None,
    target_area: jax.Array | None = None,
) -> jax.Array:
    """Re-project a world-anchored :class:`L1Directive` into legacy v5 ``float32[B, A, 8]``."""
    return project_l1_directive_obs_xy_yaw_v5(
        directive,
        agents.pos[..., :2],
        agents.yaw,
        cur_area=getattr(agents, "area_idx", None),
        tables=tables,
        target_area=target_area,
    )


def project_l2_order_obs(
    order: BotOrder,
    agents: Any,
    *,
    tables: SimStaticTables | None = None,
    target_area: jax.Array | None = None,
) -> jax.Array:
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

    diff_xy, eff_dist = _route_project_target_xy_dist(
        pos_xy,
        order.target_xy.astype(jnp.float32),
        cur_area=getattr(agents, "area_idx", None),
        target_area=target_area,
        tables=tables,
    )
    dir_dist = jnp.linalg.norm(diff_xy, axis=-1)
    has_dist = dir_dist >= jnp.float32(1e-3)
    safe_dist = jnp.where(has_dist, dir_dist, jnp.float32(1.0))
    unit_xy = jnp.where(has_dist[..., None], diff_xy / safe_dist[..., None], jnp.zeros_like(diff_xy))

    target_fwd = jnp.where(active & has_dist, jnp.sum(unit_xy * fwd_xy, axis=-1), jnp.float32(0.0))
    target_right = jnp.where(active & has_dist, jnp.sum(unit_xy * right_xy, axis=-1), jnp.float32(0.0))
    target_dist_norm = jnp.where(
        active,
        jnp.clip(eff_dist / jnp.float32(L2_ORDER_DIST_SCALE), jnp.float32(0.0), jnp.float32(1.0)),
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
    util_intent = has_dir & order.utility_intent.astype(jnp.bool_)
    util_kind = jnp.where(util_intent, jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE)).astype(jnp.int8)
    return L1Directive(
        has_directive=has_dir,
        target_xy=order.target_xy.astype(jnp.float32),
        watch_yaw=watch_yaw.astype(jnp.float32),
        urgency=jnp.clip(order.urgency.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
        utility_intent=util_intent,
        utility_kind=util_kind,
    )


class _CompactRoutedTargets(NamedTuple):
    """Compact routed target pool of width ``K = min(area_cap, MAX_COMPACT_ROUTED_TARGETS)``."""

    target_idx: jax.Array  # int32[K] or int32[B, K] (NO_INDEX padded)
    target_xy: jax.Array  # float32[K, 2] or float32[B, K, 2]
    cand_valid: jax.Array  # bool[B, A, K] routed & reachable from each agent's cur_area
    has_any: jax.Array  # bool[B, A]


def _select_best_probe_2d(
    cur_i: jax.Array,
    cur_valid: jax.Array,
    tables: SimStaticTables,
    *,
    eff_cap: int,
    num_areas_0: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Probe up to ``_COMPACT_PROBE_ROWS`` agents plus objectives and return the row with most routed columns."""
    flat_cur = cur_i.reshape(-1)
    flat_valid = cur_valid.reshape(-1)
    total = int(flat_cur.shape[0])
    if total <= _COMPACT_PROBE_ROWS:
        probe_areas = flat_cur
        probe_valid = flat_valid
    else:
        stride_idx = jnp.linspace(0, total - 1, _COMPACT_PROBE_ROWS, dtype=jnp.int32)
        probe_areas = flat_cur[stride_idx]
        probe_valid = flat_valid[stride_idx]
    if tables.objective_area_idx is not None:
        obj_idx = tables.objective_area_idx.reshape(-1).astype(jnp.int32)
        obj_valid = (obj_idx >= 0) & (obj_idx < num_areas_0) & (obj_idx < eff_cap)
        probe_areas = jnp.concatenate([probe_areas, obj_idx], axis=0)
        probe_valid = jnp.concatenate([probe_valid, obj_valid], axis=0)

    safe_probe = jnp.clip(probe_areas, 0, eff_cap - 1)
    probe_dist = tables.walk_dist[safe_probe, :eff_cap].astype(jnp.float32)
    probe_next = tables.walk_next[safe_probe, :eff_cap].astype(jnp.int32)
    area_ids = jnp.arange(eff_cap, dtype=jnp.int32)[None, :]
    probe_routed = (
        probe_valid[:, None]
        & (area_ids < num_areas_0)
        & (probe_next >= 0)
        & (probe_next < num_areas_0)
        & jnp.isfinite(probe_dist)
        & (probe_dist < jnp.float32(_NAV_DIST_FINITE_LIMIT))
    )
    counts = jnp.where(probe_valid, jnp.sum(probe_routed, axis=-1), jnp.int32(-1))
    best_m = jnp.argmax(counts)
    return probe_routed[best_m], probe_next[best_m], jnp.any(probe_valid)


def _select_best_probe_3d(
    cur_i: jax.Array,
    cur_valid: jax.Array,
    tables: SimStaticTables,
    *,
    eff_cap: int,
    num_areas_b1: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Probe up to 16 agents per batch lane on 3D ``walk_dist`` and return the row with most routed columns."""
    batch_size, num_agents = cur_i.shape
    b_vec = jnp.arange(batch_size, dtype=jnp.int32)
    max_a = min(num_agents, 16)
    if num_agents <= max_a:
        probe_areas = cur_i
        probe_valid = cur_valid
    else:
        a_idx = jnp.linspace(0, num_agents - 1, max_a, dtype=jnp.int32)
        probe_areas = cur_i[:, a_idx]
        probe_valid = cur_valid[:, a_idx]
    safe_probe = jnp.clip(probe_areas, 0, eff_cap - 1)
    probe_dist = tables.walk_dist[b_vec[:, None], safe_probe, :eff_cap].astype(jnp.float32)
    probe_next = tables.walk_next[b_vec[:, None], safe_probe, :eff_cap].astype(jnp.int32)
    area_ids = jnp.arange(eff_cap, dtype=jnp.int32)[None, None, :]
    num_areas_b11 = num_areas_b1 if num_areas_b1.ndim == 0 else num_areas_b1[:, :, None]
    probe_routed = (
        probe_valid[:, :, None]
        & (area_ids < num_areas_b11)
        & (probe_next >= 0)
        & (probe_next < num_areas_b11)
        & jnp.isfinite(probe_dist)
        & (probe_dist < jnp.float32(_NAV_DIST_FINITE_LIMIT))
    )
    counts = jnp.where(probe_valid, jnp.sum(probe_routed, axis=-1), jnp.int32(-1))
    best_m = jnp.argmax(counts, axis=-1)
    return probe_routed[b_vec, best_m], probe_next[b_vec, best_m]


def _compact_routed_targets_from_table_ba(
    cur_area: jax.Array,
    tables: SimStaticTables,
) -> _CompactRoutedTargets:
    """Fast O(1) routed-target pool extraction directly from compact ``walk_target_areas``."""
    batch_size, num_agents = cur_area.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_rows = min(int(tables.walk_dist.shape[-2]), int(tables.walk_next.shape[-2]))
    walk_cols = min(int(tables.walk_dist.shape[-1]), int(tables.walk_next.shape[-1]))
    if area_cap == 0 or walk_rows == 0 or walk_cols == 0 or tables.walk_target_areas is None:
        return _CompactRoutedTargets(
            target_idx=jnp.zeros((0,), dtype=jnp.int32),
            target_xy=jnp.zeros((0, 2), dtype=jnp.float32),
            cand_valid=jnp.zeros((batch_size, num_agents, 0), dtype=jnp.bool_),
            has_any=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        )

    num_areas = jnp.maximum(tables.num_areas.astype(jnp.int32), jnp.int32(0))
    num_areas_ba = num_areas if num_areas.ndim == 0 else num_areas[:, None]
    num_areas_ban = num_areas if num_areas.ndim == 0 else num_areas[:, None, None]
    cur_i = cur_area.astype(jnp.int32)
    cur_valid = (cur_i >= 0) & (cur_i < num_areas_ba) & (cur_i < walk_rows)
    safe_cur = jnp.clip(cur_i, 0, walk_rows - 1)
    b_vec = jnp.arange(batch_size, dtype=jnp.int32)

    wta = tables.walk_target_areas.astype(jnp.int32)[..., :walk_cols]
    if wta.ndim == 1:
        num_areas_0 = num_areas if num_areas.ndim == 0 else num_areas[0]
        target_idx = wta
        slot_valid = ((target_idx >= 0) & (target_idx < num_areas_0) & (target_idx < area_cap))[None, None, :]
        safe_tgt = jnp.clip(target_idx, 0, area_cap - 1)
        target_xy = centers[:, safe_tgt, :2] if centers.ndim == 3 else centers[safe_tgt, :2]
    else:
        num_areas_b1 = num_areas if num_areas.ndim == 0 else num_areas[:, None]
        target_idx = wta
        slot_valid = ((target_idx >= 0) & (target_idx < num_areas_b1) & (target_idx < area_cap))[:, None, :]
        safe_tgt = jnp.clip(target_idx, 0, area_cap - 1)
        target_xy = centers[b_vec[:, None], safe_tgt, :2] if centers.ndim == 3 else centers[safe_tgt, :2]

    if tables.walk_dist.ndim == 3:
        cand_dist = tables.walk_dist[b_vec[:, None], safe_cur, :walk_cols].astype(jnp.float32)
        cand_next = tables.walk_next[b_vec[:, None], safe_cur, :walk_cols].astype(jnp.int32)
    else:
        cand_dist = tables.walk_dist[safe_cur, :walk_cols].astype(jnp.float32)
        cand_next = tables.walk_next[safe_cur, :walk_cols].astype(jnp.int32)

    cand_valid = (
        cur_valid[:, :, None]
        & slot_valid
        & (cand_next >= 0)
        & (cand_next < num_areas_ban)
        & jnp.isfinite(cand_dist)
        & (cand_dist < jnp.float32(_NAV_DIST_FINITE_LIMIT))
    )
    return _CompactRoutedTargets(
        target_idx=target_idx,
        target_xy=target_xy.astype(jnp.float32),
        cand_valid=cand_valid,
        has_any=jnp.any(cand_valid, axis=-1),
    )


def _compact_routed_targets_ba(
    cur_area: jax.Array,
    tables: SimStaticTables,
) -> _CompactRoutedTargets:
    """Extract a compact ``K <= MAX_COMPACT_ROUTED_TARGETS`` routed target pool without ``[B, A, N_areas]`` tensors.

    Uses ``tables.walk_target_areas`` directly in O(1) for compact sparse walk tables;
    for legacy dense tables, probes up to ``_COMPACT_PROBE_ROWS`` strided agents (plus
    objective areas) per map and compacts routed columns with ``jnp.nonzero(..., size=K)``.
    """
    if tables.walk_target_col is not None and tables.walk_target_areas is not None:
        return _compact_routed_targets_from_table_ba(cur_area, tables)
    batch_size, num_agents = cur_area.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cap = min(int(tables.walk_dist.shape[-1]), int(tables.walk_next.shape[-1]))
    eff_cap = min(area_cap, walk_cap)
    k_cap = min(eff_cap, MAX_COMPACT_ROUTED_TARGETS)
    if k_cap == 0:
        return _CompactRoutedTargets(
            target_idx=jnp.zeros((0,), dtype=jnp.int32),
            target_xy=jnp.zeros((0, 2), dtype=jnp.float32),
            cand_valid=jnp.zeros((batch_size, num_agents, 0), dtype=jnp.bool_),
            has_any=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        )

    num_areas = jnp.maximum(tables.num_areas.astype(jnp.int32), jnp.int32(0))
    num_areas_ba = num_areas if num_areas.ndim == 0 else num_areas[:, None]
    num_areas_ban = num_areas if num_areas.ndim == 0 else num_areas[:, None, None]
    cur_i = cur_area.astype(jnp.int32)
    cur_valid = (cur_i >= 0) & (cur_i < num_areas_ba) & (cur_i < eff_cap)
    safe_cur = jnp.clip(cur_i, 0, eff_cap - 1)
    area_ids = jnp.arange(eff_cap, dtype=jnp.int32)

    if tables.walk_dist.ndim == 2:
        num_areas_0 = num_areas if num_areas.ndim == 0 else num_areas[0]
        ref_routed, ref_next, any_probe = _select_best_probe_2d(
            cur_i, cur_valid, tables, eff_cap=eff_cap, num_areas_0=num_areas_0
        )
        ref_multi = ref_routed & (ref_next != area_ids)
        use_multi = (jnp.sum(ref_routed) > jnp.int32(k_cap)) & jnp.any(ref_multi)
        routed_mask = jnp.where(use_multi, ref_multi, ref_routed)
        col_mask = jnp.where(any_probe & jnp.any(routed_mask), routed_mask, area_ids < num_areas_0)
        target_idx = jnp.nonzero(col_mask, size=k_cap, fill_value=NO_INDEX)[0].astype(jnp.int32)
        slot_valid = ((target_idx >= 0) & (target_idx < num_areas_0) & (target_idx < eff_cap))[None, None, :]
        safe_tgt = jnp.clip(target_idx, 0, eff_cap - 1)
        cand_dist = tables.walk_dist[safe_cur[:, :, None], safe_tgt[None, None, :]].astype(jnp.float32)
        cand_next = tables.walk_next[safe_cur[:, :, None], safe_tgt[None, None, :]].astype(jnp.int32)
        target_xy = centers[:, safe_tgt, :2] if centers.ndim == 3 else centers[safe_tgt, :2]
    else:
        b_vec = jnp.arange(batch_size, dtype=jnp.int32)
        num_areas_b1 = num_areas if num_areas.ndim == 0 else num_areas[:, None]
        ref_routed, ref_next = _select_best_probe_3d(
            cur_i, cur_valid, tables, eff_cap=eff_cap, num_areas_b1=num_areas_b1
        )
        ref_multi = ref_routed & (ref_next != area_ids[None, :])
        use_multi = (jnp.sum(ref_routed, axis=-1, keepdims=True) > jnp.int32(k_cap)) & jnp.any(
            ref_multi, axis=-1, keepdims=True
        )
        routed_mask = jnp.where(use_multi, ref_multi, ref_routed)
        has_valid_b = jnp.any(cur_valid, axis=-1, keepdims=True) & jnp.any(routed_mask, axis=-1, keepdims=True)
        col_mask = jnp.where(has_valid_b, routed_mask, area_ids[None, :] < num_areas_b1)
        target_idx = jax.vmap(lambda m: jnp.nonzero(m, size=k_cap, fill_value=NO_INDEX)[0].astype(jnp.int32))(col_mask)
        slot_valid = ((target_idx >= 0) & (target_idx < num_areas_b1) & (target_idx < eff_cap))[:, None, :]
        safe_tgt = jnp.clip(target_idx, 0, eff_cap - 1)
        cand_dist = tables.walk_dist[b_vec[:, None, None], safe_cur[:, :, None], safe_tgt[:, None, :]].astype(
            jnp.float32
        )
        cand_next = tables.walk_next[b_vec[:, None, None], safe_cur[:, :, None], safe_tgt[:, None, :]].astype(jnp.int32)
        target_xy = centers[b_vec[:, None], safe_tgt, :2] if centers.ndim == 3 else centers[safe_tgt, :2]

    cand_valid = (
        cur_valid[:, :, None]
        & slot_valid
        & (cand_next >= 0)
        & (cand_next < num_areas_ban)
        & jnp.isfinite(cand_dist)
        & (cand_dist < jnp.float32(_NAV_DIST_FINITE_LIMIT))
    )
    return _CompactRoutedTargets(
        target_idx=target_idx,
        target_xy=target_xy.astype(jnp.float32),
        cand_valid=cand_valid,
        has_any=jnp.any(cand_valid, axis=-1),
    )


def _snap_uncovered_xy_to_routed(
    raw_xy: jax.Array,
    pos_xy: jax.Array,
    cur_area: jax.Array,
    *,
    tables: SimStaticTables,
    compact: _CompactRoutedTargets,
) -> jax.Array:
    """Keep ``raw_xy`` when already covered (routed, same area, or SDF-free); else snap to nearest routed area."""
    if int(compact.cand_valid.shape[-1]) == 0:
        return raw_xy
    batch_size = int(raw_xy.shape[0])
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    raw_area = _resolve_target_area_xy(raw_xy, tables)
    _, raw_covered, _, _, _ = _classify_route_distance_bm(pos_xy, cur_area, raw_xy, raw_area, tables)
    tgt_xy = compact.target_xy[:, None, :, :] if compact.target_xy.ndim == 3 else compact.target_xy[None, None, :, :]
    diff = tgt_xy - raw_xy[:, :, None, :]
    d2 = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]
    nearest_k = jnp.argmin(jnp.where(compact.cand_valid, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    snapped_xy = compact.target_xy[b_idx, nearest_k] if compact.target_xy.ndim == 3 else compact.target_xy[nearest_k]
    return jnp.where((raw_covered | (~compact.has_any))[..., None], raw_xy, snapped_xy).astype(jnp.float32)


def _resolve_synth_objective_xy(
    state: SimState,
    tables: SimStaticTables,
    nav_xy: jax.Array,
    *,
    compact: _CompactRoutedTargets,
    local_radius_u: float,
) -> jax.Array:
    """Return ``obj_xy[B, A, 2]`` anchored to the routed objective area (or nearest routed area if clamped)."""
    if tables.objective_zones is None:
        return nav_xy
    batch_size, num_agents = state.agents.alive.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    num_areas = jnp.maximum(tables.num_areas.astype(jnp.int32), jnp.int32(1))
    b_vec = jnp.arange(batch_size, dtype=jnp.int32)
    zones = tables.objective_zones
    if zones.ndim == 3:
        safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
        obj_xy_b = zones[b_vec, safe_stage, :2].astype(jnp.float32)
    else:
        safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[0]) - 1)
        obj_xy_b = zones[safe_stage, :2].astype(jnp.float32)
    if tables.objective_area_idx is not None and area_cap > 0:
        obj_idx_tbl = tables.objective_area_idx.astype(jnp.int32)
        if obj_idx_tbl.ndim == 2:
            stage_b = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(obj_idx_tbl.shape[1]) - 1)
            obj_area_b = obj_idx_tbl[b_vec, stage_b]
        else:
            stage_b = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(obj_idx_tbl.shape[0]) - 1)
            obj_area_b = obj_idx_tbl[stage_b]
        obj_area_valid = (obj_area_b >= 0) & (obj_area_b < num_areas) & (obj_area_b < area_cap)
        safe_obj_area = jnp.clip(obj_area_b, 0, area_cap - 1)
        obj_area_xy_b = centers[b_vec, safe_obj_area, :2] if centers.ndim == 3 else centers[safe_obj_area, :2]
        obj_xy_b = jnp.where(obj_area_valid[:, None], obj_area_xy_b, obj_xy_b)
    obj_xy = jnp.broadcast_to(obj_xy_b[:, None, :], (batch_size, num_agents, 2))
    if local_radius_u <= 0.0:
        return obj_xy
    pos_xy = state.agents.pos[..., :2].astype(jnp.float32)
    to_obj = obj_xy - pos_xy
    obj_dist = jnp.hypot(to_obj[..., 0], to_obj[..., 1])
    clamp_scale = jnp.where(
        obj_dist > jnp.float32(local_radius_u),
        jnp.float32(local_radius_u) / jnp.maximum(obj_dist, jnp.float32(1e-3)),
        jnp.float32(1.0),
    )
    clamped_xy = pos_xy + to_obj * clamp_scale[..., None]
    return _snap_uncovered_xy_to_routed(
        clamped_xy,
        pos_xy,
        state.agents.area_idx.astype(jnp.int32),
        tables=tables,
        compact=compact,
    )


def _resolve_synth_objective_and_nav_xy(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    *,
    local_radius_u: float = 0.0,
    compact: _CompactRoutedTargets | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(obj_xy[B, A, 2], nav_xy[B, A, 2])`` for synthetic L1 tactical directive sampling."""
    batch_size, num_agents = state.agents.alive.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    num_areas = jnp.maximum(tables.num_areas.astype(jnp.int32), jnp.int32(1))
    k_global, k_routed, k_local = jax.random.split(key, 3)
    u_area = jax.random.uniform(k_global, (batch_size, num_agents), dtype=jnp.float32, minval=0.0, maxval=1.0)
    scale = num_areas.astype(jnp.float32) if num_areas.ndim == 0 else num_areas[:, None].astype(jnp.float32)
    rand_area_idx = jnp.minimum(jnp.floor(u_area * scale).astype(jnp.int32), max(area_cap - 1, 0))
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]

    cur_area = state.agents.area_idx.astype(jnp.int32)
    pool = _compact_routed_targets_ba(cur_area, tables) if compact is None else compact
    k_cap = int(pool.cand_valid.shape[-1])
    if area_cap > 0:
        fallback_xy = centers[b_idx, rand_area_idx, :2] if centers.ndim == 3 else centers[rand_area_idx, :2]
        if k_cap > 0:
            u_routed = jax.random.uniform(k_routed, (batch_size, num_agents, k_cap), dtype=jnp.float32)
            routed_k = jnp.argmax(jnp.where(pool.cand_valid, u_routed, jnp.float32(-1.0)), axis=-1).astype(jnp.int32)
            routed_xy = pool.target_xy[b_idx, routed_k] if pool.target_xy.ndim == 3 else pool.target_xy[routed_k]
            nav_xy = jnp.where(pool.has_any[..., None], routed_xy, fallback_xy)
        else:
            nav_xy = fallback_xy
    else:
        nav_xy = state.agents.pos[..., :2].astype(jnp.float32)

    if local_radius_u > 0.0 and k_cap > 0:
        pos_xy = state.agents.pos[..., :2].astype(jnp.float32)
        tgt_xy = pool.target_xy[:, None, :, :] if pool.target_xy.ndim == 3 else pool.target_xy[None, None, :, :]
        diff = tgt_xy - pos_xy[:, :, None, :]
        dist = jnp.hypot(diff[..., 0], diff[..., 1])
        min_local = min(100.0, 0.25 * float(local_radius_u))
        slot_ok = (
            (pool.target_idx >= 0)[:, None, :] if pool.target_idx.ndim == 2 else (pool.target_idx >= 0)[None, None, :]
        )
        base_local_pool = jnp.where(pool.has_any[..., None], pool.cand_valid, slot_ok)
        in_band = base_local_pool & (dist >= jnp.float32(min_local)) & (dist <= jnp.float32(local_radius_u))
        u_local = jax.random.uniform(k_local, (batch_size, num_agents, k_cap), dtype=jnp.float32)
        local_k = jnp.argmax(jnp.where(in_band, u_local, jnp.float32(-1.0)), axis=-1).astype(jnp.int32)
        local_nav_xy = pool.target_xy[b_idx, local_k] if pool.target_xy.ndim == 3 else pool.target_xy[local_k]
        nav_xy = jnp.where(jnp.any(in_band, axis=-1)[..., None], local_nav_xy, nav_xy)

    obj_xy = _resolve_synth_objective_xy(state, tables, nav_xy, compact=pool, local_radius_u=local_radius_u)
    return obj_xy, nav_xy


def sample_synthetic_l1_directives(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    *,
    utility_order_prob_scale: float = 1.0,
    local_radius_u: float = 0.0,
) -> L1Directive:
    """Sample world-anchored synthetic :class:`L1Directive`s for standalone goal-conditioned L0 training.

    Distribution per agent:
    - 30% no directive (``has_directive = False``, all zeros) so standalone L0 stays playable.
    - 50% tactical directives (move toward active objective / nav waypoint or hold an angle).
    - 20% noisy/random directives (random world offset, watch yaw, and urgency) for robustness.

    Directives specify the goal only and persist even when enemies appear.
    """
    if not math.isfinite(utility_order_prob_scale) or utility_order_prob_scale < 0.0:
        raise ValueError(f"utility_order_prob_scale must be finite and >= 0.0, got {utility_order_prob_scale}")
    if not math.isfinite(local_radius_u) or local_radius_u < 0.0:
        raise ValueError(f"local_radius_u must be finite and >= 0.0, got {local_radius_u}")
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    shape = (batch_size, num_agents)
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    k_mode, k_tac, k_area, k_hold_yaw, k_tac_urg, k_tac_util, k_rand_off, k_rand_yaw, k_rand_urg, k_rand_util, k_ord = (
        jax.random.split(key, 11)
    )

    u_mode = jax.random.uniform(k_mode, shape, dtype=jnp.float32)
    no_dir = u_mode < jnp.float32(_SYNTH_NO_DIRECTIVE_PROB)
    is_tactical = (~no_dir) & (u_mode < jnp.float32(_SYNTH_NO_DIRECTIVE_PROB + _SYNTH_TACTICAL_DIRECTIVE_PROB))
    has_directive = ~no_dir
    cur_area = agents.area_idx.astype(jnp.int32)
    compact = _compact_routed_targets_ba(cur_area, tables)
    obj_xy, nav_xy = _resolve_synth_objective_and_nav_xy(
        k_area, state, tables, local_radius_u=local_radius_u, compact=compact
    )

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
    tac_util_prob = min(1.0, 0.20 * float(utility_order_prob_scale))
    tac_utility = jax.random.uniform(k_tac_util, shape, dtype=jnp.float32) < jnp.float32(tac_util_prob)

    # Noisy/random directives for robustness to early untrained L1 outputs.
    # Keep short unobstructed offsets intact (paid via straight-line progress when free) and
    # snap obstructed unrouted offsets to the nearest routed nav area so orders never pay 0.
    rand_span = float(local_radius_u) if local_radius_u > 0.0 else L1_TARGET_SCALE
    rand_raw_xy = pos_xy + jax.random.uniform(
        k_rand_off, (batch_size, num_agents, 2), dtype=jnp.float32, minval=-rand_span, maxval=rand_span
    )
    rand_target_xy = _snap_uncovered_xy_to_routed(rand_raw_xy, pos_xy, cur_area, tables=tables, compact=compact)
    rand_watch_yaw = jax.random.uniform(k_rand_yaw, shape, dtype=jnp.float32, minval=-180.0, maxval=180.0)
    rand_urgency = jax.random.uniform(k_rand_urg, shape, dtype=jnp.float32, minval=0.0, maxval=1.0)
    rand_util_prob = min(1.0, 0.30 * float(utility_order_prob_scale))
    rand_utility = jax.random.uniform(k_rand_util, shape, dtype=jnp.float32) < jnp.float32(rand_util_prob)

    chosen_target_xy = jnp.where(is_tactical[..., None], tac_target_xy, rand_target_xy).astype(jnp.float32)
    target_dist = jnp.hypot(chosen_target_xy[..., 0] - pos_xy[..., 0], chosen_target_xy[..., 1] - pos_xy[..., 1])

    wants_util = has_directive & jnp.where(is_tactical, tac_utility, rand_utility)
    carried = agent_ordnance_stock(agents, state.pickups)[..., 1:NUM_ORD_KINDS] > jnp.int16(0)
    # Smoke (ORD_SMOKE=2 -> idx 1, ORD_GL_40MM_SMOKE=8 -> idx 7) has no self-damage;
    # all other ordnance requires a safe target distance (>= 250u) to prevent point-blank self-damage.
    safe_close = jnp.asarray([False, True, False, False, False, False, False, True], dtype=jnp.bool_)
    safe_ord_mask = safe_close[None, None, :] | (target_dist[..., None] >= jnp.float32(_SYNTH_UTILITY_SAFE_DIST_U))
    eligible_ord = carried & safe_ord_mask
    u_ord = jax.random.uniform(k_ord, (batch_size, num_agents, NUM_ORD_KINDS - 1), dtype=jnp.float32)
    avail_scores = jnp.where(eligible_ord, u_ord, jnp.float32(-1.0))
    any_eligible = jnp.any(eligible_ord, axis=-1)
    sampled_kind = jnp.where(
        any_eligible,
        jnp.argmax(avail_scores, axis=-1).astype(jnp.int8) + jnp.int8(1),
        jnp.int8(ORD_NONE),
    )
    utility_kind = jnp.where(wants_util, sampled_kind, jnp.int8(ORD_NONE)).astype(jnp.int8)

    return L1Directive(
        has_directive=has_directive,
        target_xy=jnp.where(
            has_directive[..., None],
            chosen_target_xy,
            jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32),
        ).astype(jnp.float32),
        watch_yaw=jnp.where(
            has_directive, jnp.where(is_tactical, tac_watch_yaw, rand_watch_yaw), jnp.zeros(shape, dtype=jnp.float32)
        ).astype(jnp.float32),
        urgency=jnp.where(
            has_directive, jnp.where(is_tactical, tac_urgency, rand_urgency), jnp.zeros(shape, dtype=jnp.float32)
        ).astype(jnp.float32),
        utility_intent=utility_kind > jnp.int8(ORD_NONE),
        utility_kind=utility_kind,
    )


def detect_deployed_ordnance_kind(
    prev_state: SimState,
    next_state: SimState,
    *,
    action: jax.Array | None = None,
    controlled_agent: int | None = None,
    n_att: int | None = None,
) -> jax.Array:
    """Detect the ``int8[B, A]`` ordnance kind (``0..8``) deployed by each agent on this tick."""
    batch_size, num_agents = prev_state.agents.alive.shape
    frag_decr = next_state.agents.frag_stock.astype(jnp.int32) < prev_state.agents.frag_stock.astype(jnp.int32)
    ub_decr = (
        (
            next_state.agents.weapon.underbarrel_ammo.astype(jnp.int32)
            < prev_state.agents.weapon.underbarrel_ammo.astype(jnp.int32)
        )
        & (next_state.agents.weapon.underbarrel_kind == prev_state.agents.weapon.underbarrel_kind)
        & (next_state.agents.weapon.weapon_id == prev_state.agents.weapon.weapon_id)
    )
    ub_ord = underbarrel_ordnance_kind(prev_state.agents.weapon.underbarrel_kind)

    ag_stock_decr = next_state.agents.ordnance_stock[:, :, 1:NUM_ORD_KINDS].astype(
        jnp.int32
    ) < prev_state.agents.ordnance_stock[:, :, 1:NUM_ORD_KINDS].astype(jnp.int32)
    if prev_state.pickups is not None and next_state.pickups is not None:
        pk_stock_decr = next_state.pickups.grenade_stock[:, :, 1:NUM_ORD_KINDS].astype(
            jnp.int32
        ) < prev_state.pickups.grenade_stock[:, :, 1:NUM_ORD_KINDS].astype(jnp.int32)
        stock_decr = ag_stock_decr | pk_stock_decr
    else:
        stock_decr = ag_stock_decr
    any_stock_decr = jnp.any(stock_decr, axis=-1)
    stock_kind = jnp.where(
        any_stock_decr,
        jnp.argmax(stock_decr.astype(jnp.int32), axis=-1).astype(jnp.int8) + jnp.int8(1),
        jnp.int8(ORD_NONE),
    )

    newly_spawned = (~prev_state.world.ordnance_active) & next_state.world.ordnance_active
    agent_ids = jnp.arange(num_agents, dtype=jnp.int32)[None, :, None]
    owner_match = newly_spawned[:, None, :] & (
        next_state.world.ordnance_owner[:, None, :].astype(jnp.int32) == agent_ids
    )
    world_kind = jnp.max(
        jnp.where(owner_match, next_state.world.ordnance_kind[:, None, :].astype(jnp.int8), jnp.int8(ORD_NONE)),
        axis=-1,
    ).astype(jnp.int8)

    detected = jnp.where(
        frag_decr,
        jnp.int8(ORD_FRAG),
        jnp.where(
            ub_decr & (ub_ord > jnp.int8(ORD_NONE)),
            ub_ord,
            jnp.where(any_stock_decr, stock_kind, world_kind),
        ),
    ).astype(jnp.int8)

    if action is not None and n_att is not None:
        newly_busy = (prev_state.agents.throw_busy_timer[:, :n_att] <= jnp.float32(0.0)) & (
            next_state.agents.throw_busy_timer[:, :n_att] > jnp.float32(0.0)
        )
        req_kind = decode_flat_ordnance_kind(jnp.asarray(action, dtype=jnp.float32)).reshape((batch_size, n_att))
        ctrl_det = detected[:, :n_att]
        fallback = jnp.where((ctrl_det == jnp.int8(ORD_NONE)) & newly_busy, req_kind, ctrl_det).astype(jnp.int8)
        detected = detected.at[:, :n_att].set(fallback)
    elif action is not None and controlled_agent is not None:
        newly_busy = (prev_state.agents.throw_busy_timer[:, controlled_agent] <= jnp.float32(0.0)) & (
            next_state.agents.throw_busy_timer[:, controlled_agent] > jnp.float32(0.0)
        )
        req_kind = decode_flat_ordnance_kind(jnp.asarray(action, dtype=jnp.float32))
        ctrl_det = detected[:, controlled_agent]
        fallback = jnp.where((ctrl_det == jnp.int8(ORD_NONE)) & newly_busy, req_kind, ctrl_det).astype(jnp.int8)
        detected = detected.at[:, controlled_agent].set(fallback)

    # An in-hand detonation (or death-drop) clears cooking_kind without starting throw_busy_timer;
    # it is NOT a released throw and must not earn utility obedience credit.
    in_hand_det = (
        (prev_state.agents.cooking_kind > jnp.int8(ORD_NONE))
        & (next_state.agents.cooking_kind == jnp.int8(ORD_NONE))
        & (next_state.agents.throw_busy_timer <= jnp.float32(0.0))
    )
    return jnp.where(in_hand_det, jnp.int8(ORD_NONE), detected).astype(jnp.int8)


def _directive_utility_obedience_term(
    deployed_kind: jax.Array,
    *,
    next_pos_xy: jax.Array,
    next_yaw: jax.Array,
    has_dir: jax.Array,
    target_xy: jax.Array,
    utility_kind: jax.Array,
    next_pitch: jax.Array | None = None,
    already_fulfilled: jax.Array | None = None,
    utility_throw_reward: float = _DIRECTIVE_UTILITY_THROW_REWARD,
) -> jax.Array:
    """Compute unscaled per-agent typed ordnance obedience reward for active L1 directives.

    When ``has_dir`` is True and an agent deploys ordnance (``deployed_kind > 0``):
    - ``utility_kind > 0`` and ``deployed_kind == utility_kind``: ``+0.25 * aim_align``
      (at most once per directive when ``already_fulfilled`` is tracked; zeroed if aimed
      straight down at feet with ``next_pitch < -45 deg``)
    - ``utility_kind > 0`` and ``deployed_kind != utility_kind``: ``-0.08`` (wrong utility item)
    - ``utility_kind == 0``: ``-0.05`` (uncommanded deployment)
    """
    deployed = deployed_kind.astype(jnp.int8)
    requested = utility_kind.astype(jnp.int8)
    did_deploy = deployed > jnp.int8(ORD_NONE)
    wants_util = requested > jnp.int8(ORD_NONE)
    exact_match = wants_util & (deployed == requested)
    wrong_kind = wants_util & (deployed != requested)

    diff_xy = target_xy.astype(jnp.float32) - next_pos_xy.astype(jnp.float32)
    dist = jnp.hypot(diff_xy[..., 0], diff_xy[..., 1])
    to_target_yaw = jnp.rad2deg(jnp.arctan2(diff_xy[..., 1], diff_xy[..., 0]))
    throw_yaw_err = jnp.deg2rad(wrap_yaw(next_yaw.astype(jnp.float32) - to_target_yaw))
    aim_align = jnp.where(
        dist >= jnp.float32(1e-3),
        jnp.maximum(jnp.cos(throw_yaw_err), jnp.float32(0.0)),
        jnp.float32(1.0),
    )
    if next_pitch is not None:
        pitch_f = next_pitch.astype(jnp.float32)
        pitch_align = jnp.where(
            pitch_f < jnp.float32(-45.0),
            jnp.float32(0.0),
            jnp.maximum(jnp.cos(jnp.deg2rad(pitch_f)), jnp.float32(0.0)),
        )
        aim_align = aim_align * pitch_align
    can_reward = (
        jnp.ones_like(exact_match, dtype=jnp.bool_)
        if already_fulfilled is None
        else (~already_fulfilled.astype(jnp.bool_))
    )
    commanded_rew = jnp.where(can_reward, jnp.float32(utility_throw_reward) * aim_align, jnp.float32(0.0))
    raw = jnp.where(
        exact_match,
        commanded_rew,
        jnp.where(
            wrong_kind,
            jnp.float32(_DIRECTIVE_WRONG_UTILITY_PENALTY),
            jnp.float32(_DIRECTIVE_UNCOMMANDED_THROW_PENALTY),
        ),
    )
    return jnp.where(has_dir.astype(jnp.bool_) & did_deploy, raw, jnp.float32(0.0)).astype(jnp.float32)


def _resolve_target_area_xy(
    target_xy: jax.Array,
    tables: SimStaticTables,
) -> jax.Array:
    """Snap ``target_xy`` ``float32[B, M, 2]`` to the nearest valid nav area ``int32[B, M]``."""
    batch_size = int(target_xy.shape[0])
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    if area_cap == 0:
        return jnp.full(target_xy.shape[:-1], NO_INDEX, dtype=jnp.int32)

    num_areas = tables.num_areas.astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]

    if tables.area_grid is not None and tables.area_grid_meta is not None:
        cands = _lookup_area_grid_candidates(target_xy, tables.area_grid, tables.area_grid_meta)
        num_areas_bmk = num_areas if num_areas.ndim == 0 else num_areas[:, None, None]
        cand_valid = (cands >= 0) & (cands < num_areas_bmk) & (cands < area_cap)
        safe_cands = jnp.clip(cands, 0, area_cap - 1)
        cand_xy = centers[b_idx[:, :, None], safe_cands, :2] if centers.ndim == 3 else centers[safe_cands, :2]
        diff = target_xy[:, :, None, :] - cand_xy
        d2 = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]
        best_k = jnp.argmin(jnp.where(cand_valid, d2, jnp.float32(jnp.inf)), axis=-1)
        chosen = jnp.take_along_axis(cands, best_k[..., None], axis=-1)[..., 0]
        return jnp.where(jnp.any(cand_valid, axis=-1), chosen, jnp.int32(NO_INDEX)).astype(jnp.int32)

    area_valid = valid_mask(num_areas, area_cap)
    valid_bmn = area_valid[:, None, :] if area_valid.ndim == 2 else area_valid[None, None, :]
    centers_xy = centers[:, None, :, :2] if centers.ndim == 3 else centers[None, None, :, :2]
    diff = target_xy[:, :, None, :] - centers_xy
    d2 = diff[..., 0] * diff[..., 0] + diff[..., 1] * diff[..., 1]
    best = jnp.argmin(jnp.where(valid_bmn, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    return jnp.where(jnp.any(valid_bmn, axis=-1), best, jnp.int32(NO_INDEX)).astype(jnp.int32)


def _straight_line_is_free_bm(
    pos_xy: jax.Array,
    cur_area: jax.Array,
    target_xy: jax.Array,
    target_area: jax.Array,
    tables: SimStaticTables,
) -> jax.Array:
    """Return ``bool[B, M]`` True when the 2D straight segment is short, same-storey, and SDF-free."""
    if tables.hull_sdf_stand is None:
        return jnp.zeros(cur_area.shape, dtype=jnp.bool_)

    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    if area_cap == 0:
        return jnp.zeros(cur_area.shape, dtype=jnp.bool_)

    batch_size = int(pos_xy.shape[0])
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    num_areas = tables.num_areas.astype(jnp.int32)
    num_areas_bm = num_areas if num_areas.ndim == 0 else num_areas[:, None]

    cur_i = cur_area.astype(jnp.int32)
    tgt_i = target_area.astype(jnp.int32)
    cur_valid = (cur_i >= 0) & (cur_i < num_areas_bm) & (cur_i < area_cap)
    tgt_valid = (tgt_i >= 0) & (tgt_i < num_areas_bm) & (tgt_i < area_cap)
    safe_cur = jnp.clip(cur_i, 0, area_cap - 1)
    safe_tgt = jnp.clip(tgt_i, 0, area_cap - 1)
    cur_z = centers[b_idx, safe_cur, 2] if centers.ndim == 3 else centers[safe_cur, 2]
    tgt_z = centers[b_idx, safe_tgt, 2] if centers.ndim == 3 else centers[safe_tgt, 2]
    same_storey = jnp.abs(cur_z - tgt_z) <= jnp.float32(_STRAIGHT_LINE_FREE_MAX_Z_DIFF_U)

    diff = target_xy.astype(jnp.float32) - pos_xy.astype(jnp.float32)
    dist = jnp.hypot(diff[..., 0], diff[..., 1])
    in_range = dist <= jnp.float32(_STRAIGHT_LINE_FREE_MAX_DIST_U)

    t_steps = jnp.linspace(
        1.0 / float(_STRAIGHT_LINE_FREE_STEPS),
        1.0,
        _STRAIGHT_LINE_FREE_STEPS,
        dtype=jnp.float32,
    )
    pts = pos_xy[:, :, None, :].astype(jnp.float32) + t_steps[None, None, :, None] * diff[:, :, None, :]
    inv_cell = jnp.float32(1.0 / float(CELL))
    gx = jnp.floor(pts[..., 0] * inv_cell).astype(jnp.int32)
    gy = jnp.floor(pts[..., 1] * inv_cell).astype(jnp.int32)

    sdf = tables.hull_sdf_stand
    grid_w = int(sdf.shape[-2])
    grid_h = int(sdf.shape[-1])
    inside = (gx >= 0) & (gx < grid_w) & (gy >= 0) & (gy < grid_h)
    safe_gx = jnp.clip(gx, 0, max(grid_w - 1, 0))
    safe_gy = jnp.clip(gy, 0, max(grid_h - 1, 0))
    if sdf.ndim == 3:
        sdf_vals = sdf[b_idx[:, :, None], safe_gx, safe_gy].astype(jnp.float32)
    else:
        sdf_vals = sdf[safe_gx, safe_gy].astype(jnp.float32)
    all_free = jnp.all(inside & (sdf_vals > jnp.float32(0.0)), axis=-1)
    return cur_valid & tgt_valid & same_storey & in_range & all_free


def _classify_route_with_next_bm(
    pos_xy: jax.Array,
    cur_area: jax.Array,
    target_xy: jax.Array,
    target_area: jax.Array,
    tables: SimStaticTables,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(route_dist, reachable, same_area, walk_ok, straight_free, next_center_xy, next_area)``."""
    straight = jnp.hypot(pos_xy[..., 0] - target_xy[..., 0], pos_xy[..., 1] - target_xy[..., 1])
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_next_opt = cast("jax.Array | None", tables.walk_next)
    walk_dist_opt = cast("jax.Array | None", tables.walk_dist)
    if walk_next_opt is None:
        ones = jnp.ones(cur_area.shape, dtype=jnp.bool_)
        zeros = jnp.zeros(cur_area.shape, dtype=jnp.bool_)
        no_next = jnp.full(cur_area.shape, NO_INDEX, dtype=jnp.int32)
        return (
            straight.astype(jnp.float32),
            ones,
            ones,
            zeros,
            zeros,
            target_xy.astype(jnp.float32),
            no_next,
        )
    walk_rows = (
        min(int(walk_dist_opt.shape[-2]), int(walk_next_opt.shape[-2]))
        if walk_dist_opt is not None
        else int(walk_next_opt.shape[-2])
    )
    walk_cols = (
        min(int(walk_dist_opt.shape[-1]), int(walk_next_opt.shape[-1]))
        if walk_dist_opt is not None
        else int(walk_next_opt.shape[-1])
    )
    if area_cap == 0 or walk_rows == 0 or walk_cols == 0:
        ones = jnp.ones(cur_area.shape, dtype=jnp.bool_)
        zeros = jnp.zeros(cur_area.shape, dtype=jnp.bool_)
        no_next = jnp.full(cur_area.shape, NO_INDEX, dtype=jnp.int32)
        return (
            straight.astype(jnp.float32),
            ones,
            ones,
            zeros,
            zeros,
            target_xy.astype(jnp.float32),
            no_next,
        )

    batch_size = int(pos_xy.shape[0])
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    num_areas = tables.num_areas.astype(jnp.int32)
    num_areas_bm = num_areas if num_areas.ndim == 0 else num_areas[:, None]

    tgt_limit = area_cap if tables.walk_target_col is not None else walk_cols
    cur_i = cur_area.astype(jnp.int32)
    tgt_i = target_area.astype(jnp.int32)
    cur_valid = (cur_i >= 0) & (cur_i < num_areas_bm) & (cur_i < walk_rows)
    tgt_valid = (tgt_i >= 0) & (tgt_i < num_areas_bm) & (tgt_i < tgt_limit)
    same_area = cur_valid & tgt_valid & (cur_i == tgt_i)

    safe_cur = jnp.clip(cur_i, 0, walk_rows - 1)
    safe_tgt = jnp.clip(tgt_i, 0, tgt_limit - 1)
    next_area = lookup_walk_next(tables, safe_cur, safe_tgt, b_idx=b_idx)

    next_valid = (next_area >= 0) & (next_area < num_areas_bm) & (next_area < area_cap) & (next_area < walk_rows)
    safe_next = jnp.clip(next_area, 0, min(area_cap, walk_rows) - 1)
    next_center_xy = centers[b_idx, safe_next, :2] if centers.ndim == 3 else centers[safe_next, :2]

    if walk_dist_opt is not None:
        cur_walk = lookup_walk_dist(tables, safe_cur, safe_tgt, b_idx=b_idx)
        rem_walk = lookup_walk_dist(tables, safe_next, safe_tgt, b_idx=b_idx)
        walk_ok = (
            cur_valid
            & tgt_valid
            & next_valid
            & jnp.isfinite(cur_walk)
            & (cur_walk < jnp.float32(_NAV_DIST_FINITE_LIMIT))
            & jnp.isfinite(rem_walk)
            & (rem_walk < jnp.float32(_NAV_DIST_FINITE_LIMIT))
        )
    else:
        safe_tgt_center = jnp.clip(tgt_i, 0, area_cap - 1)
        tgt_center_xy = centers[b_idx, safe_tgt_center, :2] if centers.ndim == 3 else centers[safe_tgt_center, :2]
        rem_walk = jnp.hypot(
            next_center_xy[..., 0] - tgt_center_xy[..., 0],
            next_center_xy[..., 1] - tgt_center_xy[..., 1],
        )
        walk_ok = cur_valid & tgt_valid & next_valid
    if tables.hull_sdf_stand is None:
        straight_free = jnp.zeros(cur_area.shape, dtype=jnp.bool_)
    else:
        need_straight_check = (~same_area) & (~walk_ok)
        straight_free = jax.lax.cond(
            jnp.any(need_straight_check),
            lambda _: need_straight_check & _straight_line_is_free_bm(pos_xy, cur_i, target_xy, tgt_i, tables),
            lambda _: jnp.zeros(cur_area.shape, dtype=jnp.bool_),
            operand=None,
        )
    dist_to_next = jnp.hypot(pos_xy[..., 0] - next_center_xy[..., 0], pos_xy[..., 1] - next_center_xy[..., 1])
    safe_rem = jnp.where(walk_ok, rem_walk, jnp.float32(0.0))
    route_dist = jnp.where(
        same_area | straight_free,
        straight,
        jnp.where(walk_ok, dist_to_next + safe_rem, jnp.float32(0.0)),
    )
    reachable = same_area | walk_ok | straight_free
    return (
        route_dist.astype(jnp.float32),
        reachable,
        same_area,
        walk_ok,
        straight_free,
        next_center_xy.astype(jnp.float32),
        next_area.astype(jnp.int32),
    )


def _classify_route_distance_bm(
    pos_xy: jax.Array,
    cur_area: jax.Array,
    target_xy: jax.Array,
    target_area: jax.Array,
    tables: SimStaticTables,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(route_dist, reachable, same_area, walk_ok, straight_free)`` for ``[B, M]`` pairs.

    Uses straight-line ``hypot`` when ``cur_area == target_area`` or when ``target_area`` is
    unrouted but the short same-storey 2D straight segment is SDF-free; otherwise uses
    ``hypot(pos_xy, center(next_area)) + walk_dist[next_area, target_area]``.
    Unreachable targets return ``(0.0, False, ...)`` with no ``NaN`` or ``inf``.
    """
    route_dist, reachable, same_area, walk_ok, straight_free, _, _ = _classify_route_with_next_bm(
        pos_xy, cur_area, target_xy, target_area, tables
    )
    return route_dist, reachable, same_area, walk_ok, straight_free


def _smooth_route_distance_bm(
    pos_xy: jax.Array,
    cur_area: jax.Array,
    target_xy: jax.Array,
    target_area: jax.Array,
    tables: SimStaticTables,
) -> tuple[jax.Array, jax.Array]:
    """Compute smooth nav-route distance ``float32[B, M]`` and reachability ``bool[B, M]``."""
    route_dist, reachable, _, _, _ = _classify_route_distance_bm(pos_xy, cur_area, target_xy, target_area, tables)
    return route_dist, reachable


def _order_route_progress_with_next(
    prev_xy: jax.Array,
    next_xy: jax.Array,
    prev_area: jax.Array,
    next_area: jax.Array,
    target_xy: jax.Array,
    *,
    tables: SimStaticTables | None,
    delta_clip: float,
    target_area: jax.Array | None = None,
    prev_route_dist: jax.Array | None = None,
    prev_route_reach: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(dist_delta, next_dist, both_reachable, next_reachable)`` along the smooth route.

    Accepts either single-agent ``[B, 2]`` / ``[B]`` or multi-agent ``[B, M, 2]`` / ``[B, M]``
    inputs and preserves the leading shape. Falls back to straight-line ``hypot`` when
    ``tables is None``. When ``target_area`` is provided, skips ``_resolve_target_area_xy``.
    When both ``prev_route_dist`` and ``prev_route_reach`` are provided, skips the ``prev``
    call to ``_smooth_route_distance_bm``.
    """
    squeeze_m = prev_xy.ndim == 2
    if tables is None:
        prev_d = (
            jnp.hypot(prev_xy[..., 0] - target_xy[..., 0], prev_xy[..., 1] - target_xy[..., 1])
            if prev_route_dist is None
            else prev_route_dist.astype(jnp.float32)
        )
        next_d = jnp.hypot(next_xy[..., 0] - target_xy[..., 0], next_xy[..., 1] - target_xy[..., 1])
        next_reach = jnp.ones(next_d.shape, dtype=jnp.bool_)
        both_reach = next_reach if prev_route_reach is None else (prev_route_reach.astype(jnp.bool_) & next_reach)
        raw_delta = jnp.where(both_reach, prev_d - next_d, jnp.float32(0.0))
        delta = jnp.clip(raw_delta, jnp.float32(-delta_clip), jnp.float32(delta_clip))
        return delta.astype(jnp.float32), next_d.astype(jnp.float32), both_reach, next_reach

    p_xy = prev_xy[:, None, :] if squeeze_m else prev_xy
    n_xy = next_xy[:, None, :] if squeeze_m else next_xy
    p_area = prev_area[:, None] if squeeze_m else prev_area
    n_area = next_area[:, None] if squeeze_m else next_area
    t_xy = target_xy[:, None, :] if squeeze_m else target_xy

    if target_area is None:
        resolved_target_area = _resolve_target_area_xy(t_xy, tables)
    else:
        resolved_target_area = (target_area[:, None] if squeeze_m and target_area.ndim == 1 else target_area).astype(
            jnp.int32
        )
    if prev_route_dist is None or prev_route_reach is None:
        prev_d, prev_reach = _smooth_route_distance_bm(p_xy, p_area, t_xy, resolved_target_area, tables)
    else:
        prev_d = (prev_route_dist[:, None] if squeeze_m and prev_route_dist.ndim == 1 else prev_route_dist).astype(
            jnp.float32
        )
        prev_reach = (
            prev_route_reach[:, None] if squeeze_m and prev_route_reach.ndim == 1 else prev_route_reach
        ).astype(jnp.bool_)
    next_d, next_reach = _smooth_route_distance_bm(n_xy, n_area, t_xy, resolved_target_area, tables)
    both_reach = prev_reach & next_reach
    raw_delta = jnp.where(both_reach, prev_d - next_d, jnp.float32(0.0))
    delta = jnp.clip(raw_delta, jnp.float32(-delta_clip), jnp.float32(delta_clip))
    if squeeze_m:
        return delta[:, 0].astype(jnp.float32), next_d[:, 0].astype(jnp.float32), both_reach[:, 0], next_reach[:, 0]
    return delta.astype(jnp.float32), next_d.astype(jnp.float32), both_reach, next_reach


def _order_route_progress(
    prev_xy: jax.Array,
    next_xy: jax.Array,
    prev_area: jax.Array,
    next_area: jax.Array,
    target_xy: jax.Array,
    *,
    tables: SimStaticTables | None,
    delta_clip: float,
    target_area: jax.Array | None = None,
    prev_route_dist: jax.Array | None = None,
    prev_route_reach: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute clipped smooth route-distance progress ``(dist_delta, next_dist, reachable)``.

    Accepts either single-agent ``[B, 2]`` / ``[B]`` or multi-agent ``[B, M, 2]`` / ``[B, M]``
    inputs and preserves the leading shape. Falls back to straight-line ``hypot`` when
    ``tables is None``. When ``target_area`` is provided, skips ``_resolve_target_area_xy``.
    """
    delta, next_d, both_reach, _ = _order_route_progress_with_next(
        prev_xy,
        next_xy,
        prev_area,
        next_area,
        target_xy,
        tables=tables,
        delta_clip=delta_clip,
        target_area=target_area,
        prev_route_dist=prev_route_dist,
        prev_route_reach=prev_route_reach,
    )
    return delta, next_d, both_reach


def _compute_no_vis_look_and_posture_shaping(
    prev_ag: Any,
    next_ag: Any,
    directive: L1Directive,
    *,
    sel: int | slice,
    has_dir: jax.Array,
    no_enemy_vis: jax.Array,
    next_dist: jax.Array,
    no_vis_spin_penalty: float,
    no_vis_spin_penalty_free_err_deg: float,
    no_vis_transit_crouch_penalty: float,
    no_vis_crouch_penalty: float,
    directive_look_align_reward: float,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(pitch_deg, look_and_posture_shaping)`` for out-of-combat L0 directive shaping."""
    yaw_rad = jnp.deg2rad(wrap_yaw(next_ag.yaw[:, sel].astype(jnp.float32) - directive.watch_yaw[:, sel]))
    pitch_deg = next_ag.pitch[:, sel].astype(jnp.float32)
    look_rew = jnp.where(
        has_dir & no_enemy_vis,
        jnp.float32(directive_look_align_reward) * jnp.cos(yaw_rad) * jnp.cos(jnp.deg2rad(pitch_deg)),
        jnp.float32(0.0),
    )
    pitch_excess = jnp.clip(
        (jnp.abs(pitch_deg) - jnp.float32(_NO_VIS_PITCH_LIMIT_DEG)) / jnp.float32(90.0 - _NO_VIS_PITCH_LIMIT_DEG),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    pitch_pen = jnp.where(no_enemy_vis, jnp.float32(_NO_VIS_EXTREME_PITCH_PENALTY) * pitch_excess, jnp.float32(0.0))
    yaw_delta_norm = jnp.clip(
        jnp.abs(wrap_yaw(next_ag.yaw[:, sel].astype(jnp.float32) - prev_ag.yaw[:, sel].astype(jnp.float32)))
        / jnp.float32(MAX_YAW_DELTA_DEG),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    prev_watch_err_deg = jnp.abs(wrap_yaw(prev_ag.yaw[:, sel].astype(jnp.float32) - directive.watch_yaw[:, sel]))
    spin_free = has_dir & (prev_watch_err_deg > jnp.float32(no_vis_spin_penalty_free_err_deg))
    spin_pen = (
        jnp.where(
            no_enemy_vis & (~spin_free),
            -jnp.float32(no_vis_spin_penalty) * (yaw_delta_norm * yaw_delta_norm),
            jnp.float32(0.0),
        )
        if no_vis_spin_penalty > 0.0
        else jnp.zeros_like(pitch_deg)
    )
    transit_crouch_pen = (
        jnp.where(
            no_enemy_vis
            & has_dir
            & (next_dist > jnp.float32(_NO_VIS_TRANSIT_DIST_U))
            & (next_ag.stance[:, sel] > jnp.int8(STANCE_STAND)),
            -jnp.float32(no_vis_transit_crouch_penalty),
            jnp.float32(0.0),
        )
        if no_vis_transit_crouch_penalty > 0.0
        else jnp.zeros_like(pitch_deg)
    )
    no_vis_crouch_pen = (
        jnp.where(
            no_enemy_vis & (next_ag.stance[:, sel] > jnp.int8(STANCE_STAND)),
            -jnp.float32(no_vis_crouch_penalty),
            jnp.float32(0.0),
        )
        if no_vis_crouch_penalty > 0.0
        else jnp.zeros_like(pitch_deg)
    )
    return pitch_deg, look_rew + pitch_pen + spin_pen + transit_crouch_pen + no_vis_crouch_pen


def _directive_obedience_shaping(
    prev_state: SimState,
    next_state: SimState,
    directive: L1Directive,
    action: jax.Array,
    *,
    controlled_agent: int,
    scale: float,
    tables: SimStaticTables | None = None,
    n_att: int | None = None,
    already_fulfilled: jax.Array | None = None,
    no_vis_spin_penalty: float = _NO_VIS_SPIN_PENALTY,
    no_vis_spin_penalty_free_err_deg: float = _NO_VIS_SPIN_PENALTY_FREE_ERR_DEG,
    no_vis_transit_crouch_penalty: float = _NO_VIS_TRANSIT_CROUCH_PENALTY,
    no_vis_crouch_penalty: float = _NO_VIS_CROUCH_PENALTY,
    directive_utility_throw_reward: float = _DIRECTIVE_UTILITY_THROW_REWARD,
    directive_look_align_reward: float = _DIRECTIVE_LOOK_ALIGN_REWARD,
    uncommanded_utility_press_penalty: float = _UNCOMMANDED_UTILITY_PRESS_PENALTY,
) -> jax.Array:
    """Compute per-lane dense obedience shaping for standalone goal-conditioned L0 training.

    Rewards smooth nav-route progress toward ``directive.target_xy``, watch-yaw / level-pitch
    alignment when no enemy is visible, and frag-throw obedience to ``directive.utility_intent``,
    while penalizing extreme pitch without visible enemies and commanding movement while stuck.
    Returns ``float32[B, n_att]`` when ``n_att is not None`` or ``float32[B]`` in single-agent mode.
    """
    prev_ag = prev_state.agents
    next_ag = next_state.agents
    batch_size = int(prev_ag.alive.shape[0])
    sel: int | slice = slice(None, n_att) if n_att is not None else controlled_agent
    alive = prev_ag.alive[:, sel] & next_ag.alive[:, sel] & prev_ag.active_mask[:, sel]
    has_dir = directive.has_directive[:, sel]
    target_xy = directive.target_xy[:, sel, :].astype(jnp.float32)
    prev_xy = prev_ag.pos[:, sel, :2].astype(jnp.float32)
    next_xy = next_ag.pos[:, sel, :2].astype(jnp.float32)
    next_dist = jnp.hypot(next_xy[..., 0] - target_xy[..., 0], next_xy[..., 1] - target_xy[..., 1])
    dist_delta, _, _ = _order_route_progress(
        prev_xy,
        next_xy,
        prev_ag.area_idx[:, sel],
        next_ag.area_idx[:, sel],
        target_xy,
        tables=tables,
        delta_clip=_DIRECTIVE_MOVE_DELTA_CLIP,
    )
    urgency = jnp.clip(directive.urgency[:, sel].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    move_rew = jnp.where(
        has_dir,
        jnp.float32(_DIRECTIVE_MOVE_PROGRESS_SCALE) * dist_delta * (jnp.float32(0.5) + jnp.float32(0.5) * urgency),
        jnp.float32(0.0),
    )

    ctrl_team = next_ag.team[:, sel]
    if n_att is not None:
        enemy_vis = (
            next_state.perception.sight_matrix[:, :n_att, :]
            & next_ag.active_mask[:, None, :]
            & next_ag.alive[:, None, :]
            & (next_ag.team[:, None, :] != ctrl_team[:, :, None])
            & (next_ag.team[:, None, :] != jnp.int8(TEAM_NONE))
        )
    else:
        enemy_vis = (
            next_state.perception.sight_matrix[:, controlled_agent, :]
            & next_ag.active_mask
            & next_ag.alive
            & (next_ag.team != ctrl_team[:, None])
            & (next_ag.team != jnp.int8(TEAM_NONE))
        )
    no_enemy_vis = ~jnp.any(enemy_vis, axis=-1)

    pitch_deg, look_posture_rew = _compute_no_vis_look_and_posture_shaping(
        prev_ag,
        next_ag,
        directive,
        sel=sel,
        has_dir=has_dir,
        no_enemy_vis=no_enemy_vis,
        next_dist=next_dist,
        no_vis_spin_penalty=no_vis_spin_penalty,
        no_vis_spin_penalty_free_err_deg=no_vis_spin_penalty_free_err_deg,
        no_vis_transit_crouch_penalty=no_vis_transit_crouch_penalty,
        no_vis_crouch_penalty=no_vis_crouch_penalty,
        directive_look_align_reward=directive_look_align_reward,
    )

    act_raw = jnp.asarray(action, dtype=jnp.float32)
    act_f = act_raw.reshape((batch_size, n_att, -1)) if n_att is not None else act_raw
    cmd_speed = jnp.hypot(act_f[..., 0], act_f[..., 1])
    vel_xy = next_ag.vel[:, sel, :2].astype(jnp.float32)
    actual_speed = jnp.hypot(vel_xy[..., 0], vel_xy[..., 1])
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
    deployed_kind = detect_deployed_ordnance_kind(
        prev_state,
        next_state,
        action=action,
        controlled_agent=controlled_agent if n_att is None else None,
        n_att=n_att,
    )[:, sel]
    # Latch the in-progress grenade order while L0 holds/cooks so L1 stride updates mid-cook
    # credit the original grenade that L0 started executing instead of penalizing it.
    prev_ck = prev_ag.cooking_kind[:, sel].astype(jnp.int8)
    was_cooking = (prev_ck > jnp.int8(ORD_NONE)) & (prev_ck < jnp.int8(NUM_ORD_KINDS))
    eff_utility_kind = jnp.where(was_cooking, prev_ck, directive.utility_kind[:, sel]).astype(jnp.int8)
    util_rew = _directive_utility_obedience_term(
        deployed_kind,
        next_pos_xy=next_xy,
        next_yaw=next_ag.yaw[:, sel],
        next_pitch=pitch_deg,
        has_dir=has_dir | was_cooking,
        target_xy=target_xy,
        utility_kind=eff_utility_kind,
        already_fulfilled=already_fulfilled,
        utility_throw_reward=directive_utility_throw_reward,
    )
    if uncommanded_utility_press_penalty > 0.0 and int(act_f.shape[-1]) > FLAT_DEPLOY_UTILITY_IDX:
        no_util_order = (~has_dir) | (eff_utility_kind == jnp.int8(ORD_NONE))
        if already_fulfilled is not None:
            no_util_order = no_util_order | already_fulfilled.astype(jnp.bool_)
        uncommanded_util_press = (
            no_util_order & (~was_cooking) & (act_f[..., FLAT_DEPLOY_UTILITY_IDX] > jnp.float32(0.0))
        )
        util_press_pen = jnp.where(
            uncommanded_util_press,
            -jnp.float32(uncommanded_utility_press_penalty),
            jnp.float32(0.0),
        )
    else:
        util_press_pen = jnp.zeros_like(pitch_deg)
    total = (move_rew + look_posture_rew + stuck_pen + util_rew + util_press_pen) * jnp.float32(scale)
    return jnp.where(alive, total, jnp.float32(0.0)).astype(jnp.float32)


def _apply_directive_dropout(
    key: PRNGKey,
    directive: L1Directive,
    dropout_prob: float | jax.Array,
) -> L1Directive:
    """Randomly drop active directives on ``dropout_prob`` of lanes, zeroing all directive fields."""
    if not isinstance(dropout_prob, jax.Array) and dropout_prob <= 0.0:
        return directive
    batch_size = int(directive.has_directive.shape[0])
    num_agents = int(directive.has_directive.shape[1])
    drop_lane = jax.random.uniform(key, (batch_size,), dtype=jnp.float32) < jnp.asarray(dropout_prob, dtype=jnp.float32)
    return _select_lane_mask(drop_lane, empty_l1_directive(batch_size, num_agents), directive)


def _extract_directive_env_params(
    params: Any,
    default_dropout: float,
) -> tuple[SimStaticTables, float | jax.Array]:
    """Extract ``(tables, directive_dropout_prob)`` from ``SimStaticTables`` or bundled stage params."""
    if isinstance(params, SimStaticTables):
        return params, default_dropout
    return params.tables, params.stage.directive_dropout_prob


def _sample_l1_directives_with_dropout(
    key: PRNGKey,
    sim_state: SimState,
    tables: SimStaticTables,
    dropout_prob: float | jax.Array,
    *,
    utility_order_prob_scale: float = 1.0,
    local_radius_u: float = 0.0,
) -> L1Directive:
    """Sample synthetic L1 directives and optionally drop lanes according to ``dropout_prob``."""
    if isinstance(dropout_prob, jax.Array) or dropout_prob > 0.0:
        k_dir, k_drop = jax.random.split(key)
        return _apply_directive_dropout(
            k_drop,
            sample_synthetic_l1_directives(
                k_dir,
                sim_state,
                tables,
                utility_order_prob_scale=utility_order_prob_scale,
                local_radius_u=local_radius_u,
            ),
            dropout_prob,
        )
    return sample_synthetic_l1_directives(
        key,
        sim_state,
        tables,
        utility_order_prob_scale=utility_order_prob_scale,
        local_radius_u=local_radius_u,
    )


def _update_directive_cooking_fulfillment(
    state: L0DirectiveEnvState,
    next_sim_state: SimState,
    deployed_all: jax.Array,
    *,
    controlled_agent: int,
    n_att: int | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute ``(eff_already_fulfilled_ctrl, next_fulfilled, next_eligible, next_from_cur)`` for one L0 tick."""
    prev_ck = state.sim_state.agents.cooking_kind.astype(jnp.int8)
    was_cooking = (prev_ck > jnp.int8(ORD_NONE)) & (prev_ck < jnp.int8(NUM_ORD_KINDS))
    next_ck = next_sim_state.agents.cooking_kind.astype(jnp.int8)
    is_cooking_next = (next_ck > jnp.int8(ORD_NONE)) & (next_ck < jnp.int8(NUM_ORD_KINDS))
    prev_eligible = ~state.utility_fulfilled if state.cooking_order_eligible is None else state.cooking_order_eligible
    prev_from_cur = (
        jnp.ones_like(state.utility_fulfilled)
        if state.cooking_from_current_order is None
        else state.cooking_from_current_order
    )
    matched_util = (
        state.directive.has_directive
        & (state.directive.utility_kind > jnp.int8(ORD_NONE))
        & (deployed_all == state.directive.utility_kind)
        & jnp.where(was_cooking, prev_from_cur, jnp.bool_(True))
    )
    sel: int | slice = slice(None, n_att) if n_att is not None else controlled_agent
    eff_already_fulfilled = jnp.where(
        was_cooking[:, sel],
        ~prev_eligible[:, sel],
        state.utility_fulfilled[:, sel],
    )
    next_fulfilled = state.utility_fulfilled | matched_util
    started_cook = (~was_cooking) & is_cooking_next
    next_eligible = jnp.where(
        started_cook, ~state.utility_fulfilled, jnp.where(is_cooking_next, prev_eligible, jnp.bool_(False))
    )
    next_from_cur = jnp.where(
        started_cook, jnp.bool_(True), jnp.where(is_cooking_next, prev_from_cur, jnp.bool_(False))
    )
    return eff_already_fulfilled, next_fulfilled, next_eligible, next_from_cur


def mask_directive_utility_for_obs(
    directive: L1Directive,
    fulfilled: jax.Array,
    cooking_kind: jax.Array,
) -> L1Directive:
    """Mask ``utility_kind`` to ``ORD_NONE`` in L0 directive obs once fulfilled or while cooking."""
    is_cooking = (cooking_kind > jnp.int8(ORD_NONE)) & (cooking_kind < jnp.int8(NUM_ORD_KINDS))
    mask = fulfilled.astype(jnp.bool_) | is_cooking
    return directive._replace(
        utility_kind=jnp.where(mask, jnp.int8(ORD_NONE), directive.utility_kind).astype(jnp.int8),
        utility_intent=directive.utility_intent & (~mask),
    )


def _validate_synthetic_directive_wrapper_args(
    *,
    directive_renew_ticks: int,
    directive_dropout_prob: float,
    no_vis_spin_penalty_free_err_deg: float,
    non_negative_floats: tuple[tuple[str, float], ...],
) -> None:
    """Validate scalar hyperparameters for :func:`wrap_level0_env_with_synthetic_directives`."""
    if directive_renew_ticks < 0:
        raise ValueError(f"directive_renew_ticks must be >= 0, got {directive_renew_ticks}")
    if not math.isfinite(directive_dropout_prob) or not (0.0 <= directive_dropout_prob <= 1.0):
        raise ValueError(f"directive_dropout_prob must be in [0.0, 1.0], got {directive_dropout_prob}")
    for name, val in non_negative_floats:
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0.0, got {val}")
    if not math.isfinite(no_vis_spin_penalty_free_err_deg) or not (0.0 <= no_vis_spin_penalty_free_err_deg <= 180.0):
        raise ValueError(
            f"no_vis_spin_penalty_free_err_deg must be in [0.0, 180.0], got {no_vis_spin_penalty_free_err_deg}"
        )


def _project_directive_obs_for_step(
    directive: L1Directive,
    fulfilled: jax.Array,
    sim_state: SimState,
    *,
    controlled_agent: int,
    n_att: int | None,
    tables: SimStaticTables | None = None,
) -> jax.Array:
    """Project masked ``directive`` into single-agent ``[B, D]`` or full-team ``[B * n_att, D]`` obs."""
    if n_att is not None:
        batch_size = int(sim_state.agents.alive.shape[0])
        obs_directive = mask_directive_utility_for_obs(
            _slice_l1_directive_team(directive, n_att),
            fulfilled[:, :n_att],
            sim_state.agents.cooking_kind[:, :n_att],
        )
        return project_l1_directive_obs_xy_yaw(
            obs_directive,
            sim_state.agents.pos[:, :n_att, :2],
            sim_state.agents.yaw[:, :n_att],
            cur_area=sim_state.agents.area_idx[:, :n_att],
            tables=tables,
        ).reshape((batch_size * n_att, L1_DIRECTIVE_DIM))
    obs_directive = mask_directive_utility_for_obs(
        slice_l1_directive_agent(directive, controlled_agent),
        fulfilled[:, controlled_agent],
        sim_state.agents.cooking_kind[:, controlled_agent],
    )
    return project_l1_directive_obs_xy_yaw(
        obs_directive,
        sim_state.agents.pos[:, controlled_agent, :2],
        sim_state.agents.yaw[:, controlled_agent],
        cur_area=sim_state.agents.area_idx[:, controlled_agent],
        tables=tables,
    )


def _maybe_renew_l0_directives(
    k_dir: PRNGKey,
    next_sim_state: SimState,
    *,
    tables: SimStaticTables,
    eff_dropout: float | jax.Array,
    cur_directive: L1Directive,
    cur_fulfilled: jax.Array,
    cur_from_cur: jax.Array,
    directive_renew_ticks: int,
    directive_utility_order_prob_scale: float,
    directive_local_radius_u: float,
) -> tuple[L1Directive, jax.Array, jax.Array]:
    """Periodically renew synthetic L1 directives on ``directive_renew_ticks`` boundaries."""
    if directive_renew_ticks <= 0:
        return cur_directive, cur_fulfilled, cur_from_cur
    renew = (next_sim_state.tick > jnp.int32(0)) & (
        (next_sim_state.tick % jnp.int32(directive_renew_ticks)) == jnp.int32(0)
    )

    def _do_renew(
        operand: tuple[PRNGKey, L1Directive, jax.Array, jax.Array],
    ) -> tuple[L1Directive, jax.Array, jax.Array]:
        key_in, c_dir, c_ful, c_cur = operand
        fresh_dir = _sample_l1_directives_with_dropout(
            key_in,
            next_sim_state,
            tables,
            eff_dropout,
            utility_order_prob_scale=directive_utility_order_prob_scale,
            local_radius_u=directive_local_radius_u,
        )
        return (
            _select_lane_mask(renew, fresh_dir, c_dir),
            jnp.where(renew[:, None], jnp.bool_(False), c_ful),
            jnp.where(renew[:, None], jnp.bool_(False), c_cur),
        )

    def _skip_renew(
        operand: tuple[PRNGKey, L1Directive, jax.Array, jax.Array],
    ) -> tuple[L1Directive, jax.Array, jax.Array]:
        _, c_dir, c_ful, c_cur = operand
        return c_dir, c_ful, c_cur

    return jax.lax.cond(jnp.any(renew), _do_renew, _skip_renew, (k_dir, cur_directive, cur_fulfilled, cur_from_cur))


def _wrap_team_directive_auto_reset(
    raw_step: StepFn[L0DirectiveEnvState, jax.Array, Any],
    reset_fn: ResetFn[L0DirectiveEnvState, jax.Array, Any],
) -> StepFn[L0DirectiveEnvState, jax.Array, Any]:
    """Wrap full-team directive step with per-env-lane auto-reset over ``B * n_att`` policy lanes."""

    def _team_auto_reset_step(
        key: PRNGKey,
        state: L0DirectiveEnvState,
        action: jax.Array,
        params: Any,
    ) -> tuple[L0DirectiveEnvState, StepOut]:
        step_key, reset_key = jax.random.split(key)
        next_state, step_out = raw_step(step_key, state, action, params)
        done_flat = jnp.logical_or(step_out.terminated, step_out.truncated)
        batch_size = int(state.sim_state.agents.alive.shape[0])
        n_att_local = int(state.sim_state.agents.alive.shape[1]) // 2
        done_b = jnp.any(done_flat.reshape((batch_size, n_att_local)), axis=1)

        def _do_reset() -> tuple[L0DirectiveEnvState, jax.Array]:
            reset_state, reset_obs = reset_fn(reset_key, params)
            merged_state = _select_lane_mask(done_b, reset_state, next_state)
            merged_obs = jnp.where(done_flat[:, None], reset_obs, step_out.obs)
            return merged_state, merged_obs

        merged_state, merged_obs = jax.lax.cond(jnp.any(done_b), _do_reset, lambda: (next_state, step_out.obs))
        info = dict(step_out.info)
        info["final_obs"] = step_out.obs
        return merged_state, make_step_out(
            merged_obs, step_out.reward, step_out.terminated, step_out.truncated, info=info
        )

    return _team_auto_reset_step


def wrap_level0_env_with_synthetic_directives(
    base_spec: EnvSpec,
    base_reset: ResetFn[SimState, jax.Array, Any],
    base_step: StepFn[SimState, jax.Array, Any],
    *,
    controlled_agent: int = 0,
    control_full_team: bool = False,
    auto_reset: bool = True,
    directive_renew_ticks: int = 0,
    directive_reward_scale: float = 1.0,
    directive_dropout_prob: float = 0.0,
    no_vis_spin_penalty: float = _NO_VIS_SPIN_PENALTY,
    no_vis_spin_penalty_free_err_deg: float = _NO_VIS_SPIN_PENALTY_FREE_ERR_DEG,
    no_vis_transit_crouch_penalty: float = _NO_VIS_TRANSIT_CROUCH_PENALTY,
    no_vis_crouch_penalty: float = _NO_VIS_CROUCH_PENALTY,
    directive_utility_throw_reward: float = _DIRECTIVE_UTILITY_THROW_REWARD,
    directive_look_align_reward: float = _DIRECTIVE_LOOK_ALIGN_REWARD,
    uncommanded_utility_press_penalty: float = _UNCOMMANDED_UTILITY_PRESS_PENALTY,
    directive_utility_order_prob_scale: float = 1.0,
    directive_local_radius_u: float = 0.0,
) -> tuple[
    EnvSpec,
    ResetFn[L0DirectiveEnvState, jax.Array, Any],
    StepFn[L0DirectiveEnvState, jax.Array, Any],
]:
    """Append synthetic world-anchored L1 directives (projected into body frame each tick) to an L0 env."""
    _validate_synthetic_directive_wrapper_args(
        directive_renew_ticks=directive_renew_ticks,
        directive_dropout_prob=directive_dropout_prob,
        no_vis_spin_penalty_free_err_deg=no_vis_spin_penalty_free_err_deg,
        non_negative_floats=(
            ("directive_reward_scale", directive_reward_scale),
            ("no_vis_spin_penalty", no_vis_spin_penalty),
            ("no_vis_transit_crouch_penalty", no_vis_transit_crouch_penalty),
            ("no_vis_crouch_penalty", no_vis_crouch_penalty),
            ("directive_utility_throw_reward", directive_utility_throw_reward),
            ("directive_look_align_reward", directive_look_align_reward),
            ("uncommanded_utility_press_penalty", uncommanded_utility_press_penalty),
            ("directive_utility_order_prob_scale", directive_utility_order_prob_scale),
            ("directive_local_radius_u", directive_local_radius_u),
        ),
    )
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

    def reset_fn(key: PRNGKey, params: Any) -> tuple[L0DirectiveEnvState, jax.Array]:
        k_env, k_dir = jax.random.split(key)
        sim_state, base_obs = base_reset(k_env, params)
        tables, eff_dropout = _extract_directive_env_params(params, directive_dropout_prob)
        directive = _sample_l1_directives_with_dropout(
            k_dir,
            sim_state,
            tables,
            eff_dropout,
            utility_order_prob_scale=directive_utility_order_prob_scale,
            local_radius_u=directive_local_radius_u,
        )
        fulfilled = jnp.zeros(sim_state.agents.alive.shape, dtype=jnp.bool_)
        n_att_reset = (int(sim_state.agents.alive.shape[1]) // 2) if control_full_team else None
        dir_obs = _project_directive_obs_for_step(
            directive, fulfilled, sim_state, controlled_agent=controlled_agent, n_att=n_att_reset, tables=tables
        )
        obs = jnp.concatenate([base_obs.astype(jnp.float32), dir_obs], axis=-1)
        return (
            L0DirectiveEnvState(
                sim_state=sim_state,
                directive=directive,
                utility_fulfilled=fulfilled,
                cooking_order_eligible=jnp.zeros_like(fulfilled),
                cooking_from_current_order=jnp.zeros_like(fulfilled),
            ),
            obs,
        )

    ordered_step = getattr(base_step, "_step_with_ordered_utility", None)

    def _raw_step(
        key: PRNGKey,
        state: L0DirectiveEnvState,
        action: jax.Array,
        params: Any,
    ) -> tuple[L0DirectiveEnvState, StepOut]:
        k_env, k_dir = jax.random.split(key)
        batch_size, num_agents = state.sim_state.agents.alive.shape
        n_att: int | None = (num_agents // 2) if control_full_team else None
        sel: int | slice = slice(None, n_att) if n_att is not None else controlled_agent
        if ordered_step is not None:
            unfulfilled_util = jnp.where(
                state.utility_fulfilled[:, sel],
                jnp.int8(ORD_NONE),
                state.directive.utility_kind[:, sel],
            ).astype(jnp.int8)
            next_sim_state, out = ordered_step(
                k_env,
                state.sim_state,
                action,
                params,
                ordered_utility_kind=latch_ordered_utility_kind(
                    unfulfilled_util,
                    state.sim_state.agents.cooking_kind[:, sel],
                ),
            )
        else:
            next_sim_state, out = base_step(k_env, state.sim_state, action, params)
        tables, eff_dropout = _extract_directive_env_params(params, directive_dropout_prob)
        reward = out.reward.astype(jnp.float32)
        deployed_all = detect_deployed_ordnance_kind(
            state.sim_state,
            next_sim_state,
            action=action,
            controlled_agent=controlled_agent if n_att is None else None,
            n_att=n_att,
        )
        eff_already_fulfilled, next_fulfilled, next_eligible, next_from_cur = _update_directive_cooking_fulfillment(
            state, next_sim_state, deployed_all, controlled_agent=controlled_agent, n_att=n_att
        )
        if directive_reward_scale > 0.0:
            raw_dir_rew = _directive_obedience_shaping(
                state.sim_state,
                next_sim_state,
                state.directive,
                action,
                controlled_agent=controlled_agent,
                scale=directive_reward_scale,
                tables=tables,
                n_att=n_att,
                already_fulfilled=eff_already_fulfilled,
                no_vis_spin_penalty=no_vis_spin_penalty,
                no_vis_spin_penalty_free_err_deg=no_vis_spin_penalty_free_err_deg,
                no_vis_transit_crouch_penalty=no_vis_transit_crouch_penalty,
                no_vis_crouch_penalty=no_vis_crouch_penalty,
                directive_utility_throw_reward=directive_utility_throw_reward,
                directive_look_align_reward=directive_look_align_reward,
                uncommanded_utility_press_penalty=uncommanded_utility_press_penalty,
            )
            if n_att is not None:
                raw_dir_rew = raw_dir_rew.reshape((batch_size * n_att,))
            directive_reward = jnp.where(out.terminated | out.truncated, jnp.float32(0.0), raw_dir_rew)
            reward = reward + directive_reward
        else:
            directive_reward = jnp.zeros_like(reward)
        next_directive, next_fulfilled, next_from_cur = _maybe_renew_l0_directives(
            k_dir,
            next_sim_state,
            tables=tables,
            eff_dropout=eff_dropout,
            cur_directive=state.directive,
            cur_fulfilled=next_fulfilled,
            cur_from_cur=next_from_cur,
            directive_renew_ticks=directive_renew_ticks,
            directive_utility_order_prob_scale=directive_utility_order_prob_scale,
            directive_local_radius_u=directive_local_radius_u,
        )
        dir_obs = _project_directive_obs_for_step(
            next_directive,
            next_fulfilled,
            next_sim_state,
            controlled_agent=controlled_agent,
            n_att=n_att,
            tables=tables,
        )
        obs = jnp.concatenate([out.obs.astype(jnp.float32), dir_obs], axis=-1)
        info = dict(out.info)
        info["directive_reward"] = directive_reward
        if "final_obs" in info:
            info["final_obs"] = obs
        return L0DirectiveEnvState(
            sim_state=next_sim_state,
            directive=next_directive,
            utility_fulfilled=next_fulfilled,
            cooking_order_eligible=next_eligible,
            cooking_from_current_order=next_from_cur,
        ), make_step_out(obs, reward, out.terminated, out.truncated, info=info)

    step_fn: StepFn[L0DirectiveEnvState, jax.Array, Any] = (
        _wrap_team_directive_auto_reset(_raw_step, reset_fn)
        if (auto_reset and control_full_team)
        else (auto_reset_step(_raw_step, reset_fn) if auto_reset else _raw_step)
    )
    return spec, reset_fn, step_fn


def sample_synthetic_l2_orders(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    *,
    dropout_prob: float | jax.Array = 0.25,
) -> BotOrder:
    """Sample world-anchored synthetic :class:`BotOrder` directives for L2-order-conditioned L1 training.

    With probability ``dropout_prob`` per lane, sets ``has_order = False`` and zeroes all order
    fields so L1 remains playable standalone without a Level-2 commander. Active lanes sample
    per-agent orders across ``GOAL_TAKE`` (40%, active objective), ``GOAL_MOVE`` (30%, reachable
    nav waypoint), ``GOAL_HOLD`` (20%, nearby flank offset), and ``GOAL_LEAVE`` (10%, retreat
    from active objective).
    """
    if isinstance(dropout_prob, (int, float)) and (not math.isfinite(dropout_prob) or not (0.0 <= dropout_prob <= 1.0)):
        raise ValueError(f"dropout_prob must be in [0.0, 1.0], got {dropout_prob}")
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    shape = (batch_size, num_agents)
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    k_drop, k_kind, k_nav, k_hold, k_urg, k_util = jax.random.split(key, 6)

    has_order = jax.random.uniform(k_drop, (batch_size,), dtype=jnp.float32) >= jnp.float32(dropout_prob)
    has_order_ba = has_order[:, None]

    obj_xy, nav_xy = _resolve_synth_objective_and_nav_xy(k_nav, state, tables)
    hold_offset = jax.random.uniform(
        k_hold, (batch_size, num_agents, 2), dtype=jnp.float32, minval=-192.0, maxval=192.0
    )
    hold_xy = pos_xy + hold_offset

    u_kind = jax.random.uniform(k_kind, shape, dtype=jnp.float32)
    is_take = u_kind < jnp.float32(0.40)
    is_move = (~is_take) & (u_kind < jnp.float32(0.70))
    is_hold = (~is_take) & (~is_move) & (u_kind < jnp.float32(0.90))

    goal_kind = jnp.where(
        is_take,
        jnp.int8(GOAL_TAKE),
        jnp.where(is_move, jnp.int8(GOAL_MOVE), jnp.where(is_hold, jnp.int8(GOAL_HOLD), jnp.int8(GOAL_LEAVE))),
    )
    target_xy = jnp.where(
        is_move[..., None],
        nav_xy,
        jnp.where(is_hold[..., None], hold_xy, obj_xy),
    ).astype(jnp.float32)
    urgency = jax.random.uniform(k_urg, shape, dtype=jnp.float32, minval=0.2, maxval=1.0)
    utility_intent = jax.random.uniform(k_util, shape, dtype=jnp.float32) < jnp.float32(0.15)

    return BotOrder(
        goal_kind=jnp.where(has_order_ba, goal_kind, jnp.zeros(shape, dtype=jnp.int8)),
        target_xy=jnp.where(
            has_order_ba[..., None], target_xy, jnp.zeros((batch_size, num_agents, 2), dtype=jnp.float32)
        ),
        urgency=jnp.where(has_order_ba, urgency, jnp.zeros(shape, dtype=jnp.float32)),
        utility_intent=has_order_ba & utility_intent,
        has_order=has_order,
    )


def _init_l2_order_route_state(
    sim_state: SimState,
    orders: BotOrder,
    tables: SimStaticTables,
    *,
    n_att: int | None = None,
    controlled_agent: int = 0,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Precompute ``(target_area, init_dist, init_reach)`` once before an L1 decision-stride scan."""
    ag = sim_state.agents
    if n_att is not None:
        target_xy = orders.target_xy[:, :n_att, :].astype(jnp.float32)
        target_area = _resolve_target_area_xy(target_xy, tables)
        init_dist, init_reach = _smooth_route_distance_bm(
            ag.pos[:, :n_att, :2].astype(jnp.float32),
            ag.area_idx[:, :n_att],
            target_xy,
            target_area,
            tables,
        )
        return target_area, init_dist, init_reach
    target_xy_bm = orders.target_xy[:, controlled_agent, :].astype(jnp.float32)[:, None, :]
    target_area_bm = _resolve_target_area_xy(target_xy_bm, tables)
    init_dist_bm, init_reach_bm = _smooth_route_distance_bm(
        ag.pos[:, controlled_agent, :2].astype(jnp.float32)[:, None, :],
        ag.area_idx[:, controlled_agent][:, None],
        target_xy_bm,
        target_area_bm,
        tables,
    )
    return target_area_bm[:, 0], init_dist_bm[:, 0], init_reach_bm[:, 0]


def _l2_order_progress_reward_with_next(
    prev_state: SimState,
    next_state: SimState,
    orders: BotOrder,
    *,
    tables: SimStaticTables | None = None,
    n_att: int | None = None,
    controlled_agent: int = 0,
    scale: float = 1.0,
    target_area: jax.Array | None = None,
    prev_route_dist: jax.Array | None = None,
    prev_route_reach: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute per-tick L2 order-progress reward and return ``(reward, next_dist, next_reach)``."""
    prev_ag = prev_state.agents
    next_ag = next_state.agents
    if n_att is not None:
        alive = prev_ag.alive[:, :n_att] & next_ag.alive[:, :n_att] & prev_ag.active_mask[:, :n_att]
        has_order = orders.has_order[:, None]
        goal_kind = orders.goal_kind[:, :n_att]
        target_xy = orders.target_xy[:, :n_att, :].astype(jnp.float32)
        urgency = orders.urgency[:, :n_att].astype(jnp.float32)
        prev_xy = prev_ag.pos[:, :n_att, :2].astype(jnp.float32)
        next_xy = next_ag.pos[:, :n_att, :2].astype(jnp.float32)
        prev_area = prev_ag.area_idx[:, :n_att]
        next_area = next_ag.area_idx[:, :n_att]
    else:
        alive = (
            prev_ag.alive[:, controlled_agent]
            & next_ag.alive[:, controlled_agent]
            & prev_ag.active_mask[:, controlled_agent]
        )
        has_order = orders.has_order
        goal_kind = orders.goal_kind[:, controlled_agent]
        target_xy = orders.target_xy[:, controlled_agent, :].astype(jnp.float32)
        urgency = orders.urgency[:, controlled_agent].astype(jnp.float32)
        prev_xy = prev_ag.pos[:, controlled_agent, :2].astype(jnp.float32)
        next_xy = next_ag.pos[:, controlled_agent, :2].astype(jnp.float32)
        prev_area = prev_ag.area_idx[:, controlled_agent]
        next_area = next_ag.area_idx[:, controlled_agent]

    dist_delta, next_dist, reachable, next_reach = _order_route_progress_with_next(
        prev_xy,
        next_xy,
        prev_area,
        next_area,
        target_xy,
        tables=tables,
        delta_clip=_L2_ORDER_DELTA_CLIP,
        target_area=target_area,
        prev_route_dist=prev_route_dist,
        prev_route_reach=prev_route_reach,
    )
    urg_weight = jnp.float32(0.5) + jnp.float32(0.5) * jnp.clip(urgency, jnp.float32(0.0), jnp.float32(1.0))

    is_take = goal_kind == jnp.int8(GOAL_TAKE)
    is_hold = goal_kind == jnp.int8(GOAL_HOLD)
    is_leave = goal_kind == jnp.int8(GOAL_LEAVE)

    approach_rew = jnp.float32(_L2_ORDER_PROGRESS_SCALE) * dist_delta * urg_weight
    take_bonus = jnp.where(
        is_take & (next_dist <= jnp.float32(_L2_ORDER_ARRIVE_RADIUS)),
        jnp.float32(_L2_ORDER_HOLD_BONUS),
        jnp.float32(0.0),
    )
    hold_rew = jnp.where(
        next_dist <= jnp.float32(_L2_ORDER_ARRIVE_RADIUS),
        jnp.float32(_L2_ORDER_HOLD_BONUS),
        jnp.float32(_L2_ORDER_PROGRESS_SCALE) * dist_delta,
    )
    leave_rew = jnp.where(
        next_dist < jnp.float32(_L2_ORDER_LEAVE_MAX_DIST),
        jnp.float32(_L2_ORDER_PROGRESS_SCALE) * (-dist_delta) * urg_weight,
        jnp.float32(0.0),
    )

    raw_rew = jnp.where(
        is_leave,
        leave_rew,
        jnp.where(is_hold, hold_rew, approach_rew + take_bonus),
    )
    reward = jnp.where(alive & has_order & reachable, raw_rew * jnp.float32(scale), jnp.float32(0.0)).astype(
        jnp.float32
    )
    return reward, next_dist, next_reach


def _l2_order_progress_reward(
    prev_state: SimState,
    next_state: SimState,
    orders: BotOrder,
    *,
    tables: SimStaticTables | None = None,
    n_att: int | None = None,
    controlled_agent: int = 0,
    scale: float = 1.0,
    target_area: jax.Array | None = None,
    prev_route_dist: jax.Array | None = None,
    prev_route_reach: jax.Array | None = None,
) -> jax.Array:
    """Compute per-tick outcome-based order-progress reward for L2-order-conditioned L1 training.

    Measures progress along the smooth nav-graph route when ``tables`` is provided (falling back
    to straight-line ``hypot`` when ``tables is None``). Returns ``float32[B, n_att]`` when
    ``n_att is not None`` or ``float32[B]`` in single-agent mode. Zero when ``orders.has_order``
    is ``False``, the target is unreachable, or the agent is not alive.
    """
    reward, _, _ = _l2_order_progress_reward_with_next(
        prev_state,
        next_state,
        orders,
        tables=tables,
        n_att=n_att,
        controlled_agent=controlled_agent,
        scale=scale,
        target_area=target_area,
        prev_route_dist=prev_route_dist,
        prev_route_reach=prev_route_reach,
    )
    return reward


def _maybe_renew_l2_orders(
    key: PRNGKey,
    next_state: SimState,
    prev_orders: BotOrder,
    *,
    prev_tick: jax.Array,
    final_obs: jax.Array,
    tables: SimStaticTables,
    base_obs_dim: int,
    dropout_prob: float,
    n_att: int | None = None,
    controlled_agent: int = 0,
) -> tuple[BotOrder, jax.Array]:
    """Periodically renew synthetic L2 orders across ``_L2_ORDER_RENEW_TICKS`` boundaries and refresh obs."""
    renew_mask = (next_state.tick > jnp.int32(0)) & (
        (next_state.tick // jnp.int32(_L2_ORDER_RENEW_TICKS)) != (prev_tick // jnp.int32(_L2_ORDER_RENEW_TICKS))
    )

    def _do_renew(operand: tuple[PRNGKey, BotOrder]) -> BotOrder:
        key_in, cur_orders = operand
        fresh_orders = sample_synthetic_l2_orders(key_in, next_state, tables, dropout_prob=dropout_prob)
        return _select_lane_mask(renew_mask, fresh_orders, cur_orders)

    def _skip_renew(operand: tuple[PRNGKey, BotOrder]) -> BotOrder:
        _, cur_orders = operand
        return cur_orders

    next_orders = jax.lax.cond(jnp.any(renew_mask), _do_renew, _skip_renew, (key, prev_orders))
    proj = project_l2_order_obs(next_orders, next_state.agents, tables=tables)
    ord_obs = proj[:, :n_att, :] if n_att is not None else proj[:, controlled_agent, :]
    refreshed_obs = jnp.concatenate([final_obs[..., :base_obs_dim], ord_obs], axis=-1)
    return next_orders, refreshed_obs


def _apply_l2_order_step_obs_and_reward(
    prev_state: SimState,
    stepped_state: SimState,
    orders: BotOrder,
    *,
    base_obs: jax.Array,
    base_reward: jax.Array,
    include_l2_order: bool,
    n_att: int | None,
    controlled_agent: int = 0,
    tables: SimStaticTables | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Append projected L2 order suffix to obs and add order-progress reward when enabled."""
    if not include_l2_order:
        return base_obs, base_reward
    order_rew = _l2_order_progress_reward(
        prev_state,
        stepped_state,
        orders,
        tables=tables,
        n_att=n_att,
        controlled_agent=controlled_agent,
    )
    proj = project_l2_order_obs(orders, stepped_state.agents, tables=tables)
    ord_obs = proj[:, :n_att, :] if n_att is not None else proj[:, controlled_agent, :]
    return jnp.concatenate([base_obs, ord_obs], axis=-1), base_reward + order_rew


def measure_order_route_coverage(
    pos_xy: jax.Array,
    area_idx: jax.Array,
    directive: L1Directive,
    tables: SimStaticTables,
    *,
    alive_mask: jax.Array | None = None,
    min_move_dist_u: float = 1e-3,
) -> dict[str, float]:
    """Measure route coverage and distance distribution for active synthetic movement orders.

    Returns a summary dictionary with:
    - ``total_movement_orders``: count of active non-hold movement directives evaluated
    - ``route_coverage``: share of movement orders covered by nav route, same area, or SDF-free straight line
    - ``nav_route_share``: share covered by ``same_area | walk_ok``
    - ``straight_free_share``: share covered via short unobstructed straight-line fallback
    - ``unrouted_share``: share with no valid route (would pay silent ``0.0``)
    - ``dist_p25_u`` / ``dist_median_u`` / ``dist_p75_u``: straight-line distance quartiles
    - ``dist_lt_200_share`` / ``dist_200_600_share`` / ``dist_gt_600_share``: distance band shares
    """
    p_xy = jnp.asarray(pos_xy, dtype=jnp.float32)
    cur_a = jnp.asarray(area_idx, dtype=jnp.int32)
    tgt_xy = directive.target_xy.astype(jnp.float32)
    active = directive.has_directive.astype(jnp.bool_)
    if alive_mask is not None:
        active = active & jnp.asarray(alive_mask, dtype=jnp.bool_)

    straight = jnp.hypot(tgt_xy[..., 0] - p_xy[..., 0], tgt_xy[..., 1] - p_xy[..., 1])
    is_move = active & (straight >= jnp.float32(min_move_dist_u))

    target_area = _resolve_target_area_xy(tgt_xy, tables)
    _, reachable, same_area, walk_ok, straight_free = _classify_route_distance_bm(
        p_xy, cur_a, tgt_xy, target_area, tables
    )

    move_np = np.asarray(jax.device_get(is_move), dtype=np.bool_)
    total = int(np.count_nonzero(move_np))
    if total == 0:
        return {
            "total_movement_orders": 0.0,
            "route_coverage": 1.0,
            "nav_route_share": 1.0,
            "straight_free_share": 0.0,
            "unrouted_share": 0.0,
            "dist_p25_u": 0.0,
            "dist_median_u": 0.0,
            "dist_p75_u": 0.0,
            "dist_lt_200_share": 0.0,
            "dist_200_600_share": 0.0,
            "dist_gt_600_share": 0.0,
        }

    reach_np = np.asarray(jax.device_get(reachable), dtype=np.bool_)[move_np]
    nav_np = np.asarray(jax.device_get(same_area | walk_ok), dtype=np.bool_)[move_np]
    sf_np = np.asarray(jax.device_get(straight_free), dtype=np.bool_)[move_np]
    dists = np.asarray(jax.device_get(straight), dtype=np.float32)[move_np]

    coverage = float(np.mean(reach_np))
    nav_share = float(np.mean(nav_np))
    sf_share = float(np.mean(sf_np))
    p25, med, p75 = (float(v) for v in np.percentile(dists, [25.0, 50.0, 75.0]))
    return {
        "total_movement_orders": float(total),
        "route_coverage": coverage,
        "nav_route_share": nav_share,
        "straight_free_share": sf_share,
        "unrouted_share": 1.0 - coverage,
        "dist_p25_u": p25,
        "dist_median_u": med,
        "dist_p75_u": p75,
        "dist_lt_200_share": float(np.mean(dists < 200.0)),
        "dist_200_600_share": float(np.mean((dists >= 200.0) & (dists <= 600.0))),
        "dist_gt_600_share": float(np.mean(dists > 600.0)),
    }


def validate_order_route_coverage(
    pos_xy: jax.Array,
    area_idx: jax.Array,
    directive: L1Directive,
    tables: SimStaticTables,
    *,
    alive_mask: jax.Array | None = None,
    min_coverage: float = MIN_ORDER_ROUTE_COVERAGE,
    context: str = "",
) -> dict[str, float]:
    """Validate that sampled movement orders achieve at least ``min_coverage`` route coverage.

    Raises :class:`ValueError` when ``route_coverage < min_coverage`` so training fails fast
    instead of silently paying ``0.0`` progress on unrouted orders.
    """
    if not math.isfinite(min_coverage) or not (0.0 <= min_coverage <= 1.0):
        raise ValueError(f"min_coverage must be in [0.0, 1.0], got {min_coverage}")
    stats = measure_order_route_coverage(pos_xy, area_idx, directive, tables, alive_mask=alive_mask)
    if stats["total_movement_orders"] > 0.0 and stats["route_coverage"] < min_coverage:
        prefix = f"{context}: " if context else ""
        raise ValueError(
            f"{prefix}synthetic movement order route coverage {stats['route_coverage']:.1%} "
            f"(nav={stats['nav_route_share']:.1%}, straight_free={stats['straight_free_share']:.1%}, "
            f"unrouted={stats['unrouted_share']:.1%}, n={int(stats['total_movement_orders'])}) "
            f"is below required minimum {min_coverage:.1%}"
        )
    return stats


def check_map_spec_order_route_coverage(
    map_spec: Any,
    *,
    seed: int = 0,
    num_samples: int = 256,
    local_radius_u: float = 0.0,
    utility_order_prob_scale: float = 1.0,
    min_coverage: float = MIN_ORDER_ROUTE_COVERAGE,
) -> dict[str, float]:
    """Pre-training check verifying synthetic L0 movement order route coverage on ``map_spec``."""
    tables: SimStaticTables = map_spec.tables
    num_areas = int(np.asarray(jax.device_get(tables.num_areas)).item())
    valid_edges = int(getattr(map_spec, "valid_edge_count", int(np.asarray(jax.device_get(tables.num_edges)).item())))
    if num_areas <= 1 or valid_edges <= 0:
        return {
            "total_movement_orders": 0.0,
            "route_coverage": 1.0,
            "nav_route_share": 1.0,
            "straight_free_share": 0.0,
            "unrouted_share": 0.0,
            "dist_p25_u": 0.0,
            "dist_median_u": 0.0,
            "dist_p75_u": 0.0,
            "dist_lt_200_share": 0.0,
            "dist_200_600_share": 0.0,
            "dist_gt_600_share": 0.0,
        }

    # Pick probe agent positions from connected areas (those with at least one outgoing edge).
    edge_src_np = np.asarray(jax.device_get(tables.edge_src), dtype=np.int32)
    connected = np.unique(edge_src_np[(edge_src_np >= 0) & (edge_src_np < num_areas)])
    if connected.size == 0:
        connected = np.arange(num_areas, dtype=np.int32)

    centers_np = np.asarray(jax.device_get(tables.area_centers), dtype=np.float32)
    n_agents = max(1, min(8, int(map_spec.config.caps.agents)))
    batch_size = max(1, (max(1, int(num_samples)) + n_agents - 1) // n_agents)
    rng = np.random.default_rng(seed)
    sampled_areas = rng.choice(connected, size=(batch_size, n_agents), replace=True).astype(np.int32)
    sampled_pos = centers_np[sampled_areas]

    table_devices = tables.area_centers.devices()
    dev = next(iter(table_devices)) if len(table_devices) == 1 else jax.devices("cpu")[0]
    with jax.default_device(dev):
        probe_caps = BucketCaps(agents=n_agents, areas=int(map_spec.config.caps.areas), rays=0)
        base_state = init_empty_state(jax.random.PRNGKey(seed), batch_size=batch_size, caps=probe_caps)
        probe_agents = base_state.agents._replace(
            alive=jnp.ones((batch_size, n_agents), dtype=jnp.bool_),
            active_mask=jnp.ones((batch_size, n_agents), dtype=jnp.bool_),
            pos=jnp.asarray(sampled_pos, dtype=jnp.float32),
            area_idx=jnp.asarray(sampled_areas, dtype=jnp.int32),
        )
        probe_state = base_state._replace(agents=probe_agents)
        directive = sample_synthetic_l1_directives(
            jax.random.PRNGKey(seed + 1),
            probe_state,
            tables,
            utility_order_prob_scale=utility_order_prob_scale,
            local_radius_u=local_radius_u,
        )
        return validate_order_route_coverage(
            probe_agents.pos[..., :2],
            probe_agents.area_idx,
            directive,
            tables,
            alive_mask=probe_agents.alive,
            min_coverage=min_coverage,
            context=f"map={getattr(map_spec, 'map_name', 'unknown')}",
        )
