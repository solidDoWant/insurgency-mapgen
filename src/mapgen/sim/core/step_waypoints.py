"""Nav-waypoint hysteresis and objective-zone observation helpers for the unified JAX core.

This leaf submodule has no dependencies on other ``step_*`` modules and performs no
JAX array allocation at import time.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_sim_step import cuda_waypoints_step
from mapgen.sim.core.objectives import DEFAULT_ZONE_RADIUS, agents_in_objective_zone
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    SimState,
    SimStaticTables,
    valid_mask,
)
from mapgen.sim.core.waypoints_pallas import (
    advance_waypoint_state_pallas,
    resolve_waypoints_use_pallas,
)
from mapgen.sim.map import MAX_RANGE

# Appended ego-relative objective & next-waypoint observation width.
OBJECTIVE_OBS_DIM: Final = 8
# Vertical error multiplier for Z-weighted 3D nav-area lookup.
_Z_DISTANCE_WEIGHT: Final = 2.0

WAYPOINT_REACH_RADIUS: Final[float] = 24.0
WAYPOINT_MAX_Z_DIFF: Final[float] = 96.0
WAYPOINT_MAX_XY_DIST: Final[float] = 600.0
WAYPOINT_SEGMENT_MAX_XY_STEP: Final[float] = 128.0
WAYPOINT_STUCK_MIN_PROGRESS: Final[float] = 48.0
WAYPOINT_STUCK_MIN_Z_PROGRESS: Final[float] = 72.0
WAYPOINT_STUCK_TICKS: Final[int] = 40
WAYPOINT_STUCK_MIN_MOVE_CMD: Final[float] = 0.05
WAYPOINT_STUCK_RECOVERED: Final[int] = -1


class WaypointStepOut(NamedTuple):
    """Updated per-agent held nav waypoint and stuck-recovery progress state."""

    waypoint_area_idx: jax.Array  # int32[B, A]
    waypoint_anchor_pos: jax.Array  # float32[B, A, 3]
    waypoint_stuck_ticks: jax.Array  # int32[B, A]


def _ego_dir_and_dist(
    diff: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Rotate 3D world offset ``diff[..., 3]`` into ego ``(fwd, right, up, dist, dist_xy)``."""
    dx = diff[..., 0].astype(jnp.float32)
    dy = diff[..., 1].astype(jnp.float32)
    dz = diff[..., 2].astype(jnp.float32)
    dist_xy_sq = dx * dx + dy * dy
    dist_sq = dist_xy_sq + dz * dz
    dist_xy = jnp.sqrt(jnp.maximum(dist_xy_sq, jnp.float32(0.0)))
    dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.float32(0.0)))
    safe_dist = jnp.maximum(dist, jnp.float32(1e-4))
    has_dir = dist > jnp.float32(1e-4)
    ux = jnp.where(has_dir, dx / safe_dist, jnp.float32(0.0))
    uy = jnp.where(has_dir, dy / safe_dist, jnp.float32(0.0))
    uz = jnp.where(has_dir, dz / safe_dist, jnp.float32(0.0))
    dir_fwd = ux * fwd_xy[..., 0] + uy * fwd_xy[..., 1]
    dir_right = ux * right_xy[..., 0] + uy * right_xy[..., 1]
    return dir_fwd, dir_right, uz, dist, dist_xy


def _resolve_stage_goal_area(
    tables: SimStaticTables,
    safe_stage: jax.Array,
    safe_obj_xyz: jax.Array,
    batch_size: int,
) -> jax.Array:
    """Resolve ``int32[B]`` nav area index for the active stage objective."""
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    if area_cap == 0:
        return jnp.full((batch_size,), NO_INDEX, dtype=jnp.int32)

    area_valid = valid_mask(tables.num_areas.astype(jnp.int32), area_cap)
    zw = jnp.float32(_Z_DISTANCE_WEIGHT)
    if centers.ndim == 3:
        c_diff = safe_obj_xyz[:, None, :] - centers
        valid_b = area_valid
    else:
        c_diff = safe_obj_xyz[:, None, :] - centers[None, :, :]
        valid_b = jnp.broadcast_to(area_valid[None, :], (batch_size, area_cap))

    c_d2 = c_diff[..., 0] ** 2 + c_diff[..., 1] ** 2 + (zw * c_diff[..., 2]) ** 2
    masked_c_d2 = jnp.where(valid_b, c_d2, jnp.float32(jnp.inf))
    fallback_goal = jnp.where(
        jnp.any(valid_b, axis=-1),
        jnp.argmin(masked_c_d2, axis=-1).astype(jnp.int32),
        jnp.int32(NO_INDEX),
    )
    if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
        obj_areas = tables.objective_area_idx
        if obj_areas.ndim == 2:
            o_stage = jnp.clip(safe_stage, 0, int(obj_areas.shape[1]) - 1)
            precomputed_goal = obj_areas[jnp.arange(batch_size, dtype=jnp.int32), o_stage].astype(jnp.int32)
        else:
            o_stage = jnp.clip(safe_stage, 0, int(obj_areas.shape[0]) - 1)
            precomputed_goal = obj_areas[o_stage].astype(jnp.int32)
        return jnp.where(
            (precomputed_goal >= 0) & (precomputed_goal < area_cap),
            precomputed_goal,
            fallback_goal,
        ).astype(jnp.int32)
    return fallback_goal


def _waypoint_segment_reach_xy(
    pos: jax.Array,
    prev_pos: jax.Array,
    prev_center: jax.Array,
    d_xy: jax.Array,
) -> jax.Array:
    """Return 2D XY distance from ``prev_center`` to segment ``prev_pos -> pos`` (point-only on teleports)."""
    prev_p = prev_pos.astype(jnp.float32)
    seg_xy = pos[..., :2] - prev_p[..., :2]
    seg_len2 = seg_xy[..., 0] ** 2 + seg_xy[..., 1] ** 2
    seg_dz = jnp.abs(pos[..., 2] - prev_p[..., 2])
    seg_valid = (
        jnp.all(jnp.isfinite(prev_p), axis=-1)
        & (seg_len2 > jnp.float32(1e-6))
        & (seg_len2 <= jnp.float32(WAYPOINT_SEGMENT_MAX_XY_STEP**2))
        & (seg_dz <= jnp.float32(WAYPOINT_MAX_Z_DIFF))
    )
    ap_xy = prev_center[..., :2] - prev_p[..., :2]
    t = jnp.clip(
        (ap_xy[..., 0] * seg_xy[..., 0] + ap_xy[..., 1] * seg_xy[..., 1]) / jnp.maximum(seg_len2, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    closest_xy = prev_p[..., :2] + t[..., None] * seg_xy
    seg_d_xy = jnp.linalg.norm(prev_center[..., :2] - closest_xy, axis=-1)
    return jnp.where(seg_valid, seg_d_xy, d_xy)


def _apply_stuck_recovery(
    agents: AgentState,
    *,
    pos: jax.Array,
    cur_area: jax.Array,
    area_cap: int,
    prev_wp: jax.Array,
    fresh_wp: jax.Array,
    need_new: jax.Array,
    live: jax.Array,
    reset: jax.Array,
    in_obj_zone: jax.Array,
    moving: jax.Array,
) -> WaypointStepOut:
    """Apply per-agent XY/Z progress tracking and one-shot stuck-waypoint recovery."""
    prev_anchor = agents.waypoint_anchor_pos.astype(jnp.float32)
    anchor_valid = jnp.all(jnp.isfinite(prev_anchor), axis=-1)
    made_progress = anchor_valid & (
        (jnp.linalg.norm((pos - prev_anchor)[..., :2], axis=-1) >= jnp.float32(WAYPOINT_STUCK_MIN_PROGRESS))
        | (jnp.abs(pos[..., 2] - prev_anchor[..., 2]) >= jnp.float32(WAYPOINT_STUCK_MIN_Z_PROGRESS))
    )

    prev_stuck = agents.waypoint_stuck_ticks.astype(jnp.int32)
    already_recovered = prev_stuck < jnp.int32(0)
    clear_recovered = (~live) | reset | (~anchor_valid) | made_progress
    still_recovered = already_recovered & (~clear_recovered)

    paused = in_obj_zone | (~moving)
    can_count = (
        live & (~need_new) & (~still_recovered) & (~paused) & (~made_progress) & anchor_valid & (prev_wp != cur_area)
    )
    cand_stuck = jnp.where(can_count, jnp.maximum(prev_stuck, jnp.int32(0)) + jnp.int32(1), jnp.int32(0))
    stuck_trigger = can_count & (cand_stuck >= jnp.int32(WAYPOINT_STUCK_TICKS))

    cur_area_valid = (cur_area >= 0) & (cur_area < area_cap)
    recover_wp = jnp.where(cur_area_valid, cur_area, fresh_wp)
    next_wp = jnp.where(stuck_trigger, recover_wp, jnp.where(need_new, fresh_wp, prev_wp))
    next_wp = jnp.where(live, next_wp, jnp.int32(NO_INDEX)).astype(jnp.int32)

    next_stuck = jnp.where(
        stuck_trigger | still_recovered,
        jnp.int32(WAYPOINT_STUCK_RECOVERED),
        cand_stuck,
    ).astype(jnp.int32)
    keep_anchor = (can_count & (~stuck_trigger)) | still_recovered
    return WaypointStepOut(
        waypoint_area_idx=next_wp,
        waypoint_anchor_pos=jnp.where(keep_anchor[..., None], prev_anchor, pos).astype(jnp.float32),
        waypoint_stuck_ticks=next_stuck,
    )


def advance_waypoint_state(
    agents: AgentState,
    tables: SimStaticTables | None,
    stage: jax.Array,
    *,
    reset_mask: jax.Array | None = None,
    prev_pos: jax.Array | None = None,
    moving_mask: jax.Array | None = None,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> WaypointStepOut:
    """Update per-agent held nav waypoint and stuck-recovery state.

    Holds the current ``walk_next`` waypoint until the agent (or, when ``prev_pos`` is
    provided for a non-teleport tick, the 2D XY movement segment ``prev_pos -> pos``)
    comes within ``WAYPOINT_REACH_RADIUS`` in XY, changes floor beyond
    ``WAYPOINT_MAX_Z_DIFF``, drifts beyond ``WAYPOINT_MAX_XY_DIST``, or is reset
    (stage change / respawn).

    If an alive, moving agent outside the active objective zone holds a waypoint
    other than its current nav area for ``WAYPOINT_STUCK_TICKS`` consecutive ticks
    without moving at least ``WAYPOINT_STUCK_MIN_PROGRESS`` in 3D from its
    ``waypoint_anchor_pos``, recovery re-acquires ``area_idx`` and marks
    ``waypoint_stuck_ticks = WAYPOINT_STUCK_RECOVERED`` (-1) so recovery fires at
    most once per stall until real 3D progress, death/respawn, or stage change.
    """
    batch_size, num_agents = agents.alive.shape
    pos = agents.pos.astype(jnp.float32)
    unset = jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int32)
    zero_ticks = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return WaypointStepOut(
            waypoint_area_idx=unset,
            waypoint_anchor_pos=jnp.copy(pos),
            waypoint_stuck_ticks=zero_ticks,
        )
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cap = int(tables.walk_next.shape[-1])
    if area_cap == 0 or walk_cap == 0:
        return WaypointStepOut(
            waypoint_area_idx=unset,
            waypoint_anchor_pos=jnp.copy(pos),
            waypoint_stuck_ticks=zero_ticks,
        )

    if (
        use_pallas is None
        and not pallas_interpret
        and int(agents.alive.size) > 0
        and (not bool(jax.config.jax_disable_jit))
        and cuda_ffi_available()
    ):
        return WaypointStepOut(
            *cuda_waypoints_step(
                agents, tables, stage, reset_mask=reset_mask, prev_pos=prev_pos, moving_mask=moving_mask
            )
        )

    if resolve_waypoints_use_pallas(tables, use_pallas=use_pallas, pallas_interpret=pallas_interpret):
        return WaypointStepOut(
            *advance_waypoint_state_pallas(
                agents,
                tables,
                stage,
                reset_mask=reset_mask,
                prev_pos=prev_pos,
                moving_mask=moving_mask,
                interpret=pallas_interpret,
            )
        )

    zones = tables.objective_zones
    stage_idx = stage.astype(jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[1]) - 1)
        zone_row = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage]
    else:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[0]) - 1)
        zone_row = zones[safe_stage]
    obj_xyz = zone_row[:, :3].astype(jnp.float32)
    zone_radius = (
        zone_row[:, 3].astype(jnp.float32)
        if int(zone_row.shape[-1]) >= 4
        else jnp.full((batch_size,), DEFAULT_ZONE_RADIUS, dtype=jnp.float32)
    )

    has_obj = jnp.all(jnp.isfinite(obj_xyz), axis=-1)
    safe_obj_xyz = jnp.where(has_obj[:, None], obj_xyz, jnp.float32(0.0))
    goal_area = _resolve_stage_goal_area(tables, safe_stage, safe_obj_xyz, batch_size)
    in_obj_zone = agents_in_objective_zone(
        agents,
        stage_idx,
        tables,
        zone_center=obj_xyz,
        zone_radius=zone_radius,
        has_obj=has_obj,
    )

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    cur_area = agents.area_idx.astype(jnp.int32)
    cur_valid = (cur_area >= 0) & (cur_area < walk_cap)
    goal_valid = (goal_area[:, None] >= 0) & (goal_area[:, None] < walk_cap)
    safe_cur = jnp.clip(cur_area, 0, walk_cap - 1)
    safe_goal = jnp.clip(goal_area[:, None], 0, walk_cap - 1)

    if tables.walk_next.ndim == 3:
        fresh_raw = tables.walk_next[b_idx, safe_cur, safe_goal].astype(jnp.int32)
    else:
        fresh_raw = tables.walk_next[safe_cur, safe_goal].astype(jnp.int32)
    fresh_valid = has_obj[:, None] & cur_valid & goal_valid & (fresh_raw >= 0) & (fresh_raw < area_cap)
    fresh_wp = jnp.where(fresh_valid, fresh_raw, jnp.int32(NO_INDEX))

    reset = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_) if reset_mask is None else reset_mask.astype(jnp.bool_)
    prev_wp = jnp.where(reset, jnp.int32(NO_INDEX), agents.waypoint_area_idx.astype(jnp.int32))
    prev_valid = (prev_wp >= 0) & (prev_wp < area_cap)
    safe_prev = jnp.clip(prev_wp, 0, area_cap - 1)
    prev_center = centers[b_idx, safe_prev, :] if centers.ndim == 3 else centers[safe_prev, :]

    diff = prev_center - pos
    d_xy = jnp.linalg.norm(diff[..., :2], axis=-1)
    dz = jnp.abs(diff[..., 2])
    reach_d_xy = d_xy if prev_pos is None else _waypoint_segment_reach_xy(pos, prev_pos, prev_center, d_xy)
    need_new = (
        (~prev_valid)
        | (reach_d_xy < jnp.float32(WAYPOINT_REACH_RADIUS))
        | (dz > jnp.float32(WAYPOINT_MAX_Z_DIFF))
        | (d_xy > jnp.float32(WAYPOINT_MAX_XY_DIST))
    )
    live = agents.active_mask & agents.alive & has_obj[:, None]
    moving = (
        jnp.ones((batch_size, num_agents), dtype=jnp.bool_) if moving_mask is None else moving_mask.astype(jnp.bool_)
    )
    return _apply_stuck_recovery(
        agents,
        pos=pos,
        cur_area=cur_area,
        area_cap=area_cap,
        prev_wp=prev_wp,
        fresh_wp=fresh_wp,
        need_new=need_new,
        live=live,
        reset=reset,
        in_obj_zone=in_obj_zone,
        moving=moving,
    )


def advance_waypoint_area_idx(
    agents: AgentState,
    tables: SimStaticTables | None,
    stage: jax.Array,
    *,
    reset_mask: jax.Array | None = None,
    prev_pos: jax.Array | None = None,
    moving_mask: jax.Array | None = None,
) -> jax.Array:
    """Return updated per-agent held nav waypoint ``int32[B, A]`` with reach hysteresis and stuck recovery."""
    return advance_waypoint_state(
        agents,
        tables,
        stage,
        reset_mask=reset_mask,
        prev_pos=prev_pos,
        moving_mask=moving_mask,
    ).waypoint_area_idx


def _next_waypoint_obs(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    safe_stage: jax.Array,
    safe_obj_xyz: jax.Array,
    has_obj: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    range_denom: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, 4]`` ego-relative direction and distance to next ``walk_next`` waypoint."""
    batch_size, num_agents = agents.alive.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cap = int(tables.walk_next.shape[-1])
    if area_cap == 0 or walk_cap == 0:
        return jnp.zeros((batch_size, num_agents, 4), dtype=jnp.float32)

    goal_area = _resolve_stage_goal_area(tables, safe_stage, safe_obj_xyz, batch_size)

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    cur_area = agents.area_idx.astype(jnp.int32)
    cur_valid = (cur_area >= 0) & (cur_area < walk_cap)
    goal_valid = (goal_area[:, None] >= 0) & (goal_area[:, None] < walk_cap)
    safe_cur = jnp.clip(cur_area, 0, walk_cap - 1)
    safe_goal = jnp.clip(goal_area[:, None], 0, walk_cap - 1)

    if tables.walk_next.ndim == 3:
        direct_next = tables.walk_next[b_idx, safe_cur, safe_goal].astype(jnp.int32)
    else:
        direct_next = tables.walk_next[safe_cur, safe_goal].astype(jnp.int32)

    held_wp = agents.waypoint_area_idx.astype(jnp.int32)
    held_valid = (held_wp >= 0) & (held_wp < area_cap)
    raw_next = jnp.where(held_valid, held_wp, direct_next)

    next_valid = (raw_next >= 0) & (raw_next < area_cap)
    safe_next = jnp.clip(raw_next, 0, area_cap - 1)
    at_goal = safe_cur == safe_goal
    wp_center = centers[b_idx, safe_next, :] if centers.ndim == 3 else centers[safe_next, :]
    wp_xyz = jnp.where(at_goal[..., None], safe_obj_xyz[:, None, :], wp_center)
    has_wp = has_obj[:, None] & cur_valid & goal_valid & (next_valid | at_goal)

    wp_diff = wp_xyz - agents.pos.astype(jnp.float32)
    wp_fwd, wp_right, wp_up, wp_dist, _ = _ego_dir_and_dist(wp_diff, fwd_xy, right_xy)
    wp_dist_norm = jnp.clip(wp_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.where(
        has_wp[..., None],
        jnp.stack([wp_fwd, wp_right, wp_up, wp_dist_norm], axis=-1),
        jnp.float32(0.0),
    ).astype(jnp.float32)


def _build_objective_waypoint_obs(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, OBJECTIVE_OBS_DIM]`` for the active objective and next nav waypoint.

    Layout: ``[obj_fwd, obj_right, obj_up, obj_dist_norm, wp_fwd, wp_right, wp_up, wp_dist_norm]``.
    Safely emits zeros when objective zones or nav tables are absent or disconnected.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return jnp.zeros((batch_size, num_agents, OBJECTIVE_OBS_DIM), dtype=jnp.float32)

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
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))

    obj_diff = safe_obj_xyz[:, None, :] - agents.pos.astype(jnp.float32)
    obj_fwd, obj_right, obj_up, obj_dist, _ = _ego_dir_and_dist(obj_diff, fwd_xy, right_xy)
    obj_dist_norm = jnp.clip(obj_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    obj_feats = jnp.where(
        has_obj[:, None, None],
        jnp.stack([obj_fwd, obj_right, obj_up, obj_dist_norm], axis=-1),
        jnp.float32(0.0),
    )
    wp_feats = _next_waypoint_obs(
        agents,
        tables,
        safe_stage=safe_stage,
        safe_obj_xyz=safe_obj_xyz,
        has_obj=has_obj,
        fwd_xy=fwd_xy,
        right_xy=right_xy,
        range_denom=range_denom,
    )
    return jnp.concatenate([obj_feats, wp_feats], axis=-1).astype(jnp.float32)


def _next_waypoint_obs_single(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    agent_idx: int,
    safe_stage: jax.Array,
    safe_obj_xyz: jax.Array,
    has_obj: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    range_denom: jax.Array,
) -> jax.Array:
    """Build ``float32[B, 4]`` ego-relative direction and distance to next ``walk_next`` waypoint for one agent."""
    batch_size = int(agents.alive.shape[0])
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cap = int(tables.walk_next.shape[-1])
    if area_cap == 0 or walk_cap == 0:
        return jnp.zeros((batch_size, 4), dtype=jnp.float32)

    goal_area = _resolve_stage_goal_area(tables, safe_stage, safe_obj_xyz, batch_size)

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    cur_area = agents.area_idx[:, agent_idx].astype(jnp.int32)
    cur_valid = (cur_area >= 0) & (cur_area < walk_cap)
    goal_valid = (goal_area >= 0) & (goal_area < walk_cap)
    safe_cur = jnp.clip(cur_area, 0, walk_cap - 1)
    safe_goal = jnp.clip(goal_area, 0, walk_cap - 1)

    if tables.walk_next.ndim == 3:
        direct_next = tables.walk_next[b_idx, safe_cur, safe_goal].astype(jnp.int32)
    else:
        direct_next = tables.walk_next[safe_cur, safe_goal].astype(jnp.int32)

    held_wp = agents.waypoint_area_idx[:, agent_idx].astype(jnp.int32)
    held_valid = (held_wp >= 0) & (held_wp < area_cap)
    raw_next = jnp.where(held_valid, held_wp, direct_next)

    next_valid = (raw_next >= 0) & (raw_next < area_cap)
    safe_next = jnp.clip(raw_next, 0, area_cap - 1)
    at_goal = safe_cur == safe_goal
    wp_center = centers[b_idx, safe_next, :] if centers.ndim == 3 else centers[safe_next, :]
    wp_xyz = jnp.where(at_goal[..., None], safe_obj_xyz, wp_center)
    has_wp = has_obj & cur_valid & goal_valid & (next_valid | at_goal)

    wp_diff = wp_xyz - agents.pos[:, agent_idx, :].astype(jnp.float32)
    wp_fwd, wp_right, wp_up, wp_dist, _ = _ego_dir_and_dist(wp_diff, fwd_xy, right_xy)
    wp_dist_norm = jnp.clip(wp_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.where(
        has_wp[..., None],
        jnp.stack([wp_fwd, wp_right, wp_up, wp_dist_norm], axis=-1),
        jnp.float32(0.0),
    ).astype(jnp.float32)


def _build_objective_waypoint_obs_single(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    agent_idx: int,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, OBJECTIVE_OBS_DIM]`` for the active objective and next nav waypoint for one agent."""
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return jnp.zeros((batch_size, OBJECTIVE_OBS_DIM), dtype=jnp.float32)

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
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))

    obj_diff = safe_obj_xyz - agents.pos[:, agent_idx, :].astype(jnp.float32)
    obj_fwd, obj_right, obj_up, obj_dist, _ = _ego_dir_and_dist(obj_diff, fwd_xy, right_xy)
    obj_dist_norm = jnp.clip(obj_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    obj_feats = jnp.where(
        has_obj[:, None],
        jnp.stack([obj_fwd, obj_right, obj_up, obj_dist_norm], axis=-1),
        jnp.float32(0.0),
    )
    wp_feats = _next_waypoint_obs_single(
        agents,
        tables,
        agent_idx=agent_idx,
        safe_stage=safe_stage,
        safe_obj_xyz=safe_obj_xyz,
        has_obj=has_obj,
        fwd_xy=fwd_xy,
        right_xy=right_xy,
        range_denom=range_denom,
    )
    return jnp.concatenate([obj_feats, wp_feats], axis=-1).astype(jnp.float32)


def _next_waypoint_obs_slice(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    start_agent: int,
    stop_agent: int,
    safe_stage: jax.Array,
    safe_obj_xyz: jax.Array,
    has_obj: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    range_denom: jax.Array,
) -> jax.Array:
    """Build ``float32[B, K, 4]`` ego-relative direction and distance to next ``walk_next`` waypoint for a slice."""
    batch_size = int(agents.alive.shape[0])
    num_slice = stop_agent - start_agent
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cap = int(tables.walk_next.shape[-1])
    if area_cap == 0 or walk_cap == 0:
        return jnp.zeros((batch_size, num_slice, 4), dtype=jnp.float32)

    goal_area = _resolve_stage_goal_area(tables, safe_stage, safe_obj_xyz, batch_size)

    sl = slice(start_agent, stop_agent)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    cur_area = agents.area_idx[:, sl].astype(jnp.int32)
    cur_valid = (cur_area >= 0) & (cur_area < walk_cap)
    goal_valid = (goal_area[:, None] >= 0) & (goal_area[:, None] < walk_cap)
    safe_cur = jnp.clip(cur_area, 0, walk_cap - 1)
    safe_goal = jnp.clip(goal_area[:, None], 0, walk_cap - 1)

    if tables.walk_next.ndim == 3:
        direct_next = tables.walk_next[b_idx, safe_cur, safe_goal].astype(jnp.int32)
    else:
        direct_next = tables.walk_next[safe_cur, safe_goal].astype(jnp.int32)

    held_wp = agents.waypoint_area_idx[:, sl].astype(jnp.int32)
    held_valid = (held_wp >= 0) & (held_wp < area_cap)
    raw_next = jnp.where(held_valid, held_wp, direct_next)

    next_valid = (raw_next >= 0) & (raw_next < area_cap)
    safe_next = jnp.clip(raw_next, 0, area_cap - 1)
    at_goal = safe_cur == safe_goal
    wp_center = centers[b_idx, safe_next, :] if centers.ndim == 3 else centers[safe_next, :]
    wp_xyz = jnp.where(at_goal[..., None], safe_obj_xyz[:, None, :], wp_center)
    has_wp = has_obj[:, None] & cur_valid & goal_valid & (next_valid | at_goal)

    wp_diff = wp_xyz - agents.pos[:, sl, :].astype(jnp.float32)
    wp_fwd, wp_right, wp_up, wp_dist, _ = _ego_dir_and_dist(wp_diff, fwd_xy, right_xy)
    wp_dist_norm = jnp.clip(wp_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.where(
        has_wp[..., None],
        jnp.stack([wp_fwd, wp_right, wp_up, wp_dist_norm], axis=-1),
        jnp.float32(0.0),
    ).astype(jnp.float32)


def _build_objective_waypoint_obs_slice(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    start_agent: int,
    stop_agent: int,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, K, OBJECTIVE_OBS_DIM]`` for the active objective and next nav waypoint for a slice."""
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    num_slice = stop_agent - start_agent
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return jnp.zeros((batch_size, num_slice, OBJECTIVE_OBS_DIM), dtype=jnp.float32)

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
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))

    obj_diff = safe_obj_xyz[:, None, :] - agents.pos[:, start_agent:stop_agent, :].astype(jnp.float32)
    obj_fwd, obj_right, obj_up, obj_dist, _ = _ego_dir_and_dist(obj_diff, fwd_xy, right_xy)
    obj_dist_norm = jnp.clip(obj_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    obj_feats = jnp.where(
        has_obj[:, None, None],
        jnp.stack([obj_fwd, obj_right, obj_up, obj_dist_norm], axis=-1),
        jnp.float32(0.0),
    )
    wp_feats = _next_waypoint_obs_slice(
        agents,
        tables,
        start_agent=start_agent,
        stop_agent=stop_agent,
        safe_stage=safe_stage,
        safe_obj_xyz=safe_obj_xyz,
        has_obj=has_obj,
        fwd_xy=fwd_xy,
        right_xy=right_xy,
        range_denom=range_denom,
    )
    return jnp.concatenate([obj_feats, wp_feats], axis=-1).astype(jnp.float32)


def _objective_zone_obs_flags(
    state: SimState,
    tables: SimStaticTables | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(in_capture_zone[B, A], objective_contested[B, A], is_cache[B, A])`` boolean masks."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    false_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return false_ba, false_ba, false_ba

    zones = tables.objective_zones
    stage_idx = state.objectives.stage.astype(jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[1]) - 1)
        row = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage]
    else:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[0]) - 1)
        row = zones[safe_stage]

    cols = int(row.shape[-1])
    zone_center = row[:, :3].astype(jnp.float32)
    has_obj = jnp.all(jnp.isfinite(zone_center), axis=-1)
    zone_radius = (
        row[:, 3].astype(jnp.float32) if cols >= 4 else jnp.full((batch_size,), DEFAULT_ZONE_RADIUS, dtype=jnp.float32)
    )
    is_cache_b = (row[:, 4] > jnp.float32(0.5)) & has_obj if cols >= 5 else jnp.zeros((batch_size,), dtype=jnp.bool_)

    in_zone = agents_in_objective_zone(
        agents,
        stage_idx,
        tables,
        zone_center=zone_center,
        zone_radius=zone_radius,
        has_obj=has_obj,
    )

    sec_in = jnp.sum(
        (agents.active_mask & agents.alive & (agents.team == TEAM_SECURITY) & in_zone).astype(jnp.int32),
        axis=1,
    )
    ins_in = jnp.sum(
        (agents.active_mask & agents.alive & (agents.team == TEAM_INSURGENT) & in_zone).astype(jnp.int32),
        axis=1,
    )
    contested_b = has_obj & (~is_cache_b) & (sec_in > 0) & (ins_in > 0)
    contested_ba = jnp.broadcast_to(contested_b[:, None], (batch_size, num_agents))
    is_cache_ba = jnp.broadcast_to(is_cache_b[:, None], (batch_size, num_agents))
    return in_zone, contested_ba, is_cache_ba


def _update_step_waypoints(
    prev_state: SimState,
    work_state: SimState,
    tables: SimStaticTables,
    *,
    move_xy: jax.Array | None = None,
) -> SimState:
    """Advance per-agent held nav waypoints, resetting on stage advance or death/respawn."""
    wp_reset = (
        (work_state.objectives.stage != prev_state.objectives.stage)[:, None]
        | (~work_state.agents.alive)
        | (work_state.agents.alive & (~prev_state.agents.alive))
    )
    moving_mask: jax.Array | None = None
    if move_xy is not None:
        m = move_xy.astype(jnp.float32)
        moving_mask = (m[..., 0] ** 2 + m[..., 1] ** 2) > jnp.float32(WAYPOINT_STUCK_MIN_MOVE_CMD**2)
    wp_out = advance_waypoint_state(
        work_state.agents,
        tables,
        work_state.objectives.stage,
        reset_mask=wp_reset,
        prev_pos=prev_state.agents.pos,
        moving_mask=moving_mask,
    )
    return work_state._replace(
        agents=work_state.agents._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        )
    )


__all__ = [
    "OBJECTIVE_OBS_DIM",
    "WAYPOINT_MAX_XY_DIST",
    "WAYPOINT_MAX_Z_DIFF",
    "WAYPOINT_REACH_RADIUS",
    "WAYPOINT_SEGMENT_MAX_XY_STEP",
    "WAYPOINT_STUCK_MIN_MOVE_CMD",
    "WAYPOINT_STUCK_MIN_PROGRESS",
    "WAYPOINT_STUCK_RECOVERED",
    "WAYPOINT_STUCK_TICKS",
    "WaypointStepOut",
    "advance_waypoint_area_idx",
    "advance_waypoint_state",
]
