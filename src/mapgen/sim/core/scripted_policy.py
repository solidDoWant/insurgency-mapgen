"""Pure-JAX tactical scripted ``PolicyFn`` adapters for the unified GPU simulator core.

Provides branchless, host-callback-free scripted policies using strictly 32-bit or narrower
numeric types so real maps converted via :mod:`mapgen.sim.core.map_bridge` run end-to-end on
:mod:`mapgen.sim.core.step` and the flat L0/L1/L2 ``env_contract`` adapters:

- :func:`make_scripted_sim_policy`: ``PolicyFn`` over ``float32[B, A, obs_dim]`` emitting
  full multi-agent :class:`~mapgen.sim.core.step.SimAction` PyTrees.
- :func:`make_scripted_flat_policy`: ``PolicyFn`` over ``float32[B, obs_dim]`` emitting
  ``float32[B, FLAT_ACTION_DIM]`` in ``[-1.0, 1.0]`` for ``make_level{0,1,2}_env``.
- :func:`scripted_sim_action`: state-aware helper that reads ``sight_matrix``, nav
  ``walk_next`` hops, and objective zones directly from ``SimState`` and ``SimStaticTables``.

This module performs no JAX array allocation at import time and contains zero ``while_loop``,
``lax.cond``, or nested ``jit`` calls.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.core.adapters import FLAT_ACTION_DIM, MAX_PITCH_DELTA_DEG, MAX_YAW_DELTA_DEG
from mapgen.sim.core.ballistics import CombatAction, agent_eye_heights, stance_chest_heights
from mapgen.sim.core.explosives import DEFAULT_GRAVITY, ORD_C4, ORD_FLASH, ORD_NONE, OrdnanceAction
from mapgen.sim.core.movement import MoveAction, wrap_yaw
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    TEAM_SECURITY,
    SimConfig,
    SimState,
    SimStaticTables,
    valid_mask,
)
from mapgen.sim.core.step import BASE_OBS_DIM, TACTICAL_OBS_DIM, WEAPON_OBS_DIM, SimAction
from mapgen.sim.env_contract import PolicyFn, PRNGKey

# Scalar observation channel indices matching mapgen.sim.core.step._build_obs.
_OBS_POS: Final = slice(0, 3)
_OBS_SIN_YAW: Final = 6
_OBS_COS_YAW: Final = 7
_OBS_PITCH_NORM: Final = 8
_OBS_HEALTH_NORM: Final = 10
_OBS_ALIVE: Final = 11
_OBS_TEAM_CODE: Final = 14
_OBS_ACTIVE: Final = 15
_OBS_AMMO_CLIP_NORM: Final = 19
_OBS_AMMO_RES_NORM: Final = 20
_OBS_RELOADING: Final = 21
_OBS_BLIND: Final = 22
_OBS_SUPPRESSION_NORM: Final = 24
_OBS_VIS_ENEMIES: Final = 25
_OBS_STAGE: Final = 26

_DEFAULT_YAW_GAIN: Final = 0.5
_DEFAULT_MAX_YAW_STEP: Final = MAX_YAW_DELTA_DEG
_DEFAULT_MAX_PITCH_STEP: Final = MAX_PITCH_DELTA_DEG
_DEFAULT_ARRIVE_RADIUS: Final = 96.0
_DEFAULT_COVER_HEALTH: Final = 0.45
_DEFAULT_COVER_SUPPRESSION: Final = 0.35
_DEFAULT_TACTICAL_RELOAD_FRAC: Final = 0.25
_DEFAULT_FIRE_ANGLE_DEG: Final = 25.0
_DEFAULT_RAY_WALL_DIST: Final = 0.25
_PORTAL_TOUCH_TOL: Final = 8.0
_PORTAL_ARRIVE_RADIUS: Final = 24.0
_LEDGE_JUMP_DELTA_Z: Final = 14.0
_WALL_REPULSE_DIST: Final = 0.15
_WALL_AVOID_WEIGHT: Final = 0.45
_STALL_SPEED_THRESHOLD: Final = 5.0
_STALL_NUDGE_PERIOD: Final = 15
# Cache ordnance throw geometry matching mapgen.sim.core.explosives launch height and C4 reach.
_CACHE_THROW_RANGE: Final = 320.0
_CACHE_HOLD_RADIUS: Final = 305.0
_CACHE_RETREAT_RADIUS: Final = 285.0
_CACHE_THROW_HEIGHT: Final = 52.0
_CACHE_THROW_FLIGHT_S: Final = 0.5
_CACHE_DETONATE_RADIUS: Final = 80.0
_CACHE_SETTLE_SPEED: Final = 15.0
# Vertical error multiplier for Z-weighted 3D nav-area lookup matching map_bridge.
_Z_DISTANCE_WEIGHT: Final = 2.0
# Low-arc flashbang throw geometry matching core explosives launch height and gravity.
_FLASH_THROW_SPEED: Final = 1150.0
_FLASH_THROW_HEIGHT: Final = 52.0
_FLASH_TARGET_HEIGHT: Final = 45.0
_FLASH_COVER_MARGIN: Final = 12.0
_FLASH_FUSE_S: Final = 1.4
_MIN_BALLISTIC_DIST: Final = 1e-3
# Aggressive and defensive server-bot opponent mix presets.
_AGGRESSIVE_ARRIVE_RADIUS: Final = 48.0
_AGGRESSIVE_COVER_HEALTH: Final = 0.25
_AGGRESSIVE_COVER_SUPPRESSION: Final = 0.65
_AGGRESSIVE_RELOAD_FRAC: Final = 0.15
_AGGRESSIVE_MAX_YAW_STEP: Final = 18.0
_AGGRESSIVE_FIRE_ANGLE_DEG: Final = 30.0
_AGGRESSIVE_AIM_ERROR_DEG: Final = 6.0
_DEFENSIVE_ARRIVE_RADIUS: Final = 140.0
_DEFENSIVE_COVER_HEALTH: Final = 0.65
_DEFENSIVE_COVER_SUPPRESSION: Final = 0.25
_DEFENSIVE_RELOAD_FRAC: Final = 0.35
_DEFENSIVE_FIRE_ANGLE_DEG: Final = 20.0
_DEFENSIVE_AIM_ERROR_DEG: Final = 4.5
# Base angular aim error (deg) calibrated for crouched shots against standing targets at 300u.
_DEFAULT_AIM_ERROR_DEG: Final = 5.2
_AIM_ERR_STAND_MULT: Final = 1.25
_AIM_ERR_PRONE_MULT: Final = 0.75
_AIM_ERR_MOVE_SPEED_REF: Final = 250.0
_AIM_ERR_MOVE_MAX_BONUS: Final = 0.50
_AIM_ERR_DIST_REF: Final = 300.0
_AIM_ERR_DIST_MIN_MULT: Final = 0.85
_AIM_ERR_DIST_MAX_MULT: Final = 1.05


class ScriptedPolicyParams(NamedTuple):
    """Static tunable parameters for the pure-JAX scripted tactical policy."""

    objective_zones: jax.Array | None = None  # float32[S, C>=3] or [B, S, C>=3]
    spawn_zones: jax.Array | None = None  # float32[S, 2, 3] or [B, S, 2, 3]
    attacking_team_code: jax.Array | None = None  # float32[] (+1 security, -1 insurgent)
    arrive_radius: float = _DEFAULT_ARRIVE_RADIUS
    cover_health_threshold: float = _DEFAULT_COVER_HEALTH
    cover_suppression_threshold: float = _DEFAULT_COVER_SUPPRESSION
    tactical_reload_clip_frac: float = _DEFAULT_TACTICAL_RELOAD_FRAC
    wall_avoid_dist: float = _DEFAULT_RAY_WALL_DIST
    max_yaw_step_deg: float = _DEFAULT_MAX_YAW_STEP
    max_pitch_step_deg: float = _DEFAULT_MAX_PITCH_STEP
    yaw_gain: float = _DEFAULT_YAW_GAIN
    fire_angle_deg: float = _DEFAULT_FIRE_ANGLE_DEG
    objective_areas: jax.Array | None = None  # int32[S] or [B, S] reachable nav area per stage
    aim_error_deg: float = _DEFAULT_AIM_ERROR_DEG  # 1-sigma angular aim error (deg), 0 disables jitter
    flash_throw_speed: float = _FLASH_THROW_SPEED
    flash_cover_margin: float = _FLASH_COVER_MARGIN
    flash_fuse_s: float = _FLASH_FUSE_S


def _weighted_d2_3d(centers: jax.Array, points: jax.Array) -> jax.Array:
    """Compute Z-weighted squared distance ``dx^2 + dy^2 + (2*dz)^2`` to ``centers``."""
    diff = points[..., None, :] - centers
    zw = jnp.float32(_Z_DISTANCE_WEIGHT)
    return (diff[..., 0] ** 2 + diff[..., 1] ** 2 + (zw * diff[..., 2]) ** 2).astype(jnp.float32)


def _pick_masked_argmin(d2: jax.Array, *masks: jax.Array) -> jax.Array:
    """Return ``argmin(d2)`` over the first non-empty boolean mask along the last axis."""
    choice = jnp.argmin(d2, axis=-1).astype(jnp.int32)
    for mask in reversed(masks):
        has_any = jnp.any(mask, axis=-1)
        masked_idx = jnp.argmin(jnp.where(mask, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
        choice = jnp.where(has_any, masked_idx, choice)
    return choice.astype(jnp.int32)


def _resolve_objective_areas_unbatched(
    obj_zones: jax.Array,
    spawn_zones: jax.Array | None,
    centers: jax.Array,
    walk_dist: jax.Array,
    num_areas: jax.Array,
) -> jax.Array:
    """Select the Z-weighted 3D-nearest reachable nav area index for each stage objective."""
    area_cap = int(centers.shape[0])
    num_stages = int(obj_zones.shape[0])
    area_valid = valid_mask(num_areas, area_cap)
    finite_wd = jnp.isfinite(walk_dist)
    out_count = jnp.sum(finite_wd & area_valid[None, :], axis=-1)
    max_out = jnp.max(jnp.where(area_valid, out_count, jnp.int32(0)))
    min_conn = jnp.maximum(jnp.int32(2), max_out // jnp.int32(2))
    connected = area_valid & (out_count >= min_conn)
    has_out = area_valid & (out_count > jnp.int32(1))

    if spawn_zones is not None and int(spawn_zones.shape[0]) > 0:
        att0_pos = spawn_zones[0, 0, :3].astype(jnp.float32)
        att0_d2 = _weighted_d2_3d(centers, att0_pos)
        att0_area = _pick_masked_argmin(att0_d2, connected, has_out, area_valid)
        reach_att0 = area_valid & finite_wd[att0_area]

        stage_ids = jnp.clip(jnp.arange(num_stages, dtype=jnp.int32), 0, int(spawn_zones.shape[0]) - 1)
        atts_pos = spawn_zones[stage_ids, 0, :3].astype(jnp.float32)
        atts_d2 = _weighted_d2_3d(centers[None, :, :], atts_pos)
        atts_area = _pick_masked_argmin(
            atts_d2,
            connected[None, :],
            has_out[None, :],
            area_valid[None, :],
        )
        reach_atts = area_valid[None, :] & finite_wd[atts_area]
        reach_both = reach_att0[None, :] & reach_atts
        obj_d2 = _weighted_d2_3d(centers[None, :, :], obj_zones[:, :3].astype(jnp.float32))
        resolved = _pick_masked_argmin(
            obj_d2,
            reach_both,
            reach_atts,
            reach_att0[None, :],
            connected[None, :],
            has_out[None, :],
            area_valid[None, :],
        )
    else:
        best_anchor = jnp.argmax(jnp.where(area_valid, out_count, jnp.int32(-1))).astype(jnp.int32)
        reach_anchor = area_valid & finite_wd[best_anchor]
        obj_d2 = _weighted_d2_3d(centers[None, :, :], obj_zones[:, :3].astype(jnp.float32))
        resolved = _pick_masked_argmin(
            obj_d2,
            reach_anchor[None, :],
            connected[None, :],
            has_out[None, :],
            area_valid[None, :],
        )

    return jnp.where(jnp.any(area_valid), resolved, jnp.full((num_stages,), NO_INDEX, dtype=jnp.int32))


def _compute_objective_areas(tables: SimStaticTables) -> jax.Array | None:
    """Compute per-stage reachable nav area indices ``int32[S]`` or ``int32[B, S]`` from ``tables``."""
    obj_zones = tables.objective_zones
    if obj_zones is None or int(tables.area_centers.shape[-2]) == 0:
        return None
    centers = tables.area_centers.astype(jnp.float32)
    walk_dist = tables.walk_dist.astype(jnp.float32)
    num_areas = tables.num_areas.astype(jnp.int32)
    spawn_zones = tables.spawn_zones.astype(jnp.float32) if tables.spawn_zones is not None else None

    if centers.ndim == 3:
        obj_in = 0 if obj_zones.ndim == 3 else None
        sp_in = 0 if (spawn_zones is not None and spawn_zones.ndim == 4) else None
        wd_in = 0 if walk_dist.ndim == 3 else None
        na_in = 0 if num_areas.ndim >= 1 else None
        return jax.vmap(
            _resolve_objective_areas_unbatched,
            in_axes=(obj_in, sp_in, 0, wd_in, na_in),
        )(obj_zones, spawn_zones, centers, walk_dist, num_areas)

    if obj_zones.ndim == 3 or (spawn_zones is not None and spawn_zones.ndim == 4) or walk_dist.ndim == 3:
        obj_in = 0 if obj_zones.ndim == 3 else None
        sp_in = 0 if (spawn_zones is not None and spawn_zones.ndim == 4) else None
        wd_in = 0 if walk_dist.ndim == 3 else None
        na_in = 0 if num_areas.ndim >= 1 else None
        return jax.vmap(
            _resolve_objective_areas_unbatched,
            in_axes=(obj_in, sp_in, None, wd_in, na_in),
        )(obj_zones, spawn_zones, centers, walk_dist, num_areas)

    return _resolve_objective_areas_unbatched(obj_zones, spawn_zones, centers, walk_dist, num_areas)


def default_scripted_params(
    tables: SimStaticTables | None = None,
    rules: ObjectiveRules | None = None,
) -> ScriptedPolicyParams:
    """Build default :class:`ScriptedPolicyParams`, attaching map zones and reachable objective areas."""
    att_team = TEAM_SECURITY if rules is None else rules.attacking_team
    att_code = jnp.float32(1.0) if att_team == TEAM_SECURITY else jnp.float32(-1.0)
    if tables is None:
        return ScriptedPolicyParams(attacking_team_code=att_code)
    return ScriptedPolicyParams(
        objective_zones=tables.objective_zones,
        spawn_zones=tables.spawn_zones,
        attacking_team_code=att_code,
        objective_areas=_compute_objective_areas(tables),
    )


def _normalize_xy(vec: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Return ``(unit_xy, norm)`` safely without NaNs on zero-length inputs."""
    norm = jnp.linalg.norm(vec, axis=-1, keepdims=True)
    safe = jnp.maximum(norm, jnp.float32(1e-5))
    unit = jnp.where(norm > jnp.float32(1e-4), vec / safe, jnp.zeros_like(vec))
    return unit.astype(jnp.float32), norm.squeeze(-1).astype(jnp.float32)


def _select_stage_objective_xy(
    stage_idx: jax.Array,
    params: ScriptedPolicyParams,
    batch_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Extract ``(obj_xy[..., 2], has_obj[...])`` for each agent's current stage."""
    zones = params.objective_zones
    if zones is None:
        zeros = jnp.zeros((*stage_idx.shape, 2), dtype=jnp.float32)
        return zeros, jnp.zeros(stage_idx.shape, dtype=jnp.bool_)

    if zones.ndim == 3:
        num_stages = int(zones.shape[1])
        safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        if safe_stage.ndim == 2:
            xy = zones[b_idx[:, None], safe_stage, :2].astype(jnp.float32)
        else:
            xy = zones[b_idx, safe_stage, :2].astype(jnp.float32)
        return xy, jnp.ones(stage_idx.shape, dtype=jnp.bool_)

    num_stages = int(zones.shape[0])
    safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
    xy = zones[safe_stage, :2].astype(jnp.float32)
    return xy, jnp.ones(stage_idx.shape, dtype=jnp.bool_)


def _ray_steering(
    obs: jax.Array,
    wall_avoid_dist: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(open_dir_xy, avoid_vec_xy, cover_dir_xy)`` from trailing ray ring channels."""
    extra = int(obs.shape[-1]) - BASE_OBS_DIM - TACTICAL_OBS_DIM - WEAPON_OBS_DIM
    if extra < 3 or extra % 3 != 0:
        zeros = jnp.zeros((*obs.shape[:-1], 2), dtype=jnp.float32)
        return zeros, zeros, zeros

    num_rays = extra // 3
    rays = obs[..., BASE_OBS_DIM : BASE_OBS_DIM + extra].reshape((*obs.shape[:-1], num_rays, 3)).astype(jnp.float32)
    dists = jnp.clip(rays[..., 0], jnp.float32(0.0), jnp.float32(1.0))
    low_cover = jnp.clip(rays[..., 2], jnp.float32(0.0), jnp.float32(1.0))

    angles = jnp.arange(num_rays, dtype=jnp.float32) * jnp.float32(2.0 * math.pi / num_rays)
    ray_dirs = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)  # [R, 2]

    # Longest clear direction as fallback patrol vector.
    best_idx = jnp.argmax(dists, axis=-1)
    open_dir = ray_dirs[best_idx]

    # Repulsion from nearby walls (dist < wall_avoid_dist).
    wall_thresh = jnp.float32(max(wall_avoid_dist, 1e-3))
    pressure = jnp.clip((wall_thresh - dists) / wall_thresh, jnp.float32(0.0), jnp.float32(1.0))
    avoid_raw = -jnp.sum(ray_dirs * pressure[..., None], axis=-2)
    avoid_dir, _ = _normalize_xy(avoid_raw)

    # Nearest low-cover direction (weighted toward closer cover rays).
    cover_score = low_cover * (jnp.float32(1.0) - dists)
    cover_idx = jnp.argmax(cover_score, axis=-1)
    has_cover = jnp.max(cover_score, axis=-1) > jnp.float32(0.05)
    cover_dir = jnp.where(has_cover[..., None], ray_dirs[cover_idx], avoid_dir)
    return open_dir.astype(jnp.float32), avoid_dir.astype(jnp.float32), cover_dir.astype(jnp.float32)


def _compute_obs_policy_outputs(
    obs: jax.Array,
    params: ScriptedPolicyParams,
    *,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute tactical control signals from observation array of shape ``[..., obs_dim]``."""
    pos_xy = obs[..., _OBS_POS][..., :2].astype(jnp.float32)
    sin_yaw = obs[..., _OBS_SIN_YAW].astype(jnp.float32)
    cos_yaw = obs[..., _OBS_COS_YAW].astype(jnp.float32)
    cur_yaw = jnp.rad2deg(jnp.arctan2(sin_yaw, cos_yaw))
    cur_pitch = obs[..., _OBS_PITCH_NORM].astype(jnp.float32) * jnp.float32(90.0)
    health = obs[..., _OBS_HEALTH_NORM].astype(jnp.float32)
    alive = obs[..., _OBS_ALIVE] > jnp.float32(0.5)
    team_code = obs[..., _OBS_TEAM_CODE].astype(jnp.float32)
    active = obs[..., _OBS_ACTIVE] > jnp.float32(0.5)
    ammo_clip = obs[..., _OBS_AMMO_CLIP_NORM].astype(jnp.float32)
    ammo_res = obs[..., _OBS_AMMO_RES_NORM].astype(jnp.float32)
    reloading = obs[..., _OBS_RELOADING] > jnp.float32(0.5)
    blind = obs[..., _OBS_BLIND] > jnp.float32(0.5)
    suppression = obs[..., _OBS_SUPPRESSION_NORM].astype(jnp.float32)
    vis_enemies = obs[..., _OBS_VIS_ENEMIES].astype(jnp.float32)
    stage_idx = obs[..., _OBS_STAGE].astype(jnp.int32)

    live = alive & active
    sees_enemy = vis_enemies > jnp.float32(0.5)
    has_clip = ammo_clip > jnp.float32(1e-3)
    has_reserve = ammo_res > jnp.float32(1e-3)

    obj_xy, has_obj = _select_stage_objective_xy(stage_idx, params, batch_size)
    to_obj_dir, dist_to_obj = _normalize_xy(obj_xy - pos_xy)
    open_dir, avoid_dir, cover_dir = _ray_steering(obs, params.wall_avoid_dist)

    att_code = jnp.float32(1.0) if params.attacking_team_code is None else params.attacking_team_code
    is_attacker = (team_code * att_code) > jnp.float32(0.0)

    # Seek objective (defenders hold closer to the zone edge; attackers push inside).
    hold_radius = jnp.where(
        is_attacker,
        jnp.float32(params.arrive_radius * 0.5),
        jnp.float32(params.arrive_radius),
    )
    need_advance = has_obj & (dist_to_obj > hold_radius)
    base_dir = jnp.where(need_advance[..., None], to_obj_dir, open_dir)

    want_cover = (
        (health < jnp.float32(params.cover_health_threshold))
        | (suppression > jnp.float32(params.cover_suppression_threshold))
        | reloading
    )
    raw_move = jnp.where(
        want_cover[..., None],
        cover_dir,
        base_dir + avoid_dir * jnp.float32(0.75),
    )
    move_unit, _ = _normalize_xy(raw_move)

    # Slow down or stop when actively engaging an enemy in view.
    move_scale = jnp.where(sees_enemy & (~want_cover), jnp.float32(0.35), jnp.float32(1.0))
    move_xy = jnp.where(live[..., None], move_unit * move_scale[..., None], jnp.zeros_like(move_unit))

    # Desired facing: face movement goal when advancing, level pitch.
    desired_yaw = jnp.rad2deg(jnp.arctan2(move_unit[..., 1], move_unit[..., 0]))
    yaw_err = wrap_yaw(desired_yaw - cur_yaw)
    yaw_delta = jnp.clip(
        yaw_err * jnp.float32(params.yaw_gain),
        jnp.float32(-params.max_yaw_step_deg),
        jnp.float32(params.max_yaw_step_deg),
    )
    yaw_delta = jnp.where(live, yaw_delta, jnp.float32(0.0))
    pitch_delta = jnp.clip(
        -cur_pitch * jnp.float32(0.25),
        jnp.float32(-params.max_pitch_step_deg),
        jnp.float32(params.max_pitch_step_deg),
    )
    pitch_delta = jnp.where(live, pitch_delta, jnp.float32(0.0))

    stance = jnp.where(
        want_cover | (sees_enemy & is_attacker),
        jnp.int8(STANCE_CROUCH),
        jnp.int8(STANCE_STAND),
    )
    sprint = live & need_advance & (~sees_enemy) & (~want_cover) & (~reloading)
    sights_up = live & (sees_enemy | want_cover) & (~reloading)
    lean = jnp.where(live & want_cover, jnp.int8(1), jnp.int8(0))

    empty_reload = (~has_clip) & has_reserve
    tactical_reload = (~sees_enemy) & (ammo_clip < jnp.float32(params.tactical_reload_clip_frac)) & has_reserve
    reload_cmd = live & (~reloading) & (empty_reload | tactical_reload)
    fire_cmd = live & sees_enemy & has_clip & (~reloading) & (~blind)

    return move_xy, yaw_delta, pitch_delta, stance, lean, sprint, sights_up, reload_cmd, fire_cmd


def scripted_action_from_obs(
    obs: jax.Array,
    params: ScriptedPolicyParams,
) -> SimAction:
    """Build batched multi-agent ``SimAction`` purely from ``obs[B, A, obs_dim]``."""
    batch_size, num_agents = int(obs.shape[0]), int(obs.shape[1])
    move_xy, yaw_delta, pitch_delta, stance, lean, sprint, sights_up, reload_cmd, fire_cmd = (
        _compute_obs_policy_outputs(obs, params, batch_size=batch_size)
    )
    move = MoveAction(
        move_xy=move_xy.astype(jnp.float32),
        yaw_delta=yaw_delta.astype(jnp.float32),
        pitch_delta=pitch_delta.astype(jnp.float32),
        want_stance=stance.astype(jnp.int8),
        want_sprint=sprint.astype(jnp.bool_),
        want_jump=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        want_lean=lean.astype(jnp.int8),
    )
    combat = CombatAction(
        fire=fire_cmd.astype(jnp.bool_),
        reload=reload_cmd.astype(jnp.bool_),
        switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
        sights_up=sights_up.astype(jnp.bool_),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )
    ordnance = OrdnanceAction(
        throw_kind=jnp.full((batch_size, num_agents), ORD_NONE, dtype=jnp.int8),
        throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )
    return SimAction(move=move, combat=combat, ordnance=ordnance)


def scripted_flat_action_from_obs(
    obs: jax.Array,
    params: ScriptedPolicyParams,
) -> jax.Array:
    """Build flat continuous ``float32[B, FLAT_ACTION_DIM]`` action from ``obs[B, obs_dim]``."""
    batch_size = int(obs.shape[0])
    move_xy, yaw_delta, pitch_delta, stance, lean, sprint, sights_up, reload_cmd, fire_cmd = (
        _compute_obs_policy_outputs(obs, params, batch_size=batch_size)
    )
    yaw_norm = jnp.clip(yaw_delta / jnp.float32(MAX_YAW_DELTA_DEG), jnp.float32(-1.0), jnp.float32(1.0))
    pitch_norm = jnp.clip(pitch_delta / jnp.float32(MAX_PITCH_DELTA_DEG), jnp.float32(-1.0), jnp.float32(1.0))
    stance_val = jnp.where(stance == STANCE_CROUCH, jnp.float32(-1.0), jnp.float32(0.0))
    lean_val = lean.astype(jnp.float32)
    sprint_val = jnp.where(sprint, jnp.float32(1.0), jnp.float32(-1.0))
    jump_val = jnp.full((batch_size,), -1.0, dtype=jnp.float32)
    slide_val = jnp.full((batch_size,), -1.0, dtype=jnp.float32)
    fire_val = jnp.where(fire_cmd, jnp.float32(1.0), jnp.float32(-1.0))
    reload_val = jnp.where(reload_cmd, jnp.float32(1.0), jnp.float32(-1.0))
    sights_val = jnp.where(sights_up, jnp.float32(1.0), jnp.float32(-1.0))
    throw_val = jnp.full((batch_size,), -1.0, dtype=jnp.float32)
    det_val = jnp.full((batch_size,), -1.0, dtype=jnp.float32)

    out = jnp.stack(
        [
            move_xy[..., 0],
            move_xy[..., 1],
            yaw_norm,
            pitch_norm,
            stance_val,
            lean_val,
            sprint_val,
            jump_val,
            slide_val,
            fire_val,
            reload_val,
            sights_val,
            throw_val,
            det_val,
        ],
        axis=-1,
    )
    return jnp.clip(out, jnp.float32(-1.0), jnp.float32(1.0)).astype(jnp.float32)


def make_scripted_sim_policy(
    config: SimConfig,
    *,
    tables: SimStaticTables | None = None,
    rules: ObjectiveRules | None = None,
    params: ScriptedPolicyParams | None = None,
) -> PolicyFn[jax.Array, SimAction, None, ScriptedPolicyParams]:
    """Create an ``env_contract.PolicyFn`` emitting batched multi-agent ``SimAction`` PyTrees."""
    del config, tables, rules, params

    def _policy(
        key: PRNGKey,
        policy_params: ScriptedPolicyParams,
        policy_state: None,
        obs: jax.Array,
    ) -> tuple[SimAction, None, dict[str, Any]]:
        del key
        action = scripted_action_from_obs(obs, policy_params)
        return action, policy_state, {}

    return _policy


def make_scripted_flat_policy(
    config: SimConfig,
    *,
    tables: SimStaticTables | None = None,
    rules: ObjectiveRules | None = None,
    params: ScriptedPolicyParams | None = None,
) -> PolicyFn[jax.Array, jax.Array, None, ScriptedPolicyParams]:
    """Create an ``env_contract.PolicyFn`` emitting flat ``float32[B, FLAT_ACTION_DIM]`` actions."""
    del config, tables, rules, params

    def _policy(
        key: PRNGKey,
        policy_params: ScriptedPolicyParams,
        policy_state: None,
        obs: jax.Array,
    ) -> tuple[jax.Array, None, dict[str, Any]]:
        del key
        action = scripted_flat_action_from_obs(obs, policy_params)
        assert action.shape[-1] == FLAT_ACTION_DIM
        return action, policy_state, {}

    return _policy


def _nearest_visible_enemy_aim(
    state: SimState,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(sees_enemy, aim_yaw_deg, aim_pitch_deg, enemy_dist)`` aiming eye-to-chest."""
    agents = state.agents
    perc = state.perception
    batch_size = agents.alive.shape[0]
    enemy_pair = (
        perc.sight_matrix
        & (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
        & agents.alive[:, None, :]
    )
    diff_aa = agents.pos[:, None, :, :] - agents.pos[:, :, None, :]
    d2_aa = jnp.sum(diff_aa * diff_aa, axis=-1)
    nearest_idx = jnp.argmin(jnp.where(enemy_pair, d2_aa, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    sees_enemy = jnp.any(enemy_pair, axis=-1)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    target_pos = agents.pos[b_idx, nearest_idx, :]
    target_stance = agents.stance[b_idx, nearest_idx]
    shooter_eye_z = agents.pos[..., 2] + agent_eye_heights(agents)
    target_chest_z = target_pos[..., 2] + stance_chest_heights(target_stance)
    to_enemy_xy = target_pos[..., :2] - agents.pos[..., :2]
    to_enemy_z = target_chest_z - shooter_eye_z
    enemy_dist_xy = jnp.maximum(jnp.linalg.norm(to_enemy_xy, axis=-1), jnp.float32(1e-4))
    enemy_dist = jnp.sqrt(enemy_dist_xy * enemy_dist_xy + to_enemy_z * to_enemy_z)
    return (
        sees_enemy,
        jnp.rad2deg(jnp.arctan2(to_enemy_xy[..., 1], to_enemy_xy[..., 0])),
        jnp.rad2deg(jnp.arctan2(to_enemy_z, enemy_dist_xy)),
        enemy_dist,
    )


def _effective_aim_error_deg(
    base_sigma_deg: float,
    stance: jax.Array,
    horiz_speed: jax.Array,
    enemy_dist: jax.Array,
) -> jax.Array:
    """Scale angular aim error (deg) by stance, movement speed, and engagement distance."""
    stance_mult = jnp.where(
        stance == STANCE_PRONE,
        jnp.float32(_AIM_ERR_PRONE_MULT),
        jnp.where(
            stance == STANCE_CROUCH,
            jnp.float32(1.0),
            jnp.float32(_AIM_ERR_STAND_MULT),
        ),
    )
    move_frac = jnp.clip(horiz_speed / jnp.float32(_AIM_ERR_MOVE_SPEED_REF), jnp.float32(0.0), jnp.float32(1.0))
    move_mult = jnp.float32(1.0) + move_frac * jnp.float32(_AIM_ERR_MOVE_MAX_BONUS)
    dist_mult = jnp.clip(
        jnp.float32(_AIM_ERR_DIST_MIN_MULT)
        + jnp.float32(1.0 - _AIM_ERR_DIST_MIN_MULT) * (enemy_dist / jnp.float32(_AIM_ERR_DIST_REF)),
        jnp.float32(_AIM_ERR_DIST_MIN_MULT),
        jnp.float32(_AIM_ERR_DIST_MAX_MULT),
    )
    return jnp.asarray(base_sigma_deg, dtype=jnp.float32) * stance_mult * move_mult * dist_mult


def _stage_objective_xyz_and_cache(
    stage_idx: jax.Array,
    tables: SimStaticTables,
    params: ScriptedPolicyParams,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(obj_xyz[B, 3], has_obj[B], is_cache[B])`` for each lane's active stage."""
    zones = tables.objective_zones if tables.objective_zones is not None else params.objective_zones
    if zones is None:
        return (
            jnp.zeros((batch_size, 3), dtype=jnp.float32),
            jnp.zeros((batch_size,), dtype=jnp.bool_),
            jnp.zeros((batch_size,), dtype=jnp.bool_),
        )

    if zones.ndim == 3:
        num_stages = int(zones.shape[1])
        safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        row = zones[b_idx, safe_stage, :]
    else:
        num_stages = int(zones.shape[0])
        safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
        row = zones[safe_stage, :]

    obj_xyz = row[:, :3].astype(jnp.float32)
    is_cache = (
        (row[:, 4] > jnp.float32(0.5)).astype(jnp.bool_)
        if int(row.shape[-1]) >= 5
        else jnp.zeros((batch_size,), dtype=jnp.bool_)
    )
    return obj_xyz, jnp.ones((batch_size,), dtype=jnp.bool_), is_cache


def _cache_ordnance_action(
    state: SimState,
    *,
    obj_xyz: jax.Array,
    has_obj: jax.Array,
    is_cache: jax.Array,
    live: jax.Array,
    attacking_team: int,
) -> OrdnanceAction:
    """Emit aimed C4 throws and remote detonations for attackers engaging active weapon caches."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    cache_active = has_obj & is_cache
    is_att = agents.team == attacking_team

    dist_to_cache = jnp.linalg.norm(obj_xyz[:, None, :] - agents.pos, axis=-1)
    in_throw_range = live & is_att & cache_active[:, None] & (dist_to_cache <= jnp.float32(_CACHE_THROW_RANGE))

    ord_active = state.world.ordnance_active
    ord_owner = state.world.ordnance_owner.astype(jnp.int32)
    ord_kind = state.world.ordnance_kind
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    valid_owner = (ord_owner >= 0) & (ord_owner < num_agents)
    safe_owner = jnp.clip(ord_owner, 0, num_agents - 1)
    owner_live = valid_owner & live[b_idx, safe_owner]
    live_ord_in_lane = jnp.any(ord_active & owner_live, axis=-1)

    # Pick the farthest live attacker within throw range to minimize blast self-damage.
    can_throw_lane = cache_active & (~live_ord_in_lane) & jnp.any(in_throw_range, axis=-1)
    thrower_score = jnp.where(in_throw_range, dist_to_cache, jnp.float32(-1.0))
    thrower_idx = jnp.argmax(thrower_score, axis=-1).astype(jnp.int32)
    agent_ids = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    do_throw = can_throw_lane[:, None] & (agent_ids == thrower_idx[:, None])

    t_flight = jnp.float32(_CACHE_THROW_FLIGHT_S)
    launch_pos = agents.pos + jnp.asarray([0.0, 0.0, _CACHE_THROW_HEIGHT], dtype=jnp.float32)
    delta = obj_xyz[:, None, :] - launch_pos
    vx = delta[..., 0] / t_flight
    vy = delta[..., 1] / t_flight
    vz = delta[..., 2] / t_flight + jnp.float32(0.5 * DEFAULT_GRAVITY) * t_flight
    throw_vel = jnp.where(do_throw[..., None], jnp.stack([vx, vy, vz], axis=-1), jnp.float32(0.0))
    throw_kind = jnp.where(do_throw, jnp.int8(ORD_C4), jnp.int8(ORD_NONE))

    ord_dist_cache = jnp.linalg.norm(state.world.ordnance_pos - obj_xyz[:, None, :], axis=-1)
    ord_speed = jnp.linalg.norm(state.world.ordnance_vel, axis=-1)
    is_owned_c4 = ord_active & (ord_kind == ORD_C4) & owner_live
    # Detonate any settled C4 so leftover or missed charges never deadlock subsequent cache stages.
    settled_c4 = ord_speed <= jnp.float32(_CACHE_SETTLE_SPEED)
    c4_ready = is_owned_c4 & ((ord_dist_cache <= jnp.float32(_CACHE_DETONATE_RADIUS)) | settled_c4)
    owner_matches = safe_owner[:, :, None] == agent_ids[:, None, :]
    detonate_c4 = live & cache_active[:, None] & jnp.any(c4_ready[:, :, None] & owner_matches, axis=1)

    return OrdnanceAction(
        throw_kind=throw_kind.astype(jnp.int8),
        throw_vel=throw_vel.astype(jnp.float32),
        detonate_c4=detonate_c4.astype(jnp.bool_),
    )


def _ray_wall_avoid_dir(ray_ring: jax.Array, yaw_deg: jax.Array) -> jax.Array:
    """Compute unit world-XY repulsion vector away from nearby walls in ``ray_ring``."""
    num_rays = int(ray_ring.shape[-2])
    if num_rays == 0:
        return jnp.zeros((*yaw_deg.shape, 2), dtype=jnp.float32)

    dists = jnp.clip(ray_ring[..., 0].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
    wall_thresh = jnp.float32(_WALL_REPULSE_DIST)
    pressure = jnp.where(
        dists < wall_thresh,
        (wall_thresh - dists) / wall_thresh,
        jnp.float32(0.0),
    )
    yaw_rad = jnp.deg2rad(yaw_deg.astype(jnp.float32))
    offsets = jnp.arange(num_rays, dtype=jnp.float32) * jnp.float32(2.0 * math.pi / num_rays)
    angles = yaw_rad[..., None] + offsets
    ray_dirs = jnp.stack([jnp.cos(angles), jnp.sin(angles)], axis=-1)
    avoid_raw = -jnp.sum(ray_dirs * pressure[..., None], axis=-2)
    avoid_dir, _ = _normalize_xy(avoid_raw)
    return avoid_dir


def _portal_hop_target(
    pos_xy: jax.Array,
    hop_xy: jax.Array,
    *,
    rects: jax.Array,
    b_idx: jax.Array,
    cur_area: jax.Array,
    safe_next: jax.Array,
    valid_hop: jax.Array,
) -> jax.Array:
    """Return shared portal midpoint when transitioning between touching nav rects, else ``hop_xy``."""
    cur_rect = rects[b_idx, cur_area, :] if rects.ndim == 3 else rects[cur_area, :]
    nxt_rect = rects[b_idx, safe_next, :] if rects.ndim == 3 else rects[safe_next, :]
    px0 = jnp.maximum(cur_rect[..., 0], nxt_rect[..., 0])
    px1 = jnp.minimum(cur_rect[..., 2], nxt_rect[..., 2])
    py0 = jnp.maximum(cur_rect[..., 1], nxt_rect[..., 1])
    py1 = jnp.minimum(cur_rect[..., 3], nxt_rect[..., 3])
    non_empty = (
        (cur_rect[..., 2] > cur_rect[..., 0])
        & (cur_rect[..., 3] > cur_rect[..., 1])
        & (nxt_rect[..., 2] > nxt_rect[..., 0])
        & (nxt_rect[..., 3] > nxt_rect[..., 1])
    )
    touching = non_empty & (px1 >= px0 - jnp.float32(_PORTAL_TOUCH_TOL)) & (py1 >= py0 - jnp.float32(_PORTAL_TOUCH_TOL))
    portal_xy = jnp.stack([jnp.float32(0.5) * (px0 + px1), jnp.float32(0.5) * (py0 + py1)], axis=-1)
    in_next = (
        (pos_xy[..., 0] >= nxt_rect[..., 0])
        & (pos_xy[..., 0] <= nxt_rect[..., 2])
        & (pos_xy[..., 1] >= nxt_rect[..., 1])
        & (pos_xy[..., 1] <= nxt_rect[..., 3])
    )
    near_portal = jnp.linalg.norm(portal_xy - pos_xy, axis=-1) <= jnp.float32(_PORTAL_ARRIVE_RADIUS)
    use_portal = valid_hop & touching & (~in_next) & (~near_portal)
    return jnp.where(use_portal[..., None], portal_xy, hop_xy)


def _resolve_goal_area(
    tables: SimStaticTables,
    cfg: ScriptedPolicyParams,
    *,
    cur_area: jax.Array,
    obj_xyz_bc: jax.Array,
    b_idx: jax.Array,
    batch_size: int,
    num_agents: int,
    area_cap: int,
    stage_idx: jax.Array | None,
) -> jax.Array:
    """Look up precomputed ``objective_areas`` or fall back to Z-weighted reachable argmin."""
    if cfg.objective_areas is not None and stage_idx is not None:
        obj_areas = cfg.objective_areas
        if obj_areas.ndim == 2:
            num_stages = int(obj_areas.shape[1])
            safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
            lane_goal = obj_areas[jnp.arange(batch_size, dtype=jnp.int32), safe_stage]
        else:
            num_stages = int(obj_areas.shape[0])
            safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
            lane_goal = obj_areas[safe_stage]
        return jnp.broadcast_to(lane_goal[:, None].astype(jnp.int32), (batch_size, num_agents))

    centers = tables.area_centers.astype(jnp.float32)
    area_valid = valid_mask(tables.num_areas.astype(jnp.int32), area_cap)
    if centers.ndim == 3:
        d2 = _weighted_d2_3d(centers[:, None, :, :], obj_xyz_bc)
        valid_bc = area_valid[:, None, :]
    else:
        d2 = _weighted_d2_3d(centers[None, None, :, :], obj_xyz_bc)
        valid_bc = area_valid[None, None, :]
    if tables.walk_dist.ndim == 3:
        reachable = valid_bc & jnp.isfinite(tables.walk_dist[b_idx, cur_area, :])
    else:
        reachable = valid_bc & jnp.isfinite(tables.walk_dist[cur_area, :])
    return _pick_masked_argmin(d2, reachable, valid_bc)


def _nav_goal_direction(
    state: SimState,
    tables: SimStaticTables,
    cfg: ScriptedPolicyParams,
    *,
    obj_xyz: jax.Array,
    has_obj: jax.Array,
    is_cache: jax.Array,
    attacking_team: int,
    stage_idx: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(to_goal_unit_xy, need_advance, want_jump)`` via ``tables.walk_next`` toward active objective."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    pos_xy = agents.pos[..., :2]
    obj_xy = jnp.broadcast_to(obj_xyz[:, None, :2], (batch_size, num_agents, 2))
    obj_xyz_bc = jnp.broadcast_to(obj_xyz[:, None, :], (batch_size, num_agents, 3))
    has_obj_bc = jnp.broadcast_to(has_obj[:, None], (batch_size, num_agents))
    is_cache_bc = jnp.broadcast_to(is_cache[:, None], (batch_size, num_agents))

    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    cur_area = jnp.clip(agents.area_idx, 0, area_cap - 1)
    goal_area = _resolve_goal_area(
        tables,
        cfg,
        cur_area=cur_area,
        obj_xyz_bc=obj_xyz_bc,
        b_idx=b_idx,
        batch_size=batch_size,
        num_agents=num_agents,
        area_cap=area_cap,
        stage_idx=stage_idx,
    )

    safe_goal = jnp.clip(goal_area.astype(jnp.int32), 0, area_cap - 1)
    if tables.walk_next.ndim == 3:
        raw_next = tables.walk_next[b_idx, cur_area, safe_goal]
    else:
        raw_next = tables.walk_next[cur_area, safe_goal]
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
    nav_target_xy = jnp.where(valid_hop[..., None], hop_target_xy, obj_xy)

    to_goal_dir, dist_to_hop = _normalize_xy(nav_target_xy - pos_xy)
    to_cache_dir, dist_to_obj = _normalize_xy(obj_xy - pos_xy)
    is_att = agents.team == attacking_team
    hold_r = jnp.where(
        is_att,
        jnp.where(is_cache_bc, jnp.float32(_CACHE_HOLD_RADIUS), jnp.float32(cfg.arrive_radius * 0.5)),
        jnp.float32(cfg.arrive_radius),
    )
    # Step back slightly when an attacker starts inside the C4 blast margin of a cache.
    retreat = has_obj_bc & is_att & is_cache_bc & (dist_to_obj < jnp.float32(_CACHE_RETREAT_RADIUS))
    move_dir = jnp.where(retreat[..., None], -to_cache_dir, to_goal_dir)
    need_move = has_obj_bc & (retreat | ((dist_to_obj > hold_r) & (dist_to_hop > jnp.float32(1e-3))))
    want_jump = (
        need_move
        & valid_hop
        & (next_area != cur_area)
        & agents.on_ground
        & ((nxt_center_z - agents.pos[..., 2]) > jnp.float32(_LEDGE_JUMP_DELTA_Z))
    )
    return move_dir, need_move, want_jump


def _scripted_gear_toggles(
    state: SimState,
    live: jax.Array,
    *,
    is_night_map: bool,
) -> jax.Array | None:
    """Keep flashlight, laser, and NVG off for scripted bots on night and day maps."""
    del is_night_map
    if state.gear is None:
        return None
    batch_size, num_agents = live.shape
    return jnp.zeros((batch_size, num_agents, 3), dtype=jnp.bool_)


def scripted_sim_action(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    rules: ObjectiveRules | None = None,
    params: ScriptedPolicyParams | None = None,
) -> SimAction:
    """State-aware pure-JAX tactical action selector using LOS, nav hops, and objectives.

    Uses ``state.perception.sight_matrix`` to aim at and engage the nearest visible enemy,
    ``tables.walk_next`` to step along real shortest-path nav hops toward the active stage
    objective, C4 throws/detonations to destroy active weapon caches, and suppression cues
    to crouch, lean, and reload under fire.
    """
    cfg = default_scripted_params(tables, rules) if params is None else params
    agents = state.agents
    perc = state.perception
    batch_size, num_agents = agents.alive.shape
    live = agents.alive & agents.active_mask
    att_team = TEAM_SECURITY if rules is None else rules.attacking_team
    gear_toggles = _scripted_gear_toggles(state, live, is_night_map=config.is_night_map)

    obj_xyz, has_obj, is_cache = _stage_objective_xyz_and_cache(state.objectives.stage, tables, cfg, batch_size)
    sees_enemy, aim_yaw_enemy, aim_pitch_enemy, enemy_dist = _nearest_visible_enemy_aim(state)
    to_goal_dir, need_advance, want_jump = _nav_goal_direction(
        state,
        tables,
        cfg,
        obj_xyz=obj_xyz,
        has_obj=has_obj,
        is_cache=is_cache,
        attacking_team=att_team,
        stage_idx=state.objectives.stage,
    )
    avoid_dir = _ray_wall_avoid_dir(perc.ray_ring, agents.yaw)
    blended_dir, _ = _normalize_xy(to_goal_dir + jnp.float32(_WALL_AVOID_WEIGHT) * avoid_dir)
    has_avoid = jnp.linalg.norm(avoid_dir, axis=-1, keepdims=True) > jnp.float32(1e-4)
    steer_dir = jnp.where(has_avoid, blended_dir, to_goal_dir)

    # Stall recovery: deterministic tangential nudge when an advancing agent barely moves.
    horiz_speed = jnp.linalg.norm(agents.vel[..., :2].astype(jnp.float32), axis=-1)
    is_stalled = live & need_advance & (~sees_enemy) & (horiz_speed < jnp.float32(_STALL_SPEED_THRESHOLD))
    tangent = jnp.stack([-steer_dir[..., 1], steer_dir[..., 0]], axis=-1)
    agent_ids = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    nudge_sign = (((state.tick[:, None].astype(jnp.int32) // _STALL_NUDGE_PERIOD + agent_ids) % 2) * 2 - 1).astype(
        jnp.float32
    )
    nudged_dir, _ = _normalize_xy(steer_dir + tangent * nudge_sign[..., None])
    steer_dir = jnp.where(is_stalled[..., None], nudged_dir, steer_dir)

    ordnance = _cache_ordnance_action(
        state,
        obj_xyz=obj_xyz,
        has_obj=has_obj,
        is_cache=is_cache,
        live=live,
        attacking_team=att_team,
    )

    reloading = agents.weapon.reload_kind > 0
    has_clip = agents.weapon.ammo_in_clip > 0
    has_res = agents.weapon.ammo_reserve > 0
    want_cover = (
        (agents.health < jnp.float32(cfg.cover_health_threshold * 100.0))
        | (perc.suppression > jnp.float32(cfg.cover_suppression_threshold * 100.0))
        | reloading
    )
    move_scale = jnp.where(sees_enemy & (~want_cover), jnp.float32(0.25), jnp.float32(1.0))
    raw_move_xy = jnp.where(need_advance[..., None], steer_dir * move_scale[..., None], jnp.zeros_like(steer_dir))
    move_xy = jnp.where(live[..., None], raw_move_xy, jnp.zeros_like(raw_move_xy))

    k_yaw, k_pitch = jax.random.split(key)
    aim_err_deg = _effective_aim_error_deg(cfg.aim_error_deg, agents.stance, horiz_speed, enemy_dist)
    yaw_noise = jax.random.normal(k_yaw, (batch_size, num_agents), dtype=jnp.float32) * aim_err_deg
    pitch_noise = jax.random.normal(k_pitch, (batch_size, num_agents), dtype=jnp.float32) * aim_err_deg
    noisy_aim_yaw = wrap_yaw(aim_yaw_enemy + yaw_noise)
    noisy_aim_pitch = jnp.clip(aim_pitch_enemy + pitch_noise, jnp.float32(-89.0), jnp.float32(89.0))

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

    on_target = jnp.abs(yaw_err) <= jnp.float32(cfg.fire_angle_deg)
    fire_cmd = live & sees_enemy & on_target & has_clip & (~reloading) & (perc.blind_ticks <= 0)
    reload_cmd = (
        live & (~reloading) & has_res & ((~has_clip) | ((~sees_enemy) & (agents.weapon.ammo_in_clip < jnp.int16(6))))
    )
    stance = jnp.where(want_cover | sees_enemy, jnp.int8(STANCE_CROUCH), jnp.int8(STANCE_STAND))

    return SimAction(
        move=MoveAction(
            move_xy=move_xy.astype(jnp.float32),
            yaw_delta=yaw_delta.astype(jnp.float32),
            pitch_delta=pitch_delta.astype(jnp.float32),
            want_stance=stance.astype(jnp.int8),
            want_sprint=live & need_advance & (~sees_enemy) & (~want_cover) & (~reloading),
            want_jump=(live & want_jump).astype(jnp.bool_),
            want_slide=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            want_lean=jnp.where(live & want_cover, jnp.int8(1), jnp.int8(0)),
        ),
        combat=CombatAction(
            fire=fire_cmd.astype(jnp.bool_),
            reload=reload_cmd.astype(jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
            sights_up=live & (sees_enemy | want_cover) & (~reloading),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        ordnance=ordnance,
        gear_toggles=gear_toggles,
    )


def _quadratic_pitch_roots(
    d_xy: jax.Array,
    dz: jax.Array,
    speed: jax.Array,
    gravity: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(pitch_low_rad, pitch_high_rad, reachable)`` for ballistic flight over ``(d_xy, dz)``.

    Uses strictly 32-bit arithmetic without dynamic control flow. When the target is
    unreachable at ``speed``, both returned angles fall back to the maximum-range pitch.
    """
    d_safe = jnp.maximum(d_xy.astype(jnp.float32), jnp.float32(_MIN_BALLISTIC_DIST))
    dz_f = dz.astype(jnp.float32)
    v_f = jnp.maximum(speed.astype(jnp.float32), jnp.float32(_MIN_BALLISTIC_DIST))
    g_f = jnp.maximum(gravity.astype(jnp.float32), jnp.float32(_MIN_BALLISTIC_DIST))

    v2 = v_f * v_f
    v4 = v2 * v2
    disc = v4 - g_f * (g_f * d_safe * d_safe + jnp.float32(2.0) * dz_f * v2)
    reachable = disc >= jnp.float32(0.0)
    sqrt_disc = jnp.sqrt(jnp.maximum(disc, jnp.float32(0.0)))
    denom = g_f * d_safe

    tan_low = (v2 - sqrt_disc) / denom
    tan_high = (v2 + sqrt_disc) / denom
    tan_max_range = v2 / denom

    pitch_low = jnp.arctan(jnp.where(reachable, tan_low, tan_max_range)).astype(jnp.float32)
    pitch_high = jnp.arctan(jnp.where(reachable, tan_high, tan_max_range)).astype(jnp.float32)
    return pitch_low, pitch_high, reachable


def _arc_height_at_x(
    origin_z: jax.Array,
    x: jax.Array,
    pitch_rad: jax.Array,
    speed: jax.Array,
    gravity: jax.Array,
) -> jax.Array:
    """Evaluate ballistic projectile Z elevation at horizontal distance ``x`` from launch."""
    x_f = x.astype(jnp.float32)
    cos_p = jnp.cos(pitch_rad.astype(jnp.float32))
    safe_cos_sq = jnp.maximum(cos_p * cos_p, jnp.float32(1e-6))
    v_f = jnp.maximum(speed.astype(jnp.float32), jnp.float32(_MIN_BALLISTIC_DIST))
    g_f = gravity.astype(jnp.float32)
    drop = (g_f * x_f * x_f) / (jnp.float32(2.0) * v_f * v_f * safe_cos_sq)
    return (origin_z.astype(jnp.float32) + x_f * jnp.tan(pitch_rad.astype(jnp.float32)) - drop).astype(jnp.float32)


def solve_low_arc_pitch(
    origin: jax.Array,
    target: jax.Array,
    *,
    speed: float | jax.Array = _FLASH_THROW_SPEED,
    gravity: float | jax.Array = DEFAULT_GRAVITY,
    cover_dist: float | jax.Array | None = None,
    cover_z: float | jax.Array | None = None,
    cover_margin: float | jax.Array = _FLASH_COVER_MARGIN,
) -> tuple[jax.Array, jax.Array]:
    """Select the lowest ballistic pitch (radians) reaching ``target`` while clearing cover.

    Prefers the lower quadratic pitch root so a flashbang arrives near eye/chest height
    instead of lobbing on the high arc. When the direct low root would clip the optional
    cover wall at horizontal distance ``cover_dist`` and top height ``cover_z``, selects
    the lower root that clears ``cover_z + cover_margin``, falling back to the high root
    only when no lower clearing root exists.

    Returns ``(pitch_rad, reachable)`` matching the leading batch shape of ``origin``/``target``.
    """
    orig = jnp.asarray(origin, dtype=jnp.float32)
    tgt = jnp.asarray(target, dtype=jnp.float32)
    speed_f = jnp.asarray(speed, dtype=jnp.float32)
    grav_f = jnp.asarray(gravity, dtype=jnp.float32)
    margin_f = jnp.asarray(cover_margin, dtype=jnp.float32)

    delta = tgt - orig
    d_xy = jnp.linalg.norm(delta[..., :2], axis=-1)
    dz = delta[..., 2]
    low_target, high_target, reach_target = _quadratic_pitch_roots(d_xy, dz, speed_f, grav_f)

    if cover_dist is None or cover_z is None:
        return low_target, reach_target

    cd_f = jnp.asarray(cover_dist, dtype=jnp.float32)
    cz_f = jnp.asarray(cover_z, dtype=jnp.float32)
    req_z = cz_f + margin_f
    cover_in_span = (cd_f > jnp.float32(0.0)) & (cd_f < d_xy)

    z_low_at_cover = _arc_height_at_x(orig[..., 2], cd_f, low_target, speed_f, grav_f)
    low_clears = (~cover_in_span) | (z_low_at_cover >= req_z)

    clear_low, _, reach_cover = _quadratic_pitch_roots(cd_f, req_z - orig[..., 2], speed_f, grav_f)
    use_clear_low = cover_in_span & (~low_clears) & reach_cover & (clear_low <= high_target)

    chosen = jnp.where(
        low_clears & reach_target,
        low_target,
        jnp.where(use_clear_low, clear_low, high_target),
    )
    ok = jnp.where(low_clears, reach_target, use_clear_low | (reach_target & (cover_in_span & ~reach_cover)))
    return chosen.astype(jnp.float32), ok.astype(jnp.bool_)


def low_arc_throw_velocity(
    origin: jax.Array,
    target: jax.Array,
    *,
    speed: float | jax.Array = _FLASH_THROW_SPEED,
    gravity: float | jax.Array = DEFAULT_GRAVITY,
    cover_dist: float | jax.Array | None = None,
    cover_z: float | jax.Array | None = None,
    cover_margin: float | jax.Array = _FLASH_COVER_MARGIN,
) -> jax.Array:
    """Compute initial 3D throw velocity ``float32[..., 3]`` along the low ballistic arc."""
    orig = jnp.asarray(origin, dtype=jnp.float32)
    tgt = jnp.asarray(target, dtype=jnp.float32)
    speed_f = jnp.asarray(speed, dtype=jnp.float32)

    dir_xy, _ = _normalize_xy(tgt[..., :2] - orig[..., :2])
    pitch_rad, _ = solve_low_arc_pitch(
        orig,
        tgt,
        speed=speed_f,
        gravity=gravity,
        cover_dist=cover_dist,
        cover_z=cover_z,
        cover_margin=cover_margin,
    )
    v_xy = speed_f * jnp.cos(pitch_rad)
    vz = speed_f * jnp.sin(pitch_rad)
    vx = dir_xy[..., 0] * v_xy
    vy = dir_xy[..., 1] * v_xy
    return jnp.stack([vx, vy, vz], axis=-1).astype(jnp.float32)


def low_arc_flash_throw_velocity(
    thrower_pos: jax.Array,
    target_pos: jax.Array,
    *,
    speed: float | jax.Array = _FLASH_THROW_SPEED,
    gravity: float | jax.Array = DEFAULT_GRAVITY,
    cover_dist: float | jax.Array | None = None,
    cover_z: float | jax.Array | None = None,
    cover_margin: float | jax.Array = _FLASH_COVER_MARGIN,
) -> jax.Array:
    """Compute low-arc flashbang launch velocity from thrower feet to target eye/chest height."""
    launch_offset = jnp.asarray([0.0, 0.0, _FLASH_THROW_HEIGHT], dtype=jnp.float32)
    target_offset = jnp.asarray([0.0, 0.0, _FLASH_TARGET_HEIGHT], dtype=jnp.float32)
    return low_arc_throw_velocity(
        jnp.asarray(thrower_pos, dtype=jnp.float32) + launch_offset,
        jnp.asarray(target_pos, dtype=jnp.float32) + target_offset,
        speed=speed,
        gravity=gravity,
        cover_dist=cover_dist,
        cover_z=cover_z,
        cover_margin=cover_margin,
    )


def build_low_arc_flash_action(
    thrower_pos: jax.Array,
    target_pos: jax.Array,
    throw_mask: jax.Array,
    *,
    speed: float | jax.Array = _FLASH_THROW_SPEED,
    gravity: float | jax.Array = DEFAULT_GRAVITY,
    cover_dist: float | jax.Array | None = None,
    cover_z: float | jax.Array | None = None,
    cover_margin: float | jax.Array = _FLASH_COVER_MARGIN,
) -> OrdnanceAction:
    """Build an :class:`OrdnanceAction` emitting low-arc flashbang throws where ``throw_mask`` is True."""
    mask = jnp.asarray(throw_mask, dtype=jnp.bool_)
    vel = low_arc_flash_throw_velocity(
        thrower_pos,
        target_pos,
        speed=speed,
        gravity=gravity,
        cover_dist=cover_dist,
        cover_z=cover_z,
        cover_margin=cover_margin,
    )
    throw_kind = jnp.where(mask, jnp.int8(ORD_FLASH), jnp.int8(ORD_NONE))
    throw_vel = jnp.where(mask[..., None], vel, jnp.float32(0.0))
    return OrdnanceAction(
        throw_kind=throw_kind.astype(jnp.int8),
        throw_vel=throw_vel.astype(jnp.float32),
        detonate_c4=jnp.zeros_like(mask, dtype=jnp.bool_),
    )


def server_bot_scripted_params(
    tables: SimStaticTables | None = None,
    rules: ObjectiveRules | None = None,
    *,
    aim_error_deg: float = _DEFAULT_AIM_ERROR_DEG,
) -> ScriptedPolicyParams:
    """Build :class:`ScriptedPolicyParams` calibrated to realistic server-bot combat behavior."""
    base = default_scripted_params(tables, rules)
    return base._replace(aim_error_deg=float(aim_error_deg))


def aggressive_bot_scripted_params(
    tables: SimStaticTables | None = None,
    rules: ObjectiveRules | None = None,
) -> ScriptedPolicyParams:
    """Build an aggressive server-bot profile that pushes closer and holds fire longer under pressure."""
    base = default_scripted_params(tables, rules)
    return base._replace(
        arrive_radius=_AGGRESSIVE_ARRIVE_RADIUS,
        cover_health_threshold=_AGGRESSIVE_COVER_HEALTH,
        cover_suppression_threshold=_AGGRESSIVE_COVER_SUPPRESSION,
        tactical_reload_clip_frac=_AGGRESSIVE_RELOAD_FRAC,
        max_yaw_step_deg=_AGGRESSIVE_MAX_YAW_STEP,
        fire_angle_deg=_AGGRESSIVE_FIRE_ANGLE_DEG,
        aim_error_deg=_AGGRESSIVE_AIM_ERROR_DEG,
    )


def defensive_bot_scripted_params(
    tables: SimStaticTables | None = None,
    rules: ObjectiveRules | None = None,
) -> ScriptedPolicyParams:
    """Build a defensive server-bot profile that holds angles, seeks cover early, and aims steadily."""
    base = default_scripted_params(tables, rules)
    return base._replace(
        arrive_radius=_DEFENSIVE_ARRIVE_RADIUS,
        cover_health_threshold=_DEFENSIVE_COVER_HEALTH,
        cover_suppression_threshold=_DEFENSIVE_COVER_SUPPRESSION,
        tactical_reload_clip_frac=_DEFENSIVE_RELOAD_FRAC,
        fire_angle_deg=_DEFENSIVE_FIRE_ANGLE_DEG,
        aim_error_deg=_DEFENSIVE_AIM_ERROR_DEG,
    )


def default_l1_opponent_mix() -> tuple[ScriptedPolicyParams, ScriptedPolicyParams]:
    """Return ``(aggressive, defensive)`` server-bot profiles for mixed L1 opponent training."""
    return (aggressive_bot_scripted_params(), defensive_bot_scripted_params())


def _fill_policy_map_fields(params: ScriptedPolicyParams, base: ScriptedPolicyParams) -> ScriptedPolicyParams:
    """Populate unset map-bound zone and objective fields from ``base``."""
    return params._replace(
        objective_zones=base.objective_zones if params.objective_zones is None else params.objective_zones,
        spawn_zones=base.spawn_zones if params.spawn_zones is None else params.spawn_zones,
        attacking_team_code=(
            base.attacking_team_code if params.attacking_team_code is None else params.attacking_team_code
        ),
        objective_areas=base.objective_areas if params.objective_areas is None else params.objective_areas,
    )


def make_opponent_mix_npc_policy(
    policies: Sequence[ScriptedPolicyParams],
    *,
    weights: Sequence[float] | None = None,
) -> Callable[..., SimAction]:
    """Build a branchless ``NpcPolicyFn`` mixing scripted server-bot profiles across batch lanes.

    Each batch lane is deterministically assigned one profile according to normalized ``weights``
    so opponents remain behaviorally consistent within an episode while exposing the learner to
    diverse server-bot styles (e.g., aggressive vs defensive) in parallel via ``jnp.where``.
    """
    policy_tuple = tuple(policies)
    if len(policy_tuple) == 0:
        raise ValueError("policies must be non-empty")
    if weights is None:
        raw_weights = tuple(1.0 for _ in policy_tuple)
    else:
        raw_weights = tuple(float(w) for w in weights)
        if len(raw_weights) != len(policy_tuple):
            raise ValueError(f"weights length ({len(raw_weights)}) must match policies length ({len(policy_tuple)})")
    if any(w < 0.0 for w in raw_weights):
        raise ValueError(f"weights must be non-negative, got {raw_weights}")
    total_weight = sum(raw_weights)
    if total_weight <= 0.0:
        raise ValueError(f"weights must have positive sum, got {raw_weights}")

    cum_list: list[float] = []
    running = 0.0
    for w in raw_weights:
        running += w / total_weight
        cum_list.append(running)
    cum_probs = tuple(cum_list)

    def opponent_mix_npc_policy(
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
        *,
        rules: ObjectiveRules | None = None,
    ) -> SimAction:
        base = default_scripted_params(tables, rules)
        if len(policy_tuple) == 1:
            return scripted_sim_action(
                key,
                state,
                tables,
                config,
                rules=rules,
                params=_fill_policy_map_fields(policy_tuple[0], base),
            )

        batch_size = int(state.agents.alive.shape[0])
        lane_frac = (jnp.arange(batch_size, dtype=jnp.float32) + jnp.float32(0.5)) / jnp.float32(max(batch_size, 1))
        lane_choice = jnp.zeros((batch_size,), dtype=jnp.int32)
        for idx in range(len(cum_probs) - 1):
            lane_choice = jnp.where(lane_frac >= jnp.float32(cum_probs[idx]), jnp.int32(idx + 1), lane_choice)

        sub_keys = jax.random.split(key, len(policy_tuple))
        acc_action = scripted_sim_action(
            sub_keys[0],
            state,
            tables,
            config,
            rules=rules,
            params=_fill_policy_map_fields(policy_tuple[0], base),
        )
        for idx in range(1, len(policy_tuple)):
            cand_action = scripted_sim_action(
                sub_keys[idx],
                state,
                tables,
                config,
                rules=rules,
                params=_fill_policy_map_fields(policy_tuple[idx], base),
            )
            pick = lane_choice == jnp.int32(idx)
            acc_action = jax.tree.map(
                lambda cur, cand, p=pick: jnp.where(
                    p.reshape((batch_size,) + (1,) * (cur.ndim - 1)),
                    cand,
                    cur,
                ),
                acc_action,
                cand_action,
            )
        return acc_action

    return opponent_mix_npc_policy


__all__ = [
    "ScriptedPolicyParams",
    "aggressive_bot_scripted_params",
    "build_low_arc_flash_action",
    "default_l1_opponent_mix",
    "default_scripted_params",
    "defensive_bot_scripted_params",
    "low_arc_flash_throw_velocity",
    "low_arc_throw_velocity",
    "make_opponent_mix_npc_policy",
    "make_scripted_flat_policy",
    "make_scripted_sim_policy",
    "scripted_action_from_obs",
    "scripted_flat_action_from_obs",
    "scripted_sim_action",
    "server_bot_scripted_params",
    "solve_low_arc_pitch",
]
