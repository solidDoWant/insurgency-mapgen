"""Dense combat, objective, and navigation reward shaping for unified-core adapters.

Provides pure-JAX, branchless, 32-bit-only per-tick dense reward shaping helpers
(:class:`DenseRewardShaping`, :func:`compute_dense_step_shaping`, and
:func:`compute_dense_step_shaping_per_agent`) shared across single-agent and
full-team flat-action environments. This module performs no JAX array allocation
at import time.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp

from mapgen.sim.core.ballistics import RELOAD_NONE
from mapgen.sim.core.state import (
    OUTCOME_ONGOING,
    TEAM_NONE,
    SimState,
    SimStaticTables,
    lookup_walk_dist,
)
from mapgen.sim.core.step_waypoints import _objective_zone_obs_flags


@dataclass(frozen=True, slots=True)
class DenseRewardShaping:
    """Configurable per-tick dense combat and objective reward shaping weights."""

    damage_scale: float = 0.005
    kill_reward: float = 0.5
    death_penalty: float = -0.5
    capture_progress_scale: float = 0.5
    cache_damage_scale: float = 0.005
    stage_complete_reward: float = 1.0
    team_damage_penalty: float = -0.002
    team_kill_penalty: float = -0.25
    nav_progress_scale: float = 0.0
    stage_time_bonus_scale: float = 0.0
    ammo_round_cost: float = 0.001
    stuck_wall_cost: float = 0.002

    def __post_init__(self) -> None:
        if self.damage_scale < 0.0:
            raise ValueError(f"damage_scale must be >= 0.0, got {self.damage_scale}")
        if self.kill_reward < 0.0:
            raise ValueError(f"kill_reward must be >= 0.0, got {self.kill_reward}")
        if self.death_penalty > 0.0:
            raise ValueError(f"death_penalty must be <= 0.0, got {self.death_penalty}")
        if self.capture_progress_scale < 0.0:
            raise ValueError(f"capture_progress_scale must be >= 0.0, got {self.capture_progress_scale}")
        if self.cache_damage_scale < 0.0:
            raise ValueError(f"cache_damage_scale must be >= 0.0, got {self.cache_damage_scale}")
        if self.stage_complete_reward < 0.0:
            raise ValueError(f"stage_complete_reward must be >= 0.0, got {self.stage_complete_reward}")
        if self.team_damage_penalty > 0.0:
            raise ValueError(f"team_damage_penalty must be <= 0.0, got {self.team_damage_penalty}")
        if self.team_kill_penalty > 0.0:
            raise ValueError(f"team_kill_penalty must be <= 0.0, got {self.team_kill_penalty}")
        if self.nav_progress_scale < 0.0:
            raise ValueError(f"nav_progress_scale must be >= 0.0, got {self.nav_progress_scale}")
        if self.stage_time_bonus_scale < 0.0:
            raise ValueError(f"stage_time_bonus_scale must be >= 0.0, got {self.stage_time_bonus_scale}")
        if self.ammo_round_cost < 0.0:
            raise ValueError(f"ammo_round_cost must be >= 0.0, got {self.ammo_round_cost}")
        if self.stuck_wall_cost < 0.0:
            raise ValueError(f"stuck_wall_cost must be >= 0.0, got {self.stuck_wall_cost}")


DEFAULT_DENSE_SHAPING: Final = DenseRewardShaping()
_NAV_PROGRESS_DELTA_CLIP: Final[float] = 120.0
_NAV_DIST_FINITE_LIMIT: Final[float] = 1e8
_STUCK_WALL_MIN_MOVE_CMD: Final[float] = 0.25
_STUCK_WALL_MAX_HORIZ_SPEED: Final[float] = 10.0


def _stuck_wall_per_agent(
    prev_state: SimState,
    next_state: SimState,
    move_xy: jax.Array,
    tables: SimStaticTables | None,
    *,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Return ``float32[B, K]`` indicator (1.0/0.0) for alive agents wedged into walls outside the objective."""
    in_capture_zone, _, _ = _objective_zone_obs_flags(next_state, tables)
    if agent_slice is not None:
        s0, s1 = agent_slice
        both_alive = prev_state.agents.alive[:, s0:s1] & next_state.agents.alive[:, s0:s1]
        in_capture_zone = in_capture_zone[:, s0:s1]
        m = move_xy[:, s0:s1].astype(jnp.float32)
        vel_xy = next_state.agents.vel[:, s0:s1, :2].astype(jnp.float32)
    else:
        both_alive = prev_state.agents.alive & next_state.agents.alive
        m = move_xy.astype(jnp.float32)
        vel_xy = next_state.agents.vel[..., :2].astype(jnp.float32)
    move_mag = jnp.hypot(m[..., 0], m[..., 1])
    horiz_speed = jnp.hypot(vel_xy[..., 0], vel_xy[..., 1])
    is_stuck = (
        both_alive
        & (~in_capture_zone)
        & (move_mag > jnp.float32(_STUCK_WALL_MIN_MOVE_CMD))
        & (horiz_speed < jnp.float32(_STUCK_WALL_MAX_HORIZ_SPEED))
    )
    return is_stuck.astype(jnp.float32)


def _rounds_fired_per_agent(
    prev_state: SimState,
    next_state: SimState,
    *,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Count rounds fired per agent ``[B, K]`` on ticks without reload or weapon slot change."""
    prev_w = prev_state.agents.weapon
    next_w = next_state.agents.weapon
    if agent_slice is not None:
        s0, s1 = agent_slice
        both_alive = prev_state.agents.alive[:, s0:s1] & next_state.agents.alive[:, s0:s1]
        same_slot = prev_w.slot[:, s0:s1] == next_w.slot[:, s0:s1]
        no_reload = (prev_w.reload_kind[:, s0:s1] == jnp.int8(RELOAD_NONE)) & (
            next_w.reload_kind[:, s0:s1] == jnp.int8(RELOAD_NONE)
        )
        clip_delta = jnp.maximum(
            prev_w.ammo_in_clip[:, s0:s1].astype(jnp.int32) - next_w.ammo_in_clip[:, s0:s1].astype(jnp.int32),
            jnp.int32(0),
        )
    else:
        both_alive = prev_state.agents.alive & next_state.agents.alive
        same_slot = prev_w.slot == next_w.slot
        no_reload = (prev_w.reload_kind == jnp.int8(RELOAD_NONE)) & (next_w.reload_kind == jnp.int8(RELOAD_NONE))
        clip_delta = jnp.maximum(
            prev_w.ammo_in_clip.astype(jnp.int32) - next_w.ammo_in_clip.astype(jnp.int32),
            jnp.int32(0),
        )
    return jnp.where(both_alive & same_slot & no_reload, clip_delta, jnp.int32(0)).astype(jnp.float32)


def _objective_nav_progress_per_agent(
    prev_state: SimState,
    next_state: SimState,
    tables: SimStaticTables,
    *,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Potential-based nav-graph distance reduction ``prev_walk_dist - next_walk_dist`` ``[B, K]``."""
    batch_size = int(prev_state.agents.alive.shape[0])
    out_shape = (
        (batch_size, agent_slice[1] - agent_slice[0]) if agent_slice is not None else prev_state.agents.alive.shape
    )
    zones = tables.objective_zones
    if zones is None:
        return jnp.zeros(out_shape, dtype=jnp.float32)
    area_cap = int(tables.area_centers.shape[-2])
    if area_cap == 0:
        return jnp.zeros(out_shape, dtype=jnp.float32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)

    def _compute_fallback_obj_area(_: None) -> jax.Array:
        if zones.ndim == 3:
            safe_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
            obj_xyz = zones[b_idx, safe_stage, :3].astype(jnp.float32)
        else:
            safe_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[0]) - 1)
            obj_xyz = zones[safe_stage, :3].astype(jnp.float32)
        centers = tables.area_centers.astype(jnp.float32)
        area_ids = jnp.arange(area_cap, dtype=jnp.int32)
        if centers.ndim == 3:
            valid_area = area_ids[None, :] < tables.num_areas[:, None]
            diff = centers - obj_xyz[:, None, :]
        else:
            valid_area = area_ids[None, :] < jnp.broadcast_to(tables.num_areas, (batch_size,))[:, None]
            diff = centers[None, :, :] - obj_xyz[:, None, :]
        d2 = jnp.sum(diff * diff, axis=-1)
        return jnp.argmin(jnp.where(valid_area, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)

    if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
        obj_areas = tables.objective_area_idx
        if obj_areas.ndim == 2:
            o_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(obj_areas.shape[1]) - 1)
            precomputed_obj = obj_areas[b_idx, o_stage].astype(jnp.int32)
        else:
            o_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(obj_areas.shape[0]) - 1)
            precomputed_obj = obj_areas[o_stage].astype(jnp.int32)
        precomputed_valid = (precomputed_obj >= 0) & (precomputed_obj < area_cap)
        obj_area = jax.lax.cond(
            jnp.all(precomputed_valid),
            lambda _: precomputed_obj,
            lambda _: jnp.where(precomputed_valid, precomputed_obj, _compute_fallback_obj_area(None)),
            operand=None,
        )
    else:
        obj_area = _compute_fallback_obj_area(None)

    if agent_slice is not None:
        s0, s1 = agent_slice
        prev_area = prev_state.agents.area_idx[:, s0:s1].astype(jnp.int32)
        next_area = next_state.agents.area_idx[:, s0:s1].astype(jnp.int32)
        both_alive = prev_state.agents.alive[:, s0:s1] & next_state.agents.alive[:, s0:s1]
    else:
        prev_area = prev_state.agents.area_idx.astype(jnp.int32)
        next_area = next_state.agents.area_idx.astype(jnp.int32)
        both_alive = prev_state.agents.alive & next_state.agents.alive
    prev_d = lookup_walk_dist(tables, prev_area, obj_area[:, None], b_idx=b_idx[:, None])
    next_d = lookup_walk_dist(tables, next_area, obj_area[:, None], b_idx=b_idx[:, None])

    same_stage = (prev_state.objectives.stage == next_state.objectives.stage)[:, None]
    valid = (
        both_alive
        & same_stage
        & (prev_area >= 0)
        & (next_area >= 0)
        & jnp.isfinite(prev_d)
        & jnp.isfinite(next_d)
        & (prev_d < jnp.float32(_NAV_DIST_FINITE_LIMIT))
        & (next_d < jnp.float32(_NAV_DIST_FINITE_LIMIT))
    )
    delta = jnp.clip(prev_d - next_d, jnp.float32(-_NAV_PROGRESS_DELTA_CLIP), jnp.float32(_NAV_PROGRESS_DELTA_CLIP))
    return jnp.where(valid, delta, jnp.float32(0.0)).astype(jnp.float32)


def _reduce_controlled_metric(
    values_ba: jax.Array,
    *,
    controlled_agent: int,
    controlled_mask: jax.Array | None,
) -> jax.Array:
    """Slice ``controlled_agent`` or average ``values_ba`` over ``controlled_mask`` to ``float32[B]``."""
    vals = values_ba.astype(jnp.float32)
    if controlled_mask is None:
        return vals[:, controlled_agent]
    mask_f = controlled_mask.astype(jnp.float32)
    return jnp.sum(vals * mask_f, axis=-1) / jnp.maximum(jnp.sum(mask_f, axis=-1), jnp.float32(1.0))


def compute_dense_step_shaping(
    prev_state: SimState,
    next_state: SimState,
    step_info: Mapping[str, Any],
    *,
    controlled_agent: int,
    attacking_team: int,
    shaping: DenseRewardShaping,
    controlled_mask: jax.Array | None = None,
    tables: SimStaticTables | None = None,
    max_ticks: int | None = None,
    move_xy: jax.Array | None = None,
) -> jax.Array:
    """Compute branchless float32 per-tick dense combat and objective shaping reward ``[B]``."""
    was_terminal = prev_state.objectives.outcome != jnp.int8(OUTCOME_ONGOING)
    active_lane = (~was_terminal).astype(jnp.float32)

    raw_team_dmg = step_info.get("team_damage")
    raw_team_kills = step_info.get("team_kills")
    dmg = _reduce_controlled_metric(
        step_info["damage_dealt"], controlled_agent=controlled_agent, controlled_mask=controlled_mask
    )
    kills = _reduce_controlled_metric(
        step_info["kills"], controlled_agent=controlled_agent, controlled_mask=controlled_mask
    )
    deaths = _reduce_controlled_metric(
        step_info["deaths"], controlled_agent=controlled_agent, controlled_mask=controlled_mask
    )
    team_dmg = (
        _reduce_controlled_metric(raw_team_dmg, controlled_agent=controlled_agent, controlled_mask=controlled_mask)
        if raw_team_dmg is not None
        else jnp.zeros_like(dmg)
    )
    team_kills = (
        _reduce_controlled_metric(raw_team_kills, controlled_agent=controlled_agent, controlled_mask=controlled_mask)
        if raw_team_kills is not None
        else jnp.zeros_like(kills)
    )

    is_att = prev_state.agents.team[:, controlled_agent] == jnp.int8(attacking_team)
    team_sign = jnp.where(is_att, jnp.float32(1.0), jnp.float32(-1.0))

    stage_cap = step_info["stage_captured"].astype(jnp.bool_)
    prev_prog = prev_state.objectives.capture_progress.astype(jnp.float32)
    next_prog = next_state.objectives.capture_progress.astype(jnp.float32)
    cap_delta = jnp.where(
        stage_cap,
        jnp.maximum(jnp.float32(1.0) - prev_prog, jnp.float32(0.0)),
        next_prog - prev_prog,
    )
    raw_cache_dmg = step_info.get("cache_damage")
    eff_cache_dmg = (
        jnp.minimum(
            jnp.maximum(raw_cache_dmg.astype(jnp.float32), jnp.float32(0.0)),
            jnp.maximum(prev_state.objectives.cache_health.astype(jnp.float32), jnp.float32(0.0)),
        )
        if raw_cache_dmg is not None
        else jnp.zeros_like(dmg)
    )

    nav_rew = jnp.zeros_like(dmg)
    if tables is not None:
        dyn_nav_scale = tables.nav_progress_scale
        if dyn_nav_scale is not None:
            scale_f = jnp.asarray(dyn_nav_scale, dtype=jnp.float32)

            def _compute_dyn_nav(_: None) -> jax.Array:
                nav_delta = _reduce_controlled_metric(
                    _objective_nav_progress_per_agent(prev_state, next_state, tables),
                    controlled_agent=controlled_agent,
                    controlled_mask=controlled_mask,
                )
                return jnp.where(
                    scale_f > jnp.float32(0.0),
                    scale_f * jnp.where(is_att, nav_delta, jnp.float32(0.0)),
                    jnp.float32(0.0),
                ).astype(jnp.float32)

            nav_rew = jax.lax.cond(
                jnp.any(scale_f > jnp.float32(0.0)),
                _compute_dyn_nav,
                lambda _: jnp.zeros_like(dmg),
                operand=None,
            )
        elif shaping.nav_progress_scale > 0.0:
            nav_delta = _reduce_controlled_metric(
                _objective_nav_progress_per_agent(prev_state, next_state, tables),
                controlled_agent=controlled_agent,
                controlled_mask=controlled_mask,
            )
            nav_rew = jnp.float32(shaping.nav_progress_scale) * jnp.where(is_att, nav_delta, jnp.float32(0.0))

    time_bonus = jnp.zeros_like(dmg)
    if shaping.stage_time_bonus_scale > 0.0 and max_ticks is not None and max_ticks > 0:
        rem_frac = jnp.clip(
            jnp.float32(1.0) - next_state.tick.astype(jnp.float32) / jnp.float32(max_ticks),
            jnp.float32(0.0),
            jnp.float32(1.0),
        )
        time_bonus = jnp.float32(shaping.stage_time_bonus_scale) * team_sign * stage_cap.astype(jnp.float32) * rem_frac

    ammo_cost = jnp.zeros_like(dmg)
    if shaping.ammo_round_cost > 0.0:
        rounds_fired = _reduce_controlled_metric(
            _rounds_fired_per_agent(prev_state, next_state),
            controlled_agent=controlled_agent,
            controlled_mask=controlled_mask,
        )
        ammo_cost = jnp.float32(shaping.ammo_round_cost) * rounds_fired

    stuck_cost = jnp.zeros_like(dmg)
    if shaping.stuck_wall_cost > 0.0 and move_xy is not None:
        stuck = _reduce_controlled_metric(
            _stuck_wall_per_agent(prev_state, next_state, move_xy, tables),
            controlled_agent=controlled_agent,
            controlled_mask=controlled_mask,
        )
        stuck_cost = jnp.float32(shaping.stuck_wall_cost) * stuck

    shaped = (
        jnp.float32(shaping.damage_scale) * dmg
        + jnp.float32(shaping.kill_reward) * kills
        + jnp.float32(shaping.death_penalty) * deaths
        + jnp.float32(shaping.team_damage_penalty) * team_dmg
        + jnp.float32(shaping.team_kill_penalty) * team_kills
        + jnp.float32(shaping.capture_progress_scale) * team_sign * cap_delta
        + jnp.float32(shaping.cache_damage_scale) * team_sign * eff_cache_dmg
        + jnp.float32(shaping.stage_complete_reward) * team_sign * stage_cap.astype(jnp.float32)
        + nav_rew
        + time_bonus
        - ammo_cost
        - stuck_cost
    )
    return (active_lane * shaped).astype(jnp.float32)


def _slice_agent_axis(arr: jax.Array, agent_slice: tuple[int, int] | None) -> jax.Array:
    """Slice axis 1 of ``arr`` to ``agent_slice`` when provided."""
    if agent_slice is None:
        return arr
    s0, s1 = agent_slice
    return arr[:, s0:s1]


def compute_dense_step_shaping_per_agent(
    prev_state: SimState,
    next_state: SimState,
    step_info: Mapping[str, Any],
    *,
    attacking_team: int,
    shaping: DenseRewardShaping,
    tables: SimStaticTables | None = None,
    max_ticks: int | None = None,
    move_xy: jax.Array | None = None,
    agent_slice: tuple[int, int] | None = None,
) -> jax.Array:
    """Compute branchless float32 per-agent combat and shared objective shaping ``[B, K]``."""
    was_terminal = prev_state.objectives.outcome != jnp.int8(OUTCOME_ONGOING)
    active_lane = (~was_terminal).astype(jnp.float32)[:, None]

    dmg = _slice_agent_axis(step_info["damage_dealt"], agent_slice).astype(jnp.float32)
    kills = _slice_agent_axis(step_info["kills"], agent_slice).astype(jnp.float32)
    deaths = _slice_agent_axis(step_info["deaths"], agent_slice).astype(jnp.float32)
    raw_team_dmg = step_info.get("team_damage")
    raw_team_kills = step_info.get("team_kills")
    team_dmg = (
        _slice_agent_axis(raw_team_dmg, agent_slice).astype(jnp.float32)
        if raw_team_dmg is not None
        else jnp.zeros_like(dmg)
    )
    team_kills = (
        _slice_agent_axis(raw_team_kills, agent_slice).astype(jnp.float32)
        if raw_team_kills is not None
        else jnp.zeros_like(kills)
    )
    prev_team = _slice_agent_axis(prev_state.agents.team, agent_slice)
    active_agent = (
        _slice_agent_axis(prev_state.agents.active_mask, agent_slice)
        & _slice_agent_axis(prev_state.agents.alive, agent_slice)
    ).astype(jnp.float32)

    is_att = prev_team == jnp.int8(attacking_team)
    is_def = (prev_team != jnp.int8(attacking_team)) & (prev_team != jnp.int8(TEAM_NONE))
    team_sign = jnp.where(is_att, jnp.float32(1.0), jnp.where(is_def, jnp.float32(-1.0), jnp.float32(0.0)))

    stage_cap = step_info["stage_captured"].astype(jnp.bool_)[:, None]
    prev_prog = prev_state.objectives.capture_progress.astype(jnp.float32)[:, None]
    next_prog = next_state.objectives.capture_progress.astype(jnp.float32)[:, None]
    cap_delta = jnp.where(
        stage_cap,
        jnp.maximum(jnp.float32(1.0) - prev_prog, jnp.float32(0.0)),
        next_prog - prev_prog,
    )
    raw_cache_dmg = step_info.get("cache_damage")
    eff_cache_dmg = (
        jnp.minimum(
            jnp.maximum(raw_cache_dmg.astype(jnp.float32)[:, None], jnp.float32(0.0)),
            jnp.maximum(prev_state.objectives.cache_health.astype(jnp.float32)[:, None], jnp.float32(0.0)),
        )
        if raw_cache_dmg is not None
        else jnp.zeros_like(dmg)
    )

    nav_rew = jnp.zeros_like(dmg)
    if tables is not None:
        dyn_nav_scale = tables.nav_progress_scale
        if dyn_nav_scale is not None:
            scale_f = jnp.asarray(dyn_nav_scale, dtype=jnp.float32)

            def _compute_dyn_nav_per_agent(_: None) -> jax.Array:
                nav_delta = (
                    _objective_nav_progress_per_agent(prev_state, next_state, tables, agent_slice=agent_slice)
                    if agent_slice is not None
                    else _objective_nav_progress_per_agent(prev_state, next_state, tables)
                )
                return jnp.where(
                    scale_f > jnp.float32(0.0),
                    scale_f * jnp.where(is_att, nav_delta, jnp.float32(0.0)),
                    jnp.float32(0.0),
                ).astype(jnp.float32)

            nav_rew = jax.lax.cond(
                jnp.any(scale_f > jnp.float32(0.0)),
                _compute_dyn_nav_per_agent,
                lambda _: jnp.zeros_like(dmg),
                operand=None,
            )
        elif shaping.nav_progress_scale > 0.0:
            nav_delta = (
                _objective_nav_progress_per_agent(prev_state, next_state, tables, agent_slice=agent_slice)
                if agent_slice is not None
                else _objective_nav_progress_per_agent(prev_state, next_state, tables)
            )
            nav_rew = jnp.float32(shaping.nav_progress_scale) * jnp.where(is_att, nav_delta, jnp.float32(0.0))

    time_bonus = jnp.zeros_like(dmg)
    if shaping.stage_time_bonus_scale > 0.0 and max_ticks is not None and max_ticks > 0:
        rem_frac = jnp.clip(
            jnp.float32(1.0) - next_state.tick.astype(jnp.float32) / jnp.float32(max_ticks),
            jnp.float32(0.0),
            jnp.float32(1.0),
        )[:, None]
        time_bonus = jnp.float32(shaping.stage_time_bonus_scale) * team_sign * stage_cap.astype(jnp.float32) * rem_frac

    ammo_cost = jnp.zeros_like(dmg)
    if shaping.ammo_round_cost > 0.0:
        ammo_cost = jnp.float32(shaping.ammo_round_cost) * _rounds_fired_per_agent(
            prev_state, next_state, agent_slice=agent_slice
        )

    stuck_cost = jnp.zeros_like(dmg)
    if shaping.stuck_wall_cost > 0.0 and move_xy is not None:
        stuck_cost = jnp.float32(shaping.stuck_wall_cost) * _stuck_wall_per_agent(
            prev_state, next_state, move_xy, tables, agent_slice=agent_slice
        )

    shaped = (
        jnp.float32(shaping.damage_scale) * dmg
        + jnp.float32(shaping.kill_reward) * kills
        + jnp.float32(shaping.death_penalty) * deaths
        + jnp.float32(shaping.team_damage_penalty) * team_dmg
        + jnp.float32(shaping.team_kill_penalty) * team_kills
        + jnp.float32(shaping.capture_progress_scale) * team_sign * cap_delta
        + jnp.float32(shaping.cache_damage_scale) * team_sign * eff_cache_dmg
        + jnp.float32(shaping.stage_complete_reward) * team_sign * stage_cap.astype(jnp.float32)
        + nav_rew
        + time_bonus
        - ammo_cost
        - stuck_cost
    )
    return (active_lane * active_agent * shaped).astype(jnp.float32)
