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

from mapgen.sim.core.state import (
    OUTCOME_ONGOING,
    TEAM_NONE,
    SimState,
    SimStaticTables,
)


@dataclass(frozen=True, slots=True)
class DenseRewardShaping:
    """Configurable per-tick dense combat and objective reward shaping weights."""

    damage_scale: float = 0.005
    kill_reward: float = 0.5
    death_penalty: float = -0.5
    capture_progress_scale: float = 0.5
    stage_complete_reward: float = 1.0
    team_damage_penalty: float = -0.002
    team_kill_penalty: float = -0.25
    nav_progress_scale: float = 0.0
    stage_time_bonus_scale: float = 0.0

    def __post_init__(self) -> None:
        if self.damage_scale < 0.0:
            raise ValueError(f"damage_scale must be >= 0.0, got {self.damage_scale}")
        if self.kill_reward < 0.0:
            raise ValueError(f"kill_reward must be >= 0.0, got {self.kill_reward}")
        if self.death_penalty > 0.0:
            raise ValueError(f"death_penalty must be <= 0.0, got {self.death_penalty}")
        if self.capture_progress_scale < 0.0:
            raise ValueError(f"capture_progress_scale must be >= 0.0, got {self.capture_progress_scale}")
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


DEFAULT_DENSE_SHAPING: Final = DenseRewardShaping()
_NAV_PROGRESS_DELTA_CLIP: Final[float] = 120.0
_NAV_DIST_FINITE_LIMIT: Final[float] = 1e8


def _objective_nav_progress_per_agent(
    prev_state: SimState,
    next_state: SimState,
    tables: SimStaticTables,
) -> jax.Array:
    """Potential-based nav-graph distance reduction ``prev_walk_dist - next_walk_dist`` ``[B, A]``."""
    zones = tables.objective_zones
    if zones is None:
        return jnp.zeros(prev_state.agents.alive.shape, dtype=jnp.float32)
    batch_size = int(prev_state.agents.alive.shape[0])
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
        obj_xyz = zones[b_idx, safe_stage, :3].astype(jnp.float32)
    else:
        safe_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[0]) - 1)
        obj_xyz = zones[safe_stage, :3].astype(jnp.float32)

    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    if area_cap == 0:
        return jnp.zeros(prev_state.agents.alive.shape, dtype=jnp.float32)
    area_ids = jnp.arange(area_cap, dtype=jnp.int32)
    if centers.ndim == 3:
        valid_area = area_ids[None, :] < tables.num_areas[:, None]
        diff = centers - obj_xyz[:, None, :]
    else:
        valid_area = area_ids[None, :] < jnp.broadcast_to(tables.num_areas, (batch_size,))[:, None]
        diff = centers[None, :, :] - obj_xyz[:, None, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    fallback_obj_area = jnp.argmin(jnp.where(valid_area, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
        obj_areas = tables.objective_area_idx
        if obj_areas.ndim == 2:
            o_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(obj_areas.shape[1]) - 1)
            precomputed_obj = obj_areas[b_idx, o_stage].astype(jnp.int32)
        else:
            o_stage = jnp.clip(prev_state.objectives.stage.astype(jnp.int32), 0, int(obj_areas.shape[0]) - 1)
            precomputed_obj = obj_areas[o_stage].astype(jnp.int32)
        obj_area = jnp.where(
            (precomputed_obj >= 0) & (precomputed_obj < area_cap),
            precomputed_obj,
            fallback_obj_area,
        )
    else:
        obj_area = fallback_obj_area

    prev_area = prev_state.agents.area_idx.astype(jnp.int32)
    next_area = next_state.agents.area_idx.astype(jnp.int32)
    safe_prev = jnp.clip(prev_area, 0, area_cap - 1)
    safe_next = jnp.clip(next_area, 0, area_cap - 1)
    if tables.walk_dist.ndim == 3:
        prev_d = tables.walk_dist[b_idx[:, None], safe_prev, obj_area[:, None]].astype(jnp.float32)
        next_d = tables.walk_dist[b_idx[:, None], safe_next, obj_area[:, None]].astype(jnp.float32)
    else:
        prev_d = tables.walk_dist[safe_prev, obj_area[:, None]].astype(jnp.float32)
        next_d = tables.walk_dist[safe_next, obj_area[:, None]].astype(jnp.float32)

    same_stage = (prev_state.objectives.stage == next_state.objectives.stage)[:, None]
    both_alive = prev_state.agents.alive & next_state.agents.alive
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
) -> jax.Array:
    """Compute branchless float32 per-tick dense combat and objective shaping reward ``[B]``."""
    was_terminal = prev_state.objectives.outcome != jnp.int8(OUTCOME_ONGOING)
    active_lane = (~was_terminal).astype(jnp.float32)

    raw_team_dmg = step_info.get("team_damage")
    raw_team_kills = step_info.get("team_kills")
    if controlled_mask is None:
        dmg = step_info["damage_dealt"][:, controlled_agent].astype(jnp.float32)
        kills = step_info["kills"][:, controlled_agent].astype(jnp.float32)
        deaths = step_info["deaths"][:, controlled_agent].astype(jnp.float32)
        team_dmg = (
            raw_team_dmg[:, controlled_agent].astype(jnp.float32) if raw_team_dmg is not None else jnp.zeros_like(dmg)
        )
        team_kills = (
            raw_team_kills[:, controlled_agent].astype(jnp.float32)
            if raw_team_kills is not None
            else jnp.zeros_like(kills)
        )
    else:
        mask_f = controlled_mask.astype(jnp.float32)
        denom = jnp.maximum(jnp.sum(mask_f, axis=-1), jnp.float32(1.0))
        dmg = jnp.sum(step_info["damage_dealt"].astype(jnp.float32) * mask_f, axis=-1) / denom
        kills = jnp.sum(step_info["kills"].astype(jnp.float32) * mask_f, axis=-1) / denom
        deaths = jnp.sum(step_info["deaths"].astype(jnp.float32) * mask_f, axis=-1) / denom
        team_dmg = (
            jnp.sum(raw_team_dmg.astype(jnp.float32) * mask_f, axis=-1) / denom
            if raw_team_dmg is not None
            else jnp.zeros_like(dmg)
        )
        team_kills = (
            jnp.sum(raw_team_kills.astype(jnp.float32) * mask_f, axis=-1) / denom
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

    nav_rew = jnp.zeros_like(dmg)
    if shaping.nav_progress_scale > 0.0 and tables is not None:
        nav_delta_ba = _objective_nav_progress_per_agent(prev_state, next_state, tables)
        if controlled_mask is None:
            nav_delta = nav_delta_ba[:, controlled_agent]
        else:
            mask_f = controlled_mask.astype(jnp.float32)
            nav_delta = jnp.sum(nav_delta_ba * mask_f, axis=-1) / jnp.maximum(
                jnp.sum(mask_f, axis=-1), jnp.float32(1.0)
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

    shaped = (
        jnp.float32(shaping.damage_scale) * dmg
        + jnp.float32(shaping.kill_reward) * kills
        + jnp.float32(shaping.death_penalty) * deaths
        + jnp.float32(shaping.team_damage_penalty) * team_dmg
        + jnp.float32(shaping.team_kill_penalty) * team_kills
        + jnp.float32(shaping.capture_progress_scale) * team_sign * cap_delta
        + jnp.float32(shaping.stage_complete_reward) * team_sign * stage_cap.astype(jnp.float32)
        + nav_rew
        + time_bonus
    )
    return (active_lane * shaped).astype(jnp.float32)


def compute_dense_step_shaping_per_agent(
    prev_state: SimState,
    next_state: SimState,
    step_info: Mapping[str, Any],
    *,
    attacking_team: int,
    shaping: DenseRewardShaping,
    tables: SimStaticTables | None = None,
    max_ticks: int | None = None,
) -> jax.Array:
    """Compute branchless float32 per-agent combat and shared objective shaping ``[B, A]``."""
    was_terminal = prev_state.objectives.outcome != jnp.int8(OUTCOME_ONGOING)
    active_lane = (~was_terminal).astype(jnp.float32)[:, None]

    dmg = step_info["damage_dealt"].astype(jnp.float32)
    kills = step_info["kills"].astype(jnp.float32)
    deaths = step_info["deaths"].astype(jnp.float32)
    raw_team_dmg = step_info.get("team_damage")
    raw_team_kills = step_info.get("team_kills")
    team_dmg = raw_team_dmg.astype(jnp.float32) if raw_team_dmg is not None else jnp.zeros_like(dmg)
    team_kills = raw_team_kills.astype(jnp.float32) if raw_team_kills is not None else jnp.zeros_like(kills)

    is_att = prev_state.agents.team == jnp.int8(attacking_team)
    is_def = (prev_state.agents.team != jnp.int8(attacking_team)) & (prev_state.agents.team != jnp.int8(TEAM_NONE))
    team_sign = jnp.where(is_att, jnp.float32(1.0), jnp.where(is_def, jnp.float32(-1.0), jnp.float32(0.0)))

    stage_cap = step_info["stage_captured"].astype(jnp.bool_)[:, None]
    prev_prog = prev_state.objectives.capture_progress.astype(jnp.float32)[:, None]
    next_prog = next_state.objectives.capture_progress.astype(jnp.float32)[:, None]
    cap_delta = jnp.where(
        stage_cap,
        jnp.maximum(jnp.float32(1.0) - prev_prog, jnp.float32(0.0)),
        next_prog - prev_prog,
    )

    nav_rew = jnp.zeros_like(dmg)
    if shaping.nav_progress_scale > 0.0 and tables is not None:
        nav_delta = _objective_nav_progress_per_agent(prev_state, next_state, tables)
        nav_rew = jnp.float32(shaping.nav_progress_scale) * jnp.where(is_att, nav_delta, jnp.float32(0.0))

    time_bonus = jnp.zeros_like(dmg)
    if shaping.stage_time_bonus_scale > 0.0 and max_ticks is not None and max_ticks > 0:
        rem_frac = jnp.clip(
            jnp.float32(1.0) - next_state.tick.astype(jnp.float32) / jnp.float32(max_ticks),
            jnp.float32(0.0),
            jnp.float32(1.0),
        )[:, None]
        time_bonus = jnp.float32(shaping.stage_time_bonus_scale) * team_sign * stage_cap.astype(jnp.float32) * rem_frac

    shaped = (
        jnp.float32(shaping.damage_scale) * dmg
        + jnp.float32(shaping.kill_reward) * kills
        + jnp.float32(shaping.death_penalty) * deaths
        + jnp.float32(shaping.team_damage_penalty) * team_dmg
        + jnp.float32(shaping.team_kill_penalty) * team_kills
        + jnp.float32(shaping.capture_progress_scale) * team_sign * cap_delta
        + jnp.float32(shaping.stage_complete_reward) * team_sign * stage_cap.astype(jnp.float32)
        + nav_rew
        + time_bonus
    )
    active_agent = (prev_state.agents.active_mask & prev_state.agents.alive).astype(jnp.float32)
    return (active_lane * active_agent * shaped).astype(jnp.float32)
