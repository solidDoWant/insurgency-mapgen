"""Observation dimensions and leak-free observation extractors for unified-core adapters.

Provides observation width helpers (:func:`partial_control_obs_dim`,
:func:`commander_obs_dim`, :func:`pickup_order_obs_dim`, :func:`gear_toggle_obs_dim`),
L0 pickup-order sampling, gear/teammate/team-commander observation builders
(:func:`extract_commander_obs`), and control-mask validation helpers. This module
performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from typing import Final

import jax
import jax.numpy as jnp

from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_INCENDIARY,
    ORD_NONE,
    ORD_SMOKE,
)
from mapgen.sim.core.objectives import ObjectiveRules, active_num_stages
from mapgen.sim.core.state import (
    NO_INDEX,
    PICKUP_FIREARM,
    PICKUP_GRENADE,
    PICKUP_NONE,
    PICKUP_RANGE,
    TEAM_NONE,
    TEAM_SECURITY,
    BucketCaps,
    PickupState,
    SimState,
    SimStaticTables,
    init_pickup_state,
)
from mapgen.sim.core.step_obs import l0_obs_dim, obs_dim
from mapgen.sim.env_contract import PRNGKey

# Per-slot teammate observation block appended when partial control is active:
# [pos_x, pos_y, pos_z, alive, is_controlled].
TEAMMATE_OBS_STRIDE: Final = 5
# Team commander observation block widths (leak-free team view for Level 2):
# per-teammate [pos_x, pos_y, pos_z, area_norm, health_norm, alive, is_controlled, sees_enemies_norm]
COMMANDER_TEAMMATE_STRIDE: Final = 8
# reported visible enemies [count_norm, has_any, mean_x, mean_y, mean_z, min_dist_norm]
COMMANDER_ENEMY_SUMMARY_DIM: Final = 6
# team/objective/clock/side summary
COMMANDER_GLOBAL_DIM: Final = 12
_COMMANDER_POS_SCALE: Final = 4096.0
# Observation width appended when light/laser/NVG orders are enabled: [light_on, laser_on, nvg_on].
GEAR_OBS_DIM: Final = 3
# Observation features appended when L0 pickup orders are enabled:
# [has_active_order, rel_x, rel_y, rel_z, is_grenade, ord_kind_norm, in_pickup_range].
PICKUP_ORDER_OBS_DIM: Final = 7
# Default L0 pickup-order sampling and outcome-only completion reward parameters.
DEFAULT_PICKUP_GRENADE_PROB: Final = 0.75
DEFAULT_PICKUP_SPAWN_RADIUS: Final = 160.0
DEFAULT_PICKUP_REWARD: Final = 1.0
_PICKUP_REL_POS_SCALE: Final = 512.0
_PICKUP_GRENADE_KINDS: Final[tuple[int, ...]] = (ORD_FRAG, ORD_SMOKE, ORD_FLASH, ORD_INCENDIARY, ORD_C4)


def partial_control_obs_dim(caps: BucketCaps) -> int:
    """Return observation width with teammate position, alive, and control flags appended.

    Appends ``caps.agents`` blocks of length :data:`TEAMMATE_OBS_STRIDE` after ``obs_dim(caps)``:
    ``[pos_x, pos_y, pos_z, alive, is_controlled]``. Non-teammate and inactive slots are zeroed.
    """
    return obs_dim(caps) + caps.agents * TEAMMATE_OBS_STRIDE


def commander_obs_dim(caps: BucketCaps) -> int:
    """Return observation width for the Level 2 team commander view.

    Includes per-teammate status blocks (``caps.agents * COMMANDER_TEAMMATE_STRIDE``),
    a reported/visible enemy summary (``COMMANDER_ENEMY_SUMMARY_DIM``), and a team,
    objective, clock, and side summary (``COMMANDER_GLOBAL_DIM``) with zero unseen enemy leak.
    """
    return caps.agents * COMMANDER_TEAMMATE_STRIDE + COMMANDER_ENEMY_SUMMARY_DIM + COMMANDER_GLOBAL_DIM


def pickup_order_obs_dim(caps: BucketCaps) -> int:
    """Return observation width with L0 pickup-order target features appended after ``l0_obs_dim(caps)``."""
    return l0_obs_dim(caps) + PICKUP_ORDER_OBS_DIM


def gear_toggle_obs_dim(caps: BucketCaps) -> int:
    """Return observation width with ``[light_on, laser_on, nvg_on]`` flags appended after ``obs_dim(caps)``."""
    return obs_dim(caps) + GEAR_OBS_DIM


def _build_gear_obs(state: SimState, controlled_agent: int) -> jax.Array:
    """Build ``float32[B, GEAR_OBS_DIM]`` flags ``[light_on, laser_on, nvg_on]``."""
    batch_size = int(state.tick.shape[0])
    gear = state.gear
    if gear is None:
        return jnp.zeros((batch_size, GEAR_OBS_DIM), dtype=jnp.float32)
    return jnp.stack(
        [
            gear.light_on[:, controlled_agent].astype(jnp.float32),
            gear.laser_on[:, controlled_agent].astype(jnp.float32),
            gear.nvg_on[:, controlled_agent].astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)


def _build_team_gear_obs(state: SimState, n_att: int) -> jax.Array:
    """Build ``float32[B, N_att, GEAR_OBS_DIM]`` flags ``[light_on, laser_on, nvg_on]`` for attackers."""
    batch_size = int(state.tick.shape[0])
    gear = state.gear
    if gear is None:
        return jnp.zeros((batch_size, n_att, GEAR_OBS_DIM), dtype=jnp.float32)
    return jnp.stack(
        [
            gear.light_on[:, :n_att].astype(jnp.float32),
            gear.laser_on[:, :n_att].astype(jnp.float32),
            gear.nvg_on[:, :n_att].astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)


def _sample_l0_pickup_state(
    key: PRNGKey,
    state: SimState,
    caps: BucketCaps,
    *,
    controlled_agent: int,
    pickup_order_prob: float | jax.Array,
    pickup_grenade_prob: float,
    pickup_spawn_radius: float,
) -> PickupState:
    """Sample a per-lane ground item and optional L0 pickup order near ``controlled_agent``."""
    batch_size = int(state.tick.shape[0])
    base = init_pickup_state(batch_size, caps, num_ord_kinds=NUM_ORD_KINDS)
    k_order, k_kind, k_ord, k_angle, k_dist = jax.random.split(key, 5)

    has_order = jax.random.uniform(k_order, (batch_size,), dtype=jnp.float32) < jnp.float32(pickup_order_prob)
    is_grenade = jax.random.uniform(k_kind, (batch_size,), dtype=jnp.float32) < jnp.float32(pickup_grenade_prob)
    ord_choices = jnp.asarray(_PICKUP_GRENADE_KINDS, dtype=jnp.int8)
    ord_idx = jax.random.randint(k_ord, (batch_size,), 0, len(_PICKUP_GRENADE_KINDS), dtype=jnp.int32)
    sampled_ord = ord_choices[ord_idx]

    item_kind = jnp.where(
        has_order,
        jnp.where(is_grenade, jnp.int8(PICKUP_GRENADE), jnp.int8(PICKUP_FIREARM)),
        jnp.int8(PICKUP_NONE),
    )
    item_ord_kind = jnp.where(has_order & is_grenade, sampled_ord, jnp.int8(ORD_NONE))

    angle = jax.random.uniform(k_angle, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=2.0 * math.pi)
    radius = jax.random.uniform(k_dist, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=pickup_spawn_radius)
    agent_pos = state.agents.pos[:, controlled_agent, :].astype(jnp.float32)
    offset = jnp.stack(
        [jnp.cos(angle) * radius, jnp.sin(angle) * radius, jnp.zeros((batch_size,), dtype=jnp.float32)],
        axis=-1,
    )
    target_pos = jnp.where(has_order[:, None], agent_pos + offset, jnp.zeros((batch_size, 3), dtype=jnp.float32))

    item_pos = base.item_pos.at[:, 0, :].set(target_pos)
    item_kinds = base.item_kind.at[:, 0].set(item_kind)
    item_ord_kinds = base.item_ordnance_kind.at[:, 0].set(item_ord_kind)
    item_active = base.item_active.at[:, 0].set(has_order)
    order_idx = jnp.where(has_order, jnp.int32(0), jnp.int32(NO_INDEX))

    return base._replace(
        item_pos=item_pos,
        item_kind=item_kinds,
        item_ordnance_kind=item_ord_kinds,
        item_active=item_active,
        order_active=has_order,
        order_item_idx=order_idx,
        order_pos=target_pos,
        order_item_kind=item_kind,
        order_ordnance_kind=item_ord_kind,
    )


def _build_pickup_order_obs(state: SimState, controlled_agent: int) -> jax.Array:
    """Build local ``float32[B, PICKUP_ORDER_OBS_DIM]`` pickup-order target features."""
    pickups = state.pickups
    batch_size = int(state.tick.shape[0])
    if pickups is None:
        return jnp.zeros((batch_size, PICKUP_ORDER_OBS_DIM), dtype=jnp.float32)

    active = pickups.order_active & (~pickups.order_completed)
    agent_pos = state.agents.pos[:, controlled_agent, :].astype(jnp.float32)
    rel = pickups.order_pos.astype(jnp.float32) - agent_pos
    dist_sq = jnp.sum(rel * rel, axis=-1)
    is_grenade = pickups.order_item_kind == jnp.int8(PICKUP_GRENADE)
    ord_norm = jnp.where(
        is_grenade,
        pickups.order_ordnance_kind.astype(jnp.float32) / jnp.float32(max(NUM_ORD_KINDS - 1, 1)),
        jnp.float32(0.0),
    )
    in_range = dist_sq <= jnp.float32(PICKUP_RANGE * PICKUP_RANGE)

    feats = jnp.stack(
        [
            active.astype(jnp.float32),
            rel[:, 0] / jnp.float32(_PICKUP_REL_POS_SCALE),
            rel[:, 1] / jnp.float32(_PICKUP_REL_POS_SCALE),
            rel[:, 2] / jnp.float32(_PICKUP_REL_POS_SCALE),
            is_grenade.astype(jnp.float32),
            ord_norm,
            in_range.astype(jnp.float32),
        ],
        axis=-1,
    )
    masked = jnp.where(active[:, None], feats, jnp.float32(0.0))
    return jnp.nan_to_num(masked, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


def _build_team_pickup_order_obs(state: SimState, n_att: int) -> jax.Array:
    """Build per-attacker ``float32[B, n_att, PICKUP_ORDER_OBS_DIM]`` pickup-order target features."""
    pickups = state.pickups
    batch_size = int(state.tick.shape[0])
    if pickups is None:
        return jnp.zeros((batch_size, n_att, PICKUP_ORDER_OBS_DIM), dtype=jnp.float32)

    active = pickups.order_active & (~pickups.order_completed)
    agent_pos = state.agents.pos[:, :n_att, :].astype(jnp.float32)
    rel = pickups.order_pos[:, None, :].astype(jnp.float32) - agent_pos
    dist_sq = jnp.sum(rel * rel, axis=-1)
    is_grenade = pickups.order_item_kind == jnp.int8(PICKUP_GRENADE)
    ord_norm = jnp.where(
        is_grenade,
        pickups.order_ordnance_kind.astype(jnp.float32) / jnp.float32(max(NUM_ORD_KINDS - 1, 1)),
        jnp.float32(0.0),
    )
    in_range = dist_sq <= jnp.float32(PICKUP_RANGE * PICKUP_RANGE)
    active_ba = jnp.broadcast_to(active[:, None], (batch_size, n_att))
    is_grenade_ba = jnp.broadcast_to(is_grenade[:, None], (batch_size, n_att))
    ord_norm_ba = jnp.broadcast_to(ord_norm[:, None], (batch_size, n_att))

    feats = jnp.stack(
        [
            active_ba.astype(jnp.float32),
            rel[..., 0] / jnp.float32(_PICKUP_REL_POS_SCALE),
            rel[..., 1] / jnp.float32(_PICKUP_REL_POS_SCALE),
            rel[..., 2] / jnp.float32(_PICKUP_REL_POS_SCALE),
            is_grenade_ba.astype(jnp.float32),
            ord_norm_ba,
            in_range.astype(jnp.float32),
        ],
        axis=-1,
    )
    masked = jnp.where(active_ba[..., None], feats, jnp.float32(0.0))
    return jnp.nan_to_num(masked, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


def _validate_controlled_agent(controlled_agent: int, num_agents: int) -> None:
    if controlled_agent < 0 or controlled_agent >= num_agents:
        raise ValueError(f"controlled_agent must be in [0, {num_agents}), got {controlled_agent}")


def _resolve_controlled_mask_tensor(
    controlled_mask: jax.Array,
    batch_size: int,
    num_agents: int,
) -> jax.Array:
    """Validate and broadcast ``controlled_mask`` to shape ``bool[B, A]``."""
    mask = jnp.asarray(controlled_mask, dtype=jnp.bool_)
    if mask.ndim == 1:
        if mask.shape != (num_agents,):
            raise ValueError(f"Expected 1D controlled_mask shape {(num_agents,)}, got {mask.shape}")
        return jnp.broadcast_to(mask[None, :], (batch_size, num_agents))
    if mask.ndim == 2:
        if mask.shape != (batch_size, num_agents):
            raise ValueError(f"Expected 2D controlled_mask shape {(batch_size, num_agents)}, got {mask.shape}")
        return mask
    raise ValueError(f"controlled_mask must be 1D (A,) or 2D (B, A), got shape {mask.shape}")


def _build_teammate_obs(
    state: SimState,
    controlled_agent: int,
    controlled_mask: jax.Array,
) -> jax.Array:
    """Build masked ``float32[B, A * TEAMMATE_OBS_STRIDE]`` teammate status features."""
    agents = state.agents
    cmd_team = agents.team[:, controlled_agent : controlled_agent + 1]
    is_teammate = agents.active_mask & (agents.team == cmd_team) & (agents.team != TEAM_NONE)
    feats = jnp.stack(
        [
            agents.pos[..., 0].astype(jnp.float32),
            agents.pos[..., 1].astype(jnp.float32),
            agents.pos[..., 2].astype(jnp.float32),
            agents.alive.astype(jnp.float32),
            controlled_mask.astype(jnp.float32),
        ],
        axis=-1,
    )
    masked = jnp.where(is_teammate[..., None], feats, jnp.float32(0.0))
    flat = masked.reshape(masked.shape[0], -1)
    return jnp.nan_to_num(flat, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


def _commander_global_summary(
    state: SimState,
    *,
    cmd_team: jax.Array,
    ctrl_mask: jax.Array,
    live_tm_count: jax.Array,
    any_tm_count: jax.Array,
    team_centroid: jax.Array,
    max_ticks: int | jax.Array,
    attacking_team: int,
    tables: SimStaticTables | None,
    round_time_ticks: int | None = None,
    counterattack_duration_ticks: int | None = None,
) -> jax.Array:
    """Build objective, counts, clock, and side summary for the team commander view."""
    batch_size = int(state.agents.alive.shape[0])
    pos_scale = jnp.float32(_COMMANDER_POS_SCALE)
    ctrl_count = jnp.maximum(jnp.sum(ctrl_mask.astype(jnp.float32), axis=-1), jnp.float32(1.0))
    ctrl_alive = jnp.sum((ctrl_mask & state.agents.alive).astype(jnp.float32), axis=-1)
    obj = state.objectives
    obj_rel_x = jnp.zeros((batch_size,), dtype=jnp.float32)
    obj_rel_y = jnp.zeros((batch_size,), dtype=jnp.float32)
    obj_is_cache = jnp.zeros((batch_size,), dtype=jnp.float32)
    stage_denom = jnp.float32(1.0)
    if tables is not None and tables.objective_zones is not None:
        zones = tables.objective_zones
        if zones.ndim == 3:
            num_stages = int(zones.shape[1])
            safe_stage = jnp.clip(obj.stage.astype(jnp.int32), 0, num_stages - 1)
            row = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :]
        else:
            num_stages = int(zones.shape[0])
            safe_stage = jnp.clip(obj.stage.astype(jnp.int32), 0, num_stages - 1)
            row = zones[safe_stage, :]
        stage_denom = jnp.maximum(
            jnp.asarray(active_num_stages(tables, ObjectiveRules()), dtype=jnp.float32),
            jnp.float32(1.0),
        )
        obj_rel_x = (row[:, 0].astype(jnp.float32) - team_centroid[:, 0]) / pos_scale
        obj_rel_y = (row[:, 1].astype(jnp.float32) - team_centroid[:, 1]) / pos_scale
        if int(row.shape[-1]) >= 5:
            obj_is_cache = (row[:, 4] > jnp.float32(0.5)).astype(jnp.float32)

    max_ticks_f = jnp.maximum(jnp.asarray(max_ticks, dtype=jnp.float32), jnp.float32(1.0))
    fallback_clock_rem = jnp.clip(
        jnp.float32(1.0) - state.tick.astype(jnp.float32) / max_ticks_f,
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    if round_time_ticks is not None or counterattack_duration_ticks is not None:
        round_denom = jnp.float32(max(int(round_time_ticks), 1)) if round_time_ticks is not None else max_ticks_f
        ctr_denom = (
            jnp.float32(max(int(counterattack_duration_ticks), 1))
            if counterattack_duration_ticks is not None
            else round_denom
        )
        running_denom = jnp.where(obj.counterattack, ctr_denom, round_denom)
        running_clock_rem = jnp.clip(
            obj.counter_ticks.astype(jnp.float32) / running_denom,
            jnp.float32(0.0),
            jnp.float32(1.0),
        )
        clock_rem = jnp.where(obj.counter_ticks > jnp.int32(0), running_clock_rem, fallback_clock_rem)
    else:
        clock_rem = fallback_clock_rem
    is_att_side = jnp.where(
        cmd_team[:, 0] == jnp.int8(attacking_team),
        jnp.float32(1.0),
        jnp.float32(-1.0),
    )
    return jnp.stack(
        [
            live_tm_count / any_tm_count,
            ctrl_alive / ctrl_count,
            team_centroid[:, 0] / pos_scale,
            team_centroid[:, 1] / pos_scale,
            obj.stage.astype(jnp.float32) / stage_denom,
            jnp.clip(obj.capture_progress.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
            obj.counterattack.astype(jnp.float32),
            clock_rem,
            is_att_side,
            obj_rel_x,
            obj_rel_y,
            obj_is_cache,
        ],
        axis=-1,
    )


def _build_team_commander_obs(
    state: SimState,
    *,
    controlled_agent: int,
    controlled_mask: jax.Array | None,
    max_ticks: int | jax.Array,
    attacking_team: int,
    tables: SimStaticTables | None = None,
    round_time_ticks: int | None = None,
    counterattack_duration_ticks: int | None = None,
) -> jax.Array:
    """Build leak-free ``float32[B, commander_obs_dim]`` team-level commander observation."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    pos_scale = jnp.float32(_COMMANDER_POS_SCALE)
    cmd_team = agents.team[:, controlled_agent : controlled_agent + 1]
    is_teammate = agents.active_mask & (agents.team == cmd_team) & (agents.team != TEAM_NONE)
    live_teammate = is_teammate & agents.alive
    ctrl_mask = is_teammate if controlled_mask is None else (controlled_mask & is_teammate)

    is_enemy = agents.active_mask & (agents.team != cmd_team) & (agents.team != TEAM_NONE)
    live_enemy = is_enemy & agents.alive
    # Sight matrix filtered strictly to living teammates seeing living enemies.
    vis_pair = state.perception.sight_matrix & live_teammate[:, :, None] & live_enemy[:, None, :]
    teammate_vis_count = jnp.sum(vis_pair.astype(jnp.float32), axis=-1) / jnp.float32(max(num_agents, 1))

    max_area_idx = int(tables.area_centers.shape[-2]) - 1 if tables is not None else 63
    area_denom = jnp.float32(max(max_area_idx, 1))
    area_norm = jnp.clip(agents.area_idx.astype(jnp.float32), jnp.float32(0.0), area_denom) / area_denom
    teammate_feats = jnp.stack(
        [
            agents.pos[..., 0].astype(jnp.float32) / pos_scale,
            agents.pos[..., 1].astype(jnp.float32) / pos_scale,
            agents.pos[..., 2].astype(jnp.float32) / pos_scale,
            area_norm,
            jnp.clip(agents.health.astype(jnp.float32) / jnp.float32(100.0), jnp.float32(0.0), jnp.float32(1.0)),
            agents.alive.astype(jnp.float32),
            ctrl_mask.astype(jnp.float32),
            teammate_vis_count,
        ],
        axis=-1,
    )
    teammate_block = jnp.where(is_teammate[..., None], teammate_feats, jnp.float32(0.0)).reshape(batch_size, -1)

    # Team centroid from living teammates (falls back to all active teammates if none alive).
    live_tm_f = live_teammate.astype(jnp.float32)
    live_tm_count = jnp.sum(live_tm_f, axis=-1)
    any_tm_f = is_teammate.astype(jnp.float32)
    any_tm_count = jnp.maximum(jnp.sum(any_tm_f, axis=-1), jnp.float32(1.0))
    use_live = live_tm_count > jnp.float32(0.0)
    cent_weights = jnp.where(use_live[:, None], live_tm_f, any_tm_f)
    cent_denom = jnp.where(use_live, live_tm_count, any_tm_count)
    team_centroid = jnp.sum(agents.pos.astype(jnp.float32) * cent_weights[..., None], axis=1) / cent_denom[:, None]

    # Reported enemies: ONLY enemies currently visible to at least one living teammate.
    reported_enemy = jnp.any(vis_pair, axis=1)  # bool[B, A]
    rep_f = reported_enemy.astype(jnp.float32)
    rep_count = jnp.sum(rep_f, axis=-1)
    has_rep = rep_count > jnp.float32(0.0)
    rep_denom = jnp.maximum(rep_count, jnp.float32(1.0))
    rep_mean_pos = jnp.where(
        has_rep[:, None],
        jnp.sum(agents.pos.astype(jnp.float32) * rep_f[..., None], axis=1) / rep_denom[:, None],
        jnp.zeros((batch_size, 3), dtype=jnp.float32),
    )
    enemy_dists = jnp.linalg.norm(agents.pos.astype(jnp.float32) - team_centroid[:, None, :], axis=-1)
    min_rep_dist = jnp.where(
        has_rep,
        jnp.min(jnp.where(reported_enemy, enemy_dists, jnp.float32(jnp.inf)), axis=-1),
        jnp.float32(0.0),
    )
    enemy_summary = jnp.stack(
        [
            rep_count / jnp.float32(max(num_agents, 1)),
            has_rep.astype(jnp.float32),
            rep_mean_pos[:, 0] / pos_scale,
            rep_mean_pos[:, 1] / pos_scale,
            rep_mean_pos[:, 2] / pos_scale,
            min_rep_dist / pos_scale,
        ],
        axis=-1,
    )
    global_summary = _commander_global_summary(
        state,
        cmd_team=cmd_team,
        ctrl_mask=ctrl_mask,
        live_tm_count=live_tm_count,
        any_tm_count=any_tm_count,
        team_centroid=team_centroid,
        max_ticks=max_ticks,
        attacking_team=attacking_team,
        tables=tables,
        round_time_ticks=round_time_ticks,
        counterattack_duration_ticks=counterattack_duration_ticks,
    )
    combined = jnp.concatenate([teammate_block, enemy_summary, global_summary], axis=-1)
    return jnp.nan_to_num(combined, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


def extract_commander_obs(
    full_obs: jax.Array,
    state: SimState,
    *,
    controlled_agent: int,
    controlled_mask: jax.Array | None,
    include_pickup_obs: bool = False,
    include_gear_obs: bool = False,
    team_commander: bool = False,
    max_ticks: int | jax.Array = 1,
    attacking_team: int = TEAM_SECURITY,
    tables: SimStaticTables | None = None,
    round_time_ticks: int | None = None,
    counterattack_duration_ticks: int | None = None,
) -> jax.Array:
    """Extract commander observation, supporting both flat-bot and team-commander views."""
    if team_commander:
        return _build_team_commander_obs(
            state,
            controlled_agent=controlled_agent,
            controlled_mask=controlled_mask,
            max_ticks=max_ticks,
            attacking_team=attacking_team,
            tables=tables,
            round_time_ticks=round_time_ticks,
            counterattack_duration_ticks=counterattack_duration_ticks,
        )
    base_agent_obs = full_obs if full_obs.ndim == 2 else full_obs[:, controlled_agent, :]
    parts = [base_agent_obs]
    if controlled_mask is not None:
        parts.append(_build_teammate_obs(state, controlled_agent, controlled_mask))
    if include_pickup_obs:
        parts.append(_build_pickup_order_obs(state, controlled_agent))
    if include_gear_obs:
        parts.append(_build_gear_obs(state, controlled_agent))
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


_extract_commander_obs = extract_commander_obs
