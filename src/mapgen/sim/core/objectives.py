"""Pure-JAX checkpoint objective rules, respawns, counterattack, and resupply.

Implements capture zone progress (scaled by attacker count, stalled when contested,
optionally decaying when empty), cache destruction, stage advancement with dead-player
respawns and living-attacker half-missing-health healing, counterattack countdown,
attacker-elimination defender wins (dead defenders never end the round), time-limit
timeouts, and resupply refresh in each team's resupply zone.

``ObjectiveState.counter_ticks`` acts as the counterattack timer when
``counterattack`` is True, and as the per-objective round clock countdown when
``counterattack`` is False (a value of 0 disables timeout for lanes initialized
without a clock).

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_sim_step import cuda_objectives_core_step
from mapgen.sim.core._movement_constants import DEFAULT_LOADOUT_WEIGHT, STAND_EYE_HEIGHT
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.explosives import (
    DEFAULT_UNDERBARREL_AMMO,
    ORD_INCENDIARY,
    sample_kit_frag_stock,
    squad_incendiary_impact_detonate,
    squad_ordnance_kits,
)
from mapgen.sim.core.state import (
    DEFAULT_FRAG_STOCK,
    NO_INDEX,
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    STANCE_STAND,
    TEAM_NONE,
    TEAM_SECURITY,
    AgentState,
    ObjectiveState,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    init_spare_mags,
    select_stage_spawn_slots,
    snap_pos_to_floor_z,
    valid_mask,
)
from mapgen.sim.stamina import stamina_max

# Reload code for resetting active reload state on respawn.
_RELOAD_NONE: Final = 0
# Default checkpoint zone radius (world units) when zones omit explicit radii.
DEFAULT_ZONE_RADIUS: Final = 160.0
# Default checkpoint resupply delay (seconds) between refills after grace refills expire.
DEFAULT_RESUPPLY_DELAY: Final = 15.0
# Default checkpoint maximum resupply delay (seconds).
DEFAULT_RESUPPLY_DELAY_MAX: Final = 15.0
# Default checkpoint per-resupply delay penalty (seconds).
DEFAULT_RESUPPLY_DELAY_PENALTY: Final = 0.0
# Number of quick grace refills allowed early in a life.
DEFAULT_RESUPPLY_GRACE_COUNT: Final = 4
# Short delay (seconds) between quick grace refills early in a life.
DEFAULT_RESUPPLY_GRACE_DELAY: Final = 0.5
# Life-age window (seconds) for quick grace refills after leaving the spawn/resupply zone.
DEFAULT_RESUPPLY_GRACE_WINDOW: Final = 15.0
# Life-age window (seconds) for quick grace refills while remaining in the spawn/resupply zone.
DEFAULT_RESUPPLY_GRACE_INITIAL_WINDOW: Final = 30.0
# Minimum life age (seconds) before a resupply restores health.
DEFAULT_RESUPPLY_HEALTH_MIN_AGE: Final = 60.0
DEFAULT_INITIAL_CACHE_HEALTH: Final = 200.0
# Float32 tolerance for exact tick multiples against cooldown and life-age thresholds.
_TIMER_EPS: Final = 1e-5


@dataclass(frozen=True, slots=True)
class ObjectiveRules:
    """Static compile-time checkpoint rule parameters."""

    num_stages: int = 1
    stage_is_cache: tuple[bool, ...] = ()
    attacking_team: int = TEAM_SECURITY
    capture_time: float = 30.0
    speedup_rate: float = 0.25
    speedup_max: int = 5
    defender_clear_speedup: float = 2.0
    empty_decay_rate: float = 0.0
    counterattack_disable: bool = True
    counterattack_duration_ticks: int = 650
    round_time_ticks: int = 9000
    initial_cache_health: float = DEFAULT_INITIAL_CACHE_HEALTH
    default_zone_radius: float = DEFAULT_ZONE_RADIUS
    capture_respawns: bool = True
    resupply_clip: int = 30
    resupply_reserve: int = 120
    resupply_frag_stock: int = DEFAULT_FRAG_STOCK
    attacker_frag_stock_max: int = 0
    resupply_heal: bool = True
    resupply_delay: float = DEFAULT_RESUPPLY_DELAY
    resupply_delay_max: float = DEFAULT_RESUPPLY_DELAY_MAX
    resupply_delay_penalty: float = DEFAULT_RESUPPLY_DELAY_PENALTY
    resupply_grace_count: int = DEFAULT_RESUPPLY_GRACE_COUNT
    resupply_grace_delay: float = DEFAULT_RESUPPLY_GRACE_DELAY
    resupply_grace_window: float = DEFAULT_RESUPPLY_GRACE_WINDOW
    resupply_grace_initial_window: float = DEFAULT_RESUPPLY_GRACE_INITIAL_WINDOW
    resupply_health_min_age: float = DEFAULT_RESUPPLY_HEALTH_MIN_AGE

    def __post_init__(self) -> None:
        if self.num_stages < 1:
            raise ValueError(f"ObjectiveRules.num_stages must be >= 1, got {self.num_stages}")
        if self.capture_time <= 0.0:
            raise ValueError(f"ObjectiveRules.capture_time must be > 0, got {self.capture_time}")
        if self.resupply_delay < 0.0:
            raise ValueError(f"ObjectiveRules.resupply_delay must be >= 0, got {self.resupply_delay}")
        if self.resupply_delay_max < 0.0:
            raise ValueError(f"ObjectiveRules.resupply_delay_max must be >= 0, got {self.resupply_delay_max}")
        if self.resupply_delay_penalty < 0.0:
            raise ValueError(f"ObjectiveRules.resupply_delay_penalty must be >= 0, got {self.resupply_delay_penalty}")
        if self.resupply_grace_count < 0:
            raise ValueError(f"ObjectiveRules.resupply_grace_count must be >= 0, got {self.resupply_grace_count}")
        if self.resupply_grace_delay < 0.0:
            raise ValueError(f"ObjectiveRules.resupply_grace_delay must be >= 0, got {self.resupply_grace_delay}")
        if self.attacker_frag_stock_max < 0:
            raise ValueError(f"ObjectiveRules.attacker_frag_stock_max must be >= 0, got {self.attacker_frag_stock_max}")
        if self.resupply_grace_window < 0.0:
            raise ValueError(f"ObjectiveRules.resupply_grace_window must be >= 0, got {self.resupply_grace_window}")
        if self.resupply_grace_initial_window < 0.0:
            raise ValueError(
                f"ObjectiveRules.resupply_grace_initial_window must be >= 0, got {self.resupply_grace_initial_window}"
            )
        if self.resupply_health_min_age < 0.0:
            raise ValueError(f"ObjectiveRules.resupply_health_min_age must be >= 0, got {self.resupply_health_min_age}")


class ObjectiveStepOut(NamedTuple):
    """Outputs produced by ``step_objectives`` for one tick."""

    agents: AgentState
    objectives: ObjectiveState
    stage_captured: jax.Array  # bool[B]
    round_over: jax.Array  # bool[B]
    perception: PerceptionState | None = None


def active_num_stages(tables: SimStaticTables, rules: ObjectiveRules) -> int | jax.Array:
    """Return valid stage count per map/lane, ignoring zero-radius padded ``objective_zones`` rows."""
    zones = tables.objective_zones
    if zones is None:
        return rules.num_stages
    total_stages = int(zones.shape[1] if zones.ndim == 3 else zones.shape[0])
    if int(zones.shape[-1]) >= 4:
        valid = zones[..., 3] > jnp.float32(0.0)
        count = jnp.sum(valid.astype(jnp.int32), axis=-1)
        return jnp.where(jnp.any(valid, axis=-1), count, jnp.int32(total_stages))
    return total_stages


def _extract_active_zone(
    tables: SimStaticTables,
    stage_idx: jax.Array,
    batch_size: int,
    rules: ObjectiveRules,
) -> tuple[jax.Array, jax.Array, jax.Array, int]:
    """Extract active objective ``(center[B, 3], radius[B], is_cache[B], num_stages)``."""
    zones = tables.objective_zones
    if zones is None:
        center = jnp.zeros((batch_size, 3), dtype=jnp.float32)
        radius = jnp.full((batch_size,), rules.default_zone_radius, dtype=jnp.float32)
        num_stages = rules.num_stages
        cache_flags = _cache_flags_array(num_stages, rules)
        return center, radius, cache_flags[jnp.clip(stage_idx, 0, num_stages - 1)], num_stages

    # Accept unbatched [S, C] or batched [B, S, C] where C >= 3 (optional radius, is_cache).
    is_batched = zones.ndim == 3
    num_stages = int(zones.shape[1] if is_batched else zones.shape[0])
    safe_idx = jnp.clip(stage_idx, 0, num_stages - 1)
    if is_batched:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        row = zones[b_idx, safe_idx]  # [B, C]
    else:
        row = zones[safe_idx]  # [B, C]

    cols = int(row.shape[-1])
    center = row[:, :3].astype(jnp.float32)
    radius = (
        row[:, 3].astype(jnp.float32)
        if cols >= 4
        else jnp.full((batch_size,), rules.default_zone_radius, dtype=jnp.float32)
    )
    is_cache = row[:, 4] > jnp.float32(0.5) if cols >= 5 else _cache_flags_array(num_stages, rules)[safe_idx]
    return center, radius, is_cache, num_stages


def _cache_flags_array(num_stages: int, rules: ObjectiveRules) -> jax.Array:
    """Build ``bool[num_stages]`` cache flags from ``rules.stage_is_cache``."""
    if not rules.stage_is_cache:
        return jnp.zeros((num_stages,), dtype=jnp.bool_)
    padded = list(rules.stage_is_cache[:num_stages]) + [False] * max(0, num_stages - len(rules.stage_is_cache))
    return jnp.asarray(padded, dtype=jnp.bool_)


def counterattack_defender_spawn_stage(stage: jax.Array, num_stages: int) -> jax.Array:
    """Return the defender spawn stage during a counterattack on ``stage``.

    Ordinary counterattacks advance defender spawns to ``stage + 1``. On the final
    objective (``stage + 1 >= num_stages``), defender spawns regress two stages back
    to ``max(stage - 2, 0)``, matching ``CINSRules::RegressSpawns(point - 2)``.
    """
    max_idx = max(int(num_stages) - 1, 0)
    stage_i32 = stage.astype(jnp.int32)
    is_last = (stage_i32 + jnp.int32(1)) >= jnp.int32(num_stages)
    normal_stage = jnp.clip(stage_i32 + jnp.int32(1), 0, max_idx)
    regressed_stage = jnp.clip(stage_i32 - jnp.int32(2), 0, max_idx)
    return jnp.where(is_last, regressed_stage, normal_stage).astype(jnp.int32)


def _extract_spawn_centers(
    tables: SimStaticTables,
    stage_idx: jax.Array,
    batch_size: int,
    num_stages: int,
) -> tuple[jax.Array, jax.Array] | None:
    """Return ``(attacker_spawn[B, 3], defender_spawn[B, 3])`` if available."""
    spawns = tables.spawn_zones
    if spawns is None:
        return None
    limit = int(spawns.shape[-3]) - 1 if spawns.ndim >= 3 else num_stages - 1
    safe_idx = jnp.clip(stage_idx, 0, limit)
    if spawns.ndim == 4:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        pair = spawns[b_idx, safe_idx]  # [B, 2, 3]
        return pair[:, 0, :3].astype(jnp.float32), pair[:, 1, :3].astype(jnp.float32)
    if spawns.ndim == 3:
        pair = spawns[safe_idx]  # [B, 2, 3]
        return pair[:, 0, :3].astype(jnp.float32), pair[:, 1, :3].astype(jnp.float32)
    return None


def _weapon_reload_meta(
    agents: AgentState,
    tables: SimStaticTables,
    fallback_clip: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(clip_cap[B, A], is_single_round[B, A], base_spread[B, A])`` for resupply and respawn."""
    fallback = jnp.full_like(agents.weapon.ammo_in_clip, jnp.int16(fallback_clip))
    no_single = jnp.zeros_like(agents.alive, dtype=jnp.bool_)
    default_spread = jnp.full_like(agents.weapon.spread, default_ballistics_tables().spread_hip[0], dtype=jnp.float32)
    if not isinstance(tables.weapon_tables, BallisticsTables):
        return fallback, no_single, default_spread
    wt = tables.weapon_tables
    num_weapons = int(wt.clip_size.shape[0])
    has_weapon = agents.weapon.weapon_id >= 0
    wid = jnp.clip(agents.weapon.weapon_id, 0, num_weapons - 1)
    clip_cap = jnp.where(has_weapon, wt.clip_size[wid].astype(jnp.int16), fallback)
    is_single = (
        no_single if wt.single_round is None else jnp.where(has_weapon, wt.single_round[wid].astype(jnp.bool_), False)
    )
    base_spread = jnp.where(has_weapon, wt.spread_hip[wid].astype(jnp.float32), default_spread)
    return clip_cap, is_single, base_spread


def _nearest_area_indices(pos: jax.Array, current_area: jax.Array, tables: SimStaticTables) -> jax.Array:
    """Assign each position its nearest valid nav area index, preserving ``current_area`` if none exist."""
    centers = tables.area_centers.astype(jnp.float32)
    pos_f = pos.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    area_valid = valid_mask(tables.num_areas, area_cap)
    c_sq = jnp.sum(centers * centers, axis=-1)
    if centers.ndim == 2:
        dot = jnp.einsum("bai,ni->ban", pos_f, centers, precision=jax.lax.Precision.HIGHEST)
        d2_rel = c_sq[None, None, :] - jnp.float32(2.0) * dot
        mask = area_valid[None, None, :]
    else:
        dot = jnp.einsum("bai,bni->ban", pos_f, centers, precision=jax.lax.Precision.HIGHEST)
        d2_rel = c_sq[:, None, :] - jnp.float32(2.0) * dot
        mask = area_valid[:, None, :]
    masked_d2 = jnp.where(mask, d2_rel, jnp.float32(jnp.inf))
    has_any = jnp.any(mask, axis=-1)
    return jnp.where(has_any, jnp.argmin(masked_d2, axis=-1).astype(jnp.int32), current_area).astype(jnp.int32)


def _apply_resupply_refill(
    cur_agents: AgentState,
    tables: SimStaticTables,
    rules: ObjectiveRules,
    *,
    do_resupply: jax.Array,
    clip_cap: jax.Array,
    is_single_round: jax.Array,
    can_heal: jax.Array,
    life_age: jax.Array,
    resupply_cd: jax.Array,
    left_resupply_zone: jax.Array,
) -> AgentState:
    """Apply ammo, ordnance, health, and cooldown updates for agents triggering resupply."""
    new_clip = jnp.where(
        do_resupply,
        jnp.maximum(cur_agents.weapon.ammo_in_clip, clip_cap),
        cur_agents.weapon.ammo_in_clip,
    )
    raw_reserve = jnp.where(
        do_resupply,
        jnp.maximum(cur_agents.weapon.ammo_reserve, jnp.int16(rules.resupply_reserve)),
        cur_agents.weapon.ammo_reserve,
    )
    fresh_spares = init_spare_mags(
        raw_reserve,
        clip_cap,
        max_mags=cur_agents.weapon.spare_mags.shape[-1],
    )
    new_spare_mags = jnp.where(
        (do_resupply & ~is_single_round)[..., None],
        fresh_spares,
        cur_agents.weapon.spare_mags,
    )
    new_reserve = jnp.where(
        do_resupply & ~is_single_round,
        jnp.sum(new_spare_mags.astype(jnp.int32), axis=-1).astype(jnp.int16),
        raw_reserve,
    )
    new_health = jnp.where(do_resupply & can_heal, jnp.float32(FULL_HEALTH), cur_agents.health)
    new_frag_stock = jnp.where(
        do_resupply,
        jnp.maximum(cur_agents.frag_stock, jnp.int16(rules.resupply_frag_stock)),
        cur_agents.frag_stock,
    ).astype(jnp.int16)
    kit_ord_stock, _, _ = squad_ordnance_kits(
        None,
        new_frag_stock,
        cur_agents.team,
        tables,
        attacking_team=rules.attacking_team,
        existing_ub_kind=cur_agents.weapon.underbarrel_kind,
    )
    new_ord_stock = jnp.where(
        do_resupply[..., None],
        jnp.maximum(cur_agents.ordnance_stock, kit_ord_stock),
        cur_agents.ordnance_stock,
    ).astype(jnp.int16)
    new_inc_impact = jnp.where(
        do_resupply
        & (cur_agents.ordnance_stock[..., ORD_INCENDIARY] <= jnp.int16(0))
        & (kit_ord_stock[..., ORD_INCENDIARY] > jnp.int16(0)),
        squad_incendiary_impact_detonate(cur_agents.team, attacking_team=rules.attacking_team),
        cur_agents.incendiary_impact_detonate,
    )
    new_ub_ammo = jnp.where(
        do_resupply & (cur_agents.weapon.underbarrel_kind > jnp.int8(0)),
        jnp.maximum(cur_agents.weapon.underbarrel_ammo, jnp.int16(DEFAULT_UNDERBARREL_AMMO)),
        cur_agents.weapon.underbarrel_ammo,
    ).astype(jnp.int16)

    new_count = jnp.where(
        do_resupply,
        (cur_agents.resupply_count.astype(jnp.int32) + jnp.int32(1)).astype(jnp.int16),
        cur_agents.resupply_count,
    )
    in_grace_window = (life_age < jnp.float32(rules.resupply_grace_window)) | (
        (~left_resupply_zone) & (life_age <= jnp.float32(rules.resupply_grace_initial_window))
    )
    use_grace = (new_count.astype(jnp.int32) < jnp.int32(rules.resupply_grace_count)) & in_grace_window
    eff_max_delay = jnp.float32(max(rules.resupply_delay, rules.resupply_delay_max))
    slow_delay = jnp.minimum(
        jnp.float32(rules.resupply_delay) + jnp.float32(rules.resupply_delay_penalty) * new_count.astype(jnp.float32),
        eff_max_delay,
    )
    quick_delay = jnp.minimum(jnp.float32(rules.resupply_grace_delay), slow_delay)
    next_delay = jnp.where(use_grace, quick_delay, slow_delay)
    new_cooldown = jnp.where(do_resupply, next_delay, resupply_cd).astype(jnp.float32)

    return cur_agents._replace(
        health=new_health,
        weapon=cur_agents.weapon._replace(
            ammo_in_clip=new_clip,
            ammo_reserve=new_reserve,
            spare_mags=new_spare_mags,
            underbarrel_ammo=new_ub_ammo,
        ),
        frag_stock=new_frag_stock,
        ordnance_stock=new_ord_stock,
        incendiary_impact_detonate=new_inc_impact,
        resupply_cooldown=new_cooldown,
        resupply_count=new_count,
    )


def _apply_resupply(
    agents: AgentState,
    tables: SimStaticTables,
    rules: ObjectiveRules,
    *,
    dt: jax.Array,
    respawned: jax.Array,
) -> AgentState:
    """Advance life/resupply timers and refresh ammo (and eligible health) in own resupply zone."""
    live_existing = agents.active_mask & agents.alive & ~respawned
    life_age = jnp.where(live_existing, agents.life_age + dt, agents.life_age).astype(jnp.float32)
    raw_cd = jnp.where(
        live_existing,
        jnp.maximum(agents.resupply_cooldown - dt, jnp.float32(0.0)),
        agents.resupply_cooldown,
    )
    resupply_cd = jnp.where(raw_cd <= jnp.float32(_TIMER_EPS), jnp.float32(0.0), raw_cd).astype(jnp.float32)

    zones = tables.resupply_zones
    if zones is None:
        return agents._replace(life_age=life_age, resupply_cooldown=resupply_cd)

    batch_size = agents.alive.shape[0]
    if zones.ndim == 3:
        att_zone = zones[:, 0, :]  # [B, 4]
        def_zone = zones[:, 1, :]  # [B, 4]
    else:
        att_zone = jnp.broadcast_to(zones[0, :][None, :], (batch_size, zones.shape[-1]))
        def_zone = jnp.broadcast_to(zones[1, :][None, :], (batch_size, zones.shape[-1]))

    default_r = jnp.full((batch_size,), rules.default_zone_radius, dtype=jnp.float32)
    att_r = att_zone[:, 3] if zones.shape[-1] >= 4 else default_r
    def_r = def_zone[:, 3] if zones.shape[-1] >= 4 else default_r

    is_att = agents.team == rules.attacking_team
    own_center = jnp.where(is_att[..., None], att_zone[:, None, :3], def_zone[:, None, :3])
    own_radius = jnp.where(is_att, att_r[:, None], def_r[:, None])

    dist = jnp.linalg.norm(agents.pos - own_center, axis=-1)
    live_team = agents.active_mask & agents.alive & (agents.team != TEAM_NONE)
    in_own_resupply = live_team & (dist <= own_radius)
    left_resupply_zone = agents.left_resupply_zone | (live_team & ~in_own_resupply)

    clip_cap, is_single_round, _ = _weapon_reload_meta(agents, tables, rules.resupply_clip)
    target_spares = init_spare_mags(
        jnp.full_like(agents.weapon.ammo_reserve, jnp.int16(rules.resupply_reserve)),
        clip_cap,
        max_mags=agents.weapon.spare_mags.shape[-1],
    )
    target_reserve = jnp.where(
        is_single_round,
        jnp.int16(rules.resupply_reserve),
        jnp.sum(target_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
    )

    can_heal = jnp.bool_(rules.resupply_heal) & (
        (life_age + jnp.float32(_TIMER_EPS)) >= jnp.float32(rules.resupply_health_min_age)
    )
    needs_resupply = (
        (agents.weapon.ammo_in_clip < clip_cap)
        | (agents.weapon.ammo_reserve < target_reserve)
        | (agents.frag_stock < jnp.int16(rules.resupply_frag_stock))
        | (can_heal & (agents.health < jnp.float32(FULL_HEALTH)))
    )
    do_resupply = in_own_resupply & (resupply_cd <= jnp.float32(0.0)) & needs_resupply
    base_agents = agents._replace(
        life_age=life_age,
        resupply_cooldown=resupply_cd,
        left_resupply_zone=left_resupply_zone,
    )
    return jax.lax.cond(
        jnp.any(do_resupply),
        lambda cur_agents: _apply_resupply_refill(
            cur_agents,
            tables,
            rules,
            do_resupply=do_resupply,
            clip_cap=clip_cap,
            is_single_round=is_single_round,
            can_heal=can_heal,
            life_age=life_age,
            resupply_cd=resupply_cd,
            left_resupply_zone=left_resupply_zone,
        ),
        lambda cur_agents: cur_agents,
        base_agents,
    )


def _respawn_other_slot_ammo(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    do_respawn: jax.Array,
    resupply_clip: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Reset inactive-slot clip, reserve, and spare magazines on respawn."""
    has_other = agents.weapon.other_slot_weapon_id >= jnp.int32(0)
    if isinstance(tables.weapon_tables, BallisticsTables):
        wt_other = tables.weapon_tables
        other_wid = jnp.clip(agents.weapon.other_slot_weapon_id, 0, int(wt_other.clip_size.shape[0]) - 1)
        other_clip_cap = wt_other.clip_size[other_wid].astype(jnp.int16)
        other_is_single = (
            jnp.zeros_like(has_other, dtype=jnp.bool_)
            if wt_other.single_round is None
            else wt_other.single_round[other_wid].astype(jnp.bool_)
        )
    else:
        other_clip_cap = jnp.full_like(agents.weapon.other_slot_clip, jnp.int16(resupply_clip))
        other_is_single = jnp.zeros_like(has_other, dtype=jnp.bool_)
    respawn_other_clip = jnp.where(do_respawn & has_other, other_clip_cap, agents.weapon.other_slot_clip)
    raw_other_reserve = (other_clip_cap.astype(jnp.int32) * jnp.int32(2)).astype(jnp.int16)
    fresh_other_spares = init_spare_mags(
        raw_other_reserve,
        other_clip_cap,
        max_mags=agents.weapon.other_slot_spare_mags.shape[-1],
    )
    respawn_other_spares = jnp.where(
        (do_respawn & has_other & ~other_is_single)[..., None],
        fresh_other_spares,
        jnp.where(
            (do_respawn & (~has_other | other_is_single))[..., None],
            jnp.zeros_like(agents.weapon.other_slot_spare_mags),
            agents.weapon.other_slot_spare_mags,
        ),
    )
    respawn_other_reserve = jnp.where(
        do_respawn & has_other,
        jnp.where(
            other_is_single,
            raw_other_reserve,
            jnp.sum(respawn_other_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
        ),
        jnp.where(do_respawn, jnp.int16(0), agents.weapon.other_slot_reserve),
    )
    return respawn_other_clip, respawn_other_reserve, respawn_other_spares


def _respawn_primary_slot(
    agents: AgentState,
    do_respawn: jax.Array,
    tables: SimStaticTables,
    resupply_clip: int,
) -> tuple[AgentState, jax.Array, jax.Array, jax.Array]:
    """Return agents restored to slot 0 (primary weapon in hand) on respawn plus reload metadata."""
    swap_to_primary = (
        do_respawn & (agents.weapon.slot == jnp.int8(1)) & (agents.weapon.other_slot_weapon_id >= jnp.int32(0))
    )
    respawn_slot = jnp.where(do_respawn, jnp.int8(0), agents.weapon.slot).astype(jnp.int8)
    respawn_wid = jnp.where(swap_to_primary, agents.weapon.other_slot_weapon_id, agents.weapon.weapon_id).astype(
        jnp.int32
    )
    respawn_other_wid = jnp.where(swap_to_primary, agents.weapon.weapon_id, agents.weapon.other_slot_weapon_id).astype(
        jnp.int32
    )
    agents_for_refill = agents._replace(
        weapon=agents.weapon._replace(
            slot=respawn_slot,
            weapon_id=respawn_wid,
            other_slot_weapon_id=respawn_other_wid,
        )
    )
    clip_cap, is_single_round, base_spread = _weapon_reload_meta(agents_for_refill, tables, resupply_clip)
    return agents_for_refill, clip_cap, is_single_round, base_spread


def _apply_capture_heal_and_respawn(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    is_attacker: jax.Array,
    att_alive: jax.Array,
    heal_event: jax.Array,
    advance_stage: jax.Array,
    new_stage: jax.Array,
    num_stages: int,
    rules: ObjectiveRules,
    key: jax.Array | None = None,
) -> tuple[AgentState, jax.Array]:
    """Heal living attackers by half missing health and respawn dead agents on stage advance."""
    heal_amount = jnp.floor(jnp.maximum(jnp.float32(FULL_HEALTH) - agents.health, jnp.float32(0.0)) * jnp.float32(0.5))
    healed_hp = jnp.where(
        heal_event[:, None] & att_alive,
        jnp.minimum(agents.health + heal_amount, jnp.float32(FULL_HEALTH)),
        agents.health,
    )
    do_respawn = (
        advance_stage[:, None] & agents.active_mask & ~agents.alive
        if rules.capture_respawns
        else jnp.zeros_like(agents.alive)
    )
    respawn_hp = jnp.where(do_respawn, jnp.float32(FULL_HEALTH), healed_hp)
    respawn_alive = agents.alive | do_respawn
    respawn_vel = jnp.where(do_respawn[..., None], jnp.float32(0.0), agents.vel)
    respawn_stance = jnp.where(do_respawn, jnp.int8(STANCE_STAND), agents.stance).astype(jnp.int8)
    full_stamina = jnp.where(
        agents.motor.stamina_max > jnp.float32(0.0),
        agents.motor.stamina_max,
        jnp.float32(stamina_max(DEFAULT_LOADOUT_WEIGHT)),
    )
    respawn_stamina = jnp.where(do_respawn, full_stamina, agents.stamina).astype(jnp.float32)
    respawn_on_ground, respawn_on_ladder = (
        jnp.where(do_respawn, jnp.bool_(True), agents.on_ground),
        jnp.where(do_respawn, jnp.bool_(False), agents.on_ladder),
    )

    agents_for_refill, clip_cap, is_single_round, base_spread = _respawn_primary_slot(
        agents, do_respawn, tables, rules.resupply_clip
    )
    respawn_clip = jnp.where(do_respawn, clip_cap, agents.weapon.ammo_in_clip)
    raw_respawn_reserve = jnp.where(do_respawn, jnp.int16(rules.resupply_reserve), agents.weapon.ammo_reserve)
    fresh_respawn_spares = init_spare_mags(
        raw_respawn_reserve,
        clip_cap,
        max_mags=agents.weapon.spare_mags.shape[-1],
    )
    respawn_spares = jnp.where(
        (do_respawn & ~is_single_round)[..., None],
        fresh_respawn_spares,
        jnp.where(
            (do_respawn & is_single_round)[..., None],
            jnp.zeros_like(agents.weapon.spare_mags),
            agents.weapon.spare_mags,
        ),
    )
    respawn_reserve = jnp.where(
        do_respawn & ~is_single_round,
        jnp.sum(respawn_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
        raw_respawn_reserve,
    )
    respawn_other_clip, respawn_other_reserve, respawn_other_spares = _respawn_other_slot_ammo(
        agents_for_refill,
        tables,
        do_respawn=do_respawn,
        resupply_clip=rules.resupply_clip,
    )
    respawn_weapon = agents.weapon._replace(
        slot=agents_for_refill.weapon.slot,
        weapon_id=agents_for_refill.weapon.weapon_id,
        other_slot_weapon_id=agents_for_refill.weapon.other_slot_weapon_id,
        ammo_in_clip=respawn_clip,
        ammo_reserve=respawn_reserve,
        spare_mags=respawn_spares,
        other_slot_clip=respawn_other_clip,
        other_slot_reserve=respawn_other_reserve,
        other_slot_spare_mags=respawn_other_spares,
        ammo_estimate=jnp.where(do_respawn, respawn_clip.astype(jnp.float32), agents.weapon.ammo_estimate),
        fire_cooldown=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.fire_cooldown),
        reload_timer=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.reload_timer),
        reload_elapsed=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.reload_elapsed),
        reload_kind=jnp.where(do_respawn, jnp.int8(_RELOAD_NONE), agents.weapon.reload_kind),
        draw_timer=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.draw_timer),
        recoil_pitch=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.recoil_pitch),
        recoil_yaw=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.recoil_yaw),
        spread=jnp.where(do_respawn, base_spread, agents.weapon.spread),
        sights_up=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.sights_up),
        bipod_deployed=jnp.where(do_respawn, jnp.bool_(False), agents.weapon.bipod_deployed),
        bipod_timer=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.bipod_timer),
        mode_changing=jnp.where(do_respawn, jnp.bool_(False), agents.weapon.mode_changing),
        burst_queue=jnp.where(do_respawn, jnp.int8(0), agents.weapon.burst_queue),
        burst_count=jnp.where(do_respawn, jnp.int16(0), agents.weapon.burst_count),
        trigger_held=jnp.where(do_respawn, jnp.bool_(False), agents.weapon.trigger_held),
        load_stop=jnp.where(do_respawn, jnp.bool_(False), agents.weapon.load_stop),
        racked=jnp.where(do_respawn, jnp.bool_(True), agents.weapon.racked),
        other_slot_racked=jnp.where(do_respawn, jnp.bool_(False), agents.weapon.other_slot_racked),
        uncocked=jnp.where(do_respawn, jnp.bool_(False), agents.weapon.uncocked),
        other_slot_uncocked=jnp.where(do_respawn, jnp.bool_(False), agents.weapon.other_slot_uncocked),
        swing_timer=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.swing_timer),
        melee_cooldown=jnp.where(do_respawn, jnp.float32(0.0), agents.weapon.melee_cooldown),
        underbarrel_ammo=jnp.where(
            do_respawn & (agents.weapon.underbarrel_kind > jnp.int8(0)),
            jnp.int16(DEFAULT_UNDERBARREL_AMMO),
            agents.weapon.underbarrel_ammo,
        ).astype(jnp.int16),
    )

    m = agents.motor
    respawn_motor = m._replace(
        lean=jnp.where(do_respawn, jnp.float32(0.0), m.lean),
        lean_offsets=jnp.where(do_respawn[..., None], jnp.float32(0.0), m.lean_offsets),
        eye_height=jnp.where(do_respawn, jnp.float32(STAND_EYE_HEIGHT), m.eye_height),
        crouch_frac=jnp.where(do_respawn, jnp.float32(0.0), m.crouch_frac),
        stance_from=jnp.where(do_respawn, jnp.int8(STANCE_STAND), m.stance_from),
        stance_timer=jnp.where(do_respawn, jnp.float32(0.0), m.stance_timer),
        prone_cooldown=jnp.where(do_respawn, jnp.float32(0.0), m.prone_cooldown),
        crawl_time=jnp.where(do_respawn, jnp.float32(0.0), m.crawl_time),
        sprint_time=jnp.where(do_respawn, jnp.float32(0.0), m.sprint_time),
        slide_ticks=jnp.where(do_respawn, jnp.int16(0), m.slide_ticks),
        jump_cooldown=jnp.where(do_respawn, jnp.float32(0.0), m.jump_cooldown),
        jump_held=jnp.where(do_respawn, jnp.bool_(False), m.jump_held),
        airborne_jump=jnp.where(do_respawn, jnp.bool_(False), m.airborne_jump),
        fall_start_z=jnp.where(do_respawn, jnp.float32(jnp.nan), m.fall_start_z),
        viewpunch=jnp.where(do_respawn[..., None], jnp.float32(0.0), m.viewpunch),
        reaction_timer=jnp.where(do_respawn, jnp.float32(0.0), m.reaction_timer),
        aim_error=jnp.where(do_respawn[..., None], jnp.float32(0.0), m.aim_error),
        weapon_ready_timer=jnp.where(do_respawn, jnp.float32(0.0), m.weapon_ready_timer),
        wall_blocked=jnp.where(do_respawn, jnp.bool_(False), m.wall_blocked),
        wall_check_timer=jnp.where(do_respawn, jnp.float32(0.0), m.wall_check_timer),
    )

    slot_spawn = select_stage_spawn_slots(tables, new_stage.astype(jnp.int32), is_attacker)
    if slot_spawn is not None:
        snapped_spawn = snap_pos_to_floor_z(slot_spawn, tables)
        respawn_pos = jnp.where(do_respawn[..., None], snapped_spawn, agents.pos)
    else:
        spawn_centers = _extract_spawn_centers(tables, new_stage.astype(jnp.int32), agents.alive.shape[0], num_stages)
        if spawn_centers is not None:
            att_spawn, def_spawn = spawn_centers
            team_spawn = jnp.where(is_attacker[..., None], att_spawn[:, None, :], def_spawn[:, None, :])
            snapped_spawn = snap_pos_to_floor_z(team_spawn, tables)
            respawn_pos = jnp.where(do_respawn[..., None], snapped_spawn, agents.pos)
        else:
            respawn_pos = agents.pos
    recomputed_area = _nearest_area_indices(respawn_pos, agents.area_idx, tables)
    respawn_area = jnp.where(
        agents.active_mask,
        jnp.where(do_respawn, recomputed_area, agents.area_idx),
        jnp.int32(NO_INDEX),
    ).astype(jnp.int32)

    fresh_frag_stock = (
        sample_kit_frag_stock(
            key,
            agents.team,
            tables,
            attacking_team=rules.attacking_team,
            attacker_frag_stock_max=rules.attacker_frag_stock_max,
        )
        if key is not None
        else jnp.full_like(agents.frag_stock, jnp.int16(rules.resupply_frag_stock))
    )
    respawn_frag_stock = jnp.where(do_respawn, fresh_frag_stock, agents.frag_stock).astype(jnp.int16)
    kit_key = None if key is None else jax.random.fold_in(key, 1)
    fresh_ord_stock, _, _ = squad_ordnance_kits(
        kit_key,
        fresh_frag_stock,
        agents.team,
        tables,
        attacking_team=rules.attacking_team,
        existing_ub_kind=agents.weapon.underbarrel_kind,
    )
    respawn_ord_stock = jnp.where(do_respawn[..., None], fresh_ord_stock, agents.ordnance_stock).astype(jnp.int16)
    respawn_throw_busy = jnp.where(do_respawn, jnp.float32(0.0), agents.throw_busy_timer).astype(jnp.float32)
    respawn_cooking_kind = jnp.where(do_respawn, jnp.int8(0), agents.cooking_kind).astype(jnp.int8)
    respawn_cooking_hold = jnp.where(do_respawn, jnp.int16(0), agents.cooking_hold_ticks).astype(jnp.int16)
    respawn_cooking_underhand = jnp.where(do_respawn, jnp.bool_(False), agents.cooking_underhand)
    respawn_life_age = jnp.where(do_respawn, jnp.float32(0.0), agents.life_age).astype(jnp.float32)
    respawn_resupply_cd = jnp.where(do_respawn, jnp.float32(0.0), agents.resupply_cooldown).astype(jnp.float32)
    respawn_resupply_count = jnp.where(do_respawn, jnp.int16(0), agents.resupply_count).astype(jnp.int16)
    respawn_left_zone = jnp.where(do_respawn, jnp.bool_(False), agents.left_resupply_zone)

    updated = agents._replace(
        pos=respawn_pos,
        vel=respawn_vel,
        stance=respawn_stance,
        health=respawn_hp,
        alive=respawn_alive,
        stamina=respawn_stamina,
        on_ground=respawn_on_ground,
        on_ladder=respawn_on_ladder,
        area_idx=respawn_area,
        motor=respawn_motor,
        weapon=respawn_weapon,
        frag_stock=respawn_frag_stock,
        ordnance_stock=respawn_ord_stock,
        throw_busy_timer=respawn_throw_busy,
        cooking_kind=respawn_cooking_kind,
        cooking_hold_ticks=respawn_cooking_hold,
        cooking_underhand=respawn_cooking_underhand,
        incendiary_impact_detonate=jnp.where(
            do_respawn,
            squad_incendiary_impact_detonate(agents.team, attacking_team=rules.attacking_team),
            agents.incendiary_impact_detonate,
        ),
        life_age=respawn_life_age,
        resupply_cooldown=respawn_resupply_cd,
        resupply_count=respawn_resupply_count,
        left_resupply_zone=respawn_left_zone,
    )
    return updated, do_respawn


def _advance_capture_progress(
    objectives: ObjectiveState,
    *,
    att_in_zone: jax.Array,
    def_in_zone: jax.Array,
    ongoing: jax.Array,
    att_eliminated: jax.Array,
    is_cache: jax.Array,
    dt: jax.Array,
    rules: ObjectiveRules,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute updated ``(new_progress, zone_captured, in_ctr_phase)`` for all lanes."""
    contested = (att_in_zone > 0) & (def_in_zone > 0)
    cap_time = jnp.float32(rules.capture_time)
    rate_step = jnp.float32(rules.speedup_rate)
    rate_cap = jnp.int32(rules.speedup_max)
    att_bonus = jnp.float32(1.0) + rate_step * jnp.clip(att_in_zone - 1, 0, rate_cap).astype(jnp.float32)
    def_bonus = jnp.float32(rules.defender_clear_speedup) * (
        jnp.float32(1.0) + rate_step * jnp.clip(def_in_zone - 1, 0, rate_cap).astype(jnp.float32)
    )
    net_diff = att_in_zone - def_in_zone
    total_in_zone = jnp.maximum(att_in_zone + def_in_zone, jnp.int32(1)).astype(jnp.float32)
    contest_frac = jnp.abs(net_diff).astype(jnp.float32) / total_in_zone
    contest_rate = jnp.where(
        net_diff > 0,
        (att_bonus * contest_frac) / cap_time,
        jnp.where(net_diff < 0, -(def_bonus * contest_frac) / cap_time, jnp.float32(0.0)),
    )
    delta_rate = jnp.where(
        contested,
        contest_rate,
        jnp.where(
            att_in_zone > 0,
            att_bonus / cap_time,
            jnp.where(def_in_zone > 0, -def_bonus / cap_time, -jnp.float32(rules.empty_decay_rate) / cap_time),
        ),
    )

    in_cap_phase = ongoing & ~att_eliminated & ~is_cache & ~objectives.counterattack
    in_ctr_phase = ongoing & ~att_eliminated & objectives.counterattack
    cap_max = jnp.where(def_in_zone > 0, jnp.float32(0.999), jnp.float32(1.0))
    cap_prog_normal = jnp.clip(objectives.capture_progress + delta_rate * dt, jnp.float32(0.0), cap_max)
    ctr_delta = jnp.where(
        contested,
        jnp.where(def_in_zone > att_in_zone, -(def_bonus * contest_frac) / cap_time, jnp.float32(0.0)),
        jnp.where(def_in_zone > 0, -def_bonus / cap_time, jnp.float32(0.0)),
    )
    cap_prog_counter = jnp.clip(objectives.capture_progress + ctr_delta * dt, jnp.float32(0.0), jnp.float32(1.0))
    new_progress = jnp.where(
        in_cap_phase,
        cap_prog_normal,
        jnp.where(in_ctr_phase, cap_prog_counter, objectives.capture_progress),
    )
    zone_captured = in_cap_phase & (new_progress >= jnp.float32(1.0)) & (def_in_zone == 0)
    return new_progress, zone_captured, in_ctr_phase


def agents_in_objective_zone(
    agents: AgentState,
    stage: jax.Array,
    tables: SimStaticTables | None,
    *,
    zone_center: jax.Array,
    zone_radius: jax.Array,
    has_obj: jax.Array | None = None,
) -> jax.Array:
    """Return ``bool[B, A]`` indicating which agents are inside the active objective capture zone.

    Uses ``tables.objective_area_mask[stage, area_idx]`` when present and non-empty for the
    active stage (exact 3D nav-area membership from the stage's capture trigger volume), and
    falls back to the Euclidean sphere ``dist(pos, zone_center) <= zone_radius`` otherwise.
    """
    batch_size = int(agents.pos.shape[0])
    has_obj_b = jnp.ones((batch_size,), dtype=jnp.bool_) if has_obj is None else has_obj.astype(jnp.bool_)
    safe_center = jnp.where(has_obj_b[:, None], zone_center.astype(jnp.float32), jnp.float32(0.0))
    dist_to_obj = jnp.linalg.norm(agents.pos.astype(jnp.float32) - safe_center[:, None, :], axis=-1)
    sphere_in_zone = has_obj_b[:, None] & (dist_to_obj <= zone_radius.astype(jnp.float32)[:, None])

    if tables is None or tables.objective_area_mask is None or int(tables.objective_area_mask.shape[-2]) == 0:
        return sphere_in_zone

    mask_tbl = tables.objective_area_mask.astype(jnp.bool_)
    area_cap = int(mask_tbl.shape[-1])
    if area_cap == 0:
        return sphere_in_zone

    stage_i = stage.astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    if mask_tbl.ndim == 3:
        safe_stage = jnp.clip(stage_i, 0, int(mask_tbl.shape[1]) - 1)
        row_mask = mask_tbl[b_idx, safe_stage]
    else:
        safe_stage = jnp.clip(stage_i, 0, int(mask_tbl.shape[0]) - 1)
        row_mask = mask_tbl[safe_stage]

    has_stage_mask = jnp.any(row_mask, axis=-1)
    cur_area = agents.area_idx.astype(jnp.int32)
    area_valid = (cur_area >= 0) & (cur_area < area_cap)
    safe_area = jnp.clip(cur_area, 0, area_cap - 1)
    area_in_zone = has_obj_b[:, None] & area_valid & row_mask[b_idx[:, None], safe_area]
    return jnp.where(has_stage_mask[:, None], area_in_zone, sphere_in_zone)


def _reset_respawned_perception(
    perception: PerceptionState | None,
    respawned: jax.Array,
) -> PerceptionState | None:
    """Clear blind/deaf/suppression timers for agents that respawned on stage advance."""
    if perception is None:
        return None
    return perception._replace(
        blind_ticks=jnp.where(respawned, jnp.int16(0), perception.blind_ticks).astype(jnp.int16),
        deaf_ticks=jnp.where(respawned, jnp.int16(0), perception.deaf_ticks).astype(jnp.int16),
        suppression=jnp.where(respawned, jnp.float32(0.0), perception.suppression).astype(jnp.float32),
        suppression_hold_timer=jnp.where(
            respawned,
            jnp.float32(0.0),
            perception.suppression_hold_timer,
        ).astype(jnp.float32),
        deaf_hearing_scale=jnp.where(
            respawned,
            jnp.float32(0.0),
            perception.deaf_hearing_scale,
        ).astype(jnp.float32),
    )


def _step_objectives_cuda_ffi(  # noqa: PLR0917
    agents: AgentState,
    objectives: ObjectiveState,
    cache_damage: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    active_rules: ObjectiveRules,
    *,
    dt: jax.Array,
    key: jax.Array | None,
    perception: PerceptionState | None,
) -> ObjectiveStepOut:
    """Dispatch ``step_objectives`` core transition + resupply check to ``cuda_objectives_core_kernel``."""
    clip_cap, is_single_round, _ = _weapon_reload_meta(agents, tables, active_rules.resupply_clip)
    (
        new_objectives,
        stage_captured,
        advance_stage,
        heal_event,
        round_over,
        need_cap_lane,
        life_age,
        resupply_cd,
        left_resupply_zone,
        do_resupply,
        can_heal,
        num_stages,
    ) = cuda_objectives_core_step(
        agents,
        objectives,
        cache_damage,
        tables,
        config,
        active_rules,
        clip_cap=clip_cap,
        is_single_round=is_single_round,
    )
    is_attacker = agents.active_mask & (agents.team == active_rules.attacking_team)
    att_alive = is_attacker & agents.alive

    def _run_cap_and_resupply(
        operand: tuple[AgentState, PerceptionState | None],
    ) -> tuple[AgentState, PerceptionState | None]:
        cur_agents, cur_perc = operand
        next_agents, did_respawn = _apply_capture_heal_and_respawn(
            cur_agents,
            tables,
            is_attacker=is_attacker,
            att_alive=att_alive,
            heal_event=heal_event,
            advance_stage=advance_stage,
            new_stage=new_objectives.stage,
            num_stages=num_stages,
            rules=active_rules,
            key=key,
        )
        resupplied = _apply_resupply(next_agents, tables, active_rules, dt=dt, respawned=did_respawn)
        return resupplied, _reset_respawned_perception(cur_perc, did_respawn)

    def _fast_resupply_only(
        operand: tuple[AgentState, PerceptionState | None],
    ) -> tuple[AgentState, PerceptionState | None]:
        cur_agents, cur_perc = operand
        base_agents = cur_agents._replace(
            life_age=life_age,
            resupply_cooldown=resupply_cd,
            left_resupply_zone=left_resupply_zone,
        )
        if tables.resupply_zones is None:
            return base_agents, cur_perc
        final_a = jax.lax.cond(
            jnp.any(do_resupply),
            lambda ca: _apply_resupply_refill(
                ca,
                tables,
                active_rules,
                do_resupply=do_resupply,
                clip_cap=clip_cap,
                is_single_round=is_single_round,
                can_heal=can_heal,
                life_age=life_age,
                resupply_cd=resupply_cd,
                left_resupply_zone=left_resupply_zone,
            ),
            lambda ca: ca,
            base_agents,
        )
        return final_a, cur_perc

    final_agents, updated_perception = jax.lax.cond(
        jnp.any(need_cap_lane),
        _run_cap_and_resupply,
        _fast_resupply_only,
        (agents, perception),
    )
    return ObjectiveStepOut(
        agents=final_agents,
        objectives=new_objectives,
        stage_captured=stage_captured,
        round_over=round_over,
        perception=updated_perception,
    )


def step_objectives(  # noqa: PLR0917
    agents: AgentState,
    objectives: ObjectiveState,
    cache_damage: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules | None = None,
    *,
    key: jax.Array | None = None,
    perception: PerceptionState | None = None,
    use_cuda_ffi: bool | None = None,
) -> ObjectiveStepOut:
    """Advance checkpoint capture, caches, counterattacks, respawns, and round outcomes.

    Pure JAX, branchless across lanes and agents, with strictly 32-bit or narrower dtypes.
    """
    active_rules = ObjectiveRules() if rules is None else rules
    batch_size = objectives.stage.shape[0]
    dt = jnp.asarray(config.dt, dtype=jnp.float32)

    if (
        use_cuda_ffi is not False
        and int(agents.alive.size) > 0
        and (not bool(jax.config.jax_disable_jit))
        and (use_cuda_ffi is True or cuda_ffi_available())
    ):
        return _step_objectives_cuda_ffi(
            agents,
            objectives,
            cache_damage,
            tables,
            config,
            active_rules,
            dt=dt,
            key=key,
            perception=perception,
        )

    ongoing = objectives.outcome == OUTCOME_ONGOING
    zone_center, zone_radius, is_cache, num_stages = _extract_active_zone(
        tables, objectives.stage.astype(jnp.int32), batch_size, active_rules
    )

    # Team masks and living counts inside active objective zone.
    is_attacker = agents.active_mask & (agents.team == active_rules.attacking_team)
    is_defender = agents.active_mask & (agents.team != active_rules.attacking_team) & (agents.team != TEAM_NONE)
    att_alive = is_attacker & agents.alive
    def_alive = is_defender & agents.alive

    in_zone = agents_in_objective_zone(
        agents,
        objectives.stage,
        tables,
        zone_center=zone_center,
        zone_radius=zone_radius,
    )
    att_in_zone = jnp.sum((att_alive & in_zone).astype(jnp.int32), axis=1)
    def_in_zone = jnp.sum((def_alive & in_zone).astype(jnp.int32), axis=1)

    # Attacker elimination ends the round immediately as defender win (dead defenders do not).
    att_eliminated = ongoing & ~jnp.any(att_alive, axis=1)
    in_counter = objectives.counterattack
    new_progress, zone_captured, in_ctr_phase = _advance_capture_progress(
        objectives,
        att_in_zone=att_in_zone,
        def_in_zone=def_in_zone,
        ongoing=ongoing,
        att_eliminated=att_eliminated,
        is_cache=is_cache,
        dt=dt,
        rules=active_rules,
    )

    # Cache health depletion.
    in_cache_phase = ongoing & ~att_eliminated & is_cache
    new_cache_hp = jnp.where(
        in_cache_phase,
        jnp.maximum(objectives.cache_health - jnp.maximum(cache_damage, jnp.float32(0.0)), jnp.float32(0.0)),
        objectives.cache_health,
    )
    cache_destroyed = in_cache_phase & (objectives.cache_health > jnp.float32(0.0)) & (new_cache_hp <= jnp.float32(0.0))

    # Timer countdown: counterattack duration when in_counter, else per-stage round clock if > 0.
    clock_active = ongoing & ~att_eliminated & (objectives.counter_ticks > 0)
    ticked_clock = jnp.where(clock_active, jnp.maximum(objectives.counter_ticks - 1, 0), objectives.counter_ticks)
    clock_expired = clock_active & (ticked_clock == 0)

    def_retook = in_ctr_phase & (new_progress <= jnp.float32(0.0))
    ctr_held = in_ctr_phase & ~def_retook & clock_expired

    raw_captured = zone_captured | cache_destroyed
    starts_counter = zone_captured & (not active_rules.counterattack_disable)
    stage_captured = (raw_captured & ~starts_counter) | ctr_held

    valid_stages = active_num_stages(tables, active_rules)
    is_last_stage = (objectives.stage.astype(jnp.int32) + 1) >= valid_stages
    attack_win = stage_captured & is_last_stage
    advance_stage = stage_captured & ~is_last_stage
    defend_win = att_eliminated | def_retook
    timeout = ongoing & ~att_eliminated & ~in_counter & ~stage_captured & ~starts_counter & clock_expired

    new_outcome = jnp.where(
        defend_win,
        jnp.int8(OUTCOME_DEFEND_WIN),
        jnp.where(
            attack_win,
            jnp.int8(OUTCOME_ATTACK_WIN),
            jnp.where(timeout, jnp.int8(OUTCOME_TIMEOUT), objectives.outcome),
        ),
    )
    new_stage = jnp.where(advance_stage, (objectives.stage.astype(jnp.int32) + 1).astype(jnp.int16), objectives.stage)
    new_counterattack = jnp.where(
        starts_counter,
        jnp.bool_(True),
        jnp.where(stage_captured | defend_win | timeout, jnp.bool_(False), objectives.counterattack),
    )
    new_counter_ticks = jnp.where(
        starts_counter,
        jnp.int32(active_rules.counterattack_duration_ticks),
        jnp.where(
            advance_stage,
            jnp.int32(active_rules.round_time_ticks),
            jnp.where(attack_win | defend_win | timeout, jnp.int32(0), ticked_clock),
        ),
    )
    final_progress = jnp.where(
        starts_counter,
        jnp.float32(1.0),
        jnp.where(advance_stage, jnp.float32(0.0), new_progress),
    )
    final_cache_hp = jnp.where(
        advance_stage,
        jnp.float32(active_rules.initial_cache_health),
        new_cache_hp,
    )

    new_objectives = objectives._replace(
        stage=new_stage,
        capture_progress=final_progress,
        cache_health=final_cache_hp,
        counterattack=new_counterattack,
        counter_ticks=new_counter_ticks,
        outcome=new_outcome,
    )

    heal_event = raw_captured & ~defend_win
    need_cap_event = jnp.any(heal_event) | (
        jnp.any(advance_stage & jnp.any(agents.active_mask & ~agents.alive, axis=1))
        if active_rules.capture_respawns
        else jnp.bool_(False)
    )

    def _run_cap_event(
        operand: tuple[AgentState, PerceptionState | None],
    ) -> tuple[AgentState, jax.Array, PerceptionState | None]:
        cur_agents, cur_perc = operand
        next_agents, did_respawn = _apply_capture_heal_and_respawn(
            cur_agents,
            tables,
            is_attacker=is_attacker,
            att_alive=att_alive,
            heal_event=heal_event,
            advance_stage=advance_stage,
            new_stage=new_stage,
            num_stages=num_stages,
            rules=active_rules,
            key=key,
        )
        return next_agents, did_respawn, _reset_respawned_perception(cur_perc, did_respawn)

    def _skip_cap_event(
        operand: tuple[AgentState, PerceptionState | None],
    ) -> tuple[AgentState, jax.Array, PerceptionState | None]:
        cur_agents, cur_perc = operand
        return cur_agents, jnp.zeros_like(cur_agents.alive), cur_perc

    agents_after_cap, respawned, updated_perception = jax.lax.cond(
        need_cap_event,
        _run_cap_event,
        _skip_cap_event,
        (agents, perception),
    )
    return ObjectiveStepOut(
        agents=_apply_resupply(agents_after_cap, tables, active_rules, dt=dt, respawned=respawned),
        objectives=new_objectives,
        stage_captured=stage_captured,
        round_over=new_outcome != OUTCOME_ONGOING,
        perception=updated_perception,
    )


__all__ = [
    "DEFAULT_RESUPPLY_DELAY",
    "DEFAULT_RESUPPLY_DELAY_MAX",
    "DEFAULT_RESUPPLY_DELAY_PENALTY",
    "DEFAULT_RESUPPLY_GRACE_COUNT",
    "DEFAULT_RESUPPLY_GRACE_DELAY",
    "DEFAULT_RESUPPLY_GRACE_INITIAL_WINDOW",
    "DEFAULT_RESUPPLY_GRACE_WINDOW",
    "DEFAULT_RESUPPLY_HEALTH_MIN_AGE",
    "DEFAULT_ZONE_RADIUS",
    "ObjectiveRules",
    "ObjectiveStepOut",
    "active_num_stages",
    "agents_in_objective_zone",
    "counterattack_defender_spawn_stage",
    "step_objectives",
]
