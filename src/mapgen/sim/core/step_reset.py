"""Episode reset, spawn/loadout initialization, and stage/clock randomization for the unified JAX core.

Depends on :mod:`mapgen.sim.core.step_waypoints` and :mod:`mapgen.sim.core.step_obs`
in a strictly acyclic DAG and performs no JAX array allocation at import time.
"""

from __future__ import annotations

import math
from typing import Final, overload

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._movement_constants import DEFAULT_LOADOUT_WEIGHT, STAND_EYE_HEIGHT, wrap_yaw
from mapgen.sim.core.ballistics import BallisticsTables, default_ballistics_tables
from mapgen.sim.core.doors import initial_breakable_hp
from mapgen.sim.core.explosives import (
    sample_kit_frag_stock,
    squad_incendiary_impact_detonate,
    squad_ordnance_kits,
)
from mapgen.sim.core.extensions import (
    PluginExtensionSpec,
    SpawnEvent,
    compose_extensions,
    init_extension_state,
    run_on_round_start,
    run_on_spawn,
)
from mapgen.sim.core.objectives import (
    ObjectiveRules,
    _cache_flags_array,
    _extract_active_zone,
    _extract_spawn_centers,
    active_num_stages,
    counterattack_defender_spawn_stage,
)
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    NO_INDEX,
    TEAM_INSURGENT,
    TEAM_SECURITY,
    AgentState,
    GearToggleState,
    ObjectiveState,
    SimConfig,
    SimState,
    SimStaticTables,
    WeaponSubState,
    init_empty_state,
    init_gear_state,
    init_spare_mags,
    select_stage_spawn_slots,
    snap_pos_to_floor_z,
    spawn_slot_grid_offsets,
    valid_mask,
)
from mapgen.sim.core.step_obs import build_obs
from mapgen.sim.core.step_waypoints import advance_waypoint_state
from mapgen.sim.stamina import stamina_max

_DEFAULT_COUNTERATTACK_RESET_PROB: Final = 0.25
_CACHE_NEAR_MIN_DIST: Final = 150.0
_CACHE_NEAR_MAX_DIST: Final = 320.0
_CACHE_NEAR_FALLBACK_MAX_DIST: Final = 450.0
_CACHE_NEAR_YAW_JITTER_DEG: Final = 15.0


def _select_spawn_centers(
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Extract stage-0 ``(attacker_spawn[B, 3], defender_spawn[B, 3])`` from ``tables``."""
    spawns = tables.spawn_zones
    if spawns is not None and spawns.ndim == 4:
        return spawns[:, 0, 0, :3].astype(jnp.float32), spawns[:, 0, 1, :3].astype(jnp.float32)
    if spawns is not None and spawns.ndim == 3:
        att = jnp.tile(spawns[0, 0, :3].astype(jnp.float32)[None, :], (batch_size, 1))
        dfn = jnp.tile(spawns[0, 1, :3].astype(jnp.float32)[None, :], (batch_size, 1))
        return att, dfn

    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    area_valid = valid_mask(tables.num_areas, area_cap)
    if centers.ndim == 3:
        last_idx = jnp.clip(tables.num_areas.astype(jnp.int32) - 1, 0, area_cap - 1)
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        att = jnp.where(area_valid[:, 0:1], centers[:, 0, :], jnp.zeros((batch_size, 3), dtype=jnp.float32))
        dfn = jnp.where(
            area_valid[b_idx, last_idx][:, None],
            centers[b_idx, last_idx, :],
            jnp.zeros((batch_size, 3), dtype=jnp.float32),
        )
        return att, dfn

    last_idx_scalar = jnp.clip(tables.num_areas.astype(jnp.int32) - 1, 0, area_cap - 1)
    att_one = jnp.where(area_valid[0], centers[0], jnp.zeros((3,), dtype=jnp.float32))
    dfn_one = jnp.where(area_valid[last_idx_scalar], centers[last_idx_scalar], jnp.zeros((3,), dtype=jnp.float32))
    att = jnp.tile(att_one[None, :], (batch_size, 1))
    dfn = jnp.tile(dfn_one[None, :], (batch_size, 1))
    return att, dfn


def _nearest_area_indices(pos: jax.Array, tables: SimStaticTables) -> jax.Array:
    """Assign each position the nearest valid nav area index (or ``NO_INDEX`` if none)."""
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    area_valid = valid_mask(tables.num_areas, area_cap)
    if centers.ndim == 2:
        diff = pos[:, :, None, :] - centers[None, None, :, :]
        mask = area_valid[None, None, :]
    else:
        diff = pos[:, :, None, :] - centers[:, None, :, :]
        mask = area_valid[:, None, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    masked_d2 = jnp.where(mask, d2, jnp.float32(jnp.inf))
    has_any = jnp.any(mask, axis=-1)
    return jnp.where(has_any, jnp.argmin(masked_d2, axis=-1).astype(jnp.int32), jnp.int32(NO_INDEX))


def _resolve_batch_size(tables: SimStaticTables, batch_size: int | None) -> int:
    """Infer batch size from ``tables`` when not provided explicitly."""
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        return int(batch_size)
    if tables.area_centers.ndim == 3:
        return int(tables.area_centers.shape[0])
    return 1


@overload
def _resolve_rules_and_max_ticks(
    rules: ObjectiveRules | None,
    max_ticks: int | None,
) -> tuple[ObjectiveRules, int]: ...


@overload
def _resolve_rules_and_max_ticks(
    rules: ObjectiveRules | None,
    max_ticks: jax.Array,
) -> tuple[ObjectiveRules, jax.Array]: ...


@overload
def _resolve_rules_and_max_ticks(
    rules: ObjectiveRules | None,
    max_ticks: int | jax.Array | None,
) -> tuple[ObjectiveRules, int | jax.Array]: ...


def _resolve_rules_and_max_ticks(
    rules: ObjectiveRules | None,
    max_ticks: int | jax.Array | None,
) -> tuple[ObjectiveRules, int | jax.Array]:
    """Return concrete ``(ObjectiveRules, max_ticks)`` pair, preserving traced ``jax.Array`` bounds."""
    active_rules = ObjectiveRules() if rules is None else rules
    if isinstance(max_ticks, jax.Array):
        return active_rules, jnp.maximum(max_ticks.astype(jnp.int32), jnp.int32(1))
    resolved_max = int(active_rules.round_time_ticks if max_ticks is None else max_ticks)
    if resolved_max < 1:
        raise ValueError(f"max_ticks must be >= 1, got {resolved_max}")
    return active_rules, resolved_max


def _init_agent_weapons(
    empty_weapon: WeaponSubState,
    k_state: jax.Array,
    tables: SimStaticTables,
    *,
    batch_size: int,
    num_agents: int,
    resupply_reserve: int,
) -> WeaponSubState:
    """Assign distinct initial weapons per lane when multiple weapons exist in ``tables``."""
    wt = tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    num_weapons = int(wt.clip_size.shape[0])
    if num_weapons > 1:
        k_weapon = jax.random.fold_in(k_state, 1)
        offsets = jax.random.randint(k_weapon, (batch_size, 1), minval=0, maxval=num_weapons, dtype=jnp.int32)
        idx = jnp.arange(num_agents, dtype=jnp.int32)
        weapon_id = ((offsets + idx[None, :]) % num_weapons).astype(jnp.int32)
    else:
        weapon_id = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
    init_clip = wt.clip_size[weapon_id].astype(jnp.int16)
    init_spread = wt.spread_hip[weapon_id].astype(jnp.float32)
    raw_reserve = jnp.full((batch_size, num_agents), jnp.int16(resupply_reserve), dtype=jnp.int16)
    is_single_round = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        if wt.single_round is None
        else wt.single_round[weapon_id].astype(jnp.bool_)
    )
    init_spares = jnp.where(
        is_single_round[..., None],
        jnp.zeros((batch_size, num_agents, empty_weapon.spare_mags.shape[-1]), dtype=jnp.int16),
        init_spare_mags(raw_reserve, init_clip, max_mags=empty_weapon.spare_mags.shape[-1]),
    )
    init_reserve = jnp.where(
        is_single_round,
        raw_reserve,
        jnp.sum(init_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
    )
    k_sec_has = jax.random.fold_in(k_state, 2)
    has_secondary = jax.random.uniform(k_sec_has, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(0.75)
    if wt.secondary_weapon_ids is not None and int(wt.secondary_weapon_ids.shape[0]) > 0:
        sec_pool = wt.secondary_weapon_ids.astype(jnp.int32)
        num_sec = int(sec_pool.shape[0])
        k_sec_wid = jax.random.fold_in(k_state, 3)
        pick = jax.random.randint(k_sec_wid, (batch_size, num_agents), minval=0, maxval=num_sec, dtype=jnp.int32)
        sec_wid = sec_pool[pick]
        if num_sec > 1:
            alt_wid = sec_pool[(pick + jnp.int32(1)) % jnp.int32(num_sec)]
            sec_wid = jnp.where(sec_wid == weapon_id, alt_wid, sec_wid)
        else:
            has_secondary = has_secondary & (sec_wid != weapon_id)
    elif num_weapons > 1:
        k_sec_wid = jax.random.fold_in(k_state, 3)
        sec_offset = jax.random.randint(
            k_sec_wid, (batch_size, num_agents), minval=1, maxval=num_weapons, dtype=jnp.int32
        )
        sec_wid = ((weapon_id + sec_offset) % jnp.int32(num_weapons)).astype(jnp.int32)
    else:
        sec_wid = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
    other_slot_weapon_id = jnp.where(has_secondary, sec_wid, jnp.int32(NO_INDEX))
    sec_clip_cap = wt.clip_size[sec_wid].astype(jnp.int16)
    other_slot_clip = jnp.where(has_secondary, sec_clip_cap, jnp.int16(0))
    sec_raw_reserve = (sec_clip_cap.astype(jnp.int32) * jnp.int32(2)).astype(jnp.int16)
    sec_is_single_round = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        if wt.single_round is None
        else wt.single_round[sec_wid].astype(jnp.bool_)
    )
    sec_spares = jnp.where(
        (has_secondary & ~sec_is_single_round)[..., None],
        init_spare_mags(sec_raw_reserve, sec_clip_cap, max_mags=empty_weapon.spare_mags.shape[-1]),
        jnp.zeros((batch_size, num_agents, empty_weapon.spare_mags.shape[-1]), dtype=jnp.int16),
    )
    other_slot_reserve = jnp.where(
        has_secondary,
        jnp.where(
            sec_is_single_round,
            sec_raw_reserve,
            jnp.sum(sec_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
        ),
        jnp.int16(0),
    )
    return empty_weapon._replace(
        weapon_id=weapon_id,
        ammo_in_clip=init_clip,
        ammo_reserve=init_reserve,
        spare_mags=init_spares,
        ammo_estimate=init_clip.astype(jnp.float32),
        other_slot_weapon_id=other_slot_weapon_id,
        other_slot_clip=other_slot_clip,
        other_slot_reserve=other_slot_reserve,
        other_slot_spare_mags=sec_spares,
        spread=init_spread,
        racked=jnp.ones((batch_size, num_agents), dtype=jnp.bool_),
        other_slot_racked=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        uncocked=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        other_slot_uncocked=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )


def _initial_spawn_positions(
    tables: SimStaticTables,
    *,
    batch_size: int,
    num_agents: int,
    half: int,
    idx: jax.Array,
    is_att: jax.Array,
    att_spawn: jax.Array,
    def_spawn: jax.Array,
) -> jax.Array:
    """Resolve non-overlapping, floor-snapped initial agent positions ``float32[B, A, 3]``."""
    is_att_b = jnp.broadcast_to(is_att[None, :], (batch_size, num_agents))
    slot_pos = select_stage_spawn_slots(tables, jnp.zeros((batch_size,), dtype=jnp.int32), is_att_b)
    if slot_pos is not None:
        return snap_pos_to_floor_z(slot_pos, tables)
    base_pos = jnp.where(is_att[None, :, None], att_spawn[:, None, :], def_spawn[:, None, :])
    max_team = max(1, half, num_agents - half)
    grid_xy = spawn_slot_grid_offsets(max_team)
    team_slot = jnp.clip(jnp.where(is_att, idx, idx - half), 0, max_team - 1)
    slot_xy = grid_xy[team_slot]
    slot_xyz = jnp.concatenate([slot_xy, jnp.zeros((num_agents, 1), dtype=jnp.float32)], axis=-1)
    return snap_pos_to_floor_z((base_pos + slot_xyz[None, :, :]).astype(jnp.float32), tables)


def sim_reset(
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    extensions: tuple[PluginExtensionSpec, ...] = (),
    skip_perception: bool = False,
    skip_obs: bool = False,
    scripted_viewer_mask: jax.Array | None = None,
) -> tuple[SimState, jax.Array]:
    """Allocate and populate a fresh batched ``SimState`` and initial observation.

    Every leaf array in the returned ``SimState`` is a distinct allocated buffer so
    subsequent calls to ``jax.jit(sim_step, donate_argnums=(1,))`` never alias donations.
    When ``extensions`` is empty, ``SimState.ext_state`` remains ``None`` with zero
    extra arrays, RNG splits, or operations.
    """
    b = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max = _resolve_rules_and_max_ticks(rules, None)
    caps = config.caps
    a = caps.agents

    k_state, _k_spawn, k_kit, k_perc = jax.random.split(key, 4)
    empty = init_empty_state(k_state, b, caps)

    att_team = active_rules.attacking_team
    def_team = TEAM_INSURGENT if att_team == TEAM_SECURITY else TEAM_SECURITY
    half = a // 2
    idx = jnp.arange(a, dtype=jnp.int32)
    is_att = idx < half
    team_row = jnp.where(is_att, jnp.int8(att_team), jnp.int8(def_team))
    team = jnp.tile(team_row[None, :], (b, 1)).astype(jnp.int8)

    att_spawn, def_spawn = _select_spawn_centers(tables, b)
    pos = _initial_spawn_positions(
        tables,
        batch_size=b,
        num_agents=a,
        half=half,
        idx=idx,
        is_att=is_att,
        att_spawn=att_spawn,
        def_spawn=def_spawn,
    )

    target_pos = jnp.where(is_att[None, :, None], def_spawn[:, None, :], att_spawn[:, None, :])
    look_xy = target_pos[..., :2] - pos[..., :2]
    yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(look_xy[..., 1], look_xy[..., 0])))

    area_idx = _nearest_area_indices(pos, tables)
    default_stam = jnp.float32(stamina_max(DEFAULT_LOADOUT_WEIGHT))

    motor = empty.agents.motor._replace(
        eye_height=jnp.full((b, a), STAND_EYE_HEIGHT, dtype=jnp.float32),
        stamina_max=jnp.full((b, a), default_stam, dtype=jnp.float32),
    )
    weapon = _init_agent_weapons(
        empty.agents.weapon,
        k_state,
        tables,
        batch_size=b,
        num_agents=a,
        resupply_reserve=active_rules.resupply_reserve,
    )
    frag_stock = sample_kit_frag_stock(
        k_kit,
        team,
        tables,
        attacking_team=active_rules.attacking_team,
        attacker_frag_stock_max=active_rules.attacker_frag_stock_max,
    )
    ord_stock, ub_kind, ub_ammo = squad_ordnance_kits(
        jax.random.fold_in(k_kit, 1),
        frag_stock,
        team,
        tables,
        attacking_team=active_rules.attacking_team,
        half=half,
    )
    inc_impact = squad_incendiary_impact_detonate(team, attacking_team=active_rules.attacking_team, half=half)
    agents = empty.agents._replace(
        pos=pos,
        yaw=yaw,
        health=jnp.full((b, a), FULL_HEALTH, dtype=jnp.float32),
        alive=jnp.ones((b, a), dtype=jnp.bool_),
        stamina=jnp.full((b, a), default_stam, dtype=jnp.float32),
        area_idx=area_idx,
        team=team,
        active_mask=jnp.ones((b, a), dtype=jnp.bool_),
        motor=motor,
        weapon=weapon._replace(underbarrel_kind=ub_kind, underbarrel_ammo=ub_ammo),
        frag_stock=frag_stock,
        ordnance_stock=ord_stock,
        incendiary_impact_detonate=inc_impact,
    )
    objectives = empty.objectives._replace(
        cache_health=jnp.full((b,), active_rules.initial_cache_health, dtype=jnp.float32),
        counter_ticks=jnp.full((b,), active_rules.round_time_ticks, dtype=jnp.int32),
    )
    world = (
        empty.world
        if tables.breakable_bounds is None
        else empty.world._replace(breakable_hp=initial_breakable_hp(tables, b, caps.breakables))
    )
    if config.enable_gear_toggles:
        k_gear = jax.random.fold_in(k_state, 4)
        has_light = jax.random.uniform(k_gear, (b, a), dtype=jnp.float32) < jnp.float32(0.5)
        gear: GearToggleState | None = init_gear_state(b, caps, has_light=has_light, has_laser=False, has_nvg=False)
    else:
        gear = None
    state = empty._replace(
        agents=agents,
        world=world,
        objectives=objectives,
        gear=gear,
        scripted_viewer_mask=(
            empty.scripted_viewer_mask
            if scripted_viewer_mask is None
            else jnp.broadcast_to(jnp.asarray(scripted_viewer_mask, dtype=jnp.bool_), (b, a))
        ),
    )
    if extensions:
        composed_ext = compose_extensions(extensions)
        k_ext_init, k_ext_round, k_ext_spawn = jax.random.split(jax.random.split(k_state, 2)[1], 3)
        ext_state = init_extension_state(composed_ext, k_ext_init, b, config=config, tables=tables)
        if composed_ext.has_on_round_start:
            state, ext_state = run_on_round_start(
                composed_ext, k_ext_round, state, ext_state, tables=tables, config=config
            )
        if composed_ext.has_on_spawn:
            spawn_ev = SpawnEvent(
                spawned=state.agents.active_mask & state.agents.alive,
                is_round_start=jnp.ones((b,), dtype=jnp.bool_),
                stage=state.objectives.stage,
                counterattack=state.objectives.counterattack,
            )
            state, ext_state = run_on_spawn(
                composed_ext, k_ext_spawn, state, spawn_ev, ext_state, tables=tables, config=config
            )
        state = state._replace(ext_state=ext_state)
    perc_init = (
        state.perception
        if skip_perception
        else step_perception(
            k_perc,
            state.agents,
            state.perception,
            state.world,
            tables,
            config,
            tick=state.tick,
            ray_refresh_stride=1,
            gear=state.gear,
            scripted_viewer_mask=state.scripted_viewer_mask,
        )
    )
    wp_out = advance_waypoint_state(
        state.agents,
        tables,
        state.objectives.stage,
        reset_mask=jnp.ones((b, a), dtype=jnp.bool_),
    )
    state = state._replace(
        agents=state.agents._replace(
            waypoint_area_idx=wp_out.waypoint_area_idx,
            waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
            waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
        ),
        perception=perc_init,
    )
    obs = (
        jnp.zeros((b, a, 0), dtype=jnp.float32)
        if skip_obs
        else build_obs(state, config, max_ticks=resolved_max, tables=tables)
    )
    return state, obs


def _reposition_agents_for_stage(
    agents: AgentState,
    tables: SimStaticTables,
    stage: jax.Array,
    *,
    attacking_team: int,
    num_stages: int,
    zone_center: jax.Array,
    counterattack: jax.Array | None = None,
) -> AgentState:
    """Reposition teams to ``stage`` spawn slots (with floor snapping) and face the opposing spawn.

    When ``counterattack`` is supplied, defenders on active counterattack lanes spawn at
    ``counterattack_defender_spawn_stage(stage, num_stages)`` (next stage on ordinary
    objectives, or ``max(stage - 2, 0)`` on the final objective).
    """
    b, a = agents.alive.shape
    is_att = agents.team == jnp.int8(attacking_team)
    def_stage = (
        stage
        if counterattack is None
        else jnp.where(counterattack, counterattack_defender_spawn_stage(stage, num_stages), stage)
    )
    att_pair = _extract_spawn_centers(tables, stage, b, num_stages)
    def_pair = att_pair if counterattack is None else _extract_spawn_centers(tables, def_stage, b, num_stages)
    spawn_pair = (att_pair[0], def_pair[1]) if (att_pair is not None and def_pair is not None) else att_pair
    att_slot_pos = select_stage_spawn_slots(tables, stage, is_att)
    if att_slot_pos is not None and counterattack is not None:
        def_slot_pos = select_stage_spawn_slots(tables, def_stage, is_att)
        slot_pos = att_slot_pos if def_slot_pos is None else jnp.where(is_att[..., None], att_slot_pos, def_slot_pos)
    else:
        slot_pos = att_slot_pos
    if slot_pos is None and spawn_pair is None:
        return agents
    if slot_pos is not None:
        pos = snap_pos_to_floor_z(slot_pos, tables)
    else:
        assert spawn_pair is not None
        att_spawn, def_spawn = spawn_pair
        base_pos = jnp.where(is_att[..., None], att_spawn[:, None, :], def_spawn[:, None, :])
        half = a // 2
        max_team = max(1, half, a - half)
        grid_xy = spawn_slot_grid_offsets(max_team)
        idx = jnp.arange(a, dtype=jnp.int32)
        team_slot = jnp.clip(jnp.where(is_att, idx[None, :], idx[None, :] - half), 0, max_team - 1)
        slot_xy = grid_xy[team_slot]
        slot_xyz = jnp.concatenate([slot_xy, jnp.zeros((b, a, 1), dtype=jnp.float32)], axis=-1)
        pos = snap_pos_to_floor_z((base_pos + slot_xyz).astype(jnp.float32), tables)
    if spawn_pair is not None:
        att_spawn, def_spawn = spawn_pair
        target_pos = jnp.where(is_att[..., None], def_spawn[:, None, :], att_spawn[:, None, :])
    else:
        target_pos = zone_center[:, None, :]
    look_xy = target_pos[..., :2] - pos[..., :2]
    yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(look_xy[..., 1], look_xy[..., 0])))
    area_idx = _nearest_area_indices(pos, tables)
    return agents._replace(
        pos=pos,
        yaw=yaw,
        area_idx=area_idx,
        waypoint_area_idx=jnp.full((b, a), NO_INDEX, dtype=jnp.int32),
        waypoint_anchor_pos=jnp.copy(pos),
        waypoint_stuck_ticks=jnp.zeros((b, a), dtype=jnp.int32),
    )


def _sample_near_cache_areas(
    u_pick: jax.Array,
    tables: SimStaticTables,
    *,
    zone_center: jax.Array,
    stage: jax.Array | None,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Sample near-cache walkable area indices ``(picked_area[B, A], near_pos[B, A, 3], has_candidate[B])``."""
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    area_valid = valid_mask(tables.num_areas, area_cap)
    cdf_dtype = jnp.int16 if area_cap < 32767 else jnp.int32
    zones = tables.objective_zones

    if (
        centers.ndim == 2
        and stage is not None
        and zones is not None
        and zones.ndim == 2
        and int(zones.shape[0]) < batch_size
    ):
        num_stages = int(zones.shape[0])
        safe_stage = jnp.clip(stage.astype(jnp.int32), 0, num_stages - 1)
        dist_s = jnp.linalg.norm(centers[None, :, :] - zones[:, :3].astype(jnp.float32)[:, None, :], axis=-1)
        in_band_s = (
            area_valid[None, :]
            & (dist_s >= jnp.float32(_CACHE_NEAR_MIN_DIST))
            & (dist_s <= jnp.float32(_CACHE_NEAR_MAX_DIST))
        )
        in_fallback_s = area_valid[None, :] & (dist_s <= jnp.float32(_CACHE_NEAR_FALLBACK_MAX_DIST))
        band_cdf_s = jnp.cumsum(in_band_s.astype(cdf_dtype), axis=-1)
        band_count_s = band_cdf_s[:, -1].astype(jnp.int32)
        fallback_idx_s = jnp.argmin(jnp.where(in_fallback_s, dist_s, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)

        band_count = band_count_s[safe_stage]
        has_band = band_count > jnp.int32(0)
        has_candidate = has_band | jnp.any(in_fallback_s, axis=-1)[safe_stage]
        safe_count = jnp.maximum(band_count, jnp.int32(1))
        target_rank = (
            jnp.minimum(
                jnp.floor(u_pick * safe_count[:, None].astype(jnp.float32)).astype(jnp.int32),
                safe_count[:, None] - jnp.int32(1),
            )
            + jnp.int32(1)
        ).astype(cdf_dtype)
        band_idx = jax.vmap(lambda s, r: jnp.searchsorted(band_cdf_s[s], r, side="left"))(
            safe_stage, target_rank
        ).astype(jnp.int32)
        band_idx = jnp.where(has_band[:, None], jnp.clip(band_idx, 0, area_cap - 1), jnp.int32(0))
        picked_area = jnp.where(has_band[:, None], band_idx, fallback_idx_s[safe_stage][:, None])
        return picked_area, snap_pos_to_floor_z(centers[picked_area, :], tables), has_candidate

    diff = (centers[None, :, :] if centers.ndim == 2 else centers) - zone_center[:, None, :]
    valid_b = jnp.broadcast_to(area_valid[None, :], (batch_size, area_cap)) if centers.ndim == 2 else area_valid
    dist = jnp.linalg.norm(diff, axis=-1)
    in_band = valid_b & (dist >= jnp.float32(_CACHE_NEAR_MIN_DIST)) & (dist <= jnp.float32(_CACHE_NEAR_MAX_DIST))
    in_fallback = valid_b & (dist <= jnp.float32(_CACHE_NEAR_FALLBACK_MAX_DIST))
    band_cdf = jnp.cumsum(in_band.astype(cdf_dtype), axis=-1)
    band_count = band_cdf[:, -1].astype(jnp.int32)
    has_band = band_count > jnp.int32(0)
    has_candidate = has_band | jnp.any(in_fallback, axis=-1)
    safe_count = jnp.maximum(band_count, jnp.int32(1))
    target_rank = (
        jnp.minimum(
            jnp.floor(u_pick * safe_count[:, None].astype(jnp.float32)).astype(jnp.int32),
            safe_count[:, None] - jnp.int32(1),
        )
        + jnp.int32(1)
    ).astype(cdf_dtype)
    band_idx = jax.vmap(lambda cdf_row, r_row: jnp.searchsorted(cdf_row, r_row, side="left"))(
        band_cdf, target_rank
    ).astype(jnp.int32)
    band_idx = jnp.where(has_band[:, None], jnp.clip(band_idx, 0, area_cap - 1), jnp.int32(0))
    fallback_idx = jnp.argmin(jnp.where(in_fallback, dist, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    picked_area = jnp.where(has_band[:, None], band_idx, fallback_idx[:, None])
    raw_pos = (
        centers[picked_area, :]
        if centers.ndim == 2
        else centers[jnp.arange(batch_size, dtype=jnp.int32)[:, None], picked_area, :]
    )
    return picked_area, snap_pos_to_floor_z(raw_pos, tables), has_candidate


def _apply_near_cache_spawn(
    key: jax.Array,
    agents: AgentState,
    tables: SimStaticTables,
    rules: ObjectiveRules,
    *,
    zone_center: jax.Array,
    is_cache: jax.Array,
    cache_near_spawn_prob: float,
    stage: jax.Array | None = None,
) -> AgentState:
    """Place attackers on walkable nav areas near active weapon caches on sampled curriculum lanes."""
    b, a = agents.alive.shape
    k_draw = jax.random.fold_in(key, 4)
    k_pick = jax.random.fold_in(key, 5)
    k_yaw = jax.random.fold_in(key, 6)
    use_near = is_cache & (jax.random.uniform(k_draw, (b,), dtype=jnp.float32) < jnp.float32(cache_near_spawn_prob))
    u_pick = jax.random.uniform(k_pick, (b, a), dtype=jnp.float32, minval=0.0, maxval=1.0)
    picked_area, near_pos, has_candidate = _sample_near_cache_areas(
        u_pick,
        tables,
        zone_center=zone_center,
        stage=stage,
        batch_size=b,
    )
    apply_lane = use_near & has_candidate
    to_cache_xy = zone_center[:, None, :2] - near_pos[..., :2]
    base_yaw = jnp.rad2deg(jnp.arctan2(to_cache_xy[..., 1], to_cache_xy[..., 0]))
    yaw_jitter = jax.random.uniform(
        k_yaw,
        (b, a),
        minval=-_CACHE_NEAR_YAW_JITTER_DEG,
        maxval=_CACHE_NEAR_YAW_JITTER_DEG,
        dtype=jnp.float32,
    )
    near_yaw = wrap_yaw(base_yaw + yaw_jitter)

    is_att = agents.team == jnp.int8(rules.attacking_team)
    apply_att = apply_lane[:, None] & is_att

    slot_idx = jnp.arange(a, dtype=jnp.int32)[None, :]
    if rules.attacker_frag_stock_max > 0:
        max_for_slot = jnp.where(
            slot_idx == jnp.int32(6),
            jnp.int32(min(1, rules.attacker_frag_stock_max)),
            jnp.int32(rules.attacker_frag_stock_max),
        )
    else:
        max_for_slot = jnp.where(slot_idx == jnp.int32(6), jnp.int32(1), jnp.int32(2))
    min_near_frag = jnp.minimum(jnp.int32(2), max_for_slot).astype(jnp.int16)

    new_pos = jnp.where(apply_att[..., None], near_pos, agents.pos).astype(jnp.float32)
    new_yaw = jnp.where(apply_att, near_yaw, agents.yaw).astype(jnp.float32)
    new_area = jnp.where(apply_att, picked_area, agents.area_idx).astype(jnp.int32)
    new_frag_stock = jnp.where(
        apply_att,
        jnp.maximum(agents.frag_stock, min_near_frag),
        agents.frag_stock,
    ).astype(jnp.int16)
    return agents._replace(
        pos=new_pos,
        yaw=new_yaw,
        area_idx=new_area,
        frag_stock=new_frag_stock,
        waypoint_area_idx=jnp.where(apply_att, jnp.int32(NO_INDEX), agents.waypoint_area_idx),
        waypoint_anchor_pos=jnp.copy(new_pos),
        waypoint_stuck_ticks=jnp.where(apply_att, jnp.int32(0), agents.waypoint_stuck_ticks),
    )


def _finalize_stage_state(
    key: jax.Array,
    state: SimState,
    agents: AgentState,
    tables: SimStaticTables,
    stage: jax.Array,
    *,
    objectives: ObjectiveState | None = None,
    config: SimConfig | None = None,
    scripted_viewer_mask: jax.Array | None = None,
) -> SimState:
    """Refresh waypoints and optional perception after stage or near-cache repositioning."""
    wp_out = advance_waypoint_state(
        agents,
        tables,
        stage,
        reset_mask=jnp.ones(agents.alive.shape, dtype=jnp.bool_),
    )
    updated_agents = agents._replace(
        waypoint_area_idx=wp_out.waypoint_area_idx,
        waypoint_anchor_pos=wp_out.waypoint_anchor_pos,
        waypoint_stuck_ticks=wp_out.waypoint_stuck_ticks,
    )
    eff_scripted = state.scripted_viewer_mask if scripted_viewer_mask is None else scripted_viewer_mask
    next_state = (
        state._replace(agents=updated_agents, scripted_viewer_mask=eff_scripted)
        if objectives is None
        else state._replace(agents=updated_agents, objectives=objectives, scripted_viewer_mask=eff_scripted)
    )
    if config is not None:
        k_perc = jax.random.fold_in(key, 1)
        perc_updated = step_perception(
            k_perc,
            next_state.agents,
            next_state.perception,
            next_state.world,
            tables,
            config,
            tick=next_state.tick,
            ray_refresh_stride=1,
            gear=next_state.gear,
            scripted_viewer_mask=eff_scripted,
        )
        next_state = next_state._replace(perception=perc_updated)
    return next_state


def randomize_episode_stage(
    key: jax.Array,
    state: SimState,
    tables: SimStaticTables,
    rules: ObjectiveRules,
    *,
    counterattack_prob: float = _DEFAULT_COUNTERATTACK_RESET_PROB,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
    config: SimConfig | None = None,
    scripted_viewer_mask: jax.Array | None = None,
) -> SimState:
    """Sample an active objective stage and reposition teams to its spawns.

    Pure JAX, branchless across lanes and agents, returning ``state`` unchanged when
    only a single stage exists and ``cache_near_spawn_prob == 0.0``. Updates
    ``agents.pos``, ``agents.yaw``, ``agents.area_idx``, ``objectives.stage``,
    ``objectives.cache_health``, ``objectives.capture_progress``,
    ``objectives.counterattack``, and ``objectives.counter_ticks``. When
    ``rules.counterattack_disable`` is ``True``, the effective ``counterattack_prob``
    is forced to ``0.0`` so resets never start in a counterattack. When
    ``cache_stage_prob > 0.0`` and the map has at least one weapon-cache stage,
    samples uniformly among cache stages with probability ``cache_stage_prob``
    (falling back to uniform random across all stages otherwise). When
    ``cache_near_spawn_prob > 0.0``, on cache lanes with probability
    ``cache_near_spawn_prob``, relocates attackers to walkable nav areas within
    ``[150, 320]`` u of the cache center (falling back to the closest walkable area
    within ``450`` u), facing toward the cache, with ``frag_stock >= min(2, slot_cap)``.
    """
    if not math.isfinite(cache_near_spawn_prob) or not (0.0 <= cache_near_spawn_prob <= 1.0):
        raise ValueError(f"cache_near_spawn_prob must be in [0.0, 1.0], got {cache_near_spawn_prob}")
    zones = tables.objective_zones
    num_stages = (
        int(zones.shape[1] if zones.ndim == 3 else zones.shape[0]) if zones is not None else int(rules.num_stages)
    )
    if num_stages <= 1:
        if cache_near_spawn_prob <= 0.0:
            return state
        b = int(state.agents.alive.shape[0])
        stage = state.objectives.stage.astype(jnp.int32)
        zone_center, _, is_cache, _ = _extract_active_zone(tables, stage, b, rules)
        agents = _apply_near_cache_spawn(
            key,
            state.agents,
            tables,
            rules,
            zone_center=zone_center,
            is_cache=is_cache,
            cache_near_spawn_prob=cache_near_spawn_prob,
            stage=stage,
        )
        return _finalize_stage_state(
            key, state, agents, tables, stage, config=config, scripted_viewer_mask=scripted_viewer_mask
        )

    b = int(state.agents.alive.shape[0])
    k_stage, k_ctr = jax.random.split(key, 2)
    valid_stages = active_num_stages(tables, rules)
    stage = jax.random.randint(k_stage, (b,), 0, valid_stages, dtype=jnp.int32)
    if cache_stage_prob > 0.0:
        if zones is not None and int(zones.shape[-1]) >= 5:
            valid_zone = zones[..., 3] > jnp.float32(0.0)
            has_valid = jnp.any(valid_zone, axis=-1, keepdims=True)
            stage_valid = jnp.where(has_valid, valid_zone, jnp.ones_like(valid_zone))
            is_cache_zone = (zones[..., 4] > jnp.float32(0.5)) & stage_valid
            stage_is_cache = (
                is_cache_zone if zones.ndim == 3 else jnp.broadcast_to(is_cache_zone[None, :], (b, num_stages))
            )
        else:
            stage_is_cache = jnp.broadcast_to(_cache_flags_array(num_stages, rules)[None, :], (b, num_stages))
        has_cache_stage = jnp.any(stage_is_cache, axis=-1)
        k_cache_draw = jax.random.fold_in(key, 2)
        k_cache_pick = jax.random.fold_in(key, 3)
        cache_scores = jax.random.uniform(k_cache_pick, (b, num_stages), dtype=jnp.float32)
        cache_stage = jnp.argmax(
            jnp.where(stage_is_cache, cache_scores, jnp.float32(-1.0)),
            axis=-1,
        ).astype(jnp.int32)
        pick_cache = has_cache_stage & (
            jax.random.uniform(k_cache_draw, (b,), dtype=jnp.float32) < jnp.float32(cache_stage_prob)
        )
        stage = jnp.where(pick_cache, cache_stage, stage)

    zone_center, _, is_cache, _ = _extract_active_zone(tables, stage, b, rules)
    effective_counterattack_prob = 0.0 if rules.counterattack_disable else counterattack_prob
    ctr_draw = jax.random.uniform(k_ctr, (b,), dtype=jnp.float32) < jnp.float32(effective_counterattack_prob)
    counterattack = (~is_cache) & ctr_draw
    agents = _reposition_agents_for_stage(
        state.agents,
        tables,
        stage,
        attacking_team=rules.attacking_team,
        num_stages=num_stages,
        zone_center=zone_center,
        counterattack=counterattack,
    )
    if cache_near_spawn_prob > 0.0:
        agents = _apply_near_cache_spawn(
            key,
            agents,
            tables,
            rules,
            zone_center=zone_center,
            is_cache=is_cache,
            cache_near_spawn_prob=cache_near_spawn_prob,
            stage=stage,
        )

    cache_health = jnp.where(
        is_cache,
        jnp.float32(rules.initial_cache_health),
        jnp.float32(0.0),
    ).astype(jnp.float32)
    ctr_ticks = jnp.int32(max(1, int(rules.counterattack_duration_ticks)))
    counter_ticks = jnp.where(
        counterattack,
        ctr_ticks,
        jnp.int32(rules.round_time_ticks),
    ).astype(jnp.int32)
    capture_progress = jnp.where(counterattack, jnp.float32(1.0), jnp.float32(0.0)).astype(jnp.float32)

    objectives = state.objectives._replace(
        stage=stage.astype(jnp.int16),
        capture_progress=capture_progress,
        cache_health=cache_health,
        counterattack=counterattack,
        counter_ticks=counter_ticks,
    )
    return _finalize_stage_state(
        key,
        state,
        agents,
        tables,
        stage,
        objectives=objectives,
        config=config,
        scripted_viewer_mask=scripted_viewer_mask,
    )


def randomize_episode_round_clock(
    key: jax.Array,
    state: SimState,
    rules: ObjectiveRules,
    *,
    max_ticks: int | None = None,
) -> SimState:
    """Uniformly sample the initial round clock ``counter_ticks`` across the round duration.

    Pure JAX, branchless across lanes. Only modifies non-counterattack lanes when
    ``rules.round_time_ticks > 1``, leaving counterattack timers intact. When
    ``max_ticks`` is shorter than ``rules.round_time_ticks``, the lower bound is set to
    ``max_ticks + 1`` so randomized clocks never prematurely trigger ``OUTCOME_TIMEOUT``
    before episode truncation while still spanning ``round_time_rem`` down to near zero
    over the episode. When ``max_ticks`` is omitted or ``>= rules.round_time_ticks``,
    the lower bound keeps at least 10% of ``rules.round_time_ticks`` (at least 1 tick)
    remaining.
    """
    hi = int(rules.round_time_ticks)
    if hi <= 1:
        return state
    lo = int(max_ticks) + 1 if max_ticks is not None and 1 <= int(max_ticks) < hi else max(1, hi // 10)
    if lo >= hi:
        return state
    b = int(state.objectives.counter_ticks.shape[0])
    sampled = jax.random.randint(key, (b,), lo, hi + 1, dtype=jnp.int32)
    new_ticks = jnp.where(state.objectives.counterattack, state.objectives.counter_ticks, sampled).astype(jnp.int32)
    return state._replace(objectives=state.objectives._replace(counter_ticks=new_ticks))


__all__ = [
    "randomize_episode_round_clock",
    "randomize_episode_stage",
    "sim_reset",
]
