"""Pure-JAX respawn, reinforcement-pool, counterattack, and bot-spawn plugin extension.

Implements the ``bm2_respawn`` checkpoint co-op gameplay mechanics as a branchless,
32-bit ``PluginExtensionSpec`` compatible with ``sim_reset`` and ``sim_step`` under
``jax.jit``. Only active plugin cvars are modeled; dead config lines and commented-out
timers are intentionally excluded.

This module performs no JAX array allocation at import time and uses strictly
32-bit or narrower numeric dtypes (``float32``, ``int32``, ``int16``, ``int8``, ``bool``).
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.explosives import (
    DEFAULT_UNDERBARREL_AMMO,
    sample_kit_frag_stock,
    squad_incendiary_impact_detonate,
    squad_ordnance_kits,
)
from mapgen.sim.core.extensions import (
    DeathEvent,
    HookContext,
    PluginExtensionSpec,
    SettingsMap,
    SettingValue,
    SpawnEvent,
    TickEvent,
)
from mapgen.sim.core.objectives import counterattack_defender_spawn_stage
from mapgen.sim.core.scripted_policy import ScriptedPolicyParams
from mapgen.sim.core.state import (
    TEAM_INSURGENT,
    TEAM_SECURITY,
    SimState,
    SimStaticTables,
    select_stage_spawn_slots,
    snap_pos_to_floor_z,
)

# Plugin metadata matching the surveyed co-op server build.
RESPAWN_PLUGIN_NAME: Final = "bm2_respawn"
RESPAWN_PLUGIN_VERSION: Final = "2.7.2"

# Sentinel stored in ``pending_respawn_timer`` when an agent has no pending respawn.
_NO_PENDING_TIMER: Final = -1.0

# Surveyed ``betterbots.cfg`` cvar values loaded by the respawn plugin.
BETTERBOTS_PRESET: Final[Mapping[str, float | int]] = MappingProxyType(
    {
        "bot_attack_burst_maxtime": 3.0,
        "bot_attack_burst_mintime": 1.0,
        "bot_attack_retarget_maxtime": 0.75,
        "bot_attack_retarget_mintime": 0.4,
        "ins_bot_rpg_minimum_player_cluster": 5,
        "ins_bot_max_grenade_range": 900.0,
        "bot_rpg_spawn_attackdelay": 30.0,
        "ins_bot_rpg_minimum_firing_distance": 256.0,
        "bot_attackdelay_base": 0.75,
        "bot_attackdelay_frac_desiredrange": 0.3,
        "bot_attackdelay_frac_difficulty_easy": 0.5,
        "bot_attackdelay_frac_difficulty_hard": 0.4,
        "bot_attackdelay_frac_difficulty_impossible": 0.2,
        "bot_attackdelay_frac_hipfirerange": 0.75,
        "bot_attackdelay_frac_maxrange": 1.0,
        "bot_attackdelay_frac_outofrange": 0.5,
        "bot_attackdelay_frac_outsidefov": 0.5,
        "bot_aim_aimtracking_base": 0.4,
        "bot_aim_aimtracking_frac_impossible": 0.7,
        "bot_aim_angularvelocity_frac_impossible": 1.2,
        "bot_aim_angularvelocity_frac_sprinting_target": 1.6,
        "bot_aim_attack_aimtolerance_frac_impossible": 0.5,
        "bot_aim_angularvelocity_frac_hard": 1.3,
        "bot_silhouette_range_movement": 4000.0,
        "bot_damage": 0.25,
        "ins_bot_retreat_to_cover_range": 512.0,
        "bot_recoil_multiplier": 0.3,
        "bot_attack_aimtolerance_newthreat_amt": 1.5,
        "ins_bot_attack_pistol_fire_rate": 3.0,
        "ins_bot_change_difficulty": 1,
        "ins_bot_enemy_seen_notify_distance": 400.0,
        "ins_bot_friendly_death_hearing_distance": 200.0,
        "ins_bot_radio_range": 1500.0,
        "bot_attack_aimpenalty_time_frac_dark": 1.6,
        "bot_attack_aimpenalty_amt_close": 25.0,
        "bot_attack_aimpenalty_amt_far": 45.0,
        "bot_attack_aimpenalty_time_close": 0.85,
        "bot_attack_aimpenalty_time_far": 8.0,
        "bot_hearing_silenced_weapon_sound_reduction": 0.65,
        "ins_bot_suppressing_fire_duration": 5.0,
        "ins_bot_suppress_visible_requirement": 0.25,
        "bot_vis_recognizetime_base": 0.8,
        "bot_vis_recognizetime_frac_easy": 0.7,
        "bot_vis_recognizetime_frac_hard": 0.5,
        "bot_vis_recognizetime_frac_impossible": 0.4,
        "nav_spawn_enemy_maximum_distance_conquer": 5000.0,
        "nav_spawn_enemy_minimum_distance_conquer": 1000.0,
        "nav_spawn_enemy_maximum_distance_hunt": 20000.0,
        "nav_spawn_enemy_minimum_distance_hunt": 4000.0,
        "ins_bot_arousal_frac_recognizetime_min": 0.8,
        "ins_bot_arousal_frac_recognizetime_med": 0.85,
        "ins_bot_arousal_frac_recognizetime_max": 0.5,
        "ins_bot_arousal_frac_angularvelocity_min": 1.05,
        "ins_bot_arousal_frac_angularvelocity_med": 1.6,
        "ins_bot_arousal_frac_angularvelocity_max": 1.6,
        "ins_bot_arousal_frac_aimtolerance_min": 1.15,
        "ins_bot_arousal_frac_aimtolerance_med": 1.15,
        "ins_bot_arousal_frac_aimtolerance_max": 1.25,
        "ins_bot_arousal_frac_aimtracking_min": 1.9,
        "ins_bot_arousal_frac_aimtracking_med": 1.6,
        "ins_bot_arousal_frac_aimtracking_max": 0.85,
        "ins_bot_arousal_frac_attackdelay_min": 0.85,
        "ins_bot_arousal_frac_attackdelay_med": 0.7,
        "ins_bot_arousal_frac_attackdelay_max": 0.4,
        "ins_bot_arousal_combat_max": 10.0,
        "ins_bot_arousal_firing_max": 10.0,
        "ins_bot_arousal_suppression_max": 12.0,
        "mp_conquer_last_man_standing_capture_speedup": 2.5,
        "mp_cp_proximity_distance": 4500.0,
        "mp_cp_proximity_distance_sabotage": 2500.0,
        "ins_bot_max_setup_gate_defend_range": 1500.0,
        "ins_bot_min_setup_gate_defend_range": 550.0,
        "sv_vote_issue_botcount_allowed": 0,
        "sv_vote_issue_botdifficulty_allowed": 0,
    }
)


def make_betterbots_policy_params(**overrides: Any) -> ScriptedPolicyParams:
    """Build ``ScriptedPolicyParams`` calibrated from the surveyed ``betterbots.cfg`` values.

    Maps recoil multiplier, aim-tracking base, and suppression-visibility threshold onto
    scripted tactical policy controls. Any explicit keyword argument overrides the preset.
    """
    recoil_mult = float(BETTERBOTS_PRESET["bot_recoil_multiplier"])
    aim_tracking = float(BETTERBOTS_PRESET["bot_aim_aimtracking_base"])
    suppress_vis = float(BETTERBOTS_PRESET["ins_bot_suppress_visible_requirement"])
    defaults: dict[str, Any] = {
        "aim_error_deg": 5.2 * (0.5 + 0.5 * recoil_mult),
        "max_yaw_step_deg": 18.0 * (0.5 + aim_tracking),
        "max_pitch_step_deg": 12.0 * (0.5 + aim_tracking),
        "cover_suppression_threshold": suppress_vis,
    }
    defaults.update(overrides)
    return ScriptedPolicyParams(**defaults)


def default_respawn_settings(
    *,
    profile: Literal["main", "test"] = "main",
    num_humans: int = 6,
) -> dict[str, SettingValue]:
    """Return active ``bm2_respawn`` settings matching the selected server profile."""
    if profile not in ("main", "test"):
        raise ValueError(f"profile must be 'main' or 'test', got {profile!r}")
    if num_humans < 1:
        raise ValueError(f"num_humans must be >= 1, got {num_humans}")
    counter_type = 2 if profile == "test" else 1
    return {
        "num_humans": int(num_humans),
        "lives_player_multiplier": 5,
        "reinforce_multiplier": 3,
        "reinforce_base": 18,
        "reinforce_time": 360.0,
        "reinforce_time_subsequent": 300.0,
        "delay_team_ins": 1.0,
        "counter_chance": 0.5,
        "counterattack_type": counter_type,
        "final_counterattack_type": counter_type,
        "min_counter_dur_sec": 40,
        "max_counter_dur_sec": 150,
        "final_counter_dur_sec": 180,
        "check_static_enemy": 25.0,
        "check_static_enemy_counter": 15.0,
        "idle_move_threshold": 150.0,
        "idle_obj_distance": 1000.0,
        "botspawn_objmax": 400.0,
        "botspawn_next": 0.25,
        "botspawn_capped": 500.0,
        "botspawn_counterfix": 400.0,
        "botspawn_secdist": 400.0,
        "botspawn_human_reject_dist": 1000.0,
        "defender_team": TEAM_INSURGENT,
        "attacker_team": TEAM_SECURITY,
    }


class RespawnExtState(NamedTuple):
    """Pure-JAX per-lane mutable state for the ``bm2_respawn`` plugin extension.

    All leaves carry leading batch axis ``B`` and strictly 32-bit or narrower dtypes.
    ``pending_respawn_timer`` uses ``-1.0`` for agents with no pending respawn, positive
    values while counting down, and ``0.0`` when eligible for the next 1-bot/s slot.
    """

    pool_size: jax.Array  # int32[B]  configured reinforcement pool size (5 * humans)
    remaining: jax.Array  # int32[B]  bot respawns remaining in the pool
    reinforce_countdown: jax.Array  # float32[B]  seconds until next wave refill check
    pending_respawn_timer: jax.Array  # float32[B, A]  per-bot respawn delay timer (-1 = inactive)
    last_bot_respawn_sec: jax.Array  # int32[B]  integer server second of last bot respawn
    counterattack_active: jax.Array  # bool[B]  True while plugin counterattack is active
    counterattack_timer: jax.Array  # float32[B]  remaining counterattack duration (s)
    idle_check_timer: jax.Array  # float32[B]  seconds until next idle-bot sweep
    idle_last_pos: jax.Array  # float32[B, A, 3]  anchor positions for idle-bot movement check


def _get_float(settings: SettingsMap, key: str, default: float) -> float:
    return float(settings.get(key, default))


def _get_int(settings: SettingsMap, key: str, default: int) -> int:
    return int(settings.get(key, default))


def _extract_obj_positions(
    tables: SimStaticTables,
    stage: jax.Array,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(active_obj[B,3], next_obj[B,3], prev_obj[B,3], is_final[B])``."""
    zones = tables.objective_zones
    if zones is None or int(zones.shape[-2]) == 0:
        zeros = jnp.zeros((batch_size, 3), dtype=jnp.float32)
        return zeros, zeros, zeros, jnp.ones((batch_size,), dtype=jnp.bool_)

    is_batched = zones.ndim == 3
    num_stages = int(zones.shape[1] if is_batched else zones.shape[0])
    stage_i32 = stage.astype(jnp.int32)
    cur_idx = jnp.clip(stage_i32, 0, num_stages - 1)
    nxt_idx = jnp.clip(stage_i32 + 1, 0, num_stages - 1)
    prv_idx = jnp.clip(stage_i32 - 1, 0, num_stages - 1)
    if is_batched:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        active = zones[b_idx, cur_idx, :3].astype(jnp.float32)
        nxt = zones[b_idx, nxt_idx, :3].astype(jnp.float32)
        prv = zones[b_idx, prv_idx, :3].astype(jnp.float32)
    else:
        active = zones[cur_idx, :3].astype(jnp.float32)
        nxt = zones[nxt_idx, :3].astype(jnp.float32)
        prv = zones[prv_idx, :3].astype(jnp.float32)
    is_final = (stage_i32 + 1) >= num_stages
    return active, nxt, prv, is_final


def _extract_defender_spawns(
    tables: SimStaticTables,
    stage: jax.Array,
    batch_size: int,
    fallback_active: jax.Array,
    fallback_next: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, int]:
    """Return ``(active_def_spawn[B,3], next_def_spawn[B,3], ca_def_spawn[B,3], num_stages)``."""
    spawns = tables.spawn_zones
    if spawns is None or spawns.ndim < 3 or int(spawns.shape[-3]) == 0:
        zones = tables.objective_zones
        n_stages = int(zones.shape[1] if zones.ndim == 3 else zones.shape[0]) if zones is not None else 1
        return fallback_active, fallback_next, fallback_next, max(n_stages, 1)

    num_stages = int(spawns.shape[-3])
    stage_i32 = stage.astype(jnp.int32)
    cur_idx = jnp.clip(stage_i32, 0, num_stages - 1)
    nxt_idx = jnp.clip(stage_i32 + 1, 0, num_stages - 1)
    ca_idx = counterattack_defender_spawn_stage(stage_i32, num_stages)
    if spawns.ndim == 4:
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        active = spawns[b_idx, cur_idx, 1, :3].astype(jnp.float32)
        nxt = spawns[b_idx, nxt_idx, 1, :3].astype(jnp.float32)
        ca_def = spawns[b_idx, ca_idx, 1, :3].astype(jnp.float32)
    else:
        active = spawns[cur_idx, 1, :3].astype(jnp.float32)
        nxt = spawns[nxt_idx, 1, :3].astype(jnp.float32)
        ca_def = spawns[ca_idx, 1, :3].astype(jnp.float32)
    return active, nxt, ca_def, num_stages


def _respawn_state_init(
    _key: jax.Array,
    batch_size: int,
    ctx: HookContext,
) -> RespawnExtState:
    """Allocate a freshly initialized ``RespawnExtState`` for ``batch_size`` lanes."""
    num_agents = ctx.config.caps.agents
    num_humans = _get_int(ctx.settings, "num_humans", 6)
    mult = _get_int(ctx.settings, "lives_player_multiplier", 5)
    reinforce_time = _get_float(ctx.settings, "reinforce_time", 360.0)
    idle_period = _get_float(ctx.settings, "check_static_enemy", 25.0)

    pool_val = jnp.int32(max(0, num_humans * mult))
    pool = jnp.full((batch_size,), pool_val, dtype=jnp.int32)
    return RespawnExtState(
        pool_size=pool,
        remaining=pool,
        reinforce_countdown=jnp.full((batch_size,), jnp.float32(reinforce_time), dtype=jnp.float32),
        pending_respawn_timer=jnp.full((batch_size, num_agents), jnp.float32(_NO_PENDING_TIMER), dtype=jnp.float32),
        last_bot_respawn_sec=jnp.full((batch_size,), jnp.int32(-1), dtype=jnp.int32),
        counterattack_active=jnp.zeros((batch_size,), dtype=jnp.bool_),
        counterattack_timer=jnp.zeros((batch_size,), dtype=jnp.float32),
        idle_check_timer=jnp.full((batch_size,), jnp.float32(idle_period), dtype=jnp.float32),
        idle_last_pos=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
    )


def _respawn_on_round_start(
    _key: jax.Array,
    state: SimState,
    _ext_state: Any,
    ctx: HookContext,
) -> tuple[SimState, RespawnExtState]:
    """Reset reinforcement pool, countdown, counterattack flag, and idle check timers."""
    batch_size, num_agents = state.agents.alive.shape
    num_humans = _get_int(ctx.settings, "num_humans", 6)
    mult = _get_int(ctx.settings, "lives_player_multiplier", 5)
    reinforce_time = _get_float(ctx.settings, "reinforce_time", 360.0)
    idle_period = _get_float(ctx.settings, "check_static_enemy", 25.0)

    pool_val = jnp.int32(max(0, num_humans * mult))
    pool = jnp.full((batch_size,), pool_val, dtype=jnp.int32)
    next_ext = RespawnExtState(
        pool_size=pool,
        remaining=pool,
        reinforce_countdown=jnp.full((batch_size,), jnp.float32(reinforce_time), dtype=jnp.float32),
        pending_respawn_timer=jnp.full((batch_size, num_agents), jnp.float32(_NO_PENDING_TIMER), dtype=jnp.float32),
        last_bot_respawn_sec=jnp.full((batch_size,), jnp.int32(-1), dtype=jnp.int32),
        counterattack_active=jnp.zeros((batch_size,), dtype=jnp.bool_),
        counterattack_timer=jnp.zeros((batch_size,), dtype=jnp.float32),
        idle_check_timer=jnp.full((batch_size,), jnp.float32(idle_period), dtype=jnp.float32),
        idle_last_pos=state.agents.pos.astype(jnp.float32),
    )
    return state, next_ext


def _respawn_on_spawn(
    _key: jax.Array,
    state: SimState,
    ext_state: Any,
    event: SpawnEvent,
    _ctx: HookContext,
) -> tuple[SimState, RespawnExtState]:
    """Reset idle anchor positions and clear pending timers for spawned agents."""
    rs: RespawnExtState = ext_state
    spawned = event.spawned.astype(jnp.bool_)
    next_idle_pos = jnp.where(spawned[..., None], state.agents.pos.astype(jnp.float32), rs.idle_last_pos)
    next_pending = jnp.where(spawned, jnp.float32(_NO_PENDING_TIMER), rs.pending_respawn_timer)
    return state, rs._replace(idle_last_pos=next_idle_pos, pending_respawn_timer=next_pending)


def _respawn_on_death(
    key: jax.Array,
    state: SimState,
    ext_state: Any,
    event: DeathEvent,
    ctx: HookContext,
) -> tuple[SimState, RespawnExtState]:
    """Schedule defender bot respawns and handle endless counterattack pool top-up."""
    rs: RespawnExtState = ext_state
    batch_size, num_agents = state.agents.alive.shape
    defender_team = _get_int(ctx.settings, "defender_team", TEAM_INSURGENT)
    delay_base = _get_float(ctx.settings, "delay_team_ins", 1.0)
    ca_type = _get_int(ctx.settings, "counterattack_type", 1)
    final_ca_type = _get_int(ctx.settings, "final_counterattack_type", 1)

    _, _, _, is_final = _extract_obj_positions(ctx.tables, state.objectives.stage, batch_size)
    is_defender = (state.agents.team == jnp.int8(defender_team)) & state.agents.active_mask
    def_died = event.died.astype(jnp.bool_) & is_defender
    any_def_died = jnp.any(def_died, axis=1)

    endless_ca = rs.counterattack_active & jnp.where(is_final, final_ca_type == 2, ca_type == 2)
    next_remaining = jnp.where(any_def_died & endless_ca, rs.pool_size + jnp.int32(1), rs.remaining)

    can_schedule = def_died & (next_remaining[:, None] > jnp.int32(0)) & (rs.pending_respawn_timer < jnp.float32(0.0))
    jitter = jax.random.uniform(key, (batch_size, num_agents), dtype=jnp.float32)
    delay = jnp.float32(delay_base) + jitter
    next_pending = jnp.where(can_schedule, delay, rs.pending_respawn_timer)
    return state, rs._replace(remaining=next_remaining, pending_respawn_timer=next_pending)


def _select_bot_spawn_pos(
    key: jax.Array,
    *,
    att_pos: jax.Array,
    alive_attacker: jax.Array,
    active_obj: jax.Array,
    prev_obj: jax.Array,
    active_def_spawn: jax.Array,
    next_def_spawn: jax.Array,
    ca_def_spawn: jax.Array | None = None,
    active_def_slots: jax.Array | None = None,
    next_def_slots: jax.Array | None = None,
    ca_def_slots: jax.Array | None = None,
    ca_active: jax.Array,
    is_final: jax.Array | None = None,
    num_agents: int,
    settings: SettingsMap,
) -> jax.Array:
    """Select active-objective, next-objective, or regressed final-counterattack defender spawns."""
    spawn_objmax = _get_float(settings, "botspawn_objmax", 400.0)
    spawn_next_prob = _get_float(settings, "botspawn_next", 0.25)
    spawn_counterfix = _get_float(settings, "botspawn_counterfix", 400.0)
    spawn_secdist = _get_float(settings, "botspawn_secdist", 400.0)
    spawn_reject_dist = _get_float(settings, "botspawn_human_reject_dist", 1000.0)

    batch_size = att_pos.shape[0]
    large_dist = jnp.float32(1.0e9)
    att_dist_obj = jnp.where(alive_attacker, jnp.linalg.norm(att_pos - active_obj[:, None, :], axis=-1), large_dist)
    human_near_obj = jnp.any(att_dist_obj <= jnp.float32(spawn_objmax), axis=1)

    att_dist_act_spawn = jnp.where(
        alive_attacker, jnp.linalg.norm(att_pos - active_def_spawn[:, None, :], axis=-1), large_dist
    )
    spawn_too_close_human = jnp.any(att_dist_act_spawn < jnp.float32(spawn_reject_dist), axis=1) | jnp.any(
        att_dist_act_spawn < jnp.float32(spawn_secdist), axis=1
    )
    act_near_prev_obj = jnp.linalg.norm(active_def_spawn - prev_obj, axis=-1) <= jnp.float32(spawn_counterfix)

    use_next_roll = jax.random.uniform(key, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(spawn_next_prob)
    use_next = jnp.where(
        ca_active[:, None],
        act_near_prev_obj[:, None],
        human_near_obj[:, None] | spawn_too_close_human[:, None] | use_next_roll,
    )
    act_target = active_def_spawn[:, None, :] if active_def_slots is None else active_def_slots
    nxt_target = next_def_spawn[:, None, :] if next_def_slots is None else next_def_slots
    base_pos = jnp.where(use_next[..., None], nxt_target, act_target)
    if is_final is None:
        return base_pos
    use_regressed = ca_active & is_final
    regressed_target = (
        ca_def_slots if ca_def_slots is not None else (nxt_target if ca_def_spawn is None else ca_def_spawn[:, None, :])
    )
    return jnp.where(use_regressed[:, None, None], regressed_target, base_pos)


def _step_reinforcement_and_counterattack(
    k_refill: jax.Array,
    k_ca_roll: jax.Array,
    k_ca_dur: jax.Array,
    rs: RespawnExtState,
    *,
    active_lane: jax.Array,
    stage_captured: jax.Array,
    is_final: jax.Array,
    alive_defender: jax.Array,
    dead_defender: jax.Array,
    agent_alive: jax.Array,
    agent_health: jax.Array,
    dt: jax.Array,
    settings: SettingsMap,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Update reinforcement refills, counterattack rolls/timers, and final-capture bot slay."""
    batch_size, num_agents = agent_alive.shape
    reinforce_mult = _get_int(settings, "reinforce_multiplier", 3)
    reinforce_base = _get_int(settings, "reinforce_base", 18)
    reinforce_time = _get_float(settings, "reinforce_time", 360.0)
    reinforce_subsequent = _get_float(settings, "reinforce_time_subsequent", 300.0)
    delay_base = _get_float(settings, "delay_team_ins", 1.0)
    counter_chance = _get_float(settings, "counter_chance", 0.5)
    min_ca_dur = _get_int(settings, "min_counter_dur_sec", 40)
    max_ca_dur = _get_int(settings, "max_counter_dur_sec", 150)
    final_ca_dur = _get_int(settings, "final_counter_dur_sec", 180)

    pool = rs.pool_size
    remaining = rs.remaining
    countdown = rs.reinforce_countdown
    pending = rs.pending_respawn_timer
    ca_active = rs.counterattack_active
    ca_timer = rs.counterattack_timer

    threshold = (pool // jnp.int32(reinforce_mult)) + jnp.int32(reinforce_base)
    should_tick_cd = active_lane & (remaining <= threshold)
    ticked_cd = jnp.where(should_tick_cd, jnp.maximum(countdown - dt, jnp.float32(0.0)), countdown)
    refill_hit = active_lane & should_tick_cd & (ticked_cd <= jnp.float32(0.0)) & (remaining < threshold)
    dead_bot_count = jnp.sum(dead_defender.astype(jnp.int32), axis=1)
    remaining = jnp.where(refill_hit, remaining + (pool // jnp.int32(4)) + dead_bot_count, remaining)
    countdown = jnp.where(refill_hit, jnp.float32(reinforce_subsequent), ticked_cd)
    refill_jitter = jax.random.uniform(k_refill, (batch_size, num_agents), dtype=jnp.float32)
    schedule_on_refill = refill_hit[:, None] & dead_defender & (pending < jnp.float32(0.0))
    pending = jnp.where(schedule_on_refill, jnp.float32(delay_base) + refill_jitter, pending)

    ca_ticked = jnp.where(active_lane & ca_active, jnp.maximum(ca_timer - dt, jnp.float32(0.0)), ca_timer)
    ca_ended = active_lane & ca_active & (ca_ticked <= jnp.float32(0.0))
    ca_active = jnp.where(ca_ended, jnp.bool_(False), ca_active)
    ca_timer = jnp.where(ca_ended, jnp.float32(0.0), ca_ticked)
    remaining = jnp.where(ca_ended, pool, remaining)
    countdown = jnp.where(ca_ended, jnp.float32(reinforce_time), countdown)

    captured = active_lane & stage_captured
    final_cap = captured & is_final
    normal_cap = captured & (~is_final)
    ca_roll = jax.random.uniform(k_ca_roll, (batch_size,), dtype=jnp.float32)
    ca_dur_roll = jax.random.randint(
        k_ca_dur, (batch_size,), minval=min_ca_dur, maxval=max_ca_dur + 1, dtype=jnp.int32
    ).astype(jnp.float32)
    start_normal_ca = normal_cap & (ca_roll < jnp.float32(counter_chance))
    remaining = jnp.where(normal_cap, pool, remaining)
    countdown = jnp.where(normal_cap, jnp.float32(reinforce_time), countdown)
    ca_active = jnp.where(
        final_cap | start_normal_ca,
        jnp.bool_(True),
        jnp.where(normal_cap, jnp.bool_(False), ca_active),
    )
    ca_timer = jnp.where(
        final_cap,
        jnp.float32(final_ca_dur),
        jnp.where(start_normal_ca, ca_dur_roll, jnp.where(normal_cap, jnp.float32(0.0), ca_timer)),
    )

    kill_on_final = final_cap[:, None] & alive_defender
    remaining = jnp.where(final_cap, jnp.int32(0), remaining)
    next_alive = jnp.where(kill_on_final, jnp.bool_(False), agent_alive)
    next_health = jnp.where(kill_on_final, jnp.float32(0.0), agent_health)
    pending = jnp.where(kill_on_final, jnp.float32(_NO_PENDING_TIMER), pending)
    return remaining, countdown, pending, ca_active, ca_timer, next_alive, next_health


def _step_idle_check(
    k_idle_jitter: jax.Array,
    *,
    active_lane: jax.Array,
    ca_active: jax.Array,
    is_defender: jax.Array,
    next_alive: jax.Array,
    next_health: jax.Array,
    pending: jax.Array,
    remaining: jax.Array,
    idle_timer: jax.Array,
    idle_pos: jax.Array,
    agent_pos: jax.Array,
    active_obj: jax.Array,
    dt: jax.Array,
    settings: SettingsMap,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run periodic idle-bot check (25s normal / 15s counterattack), slaying and refunding."""
    batch_size, num_agents = next_alive.shape
    delay_base = _get_float(settings, "delay_team_ins", 1.0)
    idle_period_normal = _get_float(settings, "check_static_enemy", 25.0)
    idle_period_counter = _get_float(settings, "check_static_enemy_counter", 15.0)
    idle_move_thresh = _get_float(settings, "idle_move_threshold", 150.0)
    idle_obj_dist = _get_float(settings, "idle_obj_distance", 1000.0)

    idle_ticked = jnp.where(active_lane, jnp.maximum(idle_timer - dt, jnp.float32(0.0)), idle_timer)
    do_idle_check = active_lane & (idle_ticked <= jnp.float32(0.0))
    cur_alive_def = is_defender & next_alive
    moved_dist = jnp.linalg.norm(agent_pos - idle_pos, axis=-1)
    dist_to_obj = jnp.linalg.norm(agent_pos - active_obj[:, None, :], axis=-1)
    idle_slay = (
        do_idle_check[:, None]
        & cur_alive_def
        & (moved_dist <= jnp.float32(idle_move_thresh))
        & (dist_to_obj > jnp.float32(idle_obj_dist))
    )
    remaining = remaining + jnp.sum(idle_slay.astype(jnp.int32), axis=1)
    next_alive = jnp.where(idle_slay, jnp.bool_(False), next_alive)
    next_health = jnp.where(idle_slay, jnp.float32(0.0), next_health)
    idle_jitter = jax.random.uniform(k_idle_jitter, (batch_size, num_agents), dtype=jnp.float32)
    pending = jnp.where(idle_slay, jnp.float32(delay_base) + idle_jitter, pending)
    idle_pos = jnp.where((do_idle_check[:, None] & cur_alive_def)[..., None], agent_pos, idle_pos)
    next_idle_period = jnp.where(ca_active, jnp.float32(idle_period_counter), jnp.float32(idle_period_normal))
    idle_timer = jnp.where(do_idle_check, next_idle_period, idle_ticked)
    return remaining, pending, next_alive, next_health, idle_timer, idle_pos


def _respawn_on_tick(
    key: jax.Array,
    state: SimState,
    ext_state: Any,
    event: TickEvent,
    ctx: HookContext,
) -> tuple[SimState, RespawnExtState]:
    """Run reinforcement refills, counterattack rolls/timers, idle sweeps, and throttled respawns."""
    rs: RespawnExtState = ext_state
    batch_size, num_agents = state.agents.alive.shape
    dt = jnp.float32(event.dt)
    active_lane = event.active_lane.astype(jnp.bool_)
    defender_team = _get_int(ctx.settings, "defender_team", TEAM_INSURGENT)
    attacker_team = _get_int(ctx.settings, "attacker_team", TEAM_SECURITY)

    k_refill, k_ca_roll, k_ca_dur, k_idle_jitter, k_spawn_next, k_kit = jax.random.split(key, 6)
    active_obj, next_obj, prev_obj, is_final = _extract_obj_positions(ctx.tables, state.objectives.stage, batch_size)
    active_def_spawn, next_def_spawn, ca_def_spawn, num_stages = _extract_defender_spawns(
        ctx.tables, state.objectives.stage, batch_size, active_obj, next_obj
    )

    agents = state.agents
    agent_pos = agents.pos.astype(jnp.float32)
    is_defender = (agents.team == jnp.int8(defender_team)) & agents.active_mask
    is_attacker = (agents.team == jnp.int8(attacker_team)) & agents.active_mask
    alive_defender = is_defender & agents.alive
    dead_defender = is_defender & (~agents.alive)
    alive_attacker = is_attacker & agents.alive

    remaining, countdown, pending, ca_active, ca_timer, next_alive, next_health = _step_reinforcement_and_counterattack(
        k_refill,
        k_ca_roll,
        k_ca_dur,
        rs,
        active_lane=active_lane,
        stage_captured=event.stage_captured.astype(jnp.bool_),
        is_final=is_final,
        alive_defender=alive_defender,
        dead_defender=dead_defender,
        agent_alive=agents.alive,
        agent_health=agents.health,
        dt=dt,
        settings=ctx.settings,
    )
    remaining, pending, next_alive, next_health, idle_timer, idle_pos = _step_idle_check(
        k_idle_jitter,
        active_lane=active_lane,
        ca_active=ca_active,
        is_defender=is_defender,
        next_alive=next_alive,
        next_health=next_health,
        pending=pending,
        remaining=remaining,
        idle_timer=rs.idle_check_timer,
        idle_pos=rs.idle_last_pos,
        agent_pos=agent_pos,
        active_obj=active_obj,
        dt=dt,
        settings=ctx.settings,
    )

    # Advance pending respawn timers and enforce at most 1 bot respawn per integer server second.
    is_pending = active_lane[:, None] & is_defender & (~next_alive) & (pending >= jnp.float32(0.0))
    pending = jnp.where(is_pending, jnp.maximum(pending - dt, jnp.float32(0.0)), pending)
    current_sec = jnp.floor(event.tick.astype(jnp.float32) * dt).astype(jnp.int32)
    eligible = is_pending & (pending <= jnp.float32(0.0)) & (remaining[:, None] > jnp.int32(0))
    can_spawn = active_lane & (current_sec > rs.last_bot_respawn_sec) & jnp.any(eligible, axis=1)
    chosen_idx = jnp.argmax(eligible.astype(jnp.int32), axis=1)
    chosen = can_spawn[:, None] & (jnp.arange(num_agents, dtype=jnp.int32)[None, :] == chosen_idx[:, None])

    stage_i32 = state.objectives.stage.astype(jnp.int32)
    ca_def_stage = counterattack_defender_spawn_stage(stage_i32, num_stages)
    active_def_slots = select_stage_spawn_slots(ctx.tables, stage_i32, is_attacker)
    next_def_slots = select_stage_spawn_slots(ctx.tables, stage_i32 + jnp.int32(1), is_attacker)
    ca_def_slots = select_stage_spawn_slots(ctx.tables, ca_def_stage, is_attacker)
    spawn_pos = snap_pos_to_floor_z(
        _select_bot_spawn_pos(
            k_spawn_next,
            att_pos=agent_pos,
            alive_attacker=alive_attacker,
            active_obj=active_obj,
            prev_obj=prev_obj,
            active_def_spawn=active_def_spawn,
            next_def_spawn=next_def_spawn,
            ca_def_spawn=ca_def_spawn,
            active_def_slots=active_def_slots,
            next_def_slots=next_def_slots,
            ca_def_slots=ca_def_slots,
            ca_active=ca_active,
            is_final=is_final,
            num_agents=num_agents,
            settings=ctx.settings,
        ),
        ctx.tables,
    )
    fresh_frag_stock = sample_kit_frag_stock(k_kit, agents.team, ctx.tables, attacking_team=attacker_team)
    fresh_ord_stock, _, _ = squad_ordnance_kits(
        jax.random.fold_in(key, 1),
        fresh_frag_stock,
        agents.team,
        ctx.tables,
        attacking_team=attacker_team,
        existing_ub_kind=agents.weapon.underbarrel_kind,
    )
    fresh_inc_impact = squad_incendiary_impact_detonate(agents.team, attacking_team=attacker_team)
    next_ub_ammo = jnp.where(
        chosen & (agents.weapon.underbarrel_kind > jnp.int8(0)),
        jnp.int16(DEFAULT_UNDERBARREL_AMMO),
        agents.weapon.underbarrel_ammo,
    ).astype(jnp.int16)
    next_agents = agents._replace(
        pos=jnp.where(chosen[..., None], spawn_pos, agents.pos),
        vel=jnp.where(chosen[..., None], jnp.zeros_like(agents.vel), agents.vel),
        alive=jnp.where(chosen, jnp.bool_(True), next_alive),
        health=jnp.where(chosen, jnp.float32(FULL_HEALTH), next_health),
        weapon=agents.weapon._replace(underbarrel_ammo=next_ub_ammo),
        frag_stock=jnp.where(chosen, fresh_frag_stock, agents.frag_stock).astype(jnp.int16),
        ordnance_stock=jnp.where(chosen[..., None], fresh_ord_stock, agents.ordnance_stock).astype(jnp.int16),
        throw_busy_timer=jnp.where(chosen, jnp.float32(0.0), agents.throw_busy_timer).astype(jnp.float32),
        cooking_kind=jnp.where(chosen, jnp.int8(0), agents.cooking_kind).astype(jnp.int8),
        cooking_hold_ticks=jnp.where(chosen, jnp.int16(0), agents.cooking_hold_ticks).astype(jnp.int16),
        cooking_underhand=jnp.where(chosen, jnp.bool_(False), agents.cooking_underhand),
        incendiary_impact_detonate=jnp.where(chosen, fresh_inc_impact, agents.incendiary_impact_detonate),
    )
    next_ext = RespawnExtState(
        pool_size=rs.pool_size,
        remaining=jnp.where(can_spawn, jnp.maximum(remaining - jnp.int32(1), jnp.int32(0)), remaining),
        reinforce_countdown=countdown,
        pending_respawn_timer=jnp.where(chosen, jnp.float32(_NO_PENDING_TIMER), pending),
        last_bot_respawn_sec=jnp.where(can_spawn, current_sec, rs.last_bot_respawn_sec),
        counterattack_active=ca_active,
        counterattack_timer=ca_timer,
        idle_check_timer=idle_timer,
        idle_last_pos=jnp.where(chosen[..., None], spawn_pos, idle_pos),
    )
    next_pickups = (
        None
        if state.pickups is None
        else state.pickups._replace(
            grenade_stock=jnp.where(
                chosen[..., None], jnp.zeros_like(state.pickups.grenade_stock), state.pickups.grenade_stock
            )
        )
    )
    return (
        state._replace(
            agents=next_agents, pickups=next_pickups, objectives=state.objectives._replace(counterattack=ca_active)
        ),
        next_ext,
    )


def make_respawn_extension(
    *,
    profile: Literal["main", "test"] = "main",
    num_humans: int = 6,
    settings: Mapping[str, SettingValue] | None = None,
) -> PluginExtensionSpec:
    """Create the ``bm2_respawn`` ``PluginExtensionSpec`` for the unified simulator core."""
    merged = default_respawn_settings(profile=profile, num_humans=num_humans)
    if settings is not None:
        merged.update(settings)
    return PluginExtensionSpec(
        name=RESPAWN_PLUGIN_NAME,
        version=RESPAWN_PLUGIN_VERSION,
        hooks=("state_init", "on_round_start", "on_death", "on_tick", "on_spawn"),
        default_settings=merged,
        state_init=_respawn_state_init,
        on_round_start=_respawn_on_round_start,
        on_death=_respawn_on_death,
        on_tick=_respawn_on_tick,
        on_spawn=_respawn_on_spawn,
    )


__all__ = [
    "BETTERBOTS_PRESET",
    "RESPAWN_PLUGIN_NAME",
    "RESPAWN_PLUGIN_VERSION",
    "RespawnExtState",
    "default_respawn_settings",
    "make_betterbots_policy_params",
    "make_respawn_extension",
]
