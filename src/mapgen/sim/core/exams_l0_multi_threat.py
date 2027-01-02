"""Outcome-based asymmetric multi-threat L0 exam evaluator.

Measures whether a standalone Level-0 policy naturally learns threat prioritization
(e.g., high-lethality RPG/40mm launchers vs rifles/MGs/shotguns vs pistols, enemies
aiming directly at the bot vs flanking/looking away, and outnumbered matchups ``1v2``,
``1v3``, ``2v3``, ``2v4``) strictly from outcome metrics with zero target-order or
path-specific grading.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core._movement_constants import wrap_yaw
from mapgen.sim.core.adapters import FLAT_ACTION_DIM, _validate_controlled_agent
from mapgen.sim.core.ballistics import (
    LAUNCHER_CLASS_ROCKET,
    BallisticsTables,
    LauncherTables,
    default_ballistics_tables,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy
from mapgen.sim.core.exams_eval import (
    _BASELINE_KIND_MAP,
    _BASELINE_SCRIPTED,
    _EXAM_WHILE_CHUNK_SIZE,
    _chunked_while_loop,
    _ExamCarry,
    _extract_policy_meta,
    _flat_act_cap,
    _PolicyStaticMeta,
    _select_exam_policy_action,
)
from mapgen.sim.core.exams_l0_spawn import (
    _broadcast_area_tables,
    _clamp_xy_to_rect,
    _extract_walk_target_areas,
    _look_angles_toward,
    _place_combat_enemies,
    _refresh_combat_perception,
    _sample_from_tier,
    _select_engagement_areas,
)
from mapgen.sim.core.exams_metrics import (
    _LIVES_RATIO_EPS,
    _PITCH_HIST_BINS,
    _VALID_EXAM_MODES,
    CoreExamConfig,
    ExamMode,
    _nearest_visible_enemy_errors,
)
from mapgen.sim.core.explosives import (
    DEFAULT_GL_ARMING_DISTANCE,
    NUM_ORD_KINDS,
    ORD_GL_40MM,
    ORD_ROCKET,
)
from mapgen.sim.core.hierarchy import empty_l1_directive
from mapgen.sim.core.map_bridge import (
    CommonMapPadTarget,
    MapSpec,
    compute_common_map_pad_target,
    stage_map_spec_for_device,
)
from mapgen.sim.core.movement import _sample_hullfield_floor
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    MAX_SPARE_MAGS,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    UNDERBARREL_M203_HE,
    UNDERBARREL_NONE,
    WEAPON_SLOT_PRIMARY,
    WEAPON_SLOT_SECONDARY,
    SimConfig,
    SimState,
    SimStaticTables,
    init_spare_mags,
)
from mapgen.sim.core.step import SimAction, sim_reset, sim_step
from mapgen.sim.env_contract import PRNGKey
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.rl_norm import RunningStats
from mapgen.sim.rl_trainer_core import ActorCriticParams

# Stratified asymmetric matchup presets: (num_scripted_allies, num_enemies) alongside controlled_agent.
# Yields 1v2, 1v3, 2v3, and 2v4 across the batch (requiring at most 6 agent slots).
MULTI_THREAT_MATCHUPS: Final[tuple[tuple[int, int], ...]] = (
    (0, 2),  # 1v2
    (0, 3),  # 1v3
    (1, 3),  # 2v3
    (1, 4),  # 2v4
)
MULTI_THREAT_MAX_AGENTS: Final[int] = max(1 + allies + enemies for allies, enemies in MULTI_THREAT_MATCHUPS)

# Enemy weapon archetypes stratified across multi-threat scenarios.
ARCHETYPE_PISTOL: Final[int] = 0
ARCHETYPE_RIFLE: Final[int] = 1
ARCHETYPE_SHOTGUN: Final[int] = 2
ARCHETYPE_MG: Final[int] = 3
ARCHETYPE_GL_40MM: Final[int] = 4
ARCHETYPE_RPG: Final[int] = 5
NUM_WEAPON_ARCHETYPES: Final[int] = 6

_MG_MIN_CLIP_SIZE: Final[int] = 45
_DEFAULT_MULTI_THREAT_RANGE: Final[tuple[float, float]] = (150.0, 1600.0)
_DEFAULT_MULTI_THREAT_OCCLUDED_PROB: Final[float] = 0.20
_DEFAULT_MULTI_THREAT_LONG_RANGE_PROB: Final[float] = 0.35
_DEFAULT_MULTI_THREAT_SPAWN_JITTER: Final[float] = 24.0
_DEFAULT_MULTI_THREAT_CTRL_AIM_JITTER_DEG: Final[float] = 25.0
_DEFAULT_MULTI_THREAT_CTRL_OFF_AXIS_PROB: Final[float] = 0.25
_LAUNCHER_FIRE_MAX_YAW_ERR_DEG: Final[float] = 22.0
_LAUNCHER_GL_MIN_DIST_U: Final[float] = DEFAULT_GL_ARMING_DISTANCE + 20.0
_LAUNCHER_INITIAL_STOCK: Final[int] = 2


@dataclass(frozen=True, slots=True)
class L0MultiThreatMetrics:
    """Strictly outcome-based metrics for the asymmetric multi-threat L0 exam.

    Never grades target order or kill sequence — evaluates survival, elimination,
    remaining health, time alive, kills/deaths, and damage taken across varied
    weapon mixes, facing angles, ranges, and outnumbered matchups.
    """

    win_rate: float
    survival_rate: float
    mean_remaining_hp: float
    mean_time_alive_s: float
    kills_per_episode: float
    deaths_per_episode: float
    kd_ratio: float
    mean_damage_taken: float
    episodes: int


class _MultiThreatCarry(NamedTuple):
    """Pure-JAX ``jax.lax.while_loop`` carry for a batched multi-threat exam rollout."""

    state: SimState
    policy_hidden: jax.Array  # float32[B, H_pol]
    lower_hidden: jax.Array  # float32[B, H_low]
    last_policy_action: jax.Array  # float32[B, D_pol]
    active_directive: object  # L1Directive
    done: jax.Array  # bool[B]
    won: jax.Array  # bool[B]
    kills: jax.Array  # float32[B]
    deaths: jax.Array  # float32[B]
    damage_taken: jax.Array  # float32[B]
    alive_ticks: jax.Array  # float32[B]


class _MultiThreatBatchOut(NamedTuple):
    """Per-lane raw outcome vectors returned by :func:`_eval_l0_multi_threat_rollout_jit`."""

    won: jax.Array  # float32[B]
    survived: jax.Array  # float32[B]
    remaining_hp: jax.Array  # float32[B]
    time_alive_s: jax.Array  # float32[B]
    kills: jax.Array  # float32[B]
    deaths: jax.Array  # float32[B]
    damage_taken: jax.Array  # float32[B]


def _assign_multi_threat_teams(
    state: SimState,
    *,
    controlled_agent: int,
    target_allies: jax.Array,
    target_enemies: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Assign per-lane ``(new_team[B, A], is_ctrl[B, A], keep_ally[B, A], keep_enemy[B, A])``.

    Promotes excess unused ally slots to the enemy team when compact ``caps.agents``
    (e.g., 6 agents for ``2v4``) needs more enemy slots than half of ``caps.agents``.
    """
    batch_size, num_agents = state.agents.alive.shape
    ctrl_team = state.agents.team[:, controlled_agent : controlled_agent + 1]
    enemy_team = jnp.where(
        ctrl_team == jnp.int8(TEAM_SECURITY),
        jnp.int8(TEAM_INSURGENT),
        jnp.int8(TEAM_SECURITY),
    )
    raw_ctrl_team = state.agents.active_mask & (state.agents.team == ctrl_team) & (state.agents.team != TEAM_NONE)
    raw_enemy = state.agents.active_mask & (state.agents.team != ctrl_team) & (state.agents.team != TEAM_NONE)

    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    is_ctrl = raw_ctrl_team & (agent_idx == jnp.int32(controlled_agent))
    raw_ally = raw_ctrl_team & (~is_ctrl)

    avail_enemies = jnp.sum(raw_enemy.astype(jnp.int32), axis=1)
    need_extra = jnp.maximum(target_enemies - avail_enemies, jnp.int32(0))
    ally_rank = jnp.cumsum(raw_ally.astype(jnp.int32), axis=1)
    spare_ally = raw_ally & (ally_rank > target_allies[:, None])
    promote = spare_ally & (jnp.cumsum(spare_ally.astype(jnp.int32), axis=1) <= need_extra[:, None])

    new_team = jnp.where(promote, enemy_team, state.agents.team).astype(jnp.int8)
    final_raw_ally = raw_ally & (~promote)
    final_raw_enemy = raw_enemy | promote

    keep_ally = final_raw_ally & (jnp.cumsum(final_raw_ally.astype(jnp.int32), axis=1) <= target_allies[:, None])
    keep_enemy = final_raw_enemy & (jnp.cumsum(final_raw_enemy.astype(jnp.int32), axis=1) <= target_enemies[:, None])
    del batch_size
    return new_team, is_ctrl, keep_ally, keep_enemy


def _weapon_class_masks(wt: BallisticsTables) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return boolean ``(pistol_mask, rifle_mask, shotgun_mask, mg_mask)`` of shape ``[W]``."""
    num_weapons = int(wt.clip_size.shape[0])
    all_valid = jnp.ones((num_weapons,), dtype=jnp.bool_)

    if wt.secondary_weapon_ids is not None and int(wt.secondary_weapon_ids.shape[0]) > 0:
        sec_ids = jnp.clip(wt.secondary_weapon_ids.astype(jnp.int32), 0, num_weapons - 1)
        is_sec = jnp.zeros((num_weapons,), dtype=jnp.bool_).at[sec_ids].set(True)
    else:
        is_sec = jnp.zeros((num_weapons,), dtype=jnp.bool_)

    is_sg = wt.is_shotgun.astype(jnp.bool_) if wt.is_shotgun is not None else jnp.zeros((num_weapons,), dtype=jnp.bool_)
    is_mg = (wt.clip_size >= jnp.int16(_MG_MIN_CLIP_SIZE)) & (~is_sec) & (~is_sg)
    is_rifle = (~is_sec) & (~is_sg) & (~is_mg)

    pistol_mask = jnp.where(jnp.any(is_sec), is_sec, all_valid)
    shotgun_mask = jnp.where(jnp.any(is_sg), is_sg, all_valid)
    mg_mask = jnp.where(jnp.any(is_mg), is_mg, all_valid)
    rifle_mask = jnp.where(jnp.any(is_rifle), is_rifle, all_valid)
    return pistol_mask, rifle_mask, shotgun_mask, mg_mask


def _assign_multi_threat_loadouts(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    *,
    is_ctrl: jax.Array,
    is_enemy: jax.Array,
) -> SimState:
    """Assign varied weapon classes (pistol, rifle, shotgun, MG, 40mm GL, RPG) across active enemies."""
    batch_size, num_agents = state.agents.alive.shape
    wt = tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    num_weapons = int(wt.clip_size.shape[0])
    pistol_mask, rifle_mask, shotgun_mask, mg_mask = _weapon_class_masks(wt)

    k_pistol, k_rifle, k_sg, k_mg = jax.random.split(key, 4)
    pistol_wids = _sample_from_tier(
        k_pistol, jnp.broadcast_to(pistol_mask[None, None, :], (batch_size, num_agents, num_weapons))
    )
    rifle_wids = _sample_from_tier(
        k_rifle, jnp.broadcast_to(rifle_mask[None, None, :], (batch_size, num_agents, num_weapons))
    )
    sg_wids = _sample_from_tier(
        k_sg, jnp.broadcast_to(shotgun_mask[None, None, :], (batch_size, num_agents, num_weapons))
    )
    mg_wids = _sample_from_tier(k_mg, jnp.broadcast_to(mg_mask[None, None, :], (batch_size, num_agents, num_weapons)))

    # Stratify archetypes across lanes and enemy ranks so every multi-enemy fight is asymmetric
    # and every batch of >= 6 lanes covers all 6 weapon archetypes.
    lane_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    enemy_rank = jnp.cumsum(is_enemy.astype(jnp.int32), axis=1)
    archetype = (lane_idx + jnp.maximum(enemy_rank - jnp.int32(1), jnp.int32(0)) * jnp.int32(2)) % jnp.int32(
        NUM_WEAPON_ARCHETYPES
    )

    lt = wt.launcher_tables if isinstance(wt.launcher_tables, LauncherTables) else None
    has_rocket_row = (
        bool(lt is not None and int(lt.blast_damage.shape[0]) > 0)
        and jnp.any(lt.ordnance_class.astype(jnp.int32) == jnp.int32(LAUNCHER_CLASS_ROCKET))
        if lt is not None
        else jnp.bool_(False)
    )

    is_arch_pistol = is_enemy & (archetype == jnp.int32(ARCHETYPE_PISTOL))
    is_arch_sg = is_enemy & (archetype == jnp.int32(ARCHETYPE_SHOTGUN))
    is_arch_mg = is_enemy & (archetype == jnp.int32(ARCHETYPE_MG))
    is_arch_gl = is_enemy & (archetype == jnp.int32(ARCHETYPE_GL_40MM))
    is_arch_rpg = is_enemy & (archetype == jnp.int32(ARCHETYPE_RPG))

    # For RPG enemies on tables with LauncherTables, weapon_id = -1 + ORD_ROCKET stock triggers
    # agent_enemy_weapon_props' rocket launcher row so L0 observes the RPG threat directly, while
    # keeping a backup pistol in other_slot_weapon_id once rockets are spent.
    rpg_wid = jnp.where(has_rocket_row, jnp.int32(-1), rifle_wids)
    enemy_wid = jnp.where(
        is_arch_pistol,
        pistol_wids,
        jnp.where(
            is_arch_sg,
            sg_wids,
            jnp.where(
                is_arch_mg,
                mg_wids,
                jnp.where(is_arch_rpg, rpg_wid, rifle_wids),
            ),
        ),
    ).astype(jnp.int32)

    w = state.agents.weapon
    new_wid = jnp.where(is_enemy, enemy_wid, jnp.where(is_ctrl, rifle_wids, w.weapon_id)).astype(jnp.int32)
    wid_safe = jnp.clip(new_wid, 0, num_weapons - 1)
    clip_size = wt.clip_size[wid_safe].astype(jnp.int16)
    is_single = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        if wt.single_round is None
        else wt.single_round[wid_safe].astype(jnp.bool_)
    )

    is_pure_rpg = is_arch_rpg & has_rocket_row
    new_clip = jnp.where(is_pure_rpg, jnp.int16(0), clip_size).astype(jnp.int16)
    reserve_total = jnp.where(is_pure_rpg, jnp.int16(0), (clip_size.astype(jnp.int32) * jnp.int32(3)).astype(jnp.int16))
    new_spares = jnp.where(
        is_single[..., None] | is_pure_rpg[..., None],
        jnp.zeros((batch_size, num_agents, MAX_SPARE_MAGS), dtype=jnp.int16),
        init_spare_mags(reserve_total, clip_size, max_mags=MAX_SPARE_MAGS),
    )
    new_reserve = jnp.where(
        is_single | is_pure_rpg,
        reserve_total,
        jnp.sum(new_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
    ).astype(jnp.int16)

    pistol_safe = jnp.clip(pistol_wids, 0, num_weapons - 1)
    pistol_clip = wt.clip_size[pistol_safe].astype(jnp.int16)
    pistol_res = (pistol_clip.astype(jnp.int32) * jnp.int32(3)).astype(jnp.int16)
    pistol_spares = init_spare_mags(pistol_res, pistol_clip, max_mags=MAX_SPARE_MAGS)

    new_slot = jnp.where(is_enemy | is_ctrl, jnp.int8(WEAPON_SLOT_PRIMARY), w.slot).astype(jnp.int8)
    new_other_wid = jnp.where(is_enemy | is_ctrl, pistol_wids, w.other_slot_weapon_id).astype(jnp.int32)
    new_other_clip = jnp.where(is_enemy | is_ctrl, pistol_clip, w.other_slot_clip).astype(jnp.int16)
    new_other_res = jnp.where(is_enemy | is_ctrl, pistol_res, w.other_slot_reserve).astype(jnp.int16)
    new_other_spares = jnp.where((is_enemy | is_ctrl)[..., None], pistol_spares, w.other_slot_spare_mags).astype(
        jnp.int16
    )

    new_ub_kind = jnp.where(is_arch_gl, jnp.int8(UNDERBARREL_M203_HE), jnp.int8(UNDERBARREL_NONE)).astype(jnp.int8)
    new_ub_ammo = jnp.where(is_arch_gl, jnp.int16(_LAUNCHER_INITIAL_STOCK), jnp.int16(0)).astype(jnp.int16)

    ord_stock = state.agents.ordnance_stock.astype(jnp.int16)
    ord_stock = ord_stock.at[:, :, ORD_ROCKET].set(
        jnp.where(is_arch_rpg, jnp.int16(_LAUNCHER_INITIAL_STOCK), jnp.int16(0))
    )
    ord_stock = ord_stock.at[:, :, ORD_GL_40MM].set(
        jnp.where(is_arch_gl, jnp.int16(_LAUNCHER_INITIAL_STOCK), jnp.int16(0))
    )

    updated_weapon = w._replace(
        slot=new_slot,
        weapon_id=new_wid,
        ammo_in_clip=jnp.where(is_enemy | is_ctrl, new_clip, w.ammo_in_clip).astype(jnp.int16),
        ammo_reserve=jnp.where(is_enemy | is_ctrl, new_reserve, w.ammo_reserve).astype(jnp.int16),
        spare_mags=jnp.where((is_enemy | is_ctrl)[..., None], new_spares, w.spare_mags).astype(jnp.int16),
        ammo_estimate=jnp.where(is_enemy | is_ctrl, new_clip.astype(jnp.float32), w.ammo_estimate).astype(jnp.float32),
        spread=jnp.where(is_enemy | is_ctrl, wt.spread_hip[wid_safe].astype(jnp.float32), w.spread).astype(jnp.float32),
        other_slot_weapon_id=new_other_wid,
        other_slot_clip=new_other_clip,
        other_slot_reserve=new_other_res,
        other_slot_spare_mags=new_other_spares,
        underbarrel_kind=jnp.where(is_enemy | is_ctrl, new_ub_kind, w.underbarrel_kind).astype(jnp.int8),
        underbarrel_ammo=jnp.where(is_enemy | is_ctrl, new_ub_ammo, w.underbarrel_ammo).astype(jnp.int16),
    )
    updated_agents = state.agents._replace(
        weapon=updated_weapon,
        ordnance_stock=ord_stock,
    )
    return state._replace(agents=updated_agents)


def _sample_multi_threat_facing(
    key: PRNGKey,
    state: SimState,
    new_pos: jax.Array,
    look_target: jax.Array,
    *,
    is_ctrl: jax.Array,
    is_enemy: jax.Array,
    keep_mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Sample asymmetric facing: mix enemies aiming directly at the bot vs flanking vs looking away."""
    batch_size, num_agents = state.agents.alive.shape
    k_ctrl_j, k_ctrl_off, k_ctrl_ry, k_dir, k_flank, k_away, k_sign = jax.random.split(key, 7)

    base_yaw, base_pitch = _look_angles_toward(new_pos, look_target)
    ctrl_jit = jax.random.uniform(
        k_ctrl_j,
        (batch_size, num_agents),
        dtype=jnp.float32,
        minval=-_DEFAULT_MULTI_THREAT_CTRL_AIM_JITTER_DEG,
        maxval=_DEFAULT_MULTI_THREAT_CTRL_AIM_JITTER_DEG,
    )
    ctrl_off = jax.random.uniform(k_ctrl_off, (batch_size,), dtype=jnp.float32) < jnp.float32(
        _DEFAULT_MULTI_THREAT_CTRL_OFF_AXIS_PROB
    )
    ctrl_rand_yaw = jax.random.uniform(k_ctrl_ry, (batch_size,), dtype=jnp.float32, minval=-180.0, maxval=180.0)
    ctrl_yaw = jnp.where(ctrl_off[:, None], ctrl_rand_yaw[:, None], wrap_yaw(base_yaw + ctrl_jit))
    ctrl_pitch = base_pitch

    # Enemies get stratified facing buckets rotated by lane so every multi-enemy scenario
    # mixes direct-aim threats with flanking and looking-away enemies.
    lane_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    enemy_rank = jnp.cumsum(is_enemy.astype(jnp.int32), axis=1)
    facing_bucket = (lane_idx + enemy_rank) % jnp.int32(3)

    sign = jnp.where(
        jax.random.uniform(k_sign, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(0.5),
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    direct_off = jax.random.uniform(k_dir, (batch_size, num_agents), dtype=jnp.float32, minval=-12.0, maxval=12.0)
    flank_off = sign * jax.random.uniform(
        k_flank, (batch_size, num_agents), dtype=jnp.float32, minval=45.0, maxval=110.0
    )
    away_off = sign * jax.random.uniform(
        k_away, (batch_size, num_agents), dtype=jnp.float32, minval=120.0, maxval=180.0
    )

    enemy_off = jnp.where(
        facing_bucket == jnp.int32(0),
        direct_off,
        jnp.where(facing_bucket == jnp.int32(1), flank_off, away_off),
    )
    enemy_yaw = wrap_yaw(base_yaw + enemy_off)
    enemy_pitch = jnp.where(
        facing_bucket == jnp.int32(0),
        base_pitch,
        jnp.where(facing_bucket == jnp.int32(1), base_pitch * jnp.float32(0.5), jnp.float32(0.0)),
    )

    target_yaw = jnp.where(is_ctrl, ctrl_yaw, jnp.where(is_enemy, enemy_yaw, base_yaw))
    target_pitch = jnp.where(is_ctrl, ctrl_pitch, jnp.where(is_enemy, enemy_pitch, base_pitch))
    new_yaw = jnp.where(keep_mask, target_yaw, state.agents.yaw).astype(jnp.float32)
    new_pitch = jnp.where(keep_mask, target_pitch, state.agents.pitch).astype(jnp.float32)
    return new_yaw, new_pitch


def _reset_multi_threat_scenarios(
    key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    *,
    batch_size: int,
    controlled_agent: int = 0,
    scripted_viewer_mask: jax.Array | None = None,
) -> SimState:
    """Build a diverse batched multi-threat initial :class:`SimState` (pure JAX, zero host sync)."""
    k_reset, k_areas, k_jit, k_place, k_view, k_loadout, k_perc = jax.random.split(key, 7)
    base_state, _ = sim_reset(
        k_reset,
        tables,
        config,
        batch_size=batch_size,
        rules=rules,
        skip_perception=True,
        skip_obs=True,
        scripted_viewer_mask=scripted_viewer_mask,
    )
    num_agents = int(base_state.agents.alive.shape[1])

    matchup_allies = jnp.asarray([m[0] for m in MULTI_THREAT_MATCHUPS], dtype=jnp.int32)
    matchup_enemies = jnp.asarray([m[1] for m in MULTI_THREAT_MATCHUPS], dtype=jnp.int32)
    lane_matchup = jnp.arange(batch_size, dtype=jnp.int32) % jnp.int32(len(MULTI_THREAT_MATCHUPS))
    target_allies = matchup_allies[lane_matchup]
    target_enemies = matchup_enemies[lane_matchup]

    new_team, is_ctrl, keep_ally, keep_enemy = _assign_multi_threat_teams(
        base_state,
        controlled_agent=controlled_agent,
        target_allies=target_allies,
        target_enemies=target_enemies,
    )
    is_ctrl_team = is_ctrl | keep_ally
    is_enemy = keep_enemy
    keep_mask = is_ctrl_team | is_enemy

    centers, rects, walk_dist, area_valid, sight_b = _broadcast_area_tables(tables, batch_size)
    area_z = centers[: int(area_valid.shape[0]), :, 2]
    walk_target_areas = _extract_walk_target_areas(tables)
    lo, hi = _DEFAULT_MULTI_THREAT_RANGE
    ctrl_area, enemy_area = _select_engagement_areas(
        k_areas,
        walk_dist,
        area_valid,
        sight_b,
        batch_size=batch_size,
        lo=lo,
        hi=hi,
        occluded_prob=_DEFAULT_MULTI_THREAT_OCCLUDED_PROB,
        long_range_prob=_DEFAULT_MULTI_THREAT_LONG_RANGE_PROB,
        walk_target_areas=walk_target_areas,
        area_z=area_z,
    )
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    ctrl_center = centers[b_idx, ctrl_area, :]
    ctrl_rect = rects[b_idx, ctrl_area, :]

    jitter_xy = jax.random.uniform(
        k_jit,
        (batch_size, num_agents, 2),
        dtype=jnp.float32,
        minval=-_DEFAULT_MULTI_THREAT_SPAWN_JITTER,
        maxval=_DEFAULT_MULTI_THREAT_SPAWN_JITTER,
    )
    ctrl_xy = _clamp_xy_to_rect(ctrl_center[:, None, :2] + jitter_xy, ctrl_rect[:, None, :])
    ctrl_pos = jnp.concatenate(
        [ctrl_xy, jnp.broadcast_to(ctrl_center[:, None, 2:3], (batch_size, num_agents, 1))],
        axis=-1,
    )
    enemy_pos, enemy_area_ba, ctrl_look_target = _place_combat_enemies(
        k_place,
        ctrl_area=ctrl_area,
        enemy_area=enemy_area,
        is_enemy=is_enemy,
        centers=centers,
        rects=rects,
        walk_dist=walk_dist,
        area_valid=area_valid,
        sight_b=sight_b,
        jitter_xy=jitter_xy,
        lo=lo,
        hi=hi,
        occluded_prob=_DEFAULT_MULTI_THREAT_OCCLUDED_PROB,
        long_range_prob=_DEFAULT_MULTI_THREAT_LONG_RANGE_PROB,
        scatter_enemies=True,
        force_occluded_mask=None,
        walk_target_areas=walk_target_areas,
        area_z=area_z,
    )

    new_pos = jnp.where(
        is_ctrl_team[..., None],
        ctrl_pos,
        jnp.where(is_enemy[..., None], enemy_pos, base_state.agents.pos),
    ).astype(jnp.float32)
    new_area = jnp.where(
        is_ctrl_team,
        ctrl_area[:, None],
        jnp.where(is_enemy, enemy_area_ba, base_state.agents.area_idx),
    ).astype(jnp.int32)

    if (
        tables.hull_grid is not None
        and tables.hull_free is not None
        and tables.hull_grid.ndim in (3, 4)
        and bool(jnp.issubdtype(tables.hull_grid.dtype, jnp.floating))
    ):
        safe_area = jnp.clip(new_area, 0, int(centers.shape[-2]) - 1)
        fallback_pos = centers[b_idx[:, None], safe_area, :]
        body_h_stand = jnp.full((batch_size, num_agents), float(STANCE_HEIGHTS[0]), dtype=jnp.float32)
        origin_zero = jnp.zeros((batch_size, 2), dtype=jnp.float32)
        fits_pos, sup_z = _sample_hullfield_floor(
            tables.hull_grid,
            tables.hull_free,
            new_pos[..., :2],
            new_pos[..., 2],
            origin_xy=origin_zero,
            cell_size=float(CELL),
            body_radius=float(HULL_HALF_WIDTH),
            max_step_up=float(STEP_HEIGHT),
            body_height=body_h_stand,
        )
        fits_settled, _ = _sample_hullfield_floor(
            tables.hull_grid,
            tables.hull_free,
            new_pos[..., :2],
            sup_z,
            origin_xy=origin_zero,
            cell_size=float(CELL),
            body_radius=float(HULL_HALF_WIDTH),
            max_step_up=float(STEP_HEIGHT),
            body_height=body_h_stand,
        )
        snapped_pos = jnp.concatenate([new_pos[..., :2], sup_z[..., None]], axis=-1)
        new_pos = jnp.where(
            (keep_mask & (~(fits_pos & fits_settled)))[..., None],
            fallback_pos,
            jnp.where(keep_mask[..., None], snapped_pos, new_pos),
        ).astype(jnp.float32)

    look_target = jnp.where(is_ctrl_team[..., None], ctrl_look_target[:, None, :], ctrl_center[:, None, :])
    new_yaw, new_pitch = _sample_multi_threat_facing(
        k_view,
        base_state,
        new_pos,
        look_target,
        is_ctrl=is_ctrl,
        is_enemy=is_enemy,
        keep_mask=keep_mask,
    )

    new_active_mask = base_state.agents.active_mask & keep_mask
    new_alive = base_state.agents.alive & keep_mask
    new_health = jnp.where(keep_mask, jnp.float32(FULL_HEALTH), jnp.float32(0.0)).astype(jnp.float32)

    agents = base_state.agents._replace(
        pos=new_pos,
        vel=jnp.zeros_like(base_state.agents.vel),
        yaw=new_yaw,
        pitch=new_pitch,
        health=new_health,
        alive=new_alive,
        area_idx=new_area,
        team=new_team,
        active_mask=new_active_mask,
    )
    state = base_state._replace(agents=agents)
    state = _assign_multi_threat_loadouts(k_loadout, state, tables, is_ctrl=is_ctrl, is_enemy=is_enemy)
    perc = _refresh_combat_perception(
        k_perc,
        state,
        state.agents,
        tables,
        config,
        is_ctrl=is_ctrl,
        rand_supp=None,
        rand_supp_hold=None,
        scripted_viewer_mask=scripted_viewer_mask,
    )
    eff_scripted = state.scripted_viewer_mask if scripted_viewer_mask is None else scripted_viewer_mask
    return state._replace(perception=perc, scripted_viewer_mask=eff_scripted)


def _augment_multi_threat_launcher_actions(
    state: SimState,
    action: SimAction,
    *,
    controlled_agent: int,
) -> SimAction:
    """Allow scripted enemy launcher specialists to fire RPG / 40mm rounds and switch to pistol when empty."""
    agents = state.agents
    ctrl_team = agents.team[:, controlled_agent : controlled_agent + 1]
    is_enemy = agents.active_mask & agents.alive & (agents.team != ctrl_team) & (agents.team != TEAM_NONE)

    sees_all, abs_yaw_err, _ = _nearest_visible_enemy_errors(state)
    enemy_pair = (
        state.perception.sight_matrix
        & (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
        & agents.alive[:, None, :]
    )
    diff_xy = agents.pos[:, None, :, :2] - agents.pos[:, :, None, :2]
    dist_xy = jnp.hypot(diff_xy[..., 0], diff_xy[..., 1])
    nearest_dist = jnp.min(jnp.where(enemy_pair, dist_xy, jnp.float32(jnp.inf)), axis=-1)

    aimed = sees_all & (abs_yaw_err <= jnp.float32(_LAUNCHER_FIRE_MAX_YAW_ERR_DEG))
    not_busy = agents.throw_busy_timer <= jnp.float32(0.0)
    has_rocket = agents.ordnance_stock[..., ORD_ROCKET] > jnp.int16(0)
    has_gl = (agents.weapon.underbarrel_ammo > jnp.int16(0)) | (agents.ordnance_stock[..., ORD_GL_40MM] > jnp.int16(0))

    fire_rocket = is_enemy & aimed & not_busy & has_rocket
    fire_gl = (
        is_enemy & aimed & not_busy & (~fire_rocket) & has_gl & (nearest_dist >= jnp.float32(_LAUNCHER_GL_MIN_DIST_U))
    )
    launching = fire_rocket | fire_gl

    new_throw_kind = jnp.where(
        fire_rocket,
        jnp.int8(ORD_ROCKET),
        jnp.where(fire_gl, jnp.int8(ORD_GL_40MM), action.ordnance.throw_kind),
    ).astype(jnp.int8)

    # Once an RPG specialist (weapon_id < 0) spends its rockets, draw the backup pistol.
    draw_backup_pistol = (
        is_enemy
        & (~has_rocket)
        & (agents.weapon.weapon_id < jnp.int32(0))
        & (agents.weapon.other_slot_weapon_id >= jnp.int32(0))
    )
    new_switch_slot = jnp.where(
        draw_backup_pistol,
        jnp.int8(WEAPON_SLOT_SECONDARY),
        action.combat.switch_slot,
    ).astype(jnp.int8)

    new_combat = action.combat._replace(
        fire=action.combat.fire & (~launching),
        reload=action.combat.reload & (~launching),
        switch_slot=new_switch_slot,
    )
    new_ordnance = action.ordnance._replace(throw_kind=new_throw_kind)
    return action._replace(combat=new_combat, ordnance=new_ordnance)


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "mode",
        "episodes_per_map",
        "controlled_agent",
        "policy_meta",
        "lower_meta",
        "deterministic",
        "while_chunk_size",
    ),
)
def _eval_l0_multi_threat_rollout_jit(
    key: PRNGKey,
    tables: SimStaticTables,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    *,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    config: SimConfig,
    rules: ObjectiveRules,
    mode: str,
    episodes_per_map: int,
    max_ticks: jax.Array,
    controlled_agent: int,
    policy_meta: _PolicyStaticMeta | None,
    lower_meta: _PolicyStaticMeta | None,
    deterministic: bool = True,
    baseline_kind: jax.Array | None = None,
    while_chunk_size: int = _EXAM_WHILE_CHUNK_SIZE,
) -> _MultiThreatBatchOut:
    """Module-level compiled batched L0 multi-threat exam rollout (zero nested ``jax.jit``)."""
    k_reset, k_scan = jax.random.split(key, 2)
    num_agents = int(config.caps.agents)
    mt_scripted_mask = jnp.where(
        (jnp.bool_(True) if baseline_kind is None else (baseline_kind == jnp.int32(_BASELINE_SCRIPTED)))
        if mode == "baseline"
        else jnp.bool_(False),
        jnp.ones((episodes_per_map, num_agents), dtype=jnp.bool_),
        jnp.broadcast_to(
            (jnp.arange(num_agents, dtype=jnp.int32) != jnp.int32(controlled_agent))[None, :],
            (episodes_per_map, num_agents),
        ),
    )
    init_state = _reset_multi_threat_scenarios(
        k_reset,
        tables,
        config,
        rules,
        batch_size=episodes_per_map,
        controlled_agent=controlled_agent,
        scripted_viewer_mask=mt_scripted_mask,
    )
    pol_h_dim = 1 if policy_meta is None else policy_meta.hidden_dim
    low_h_dim = 1 if lower_meta is None else lower_meta.hidden_dim
    zero_f = jnp.zeros((episodes_per_map,), dtype=jnp.float32)
    zero_b = jnp.zeros((episodes_per_map,), dtype=jnp.bool_)

    init_carry = _MultiThreatCarry(
        state=init_state,
        policy_hidden=jnp.zeros((episodes_per_map, pol_h_dim), dtype=jnp.float32),
        lower_hidden=jnp.zeros((episodes_per_map, low_h_dim), dtype=jnp.float32),
        last_policy_action=jnp.zeros(
            (
                episodes_per_map,
                FLAT_ACTION_DIM if policy_meta is None else min(policy_meta.action_dim, _flat_act_cap(policy_meta)),
            ),
            dtype=jnp.float32,
        ),
        active_directive=empty_l1_directive(episodes_per_map, num_agents),
        done=zero_b,
        won=zero_b,
        kills=zero_f,
        deaths=zero_f,
        damage_taken=zero_f,
        alive_ticks=zero_f,
    )

    def _body(t: jax.Array, carry: _MultiThreatCarry) -> _MultiThreatCarry:
        tick_key = jax.random.fold_in(k_scan, t)
        exam_view = _ExamCarry(
            state=carry.state,
            policy_hidden=carry.policy_hidden,
            lower_hidden=carry.lower_hidden,
            last_policy_action=carry.last_policy_action,
            active_directive=carry.active_directive,  # ty: ignore[invalid-argument-type]
            total_reward=zero_f,
            kills=carry.kills,
            team_kills=zero_f,
            deaths=carry.deaths,
            objectives=zero_f,
            damage_dealt=zero_f,
            cache_damage=zero_f,
            frags_thrown=zero_f,
            ordnance_thrown=jnp.zeros((episodes_per_map, NUM_ORD_KINDS - 1), dtype=jnp.float32),
            extreme_pitch_ticks=zero_f,
            alive_ticks=carry.alive_ticks,
            no_vis_extreme_pitch_ticks=zero_f,
            no_vis_alive_ticks=zero_f,
            visible_enemy_streak=jnp.zeros((episodes_per_map, num_agents), dtype=jnp.int32),
            aim_yaw_error_sum=zero_f,
            aim_pitch_error_sum=zero_f,
            aim_visible_ticks=zero_f,
            empty_mag_reload_ticks=zero_f,
            empty_mag_ticks=zero_f,
            stuck_walk_ticks=zero_f,
            walk_cmd_ticks=zero_f,
            fire_order_ticks=zero_f,
            no_vis_fire_ticks=zero_f,
            loaded_reload_ticks=zero_f,
            no_vis_pitch_hist=jnp.zeros((episodes_per_map, _PITCH_HIST_BINS), dtype=jnp.int32),
            crouch_ticks=zero_f,
            no_vis_crouch_ticks=zero_f,
            no_vis_speed_hist=jnp.zeros((episodes_per_map, 1), dtype=jnp.int32),
            target_route_angle_hist=jnp.zeros((episodes_per_map, 1), dtype=jnp.int32),
            pistol_ticks=zero_f,
            knife_ticks=zero_f,
            fire_aim_yaw_error_sum=zero_f,
            fire_aim_pitch_error_sum=zero_f,
            fire_aim_ticks=zero_f,
        )
        step_key, action, next_pol_h, next_low_h, next_last_pol, next_dir = _select_exam_policy_action(
            exam_view,
            tick_key,
            tables,
            config,
            rules,
            mode=mode,
            obs_max_ticks=max_ticks,
            controlled_agent=controlled_agent,
            control_full_team=False,
            policy_params=policy_params,
            policy_obs_norm=policy_obs_norm,
            policy_meta=policy_meta,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            lower_meta=lower_meta,
            deterministic=deterministic,
            baseline_kind=baseline_kind,
        )
        action = _augment_multi_threat_launcher_actions(
            carry.state,
            action,
            controlled_agent=controlled_agent,
        )
        next_state, out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
            scripted_viewer_mask=mt_scripted_mask,
            skip_obs=True,
        )

        active_lane = ~carry.done
        lane_f = active_lane.astype(jnp.float32)

        ctrl_team = next_state.agents.team[:, controlled_agent : controlled_agent + 1]
        is_enemy_mask = (next_state.agents.team != ctrl_team) & (next_state.agents.team != TEAM_NONE)
        all_enemies_dead = ~jnp.any(next_state.agents.active_mask & next_state.agents.alive & is_enemy_mask, axis=1)
        ctrl_alive = next_state.agents.active_mask[:, controlled_agent] & next_state.agents.alive[:, controlled_agent]
        ctrl_dead = ~next_state.agents.alive[:, controlled_agent]

        died_ctrl = (
            active_lane
            & carry.state.agents.active_mask[:, controlled_agent]
            & carry.state.agents.alive[:, controlled_agent]
            & ctrl_dead
        )
        tick_deaths = jnp.maximum(
            out.info["deaths"][:, controlled_agent].astype(jnp.int32),
            died_ctrl.astype(jnp.int32),
        )
        prev_hp = jnp.where(
            carry.state.agents.alive[:, controlled_agent],
            carry.state.agents.health[:, controlled_agent].astype(jnp.float32),
            jnp.float32(0.0),
        )
        next_hp = jnp.where(
            next_state.agents.alive[:, controlled_agent],
            next_state.agents.health[:, controlled_agent].astype(jnp.float32),
            jnp.float32(0.0),
        )
        tick_damage_taken = jnp.maximum(prev_hp - next_hp, jnp.float32(0.0))
        tick_alive = active_lane & ctrl_alive

        episode_ended = out.terminated | out.truncated | all_enemies_dead | ctrl_dead
        tick_won = active_lane & all_enemies_dead & ctrl_alive
        next_won = carry.won | tick_won
        next_done = carry.done | episode_ended

        def _freeze_lane(prev_leaf: jax.Array, next_leaf: jax.Array) -> jax.Array:
            mask = carry.done.reshape((episodes_per_map,) + (1,) * (prev_leaf.ndim - 1))
            return jnp.where(mask, prev_leaf, next_leaf)

        frozen_state = jax.tree.map(_freeze_lane, carry.state, next_state)
        frozen_dir = jax.tree.map(_freeze_lane, carry.active_directive, next_dir)
        return _MultiThreatCarry(
            state=frozen_state,
            policy_hidden=jnp.where(carry.done[:, None], carry.policy_hidden, next_pol_h),
            lower_hidden=jnp.where(carry.done[:, None], carry.lower_hidden, next_low_h),
            last_policy_action=jnp.where(carry.done[:, None], carry.last_policy_action, next_last_pol),
            active_directive=frozen_dir,
            done=next_done,
            won=next_won,
            kills=carry.kills + lane_f * out.info["kills"][:, controlled_agent].astype(jnp.float32),
            deaths=carry.deaths + lane_f * tick_deaths.astype(jnp.float32),
            damage_taken=carry.damage_taken + lane_f * tick_damage_taken,
            alive_ticks=carry.alive_ticks + tick_alive.astype(jnp.float32),
        )

    final_carry = _chunked_while_loop(
        lambda c: jnp.any(~c.done),
        _body,
        init_carry,
        max_ticks=max_ticks,
        chunk_size=while_chunk_size,
    )
    survived = (
        final_carry.state.agents.active_mask[:, controlled_agent] & final_carry.state.agents.alive[:, controlled_agent]
    )
    remaining_hp = jnp.where(
        survived,
        jnp.clip(
            final_carry.state.agents.health[:, controlled_agent].astype(jnp.float32),
            jnp.float32(0.0),
            jnp.float32(FULL_HEALTH),
        ),
        jnp.float32(0.0),
    )
    time_alive_s = final_carry.alive_ticks * jnp.float32(config.dt)
    return _MultiThreatBatchOut(
        won=final_carry.won.astype(jnp.float32),
        survived=survived.astype(jnp.float32),
        remaining_hp=remaining_hp,
        time_alive_s=time_alive_s,
        kills=final_carry.kills,
        deaths=final_carry.deaths,
        damage_taken=final_carry.damage_taken,
    )


def _l0_multi_threat_metrics_from_host_out(
    host_out: _MultiThreatBatchOut,
    *,
    episodes: int,
) -> L0MultiThreatMetrics:
    """Summarize one host-transferred :class:`_MultiThreatBatchOut` into :class:`L0MultiThreatMetrics`."""
    won_np = np.asarray(host_out.won, dtype=np.float32)
    surv_np = np.asarray(host_out.survived, dtype=np.float32)
    hp_np = np.asarray(host_out.remaining_hp, dtype=np.float32)
    alive_s_np = np.asarray(host_out.time_alive_s, dtype=np.float32)
    kills_np = np.asarray(host_out.kills, dtype=np.float32)
    deaths_np = np.asarray(host_out.deaths, dtype=np.float32)
    dmg_taken_np = np.asarray(host_out.damage_taken, dtype=np.float32)

    kills_ep = float(np.mean(kills_np))
    deaths_ep = float(np.mean(deaths_np))
    return L0MultiThreatMetrics(
        win_rate=float(np.mean(won_np)),
        survival_rate=float(np.mean(surv_np)),
        mean_remaining_hp=float(np.mean(hp_np)),
        mean_time_alive_s=float(np.mean(alive_s_np)),
        kills_per_episode=kills_ep,
        deaths_per_episode=deaths_ep,
        kd_ratio=kills_ep / max(deaths_ep, _LIVES_RATIO_EPS),
        mean_damage_taken=float(np.mean(dmg_taken_np)),
        episodes=int(episodes),
    )


def _dispatch_l0_multi_threat_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy | None,
    *,
    cfg: CoreExamConfig | None = None,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    controlled_agent: int = 0,
    seed: int = 42,
    deterministic: bool = True,
    mode: ExamMode = "policy",
    lower_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[_MultiThreatBatchOut, int]:
    """Enqueue one L0 multi-threat exam rollout asynchronously on device without blocking on D2H."""
    if mode not in _VALID_EXAM_MODES:
        raise ValueError(f"Unsupported exam mode {mode!r}; expected one of {sorted(_VALID_EXAM_MODES)}")
    _validate_controlled_agent(controlled_agent, map_spec.config.caps.agents)
    resolved_ep = cfg.episodes_per_map if cfg is not None else int(episodes_per_map)
    resolved_ticks = cfg.max_ticks if cfg is not None else int(max_ticks)
    resolved_seed = cfg.seed if cfg is not None else int(seed)
    resolved_det = cfg.deterministic if cfg is not None else bool(deterministic)
    if resolved_ep < 1:
        raise ValueError(f"episodes_per_map must be >= 1, got {resolved_ep}")
    if resolved_ticks < 1:
        raise ValueError(f"max_ticks must be >= 1, got {resolved_ticks}")

    if mode == "policy":
        if policy is None:
            raise ValueError("policy must be provided when mode='policy'")
        policy_params: ActorCriticParams | None = policy.params
        policy_obs_norm: RunningStats | None = policy.obs_norm
        policy_meta: _PolicyStaticMeta | None = _extract_policy_meta(policy)
        if lower_policy is not None:
            lower_params: ActorCriticParams | None = lower_policy.params
            lower_obs_norm: RunningStats | None = lower_policy.obs_norm
            lower_meta: _PolicyStaticMeta | None = _extract_policy_meta(lower_policy)
        else:
            lower_params = None
            lower_obs_norm = None
            lower_meta = None
    else:
        policy_params = None
        policy_obs_norm = None
        policy_meta = None
        lower_params = None
        lower_obs_norm = None
        lower_meta = None

    is_baseline = mode != "policy"
    staged_spec = stage_map_spec_for_device(map_spec, pad_target)
    config = replace(staged_spec.config, enable_explosives=True)
    try:
        batch_out = _eval_l0_multi_threat_rollout_jit(
            jax.random.PRNGKey(resolved_seed),
            staged_spec.tables,
            policy_params,
            policy_obs_norm,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            config=config,
            rules=staged_spec.rules,
            mode="baseline" if is_baseline else mode,
            episodes_per_map=resolved_ep,
            max_ticks=jnp.int32(resolved_ticks),
            controlled_agent=controlled_agent,
            policy_meta=policy_meta,
            lower_meta=lower_meta,
            deterministic=True if is_baseline else resolved_det,
            baseline_kind=jnp.int32(_BASELINE_KIND_MAP[mode]) if is_baseline else None,
        )
        return batch_out, resolved_ep
    finally:
        del staged_spec


def evaluate_l0_multi_threat_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy | None,
    *,
    cfg: CoreExamConfig | None = None,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    controlled_agent: int = 0,
    seed: int = 42,
    deterministic: bool = True,
    mode: ExamMode = "policy",
    lower_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> L0MultiThreatMetrics:
    """Evaluate a policy or baseline on the outcome-based asymmetric multi-threat L0 exam on one ``MapSpec``."""
    batch_out, resolved_ep = _dispatch_l0_multi_threat_on_map(
        map_spec,
        policy,
        cfg=cfg,
        episodes_per_map=episodes_per_map,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        seed=seed,
        deterministic=deterministic,
        mode=mode,
        lower_policy=lower_policy,
        pad_target=pad_target,
    )
    host_out: _MultiThreatBatchOut = jax.device_get(batch_out)
    return _l0_multi_threat_metrics_from_host_out(host_out, episodes=resolved_ep)


def evaluate_l0_multi_threat_exam(
    policy: LoadedCorePolicy | Path | None,
    map_specs: Sequence[MapSpec],
    *,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    controlled_agent: int = 0,
    seed: int = 42,
    deterministic: bool = True,
    mode: ExamMode = "policy",
    lower_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> L0MultiThreatMetrics:
    """Run the deterministic outcome-based multi-threat L0 exam across ``map_specs`` and aggregate metrics."""
    if len(map_specs) == 0:
        raise ValueError("map_specs must be non-empty")
    resolved_policy = load_core_policy(policy) if isinstance(policy, Path) else policy
    resolved_pad_target = (
        pad_target
        if pad_target is not None
        else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
    )
    dispatched = [
        _dispatch_l0_multi_threat_on_map(
            map_spec,
            resolved_policy,
            episodes_per_map=episodes_per_map,
            max_ticks=max_ticks,
            controlled_agent=controlled_agent,
            seed=seed + idx,
            deterministic=deterministic,
            mode=mode,
            lower_policy=lower_policy,
            pad_target=resolved_pad_target,
        )
        for idx, map_spec in enumerate(map_specs)
    ]
    host_outs: list[_MultiThreatBatchOut] = jax.device_get([batch_out for batch_out, _ in dispatched])
    per_map = [
        _l0_multi_threat_metrics_from_host_out(host_out, episodes=ep)
        for host_out, (_, ep) in zip(host_outs, dispatched, strict=True)
    ]
    total_ep = sum(m.episodes for m in per_map)
    if total_ep <= 0:
        return L0MultiThreatMetrics(
            win_rate=0.0,
            survival_rate=0.0,
            mean_remaining_hp=0.0,
            mean_time_alive_s=0.0,
            kills_per_episode=0.0,
            deaths_per_episode=0.0,
            kd_ratio=0.0,
            mean_damage_taken=0.0,
            episodes=0,
        )
    win_rate = sum(m.win_rate * m.episodes for m in per_map) / total_ep
    survival_rate = sum(m.survival_rate * m.episodes for m in per_map) / total_ep
    mean_hp = sum(m.mean_remaining_hp * m.episodes for m in per_map) / total_ep
    mean_alive_s = sum(m.mean_time_alive_s * m.episodes for m in per_map) / total_ep
    kills_ep = sum(m.kills_per_episode * m.episodes for m in per_map) / total_ep
    deaths_ep = sum(m.deaths_per_episode * m.episodes for m in per_map) / total_ep
    mean_dmg_taken = sum(m.mean_damage_taken * m.episodes for m in per_map) / total_ep
    return L0MultiThreatMetrics(
        win_rate=float(win_rate),
        survival_rate=float(survival_rate),
        mean_remaining_hp=float(mean_hp),
        mean_time_alive_s=float(mean_alive_s),
        kills_per_episode=float(kills_ep),
        deaths_per_episode=float(deaths_ep),
        kd_ratio=float(kills_ep / max(deaths_ep, _LIVES_RATIO_EPS)),
        mean_damage_taken=float(mean_dmg_taken),
        episodes=int(total_ep),
    )
