"""L0 combat duel environment factory and L0 combat/directive exam evaluators.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core._movement_constants import wrap_yaw
from mapgen.sim.core.adapters import (
    DEFAULT_PICKUP_GRENADE_PROB,
    DEFAULT_PICKUP_REWARD,
    DEFAULT_PICKUP_SPAWN_RADIUS,
    FLAT_ACTION_DIM,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    PICKUP_ACTION_DIM,
    NpcPolicyFn,
    _attach_pickup_reward_and_info,
    _build_team_pickup_order_obs,
    _decode_step_action,
    _decode_team_step_action,
    _finalize_step_info,
    _merge_controlled_action,
    _resolve_tick_action,
    _sample_l0_pickup_state,
    _select_lane_mask,
    _validate_controlled_agent,
    _validate_pickup_config,
    decode_flat_ordnance_kind,
    extract_commander_obs,
    flat_action_dim_for_layout,
    pickup_order_obs_dim,
)
from mapgen.sim.core.ballistics import RELOAD_NONE, RELOAD_TACTICAL, BallisticsTables, default_ballistics_tables
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy
from mapgen.sim.core.exams_eval import (
    _BASELINE_KIND_MAP,
    _BASELINE_SCRIPTED,
    _EXAM_WHILE_CHUNK_SIZE,
    _can_use_l0_only_obs,
    _chunked_while_loop,
    _eval_policy_step,
    _ExamCarry,
    _extract_policy_meta,
    _flat_act_cap,
    _PolicyStaticMeta,
    _resolve_obs_max_ticks,
    _select_exam_policy_action,
    evaluate_policy_on_map,
)
from mapgen.sim.core.exams_l0_spawn import (
    _DEFAULT_ELEVATED_PROB,
    _DEFAULT_ENGAGEMENT_RANGE,
    _DEFAULT_LONG_RANGE_PROB,
    _DEFAULT_LOW_AMMO_PROB,
    _apply_contact_delay_hold,
    _compute_lane_delay_ticks_jax,
    _compute_lane_delay_ticks_np,
    _reposition_for_combat,
)
from mapgen.sim.core.exams_metrics import (
    _AIM_VISIBLE_MIN_SECONDS,
    _ANGLE_HIST_BINS,
    _EXTREME_PITCH_DEG,
    _PITCH_HIST_BINS,
    _VALID_EXAM_MODES,
    DEFAULT_EXAM_CONFIG,
    CoreExamConfig,
    CoreExamMetrics,
    ExamMode,
    _angle_hist_increment,
    _empty_mag_reload_flags,
    _ExamBatchOut,
    _loaded_reload_flags,
    _median_angle_from_hist,
    _metrics_from_batch_out,
    _nearest_visible_enemy_errors,
    _no_vis_pitch_hist_increment,
    _sees_any_enemy,
)
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_FRAG,
    ORD_NONE,
    agent_ordnance_stock,
    latch_ordered_utility_kind,
    ordnance_action_mask,
)
from mapgen.sim.core.hierarchy import (
    L1Directive,
    detect_deployed_ordnance_kind,
    empty_l1_directive,
    project_l1_directive_obs_agent,
    sample_synthetic_l1_directives,
)
from mapgen.sim.core.hierarchy_directives import _DIRECTIVE_MOVE_DELTA_CLIP, _order_route_progress
from mapgen.sim.core.map_bridge import (
    CommonMapPadTarget,
    MapSpec,
    compute_common_map_pad_target,
    stage_map_spec_for_device,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import scripted_sim_action
from mapgen.sim.core.state import (
    OUTCOME_ONGOING,
    STANCE_CROUCH,
    TEAM_NONE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_NONE,
    WEAPON_SLOT_KNIFE,
    WEAPON_SLOT_SECONDARY,
    BucketCaps,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step import (
    _resolve_batch_size,
    build_obs_single,
    l0_obs_dim,
    sim_reset,
    sim_step,
)
from mapgen.sim.core.step_obs import build_obs_agents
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
from mapgen.sim.rl_norm import RunningStats
from mapgen.sim.rl_trainer_core import ActorCriticParams

_DRY_FIRE_PENALTY: Final[float] = -0.002
_SHOT_FIRED_COST: Final[float] = -0.001
_TACTICAL_RELOAD_START_COST: Final[float] = -0.05
_EMPTY_GUN_IDLE_COST: Final[float] = -0.005
_EMPTY_GRENADE_ORDER_COST: Final[float] = -0.02
_NO_VIS_PITCH_LIMIT_DEG: Final[float] = 15.0
_NO_VIS_EXTREME_PITCH_COST: Final[float] = -0.004


# Realistic squad ordnance kits for standalone L0 multi-utility practice.
# Rows: (none, frag, smoke, flash, incendiary, c4, rocket, gl_40mm, gl_40mm_smoke) in ordnance_stock,
# plus paired (underbarrel_kind, underbarrel_ammo) — 40mm underbarrels only on Demolitions kits.
_L0_SQUAD_KIT_GRENADE_STOCK: Final[tuple[tuple[int, ...], ...]] = (
    (0, 2, 1, 0, 0, 0, 0, 0, 0),  # Rifleman: frag + smoke
    (0, 1, 0, 2, 0, 1, 0, 0, 0),  # Breacher: frag + flash + C4
    (0, 1, 1, 0, 2, 0, 0, 0, 0),  # Support / Area Denial: frag + smoke + incendiary
    (0, 1, 0, 0, 0, 1, 1, 0, 0),  # Demolitions AT: frag + C4 + rocket
    (0, 1, 1, 0, 0, 0, 0, 0, 0),  # Demolitions GL-HE: frag + smoke + M203 HE (underbarrel)
    (0, 1, 0, 1, 0, 0, 0, 0, 0),  # Demolitions GL-Smoke: frag + flash + M203 Smoke (underbarrel)
    (0, 0, 2, 2, 0, 0, 0, 0, 0),  # Flanker: smoke + flash
    (0, 1, 0, 0, 1, 0, 1, 0, 0),  # Demolitions Heavy: frag + incendiary + rocket
)
_L0_SQUAD_KIT_UNDERBARREL_KIND: Final[tuple[int, ...]] = (
    UNDERBARREL_NONE,
    UNDERBARREL_NONE,
    UNDERBARREL_NONE,
    UNDERBARREL_NONE,
    UNDERBARREL_M203_HE,
    UNDERBARREL_M203_SMOKE,
    UNDERBARREL_NONE,
    UNDERBARREL_NONE,
)
_L0_SQUAD_KIT_UNDERBARREL_AMMO: Final[tuple[int, ...]] = (0, 0, 0, 0, 2, 2, 0, 0)


def _randomize_controlled_ordnance_loadout(
    key: PRNGKey,
    state: SimState,
    caps: BucketCaps,
    *,
    controlled_agent: int,
    n_att: int | None = None,
) -> SimState:
    """Randomize the controlled agent(s)' carried ordnance across realistic squad kits (all 8 ORD_* kinds)."""
    del caps
    batch_size = int(state.agents.alive.shape[0])
    kit_stock_tbl = jnp.asarray(_L0_SQUAD_KIT_GRENADE_STOCK, dtype=jnp.int16)
    kit_ub_kind_tbl = jnp.asarray(_L0_SQUAD_KIT_UNDERBARREL_KIND, dtype=jnp.int8)
    kit_ub_ammo_tbl = jnp.asarray(_L0_SQUAD_KIT_UNDERBARREL_AMMO, dtype=jnp.int16)
    if n_att is not None:
        kit_idx = jax.random.randint(key, (batch_size, n_att), 0, len(_L0_SQUAD_KIT_GRENADE_STOCK), dtype=jnp.int32)
        chosen_stock = kit_stock_tbl[kit_idx]  # int16[B, n_att, NUM_ORD_KINDS]
        chosen_frag = chosen_stock[..., ORD_FRAG]
        chosen_ub_kind = kit_ub_kind_tbl[kit_idx]
        chosen_ub_ammo = kit_ub_ammo_tbl[kit_idx]
        sel: int | slice = slice(None, n_att)
    else:
        kit_idx = jax.random.randint(key, (batch_size,), 0, len(_L0_SQUAD_KIT_GRENADE_STOCK), dtype=jnp.int32)
        chosen_stock = kit_stock_tbl[kit_idx]  # int16[B, NUM_ORD_KINDS]
        chosen_frag = chosen_stock[:, ORD_FRAG]
        chosen_ub_kind = kit_ub_kind_tbl[kit_idx]
        chosen_ub_ammo = kit_ub_ammo_tbl[kit_idx]
        sel = controlled_agent

    next_pickups = (
        None
        if state.pickups is None
        else state.pickups._replace(grenade_stock=state.pickups.grenade_stock.at[:, sel, :].set(chosen_stock))
    )
    next_weapon = state.agents.weapon._replace(
        underbarrel_kind=state.agents.weapon.underbarrel_kind.at[:, sel].set(chosen_ub_kind),
        underbarrel_ammo=state.agents.weapon.underbarrel_ammo.at[:, sel].set(chosen_ub_ammo),
    )
    next_agents = state.agents._replace(
        frag_stock=state.agents.frag_stock.at[:, sel].set(chosen_frag),
        ordnance_stock=state.agents.ordnance_stock.at[:, sel, :].set(chosen_stock),
        weapon=next_weapon,
    )
    return state._replace(agents=next_agents, pickups=next_pickups)


def _compute_loaded_reload_penalty(
    prev_w: Any,
    act_f: jax.Array,
    *,
    sel: int | slice,
    alive: jax.Array,
    not_knife_prev: jax.Array,
    same_slot: jax.Array,
    prev_clip: jax.Array,
    prev_reload: jax.Array,
    next_reload: jax.Array,
    penalize_all_loaded_reloads: bool,
    tables: SimStaticTables | None,
) -> jax.Array:
    """Compute loaded-gun reload penalty for single-agent or full-team L0 shaping."""
    if not penalize_all_loaded_reloads:
        tactical_reload_start = (
            alive
            & same_slot
            & (prev_clip > jnp.int16(0))
            & (prev_reload == jnp.int8(RELOAD_NONE))
            & (next_reload == jnp.int8(RELOAD_TACTICAL))
        )
        return jnp.where(tactical_reload_start, jnp.float32(_TACTICAL_RELOAD_START_COST), jnp.float32(0.0))
    loaded_reload_start = (
        alive
        & not_knife_prev
        & same_slot
        & (prev_clip > jnp.int16(0))
        & (prev_reload == jnp.int8(RELOAD_NONE))
        & (next_reload != jnp.int8(RELOAD_NONE))
    )
    loaded_reload_refused = (
        alive
        & not_knife_prev
        & same_slot
        & (prev_clip > jnp.int16(0))
        & (prev_reload == jnp.int8(RELOAD_NONE))
        & (next_reload == jnp.int8(RELOAD_NONE))
        & (act_f[..., 10] > jnp.float32(0.0))
    )
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    wid_safe = jnp.clip(prev_w.weapon_id[:, sel], 0, int(wt.clip_size.shape[0]) - 1)
    max_cap = jnp.maximum(wt.clip_size[wid_safe].astype(jnp.float32), jnp.float32(1.0))
    fullness = jnp.clip(prev_clip.astype(jnp.float32) / max_cap, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.where(
        loaded_reload_refused,
        jnp.float32(_TACTICAL_RELOAD_START_COST),
        jnp.where(
            loaded_reload_start,
            jnp.float32(_TACTICAL_RELOAD_START_COST) * (fullness * fullness),
            jnp.float32(0.0),
        ),
    )


def _empty_reload_and_dry_fire_shaping(
    prev_state: SimState,
    next_state: SimState,
    action: jax.Array,
    *,
    controlled_agent: int,
    n_att: int | None = None,
    ordered_utility_kind: jax.Array | None = None,
    penalize_all_loaded_reloads: bool = False,
    tables: SimStaticTables | None = None,
) -> jax.Array:
    """Apply ammo, tactical-reload, dry-fire, neutral empty-gun idle, empty-grenade, and no-vis pitch costs."""
    prev_w = prev_state.agents.weapon
    next_w = next_state.agents.weapon
    batch_size = int(prev_state.agents.alive.shape[0])
    sel: int | slice = slice(None, n_att) if n_att is not None else controlled_agent
    act_raw = jnp.asarray(action, dtype=jnp.float32)
    act_f = act_raw.reshape((batch_size, n_att, -1)) if n_att is not None else act_raw
    alive = prev_state.agents.alive[:, sel] & next_state.agents.alive[:, sel]
    if n_att is not None:
        alive = alive & prev_state.agents.active_mask[:, sel]
    prev_clip = prev_w.ammo_in_clip[:, sel]
    next_clip = next_w.ammo_in_clip[:, sel]
    prev_reload = prev_w.reload_kind[:, sel]
    next_reload = next_w.reload_kind[:, sel]
    same_slot = prev_w.slot[:, sel] == next_w.slot[:, sel]
    has_spare = (jnp.max(prev_w.spare_mags[:, sel, :], axis=-1) > jnp.int16(0)) | (
        prev_w.ammo_reserve[:, sel] > jnp.int16(0)
    )
    has_next_spare = (jnp.max(next_w.spare_mags[:, sel, :], axis=-1) > jnp.int16(0)) | (
        next_w.ammo_reserve[:, sel] > jnp.int16(0)
    )
    has_other_loaded = next_w.other_slot_clip[:, sel] > jnp.int16(0)
    has_other_spare = (jnp.max(next_w.other_slot_spare_mags[:, sel, :], axis=-1) > jnp.int16(0)) | (
        next_w.other_slot_reserve[:, sel] > jnp.int16(0)
    )
    not_knife_prev = prev_w.slot[:, sel] != jnp.int8(WEAPON_SLOT_KNIFE)
    not_knife_next = next_w.slot[:, sel] != jnp.int8(WEAPON_SLOT_KNIFE)
    dry_fire = (
        alive
        & not_knife_prev
        & (prev_clip <= jnp.int16(0))
        & has_spare
        & (prev_reload == jnp.int8(RELOAD_NONE))
        & (act_f[..., 9] > jnp.float32(0.0))
    )
    rounds_fired = jnp.where(
        alive & same_slot & (prev_reload == jnp.int8(RELOAD_NONE)) & (next_reload == jnp.int8(RELOAD_NONE)),
        jnp.maximum(prev_clip.astype(jnp.int32) - next_clip.astype(jnp.int32), jnp.int32(0)),
        jnp.int32(0),
    )
    loaded_reload_pen = _compute_loaded_reload_penalty(
        prev_w,
        act_f,
        sel=sel,
        alive=alive,
        not_knife_prev=not_knife_prev,
        same_slot=same_slot,
        prev_clip=prev_clip,
        prev_reload=prev_reload,
        next_reload=next_reload,
        penalize_all_loaded_reloads=penalize_all_loaded_reloads,
        tables=tables,
    )
    not_switching = same_slot & (next_w.draw_timer[:, sel] <= jnp.float32(0.0))
    gun_empty_idle = (
        alive
        & not_knife_next
        & (prev_clip <= jnp.int16(0))
        & (next_clip <= jnp.int16(0))
        & (next_reload == jnp.int8(RELOAD_NONE))
        & not_switching
        & (has_next_spare | has_other_loaded)
    )
    # Invariant (ballistics.py): when slot == WEAPON_SLOT_KNIFE, ammo_in_clip / ammo_reserve /
    # spare_mags hold the stowed primary firearm's state and other_slot_* holds the secondary.
    # Charge empty_gun_idle by the state of the guns (primary empty, not reloading, with spare
    # ammo or another usable gun) so holding/switching to the knife does not dodge the cost.
    knife_empty_idle = (
        alive
        & (~not_knife_next)
        & (next_clip <= jnp.int16(0))
        & (next_reload == jnp.int8(RELOAD_NONE))
        & (has_next_spare | has_other_loaded | has_other_spare)
    )
    empty_gun_idle = gun_empty_idle | knife_empty_idle
    if ordered_utility_kind is not None:
        deploy_req = act_f[..., 12] > jnp.float32(0.0)
        ord_k = jnp.asarray(ordered_utility_kind, dtype=jnp.int8)
        if n_att is not None and ord_k.ndim == 1:
            ord_k = ord_k.reshape((batch_size, n_att))
        valid_order = (ord_k > jnp.int8(ORD_NONE)) & (ord_k < jnp.int8(NUM_ORD_KINDS))
        req_ord = jnp.where(deploy_req & valid_order, ord_k, jnp.int8(ORD_NONE))
    else:
        req_ord = decode_flat_ordnance_kind(act_raw[:, :FLAT_ACTION_DIM])
        if n_att is not None:
            req_ord = req_ord.reshape((batch_size, n_att))
    if prev_state.pickups is not None or ordered_utility_kind is not None:
        ctrl_stock = agent_ordnance_stock(prev_state.agents, prev_state.pickups)[:, sel, :]
        safe_req = jnp.clip(req_ord.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)
        has_req_stock = jnp.take_along_axis(ctrl_stock, safe_req[..., None], axis=-1)[..., 0] > jnp.int16(0)
        empty_grenade_order = alive & (req_ord > jnp.int8(ORD_NONE)) & (~has_req_stock)
    else:
        empty_grenade_order = (
            alive & (req_ord == jnp.int8(ORD_FRAG)) & (prev_state.agents.frag_stock[:, sel] <= jnp.int16(0))
        )
    pitch_excess = jnp.clip(
        (jnp.abs(next_state.agents.pitch[:, sel].astype(jnp.float32)) - jnp.float32(_NO_VIS_PITCH_LIMIT_DEG))
        / jnp.float32(90.0 - _NO_VIS_PITCH_LIMIT_DEG),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    no_vis_pitch_pen = jnp.where(
        alive & (~_sees_any_enemy(next_state)[:, sel]),
        jnp.float32(_NO_VIS_EXTREME_PITCH_COST) * pitch_excess,
        jnp.float32(0.0),
    )
    return (
        jnp.where(dry_fire, jnp.float32(_DRY_FIRE_PENALTY), jnp.float32(0.0))
        + rounds_fired.astype(jnp.float32) * jnp.float32(_SHOT_FIRED_COST)
        + loaded_reload_pen
        + jnp.where(empty_gun_idle, jnp.float32(_EMPTY_GUN_IDLE_COST), jnp.float32(0.0))
        + jnp.where(empty_grenade_order, jnp.float32(_EMPTY_GRENADE_ORDER_COST), jnp.float32(0.0))
        + no_vis_pitch_pen
    ).astype(jnp.float32)


class _DuelStepOutcome(NamedTuple):
    """Per-lane combat duel termination and shaped reward outputs."""

    outcome_reward: jax.Array  # float32[B]
    shaped_reward: jax.Array  # float32[B]
    duel_terminated: jax.Array  # bool[B]
    duel_truncated: jax.Array  # bool[B]
    duel_win: jax.Array  # bool[B]


def _compute_duel_step_outcome(
    prev_state: SimState,
    next_state: SimState,
    out: StepOut,
    *,
    controlled_agent: int,
    n_att: int | None = None,
    damage_reward_scale: float | jax.Array,
    kill_reward: float | jax.Array,
    death_penalty: float | jax.Array,
    team_damage_penalty: float | jax.Array = -0.01,
    team_kill_penalty: float | jax.Array = -0.5,
) -> _DuelStepOutcome:
    """Compute duel termination, sparse win/loss outcome reward, and dense combat shaping."""
    ctrl_team = next_state.agents.team[:, controlled_agent : controlled_agent + 1]
    is_ally_mask = (next_state.agents.team == ctrl_team) & (next_state.agents.team != TEAM_NONE)
    is_enemy_mask = (next_state.agents.team != ctrl_team) & (next_state.agents.team != TEAM_NONE)
    prev_ctrl_team = prev_state.agents.team[:, controlled_agent : controlled_agent + 1]
    prev_ally_mask = (prev_state.agents.team == prev_ctrl_team) & (prev_state.agents.team != TEAM_NONE)
    prev_enemy_mask = (prev_state.agents.team != prev_ctrl_team) & (prev_state.agents.team != TEAM_NONE)

    if n_att is not None:
        was_all_allies_dead = ~jnp.any(prev_state.agents.active_mask & prev_state.agents.alive & prev_ally_mask, axis=1)
        all_allies_dead = ~jnp.any(next_state.agents.active_mask & next_state.agents.alive & is_ally_mask, axis=1)
        was_duel_done = (
            (prev_state.objectives.outcome != jnp.int8(OUTCOME_ONGOING))
            | (~jnp.any(prev_state.agents.active_mask & prev_state.agents.alive & prev_enemy_mask, axis=1))
            | was_all_allies_dead
        )
        all_enemies_dead = ~jnp.any(next_state.agents.active_mask & next_state.agents.alive & is_enemy_mask, axis=1)
        duel_terminated = out.terminated | all_enemies_dead | all_allies_dead
        duel_truncated = out.truncated & (~duel_terminated)

        raw_outcome_reward = out.reward[:, :n_att].astype(jnp.float32)
        duel_win = (~was_duel_done) & all_enemies_dead & (~all_allies_dead)
        duel_loss_death = (~was_duel_done) & all_allies_dead & (~all_enemies_dead)
        duel_timeout = (~was_duel_done) & duel_truncated
        outcome_reward_b = jnp.where(
            duel_win,
            jnp.float32(1.0),
            jnp.where(duel_timeout | duel_loss_death, jnp.float32(-1.0), jnp.float32(0.0)),
        )
        outcome_reward = jnp.where(
            (duel_win | duel_timeout | duel_loss_death)[:, None],
            outcome_reward_b[:, None],
            jnp.where(was_duel_done[:, None], jnp.float32(0.0), raw_outcome_reward),
        ).astype(jnp.float32)

        prev_att_active = prev_state.agents.active_mask[:, :n_att] & prev_ally_mask[:, :n_att]
        dmg = out.info["damage_dealt"][:, :n_att].astype(jnp.float32)
        kills = out.info["kills"][:, :n_att].astype(jnp.float32)
        deaths = out.info["deaths"][:, :n_att].astype(jnp.float32)
        raw_team_dmg = out.info.get("team_damage")
        raw_team_kills = out.info.get("team_kills")
        team_dmg = raw_team_dmg[:, :n_att].astype(jnp.float32) if raw_team_dmg is not None else jnp.zeros_like(dmg)
        team_kills = (
            raw_team_kills[:, :n_att].astype(jnp.float32) if raw_team_kills is not None else jnp.zeros_like(kills)
        )
        shaped_reward = jnp.where(
            prev_att_active,
            outcome_reward
            + jnp.float32(damage_reward_scale) * dmg
            + jnp.float32(kill_reward) * kills
            + jnp.float32(death_penalty) * deaths
            + jnp.float32(team_damage_penalty) * team_dmg
            + jnp.float32(team_kill_penalty) * team_kills,
            jnp.float32(0.0),
        ).astype(jnp.float32)
        return _DuelStepOutcome(
            outcome_reward=outcome_reward,
            shaped_reward=shaped_reward,
            duel_terminated=duel_terminated,
            duel_truncated=duel_truncated,
            duel_win=duel_win,
        )

    was_duel_done = (
        (prev_state.objectives.outcome != jnp.int8(OUTCOME_ONGOING))
        | (~jnp.any(prev_state.agents.active_mask & prev_state.agents.alive & prev_enemy_mask, axis=1))
        | (~prev_state.agents.alive[:, controlled_agent])
    )
    all_enemies_dead = ~jnp.any(next_state.agents.active_mask & next_state.agents.alive & is_enemy_mask, axis=1)
    ctrl_dead = ~next_state.agents.alive[:, controlled_agent]
    duel_terminated = out.terminated | all_enemies_dead | ctrl_dead
    duel_truncated = out.truncated & (~duel_terminated)

    raw_outcome_reward = out.reward[:, controlled_agent].astype(jnp.float32)
    duel_win = (~was_duel_done) & all_enemies_dead & (~ctrl_dead)
    duel_loss_death = (~was_duel_done) & ctrl_dead & (~all_enemies_dead)
    duel_timeout = (~was_duel_done) & duel_truncated
    outcome_reward = jnp.where(
        duel_win,
        jnp.float32(1.0),
        jnp.where(
            duel_timeout,
            jnp.float32(-1.0),
            jnp.where(
                duel_loss_death,
                jnp.float32(-1.0),
                jnp.where(was_duel_done, jnp.float32(0.0), raw_outcome_reward),
            ),
        ),
    ).astype(jnp.float32)

    dmg = out.info["damage_dealt"][:, controlled_agent].astype(jnp.float32)
    kills = out.info["kills"][:, controlled_agent].astype(jnp.float32)
    deaths = out.info["deaths"][:, controlled_agent].astype(jnp.float32)
    raw_team_dmg = out.info.get("team_damage")
    raw_team_kills = out.info.get("team_kills")
    team_dmg = (
        raw_team_dmg[:, controlled_agent].astype(jnp.float32) if raw_team_dmg is not None else jnp.zeros_like(dmg)
    )
    team_kills = (
        raw_team_kills[:, controlled_agent].astype(jnp.float32) if raw_team_kills is not None else jnp.zeros_like(kills)
    )
    shaped_reward = (
        outcome_reward
        + jnp.float32(damage_reward_scale) * dmg
        + jnp.float32(kill_reward) * kills
        + jnp.float32(death_penalty) * deaths
        + jnp.float32(team_damage_penalty) * team_dmg
        + jnp.float32(team_kill_penalty) * team_kills
    ).astype(jnp.float32)
    return _DuelStepOutcome(
        outcome_reward=outcome_reward,
        shaped_reward=shaped_reward,
        duel_terminated=duel_terminated,
        duel_truncated=duel_truncated,
        duel_win=duel_win,
    )


def _validate_combat_env_args(
    map_spec: MapSpec,
    *,
    engagement_range: tuple[float, float],
    max_ticks: int,
    aim_jitter_deg: float,
    enemy_spawn_jitter: float,
    num_allies: int | None,
    num_enemies: int | None,
    off_axis_prob: float = 0.5,
    occluded_prob: float = 0.25,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    elevated_prob: float = _DEFAULT_ELEVATED_PROB,
    pitch_stop_prob: float = 0.0,
    max_contact_delay_ticks: int = 0,
    team_damage_penalty: float = -0.01,
    team_kill_penalty: float = -0.5,
) -> tuple[float, float]:
    """Validate common L0 combat duel arguments and return ``(lo, hi)``."""
    lo, hi = float(engagement_range[0]), float(engagement_range[1])
    if lo < 0.0 or hi <= 0.0 or lo > hi:
        raise ValueError(f"engagement_range must satisfy 0 <= lo <= hi and hi > 0, got {engagement_range}")
    if max_ticks < 1:
        raise ValueError(f"max_ticks must be >= 1, got {max_ticks}")
    if aim_jitter_deg < 0.0:
        raise ValueError(f"aim_jitter_deg must be >= 0.0, got {aim_jitter_deg}")
    if enemy_spawn_jitter < 0.0:
        raise ValueError(f"enemy_spawn_jitter must be >= 0.0, got {enemy_spawn_jitter}")
    if num_allies is not None and num_allies < 0:
        raise ValueError(f"num_allies must be >= 0 or None, got {num_allies}")
    if num_enemies is not None and num_enemies < 1:
        raise ValueError(f"num_enemies must be >= 1 or None, got {num_enemies}")
    if team_damage_penalty > 0.0 or not math.isfinite(team_damage_penalty):
        raise ValueError(f"team_damage_penalty must be finite and <= 0.0, got {team_damage_penalty}")
    if team_kill_penalty > 0.0 or not math.isfinite(team_kill_penalty):
        raise ValueError(f"team_kill_penalty must be finite and <= 0.0, got {team_kill_penalty}")
    for name, prob in (
        ("off_axis_prob", off_axis_prob),
        ("occluded_prob", occluded_prob),
        ("low_ammo_prob", low_ammo_prob),
        ("long_range_prob", long_range_prob),
        ("elevated_prob", elevated_prob),
        ("pitch_stop_prob", pitch_stop_prob),
    ):
        if not (0.0 <= prob <= 1.0) or not math.isfinite(prob):
            raise ValueError(f"{name} must be in [0.0, 1.0], got {prob}")
    if max_contact_delay_ticks < 0:
        raise ValueError(f"max_contact_delay_ticks must be >= 0, got {max_contact_delay_ticks}")
    if not map_spec.config.enable_rays or map_spec.config.caps.rays < 1:
        raise ValueError(
            f"make_l0_combat_env_from_map_spec requires enable_rays=True and caps.rays >= 1, "
            f"got enable_rays={map_spec.config.enable_rays}, rays={map_spec.config.caps.rays}"
        )
    return lo, hi


class L0CombatStageParams(NamedTuple):
    """Dynamic per-stage L0 combat curriculum parameters passed at runtime without XLA recompilation."""

    num_allies: jax.Array  # int32 scalar (-1 = all available)
    num_enemies: jax.Array  # int32 scalar (-1 = all available)
    randomize_team_sizes: jax.Array  # bool scalar
    scatter_enemies: jax.Array  # bool scalar
    randomize_initial_state: jax.Array  # bool scalar
    aim_jitter_deg: jax.Array  # float32 scalar
    engagement_lo: jax.Array  # float32 scalar
    engagement_hi: jax.Array  # float32 scalar
    max_contact_delay_ticks: jax.Array  # int32 scalar
    max_ticks: jax.Array  # int32 scalar
    occluded_prob: jax.Array  # float32 scalar
    off_axis_prob: jax.Array  # float32 scalar
    low_ammo_prob: jax.Array  # float32 scalar
    long_range_prob: jax.Array  # float32 scalar
    elevated_prob: jax.Array  # float32 scalar
    pitch_stop_prob: jax.Array  # float32 scalar
    directive_dropout_prob: jax.Array  # float32 scalar
    pickup_order_prob: jax.Array  # float32 scalar


class L0CombatEnvParams(NamedTuple):
    """Bundled dynamic ``(tables, stage)`` env params for zero-recompile L0 curriculum training."""

    tables: SimStaticTables
    stage: L0CombatStageParams


def make_l0_combat_stage_params(
    *,
    num_allies: int | None = 0,
    num_enemies: int | None = 1,
    randomize_team_sizes: bool = False,
    scatter_enemies: bool = False,
    randomize_initial_state: bool = False,
    aim_jitter_deg: float = 20.0,
    engagement_range: tuple[float, float] = _DEFAULT_ENGAGEMENT_RANGE,
    max_contact_delay_ticks: int = 0,
    max_ticks: int = 300,
    occluded_prob: float = 0.25,
    off_axis_prob: float = 0.5,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    elevated_prob: float = _DEFAULT_ELEVATED_PROB,
    pitch_stop_prob: float = 0.0,
    directive_dropout_prob: float = 0.0,
    pickup_order_prob: float = 0.0,
) -> L0CombatStageParams:
    """Build a pure-JAX :class:`L0CombatStageParams` PyTree from Python stage scalars."""
    return L0CombatStageParams(
        num_allies=jnp.int32(-1 if num_allies is None else int(num_allies)),
        num_enemies=jnp.int32(-1 if num_enemies is None else int(num_enemies)),
        randomize_team_sizes=jnp.bool_(bool(randomize_team_sizes)),
        scatter_enemies=jnp.bool_(bool(scatter_enemies)),
        randomize_initial_state=jnp.bool_(bool(randomize_initial_state)),
        aim_jitter_deg=jnp.float32(float(aim_jitter_deg)),
        engagement_lo=jnp.float32(float(engagement_range[0])),
        engagement_hi=jnp.float32(float(engagement_range[1])),
        max_contact_delay_ticks=jnp.int32(int(max_contact_delay_ticks)),
        max_ticks=jnp.int32(int(max_ticks)),
        occluded_prob=jnp.float32(float(occluded_prob)),
        off_axis_prob=jnp.float32(float(off_axis_prob)),
        low_ammo_prob=jnp.float32(float(low_ammo_prob)),
        long_range_prob=jnp.float32(float(long_range_prob)),
        elevated_prob=jnp.float32(float(elevated_prob)),
        pitch_stop_prob=jnp.float32(float(pitch_stop_prob)),
        directive_dropout_prob=jnp.float32(float(directive_dropout_prob)),
        pickup_order_prob=jnp.float32(float(pickup_order_prob)),
    )


def _resolve_combat_reset_params(
    params: Any,
    *,
    dynamic_stage_params: bool,
    resolved_batch: int,
    lane_delay_np: Any,
    static_reposition_kwargs: dict[str, Any],
) -> tuple[SimStaticTables, dict[str, Any], jax.Array | None]:
    """Unpack ``(tables, reposition_kwargs, force_occluded_mask)`` for combat env reset."""
    if dynamic_stage_params:
        env_params: L0CombatEnvParams = params
        st = env_params.stage
        force_occ: jax.Array | None = _compute_lane_delay_ticks_jax(resolved_batch, st.max_contact_delay_ticks) > 0
        reposition_kwargs: dict[str, Any] = {
            "lo": st.engagement_lo,
            "hi": st.engagement_hi,
            "aim_jitter_deg": st.aim_jitter_deg,
            "max_ticks": st.max_ticks,
            "num_allies": st.num_allies,
            "num_enemies": st.num_enemies,
            "off_axis_prob": st.off_axis_prob,
            "occluded_prob": st.occluded_prob,
            "low_ammo_prob": st.low_ammo_prob,
            "long_range_prob": st.long_range_prob,
            "elevated_prob": st.elevated_prob,
            "pitch_stop_prob": st.pitch_stop_prob,
            "randomize_initial_state": st.randomize_initial_state,
            "randomize_team_sizes": st.randomize_team_sizes,
            "scatter_enemies": st.scatter_enemies,
        }
        return env_params.tables, reposition_kwargs, force_occ
    force_occ = (jnp.asarray(lane_delay_np, dtype=jnp.int32) > jnp.int32(0)) if lane_delay_np is not None else None
    return params, static_reposition_kwargs, force_occ


def _resolve_combat_step_params(
    params: Any,
    *,
    dynamic_stage_params: bool,
    resolved_batch: int,
    static_max_ticks: int,
    lane_delay_np: Any,
) -> tuple[SimStaticTables, int | jax.Array, jax.Array | None]:
    """Unpack ``(tables, max_ticks, lane_delay_ticks)`` for combat env step."""
    if dynamic_stage_params:
        env_params: L0CombatEnvParams = params
        return (
            env_params.tables,
            env_params.stage.max_ticks,
            _compute_lane_delay_ticks_jax(resolved_batch, env_params.stage.max_contact_delay_ticks),
        )
    delay = jnp.asarray(lane_delay_np, dtype=jnp.int32) if lane_delay_np is not None else None
    return params, static_max_ticks, delay


def _wrap_team_auto_reset[StateT](
    raw_step: StepFn[StateT, jax.Array, Any],
    reset_fn: ResetFn[StateT, jax.Array, Any],
    *,
    resolved_batch: int,
    n_att: int,
) -> StepFn[StateT, jax.Array, Any]:
    """Wrap a full-team step function with per-env-lane auto-reset over ``B * n_att`` policy lanes."""

    def _team_auto_reset_step(
        key: PRNGKey,
        state: StateT,
        action: jax.Array,
        params: Any,
    ) -> tuple[StateT, StepOut]:
        step_key, reset_key = jax.random.split(key)
        next_state, step_out = raw_step(step_key, state, action, params)
        done_flat = jnp.logical_or(step_out.terminated, step_out.truncated)
        done_b = jnp.any(done_flat.reshape((resolved_batch, n_att)), axis=1)

        def _do_reset() -> tuple[StateT, jax.Array]:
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


def _combat_team_step(
    key: PRNGKey,
    state: SimState,
    action: jax.Array,
    tables: SimStaticTables,
    *,
    config: SimConfig,
    rules: ObjectiveRules,
    eff_max_ticks: int | jax.Array,
    dyn_lane_delay: jax.Array | None,
    resolved_batch: int,
    n_att: int,
    num_agents: int,
    step_obs_dim: int,
    step_action_dim: int,
    controlled_agent: int,
    enable_pickups: bool,
    pickup_reward: float,
    active_npc: NpcPolicyFn,
    ordered_utility_kind: jax.Array | None,
    immediate_ordered_utility: bool,
    damage_reward_scale: float,
    kill_reward: float,
    death_penalty: float,
    team_damage_penalty: float,
    team_kill_penalty: float,
    penalize_all_loaded_reloads: bool,
) -> tuple[SimState, StepOut]:
    """Execute one full-team L0 combat duel step over all ``n_att`` attacker slots."""
    policy_batch = resolved_batch * n_att
    ctrl_team = state.agents.team[:, controlled_agent : controlled_agent + 1]
    att_mask = state.agents.active_mask & (state.agents.team == ctrl_team) & (state.agents.team != TEAM_NONE)
    valid_mask = (att_mask[:, :n_att] & state.agents.alive[:, :n_att]).reshape((policy_batch,))
    ctrl_action = _decode_team_step_action(
        action,
        resolved_batch=resolved_batch,
        n_att=n_att,
        num_agents=num_agents,
        step_action_dim=step_action_dim,
        enable_pickups=enable_pickups,
        enable_gear_toggles=False,
        ordered_utility_kind=ordered_utility_kind,
        immediate_ordered_utility=immediate_ordered_utility,
    )
    if state.gear is None:
        ctrl_action = ctrl_action._replace(gear_toggles=None)
    step_key, sim_action = _resolve_tick_action(
        key,
        state,
        ctrl_action,
        tables,
        config=config,
        active_rules=rules,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
        controlled_mask=att_mask,
        npc_policy=active_npc,
        throw_policy=None,
    )
    if dyn_lane_delay is not None:
        sim_action = _apply_contact_delay_hold(
            state, sim_action, controlled_agent=controlled_agent, lane_delay_ticks=dyn_lane_delay
        )
    next_state, out = sim_step(
        step_key,
        state,
        sim_action,
        tables,
        config,
        rules=rules,
        max_ticks=eff_max_ticks,
        scripted_viewer_mask=~att_mask,
        skip_obs=True,
    )
    att_obs = build_obs_agents(
        next_state, config, start_agent=0, stop_agent=n_att, max_ticks=eff_max_ticks, tables=tables, l0_only=True
    )
    if enable_pickups:
        att_obs = jnp.concatenate([att_obs, _build_team_pickup_order_obs(next_state, n_att)], axis=-1)
    ctrl_obs = att_obs.reshape((policy_batch, step_obs_dim))
    duel_out = _compute_duel_step_outcome(
        state,
        next_state,
        out,
        controlled_agent=controlled_agent,
        n_att=n_att,
        damage_reward_scale=damage_reward_scale,
        kill_reward=kill_reward,
        death_penalty=death_penalty,
        team_damage_penalty=team_damage_penalty,
        team_kill_penalty=team_kill_penalty,
    )
    reload_shaping = _empty_reload_and_dry_fire_shaping(
        state,
        next_state,
        action,
        controlled_agent=controlled_agent,
        n_att=n_att,
        ordered_utility_kind=ordered_utility_kind,
        penalize_all_loaded_reloads=penalize_all_loaded_reloads,
        tables=tables,
    )
    term_flat = jnp.broadcast_to(duel_out.duel_terminated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))
    trunc_flat = jnp.broadcast_to(duel_out.duel_truncated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))
    shaped_reward = duel_out.shaped_reward.reshape((policy_batch,)) + jnp.where(
        term_flat | trunc_flat, jnp.float32(0.0), reload_shaping.reshape((policy_batch,))
    )
    info = _finalize_step_info(out.info, ctrl_obs, None)
    if enable_pickups:
        pickup_completed = out.info.get("pickup_completed", jnp.zeros((resolved_batch,), dtype=jnp.bool_))
        pickup_rew_flat = jnp.broadcast_to(
            jnp.where(pickup_completed, jnp.float32(pickup_reward), jnp.float32(0.0))[:, None],
            (resolved_batch, n_att),
        ).reshape((policy_batch,))
        shaped_reward = shaped_reward + jnp.where(valid_mask, pickup_rew_flat, jnp.float32(0.0))
        _attach_pickup_reward_and_info(
            jnp.zeros((resolved_batch,), dtype=jnp.float32),
            info,
            step_info=out.info,
            pre_state=state,
            next_state=next_state,
            resolved_batch=resolved_batch,
            pickup_reward=0.0,
        )
    info["outcome_reward"] = duel_out.outcome_reward.reshape((policy_batch,))
    info["combat_reward"] = shaped_reward
    info["valid_mask"] = valid_mask
    info["terminal_timeout"] = trunc_flat
    return next_state, make_step_out(ctrl_obs, shaped_reward, term_flat, trunc_flat, info=info)


def _build_combat_reset_obs(
    combat_state: SimState,
    config: SimConfig,
    tables: SimStaticTables,
    *,
    max_ticks: int | jax.Array,
    controlled_agent: int,
    n_att: int | None,
    policy_batch: int,
    step_obs_dim: int,
    enable_pickups: bool,
) -> jax.Array:
    """Build initial L0 combat observations for single-agent or full-team mode."""
    if n_att is not None:
        att_obs = build_obs_agents(
            combat_state,
            config,
            start_agent=0,
            stop_agent=n_att,
            max_ticks=max_ticks,
            tables=tables,
            l0_only=True,
        )
        if enable_pickups:
            att_obs = jnp.concatenate([att_obs, _build_team_pickup_order_obs(combat_state, n_att)], axis=-1)
        return att_obs.reshape((policy_batch, step_obs_dim))
    base_obs = build_obs_single(
        combat_state,
        config,
        agent_idx=controlled_agent,
        max_ticks=max_ticks,
        tables=tables,
        l0_only=True,
    )
    return extract_commander_obs(
        base_obs,
        combat_state,
        controlled_agent=controlled_agent,
        controlled_mask=None,
        include_pickup_obs=enable_pickups,
    )


def make_l0_combat_env_from_map_spec(
    map_spec: MapSpec,
    *,
    engagement_range: tuple[float, float] = _DEFAULT_ENGAGEMENT_RANGE,
    max_ticks: int = 300,
    batch_size: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    damage_reward_scale: float = 0.01,
    kill_reward: float = 1.0,
    death_penalty: float = -0.25,
    team_damage_penalty: float = -0.01,
    team_kill_penalty: float = -0.5,
    aim_jitter_deg: float = 20.0,
    enemy_spawn_jitter: float = 16.0,
    num_allies: int | None = 0,
    num_enemies: int | None = 1,
    off_axis_prob: float = 0.5,
    occluded_prob: float = 0.25,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    elevated_prob: float = _DEFAULT_ELEVATED_PROB,
    pitch_stop_prob: float = 0.0,
    randomize_initial_state: bool = False,
    randomize_team_sizes: bool = False,
    scatter_enemies: bool = False,
    max_contact_delay_ticks: int = 0,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    dynamic_stage_params: bool = False,
    immediate_ordered_utility: bool = False,
    penalize_all_loaded_reloads: bool = False,
    control_full_team: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, Any], StepFn[SimState, jax.Array, Any]]:
    """Build a pure-JAX L0 combat duel env spawning opponents within ``engagement_range``.

    Defaults to a solo 1v1 combat duel (``num_allies=0, num_enemies=1``) so the controlled
    agent cannot free-ride on scripted teammates. Eliminating all active enemies immediately
    terminates the duel with a ``+1.0`` win reward, while timing out at ``max_ticks`` awards
    ``-1.0``. Applies optional dense-to-sparse combat shaping via ``damage_reward_scale``,
    ``kill_reward``, and ``death_penalty``.

    Optional scenario diversity controls (all disabled by default):

    - ``randomize_team_sizes``: uniformly samples per-lane ally count in ``[0, max_allies]``
      and enemy count in ``[1, max_enemies]``.
    - ``scatter_enemies``: samples an independent valid engagement area per enemy slot so
      multi-enemy fights test crossfire, flanking, and elevation angles.
    - ``max_contact_delay_ticks``: assigns each lane a stratified contact delay in
      ``[0, max_contact_delay_ticks]``, forces occluded enemy placement on delayed lanes,
      and holds unseen enemies idle behind cover until spotted or ``tick >= lane_delay_ticks``.
    """
    lo, hi = _validate_combat_env_args(
        map_spec,
        engagement_range=engagement_range,
        max_ticks=max_ticks,
        aim_jitter_deg=aim_jitter_deg,
        enemy_spawn_jitter=enemy_spawn_jitter,
        num_allies=num_allies,
        num_enemies=num_enemies,
        off_axis_prob=off_axis_prob,
        occluded_prob=occluded_prob,
        low_ammo_prob=low_ammo_prob,
        long_range_prob=long_range_prob,
        elevated_prob=elevated_prob,
        pitch_stop_prob=pitch_stop_prob,
        max_contact_delay_ticks=max_contact_delay_ticks,
        team_damage_penalty=team_damage_penalty,
        team_kill_penalty=team_kill_penalty,
    )

    config = replace(map_spec.config, enable_gear_toggles=True)
    enable_pickups = _validate_pickup_config(
        config,
        decision_stride=1,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
    )
    rules = map_spec.rules
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)
    n_att: int | None = (num_agents // 2) if control_full_team else None
    if control_full_team and (n_att is None or n_att < 1):
        raise ValueError(f"control_full_team requires num_agents >= 2, got {num_agents}")
    resolved_batch = _resolve_batch_size(map_spec.tables, batch_size)
    policy_batch = resolved_batch * n_att if n_att is not None else resolved_batch
    active_npc: NpcPolicyFn = scripted_sim_action if npc_policy is None else npc_policy
    step_obs_dim = pickup_order_obs_dim(config.caps) if enable_pickups else l0_obs_dim(config.caps)
    step_action_dim = PICKUP_ACTION_DIM if enable_pickups else FLAT_ACTION_DIM
    lane_delay_np = (
        _compute_lane_delay_ticks_np(resolved_batch, int(max_contact_delay_ticks))
        if max_contact_delay_ticks > 0
        else None
    )

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(step_action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=policy_batch,
        num_agents=1,
        max_episode_steps=int(max_ticks),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    static_reposition_kwargs: dict[str, Any] = {
        "lo": lo,
        "hi": hi,
        "aim_jitter_deg": aim_jitter_deg,
        "max_ticks": max_ticks,
        "num_allies": num_allies,
        "num_enemies": num_enemies,
        "off_axis_prob": off_axis_prob,
        "occluded_prob": occluded_prob,
        "low_ammo_prob": low_ammo_prob,
        "long_range_prob": long_range_prob,
        "elevated_prob": elevated_prob,
        "pitch_stop_prob": pitch_stop_prob,
        "randomize_initial_state": randomize_initial_state,
        "randomize_team_sizes": randomize_team_sizes,
        "scatter_enemies": scatter_enemies,
    }

    def reset_fn(key: PRNGKey, params: Any) -> tuple[SimState, jax.Array]:
        k_base, k_combat = jax.random.split(key)
        tables, reposition_kwargs, force_occ = _resolve_combat_reset_params(
            params,
            dynamic_stage_params=dynamic_stage_params,
            resolved_batch=resolved_batch,
            lane_delay_np=lane_delay_np,
            static_reposition_kwargs=static_reposition_kwargs,
        )
        l0_scripted_mask = jnp.broadcast_to(
            (jnp.arange(num_agents, dtype=jnp.int32) != jnp.int32(controlled_agent))[None, :],
            (resolved_batch, num_agents),
        )
        base_state, _ = sim_reset(
            k_base,
            tables,
            config,
            batch_size=resolved_batch,
            rules=rules,
            skip_perception=True,
            skip_obs=True,
            scripted_viewer_mask=l0_scripted_mask,
        )
        combat_state, _ = _reposition_for_combat(
            k_combat,
            base_state,
            tables,
            config,
            controlled_agent=controlled_agent,
            enemy_spawn_jitter=enemy_spawn_jitter,
            force_occluded_mask=force_occ,
            compute_obs=False,
            scripted_viewer_mask=l0_scripted_mask,
            control_full_team=control_full_team,
            **reposition_kwargs,
        )
        if enable_pickups:
            eff_pickup_prob: float | jax.Array = (
                params.stage.pickup_order_prob if isinstance(params, L0CombatEnvParams) else pickup_order_prob
            )
            pickups = _sample_l0_pickup_state(
                jax.random.fold_in(key, 9),
                combat_state,
                config.caps,
                controlled_agent=controlled_agent,
                pickup_order_prob=eff_pickup_prob,
                pickup_grenade_prob=pickup_grenade_prob,
                pickup_spawn_radius=pickup_spawn_radius,
            )
            combat_state = combat_state._replace(pickups=pickups)
        combat_state = _randomize_controlled_ordnance_loadout(
            jax.random.fold_in(key, 10),
            combat_state,
            config.caps,
            controlled_agent=controlled_agent,
            n_att=n_att,
        )
        ctrl_obs = _build_combat_reset_obs(
            combat_state,
            config,
            tables,
            max_ticks=reposition_kwargs["max_ticks"],
            controlled_agent=controlled_agent,
            n_att=n_att,
            policy_batch=policy_batch,
            step_obs_dim=step_obs_dim,
            enable_pickups=enable_pickups,
        )
        return combat_state, ctrl_obs

    def _step_with_ordered_utility(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: Any,
        *,
        ordered_utility_kind: jax.Array | None = None,
    ) -> tuple[SimState, StepOut]:
        tables, eff_max_ticks, dyn_lane_delay = _resolve_combat_step_params(
            params,
            dynamic_stage_params=dynamic_stage_params,
            resolved_batch=resolved_batch,
            static_max_ticks=max_ticks,
            lane_delay_np=lane_delay_np,
        )
        if n_att is not None:
            return _combat_team_step(
                key,
                state,
                action,
                tables,
                config=config,
                rules=rules,
                eff_max_ticks=eff_max_ticks,
                dyn_lane_delay=dyn_lane_delay,
                resolved_batch=resolved_batch,
                n_att=n_att,
                num_agents=num_agents,
                step_obs_dim=step_obs_dim,
                step_action_dim=step_action_dim,
                controlled_agent=controlled_agent,
                enable_pickups=enable_pickups,
                pickup_reward=pickup_reward,
                active_npc=active_npc,
                ordered_utility_kind=ordered_utility_kind,
                immediate_ordered_utility=immediate_ordered_utility,
                damage_reward_scale=damage_reward_scale,
                kill_reward=kill_reward,
                death_penalty=death_penalty,
                team_damage_penalty=team_damage_penalty,
                team_kill_penalty=team_kill_penalty,
                penalize_all_loaded_reloads=penalize_all_loaded_reloads,
            )

        ctrl_action = _decode_step_action(
            action,
            resolved_batch=resolved_batch,
            step_action_dim=step_action_dim,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            active_mask=None,
            enable_pickups=enable_pickups,
            enable_gear_toggles=False,
            has_gear=state.gear is not None,
            ordered_utility_kind=ordered_utility_kind,
            immediate_ordered_utility=immediate_ordered_utility,
        )
        step_key, sim_action = _resolve_tick_action(
            key,
            state,
            ctrl_action,
            tables,
            config=config,
            active_rules=rules,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            controlled_mask=None,
            npc_policy=active_npc,
            throw_policy=None,
        )
        if dyn_lane_delay is not None:
            sim_action = _apply_contact_delay_hold(
                state,
                sim_action,
                controlled_agent=controlled_agent,
                lane_delay_ticks=dyn_lane_delay,
            )
        next_state, out = sim_step(
            step_key,
            state,
            sim_action,
            tables,
            config,
            rules=rules,
            max_ticks=eff_max_ticks,
            scripted_viewer_mask=jnp.broadcast_to(
                (jnp.arange(num_agents, dtype=jnp.int32) != jnp.int32(controlled_agent))[None, :],
                (resolved_batch, num_agents),
            ),
            obs_agent_idx=controlled_agent,
            obs_l0_only=True,
        )
        ctrl_obs = extract_commander_obs(
            out.obs,
            next_state,
            controlled_agent=controlled_agent,
            controlled_mask=None,
            include_pickup_obs=enable_pickups,
        )
        duel_out = _compute_duel_step_outcome(
            state,
            next_state,
            out,
            controlled_agent=controlled_agent,
            damage_reward_scale=damage_reward_scale,
            kill_reward=kill_reward,
            death_penalty=death_penalty,
            team_damage_penalty=team_damage_penalty,
            team_kill_penalty=team_kill_penalty,
        )
        reload_shaping = _empty_reload_and_dry_fire_shaping(
            state,
            next_state,
            action,
            controlled_agent=controlled_agent,
            ordered_utility_kind=ordered_utility_kind,
            penalize_all_loaded_reloads=penalize_all_loaded_reloads,
            tables=tables,
        )
        shaped_reward = duel_out.shaped_reward + jnp.where(
            duel_out.duel_terminated | duel_out.duel_truncated, jnp.float32(0.0), reload_shaping
        )
        info = _finalize_step_info(out.info, ctrl_obs, None)
        if enable_pickups:
            shaped_reward = _attach_pickup_reward_and_info(
                shaped_reward,
                info,
                step_info=out.info,
                pre_state=state,
                next_state=next_state,
                resolved_batch=resolved_batch,
                pickup_reward=pickup_reward,
            )
        info.update(
            outcome_reward=duel_out.outcome_reward,
            combat_reward=shaped_reward,
            terminal_timeout=duel_out.duel_truncated,
        )
        return next_state, make_step_out(
            ctrl_obs, shaped_reward, duel_out.duel_terminated, duel_out.duel_truncated, info=info
        )

    def _raw_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        return _step_with_ordered_utility(key, state, action, params, ordered_utility_kind=None)

    _raw_step._step_with_ordered_utility = _step_with_ordered_utility  # ty: ignore[missing-attribute]

    step_fn: StepFn[SimState, jax.Array, Any] = (
        _wrap_team_auto_reset(_raw_step, reset_fn, resolved_batch=resolved_batch, n_att=n_att)
        if (auto_reset and n_att is not None)
        else (auto_reset_step(_raw_step, reset_fn) if auto_reset else _raw_step)
    )
    return spec, reset_fn, step_fn


def _combat_tick_weapon_and_fire_aim(
    next_state: SimState,
    *,
    controlled_agent: int,
    alive_ctrl: jax.Array,
    fire_ctrl: jax.Array,
    sees_ctrl: jax.Array,
    yaw_err_all: jax.Array,
    pitch_err_all: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(pistol_ctrl, knife_ctrl, tick_fire_aim_yaw, tick_fire_aim_pitch, fire_aim_ctrl)``."""
    slot_ctrl = next_state.agents.weapon.slot[:, controlled_agent]
    pistol_ctrl = alive_ctrl & (slot_ctrl == jnp.int8(WEAPON_SLOT_SECONDARY))
    knife_ctrl = alive_ctrl & (slot_ctrl == jnp.int8(WEAPON_SLOT_KNIFE))
    fire_aim_ctrl = fire_ctrl & sees_ctrl
    tick_fire_aim_yaw = jnp.where(fire_aim_ctrl, yaw_err_all[:, controlled_agent], jnp.float32(0.0))
    tick_fire_aim_pitch = jnp.where(fire_aim_ctrl, pitch_err_all[:, controlled_agent], jnp.float32(0.0))
    return pistol_ctrl, knife_ctrl, tick_fire_aim_yaw, tick_fire_aim_pitch, fire_aim_ctrl


class _CombatExamCarry(NamedTuple):
    """Pure-JAX ``jax.lax.scan`` carry for a batched L0 combat duel exam rollout."""

    state: SimState
    policy_hidden: jax.Array  # float32[B, H_pol]
    lower_hidden: jax.Array  # float32[B, H_low]
    last_policy_action: jax.Array  # float32[B, D_pol]
    active_directive: L1Directive
    done: jax.Array  # bool[B]
    won: jax.Array  # bool[B]
    total_reward: jax.Array  # float32[B]
    kills: jax.Array  # float32[B]
    team_kills: jax.Array  # float32[B]
    deaths: jax.Array  # float32[B]
    objectives: jax.Array  # float32[B]
    damage_dealt: jax.Array  # float32[B]
    extreme_pitch_ticks: jax.Array  # float32[B]
    alive_ticks: jax.Array  # float32[B]
    no_vis_extreme_pitch_ticks: jax.Array  # float32[B]
    no_vis_alive_ticks: jax.Array  # float32[B]
    visible_enemy_streak: jax.Array  # int32[B]
    aim_yaw_error_sum: jax.Array  # float32[B]
    aim_pitch_error_sum: jax.Array  # float32[B]
    aim_visible_ticks: jax.Array  # float32[B]
    empty_mag_reload_ticks: jax.Array  # float32[B]
    empty_mag_ticks: jax.Array  # float32[B]
    fire_order_ticks: jax.Array  # float32[B]
    no_vis_fire_ticks: jax.Array  # float32[B]
    loaded_reload_ticks: jax.Array  # float32[B]
    no_vis_pitch_hist: jax.Array  # int32[B, 181]
    crouch_ticks: jax.Array  # float32[B]
    no_vis_crouch_ticks: jax.Array  # float32[B]
    pistol_ticks: jax.Array  # float32[B]
    knife_ticks: jax.Array  # float32[B]
    fire_aim_yaw_error_sum: jax.Array  # float32[B]
    fire_aim_pitch_error_sum: jax.Array  # float32[B]
    fire_aim_ticks: jax.Array  # float32[B]


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "mode",
        "episodes_per_map",
        "controlled_agent",
        "num_allies",
        "num_enemies",
        "policy_meta",
        "lower_meta",
        "deterministic",
        "while_chunk_size",
    ),
)
def _eval_l0_combat_rollout_jit(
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
    lo: jax.Array,
    hi: jax.Array,
    aim_jitter_deg: jax.Array,
    enemy_spawn_jitter: jax.Array,
    num_allies: int | None,
    num_enemies: int | None,
    off_axis_prob: jax.Array,
    occluded_prob: jax.Array,
    low_ammo_prob: jax.Array,
    long_range_prob: jax.Array,
    pitch_stop_prob: jax.Array,
    damage_reward_scale: jax.Array,
    kill_reward: jax.Array,
    death_penalty: jax.Array,
    team_damage_penalty: jax.Array,
    team_kill_penalty: jax.Array,
    policy_meta: _PolicyStaticMeta | None,
    lower_meta: _PolicyStaticMeta | None,
    deterministic: bool = True,
    baseline_kind: jax.Array | None = None,
    while_chunk_size: int = _EXAM_WHILE_CHUNK_SIZE,
    elevated_prob: float | jax.Array = _DEFAULT_ELEVATED_PROB,
) -> _ExamBatchOut:
    """Module-level compiled batched L0 1v1 combat duel rollout (zero nested ``jax.jit``)."""
    k_reset, k_combat, k_scan = jax.random.split(key, 3)
    duel_scripted_mask = jnp.where(
        (jnp.bool_(True) if baseline_kind is None else (baseline_kind == jnp.int32(_BASELINE_SCRIPTED)))
        if mode == "baseline"
        else jnp.bool_(False),
        jnp.ones((episodes_per_map, config.caps.agents), dtype=jnp.bool_),
        jnp.broadcast_to(
            (jnp.arange(config.caps.agents, dtype=jnp.int32) != jnp.int32(controlled_agent))[None, :],
            (episodes_per_map, config.caps.agents),
        ),
    )
    base_state, _ = sim_reset(
        k_reset,
        tables,
        config,
        batch_size=episodes_per_map,
        rules=rules,
        skip_perception=True,
        skip_obs=True,
        scripted_viewer_mask=duel_scripted_mask,
    )
    init_state, _ = _reposition_for_combat(
        k_combat,
        base_state,
        tables,
        config,
        controlled_agent=controlled_agent,
        lo=lo,
        hi=hi,
        aim_jitter_deg=aim_jitter_deg,
        enemy_spawn_jitter=enemy_spawn_jitter,
        max_ticks=max_ticks,
        num_allies=num_allies,
        num_enemies=num_enemies,
        off_axis_prob=off_axis_prob,
        occluded_prob=occluded_prob,
        low_ammo_prob=low_ammo_prob,
        long_range_prob=long_range_prob,
        elevated_prob=elevated_prob,
        pitch_stop_prob=pitch_stop_prob,
        compute_obs=False,
        scripted_viewer_mask=duel_scripted_mask,
    )
    pol_h_dim = 1 if policy_meta is None else policy_meta.hidden_dim
    low_h_dim = 1 if lower_meta is None else lower_meta.hidden_dim
    min_visible_ticks = max(1, round(_AIM_VISIBLE_MIN_SECONDS / float(config.dt)))

    init_carry = _CombatExamCarry(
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
        active_directive=empty_l1_directive(episodes_per_map, config.caps.agents),
        done=jnp.zeros((episodes_per_map,), dtype=jnp.bool_),
        won=jnp.zeros((episodes_per_map,), dtype=jnp.bool_),
        total_reward=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        kills=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        team_kills=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        deaths=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        objectives=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        damage_dealt=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        extreme_pitch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        alive_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_extreme_pitch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_alive_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        visible_enemy_streak=jnp.zeros((episodes_per_map,), dtype=jnp.int32),
        aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_visible_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_reload_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_order_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_fire_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        loaded_reload_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_pitch_hist=jnp.zeros((episodes_per_map, _PITCH_HIST_BINS), dtype=jnp.int32),
        crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        no_vis_crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        pistol_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        knife_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        fire_aim_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
    )

    def _body(t: jax.Array, carry: _CombatExamCarry) -> _CombatExamCarry:
        tick_key = jax.random.fold_in(k_scan, t)
        exam_view = _ExamCarry(
            state=carry.state,
            policy_hidden=carry.policy_hidden,
            lower_hidden=carry.lower_hidden,
            last_policy_action=carry.last_policy_action,
            active_directive=carry.active_directive,
            total_reward=carry.total_reward,
            kills=carry.kills,
            team_kills=carry.team_kills,
            deaths=carry.deaths,
            objectives=carry.objectives,
            damage_dealt=carry.damage_dealt,
            cache_damage=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            frags_thrown=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            ordnance_thrown=jnp.zeros((episodes_per_map, NUM_ORD_KINDS - 1), dtype=jnp.float32),
            extreme_pitch_ticks=carry.extreme_pitch_ticks,
            alive_ticks=carry.alive_ticks,
            no_vis_extreme_pitch_ticks=carry.no_vis_extreme_pitch_ticks,
            no_vis_alive_ticks=carry.no_vis_alive_ticks,
            visible_enemy_streak=jnp.zeros((episodes_per_map, config.caps.agents), dtype=jnp.int32),
            aim_yaw_error_sum=carry.aim_yaw_error_sum,
            aim_pitch_error_sum=carry.aim_pitch_error_sum,
            aim_visible_ticks=carry.aim_visible_ticks,
            empty_mag_reload_ticks=carry.empty_mag_reload_ticks,
            empty_mag_ticks=carry.empty_mag_ticks,
            stuck_walk_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            walk_cmd_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            fire_order_ticks=carry.fire_order_ticks,
            no_vis_fire_ticks=carry.no_vis_fire_ticks,
            loaded_reload_ticks=carry.loaded_reload_ticks,
            no_vis_pitch_hist=carry.no_vis_pitch_hist,
            crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            no_vis_crouch_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            no_vis_speed_hist=jnp.zeros((episodes_per_map, 1), dtype=jnp.int32),
            target_route_angle_hist=jnp.zeros((episodes_per_map, 1), dtype=jnp.int32),
            pistol_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            knife_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            fire_aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            fire_aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
            fire_aim_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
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
        next_state, out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
            scripted_viewer_mask=duel_scripted_mask,
            skip_obs=True,
        )
        duel_out = _compute_duel_step_outcome(
            carry.state,
            next_state,
            out,
            controlled_agent=controlled_agent,
            damage_reward_scale=damage_reward_scale,
            kill_reward=kill_reward,
            death_penalty=death_penalty,
            team_damage_penalty=team_damage_penalty,
            team_kill_penalty=team_kill_penalty,
        )
        active_lane = ~carry.done
        lane_f = active_lane.astype(jnp.float32)
        died_ctrl = (
            active_lane
            & carry.state.agents.active_mask[:, controlled_agent]
            & carry.state.agents.alive[:, controlled_agent]
            & (~next_state.agents.alive[:, controlled_agent])
        )
        tick_deaths = jnp.maximum(
            out.info["deaths"][:, controlled_agent].astype(jnp.int32),
            died_ctrl.astype(jnp.int32),
        )
        alive_ctrl = (
            active_lane
            & next_state.agents.active_mask[:, controlled_agent]
            & next_state.agents.alive[:, controlled_agent]
        )
        extreme_ctrl = alive_ctrl & (
            jnp.abs(next_state.agents.pitch[:, controlled_agent]) > jnp.float32(_EXTREME_PITCH_DEG)
        )
        sees_all, yaw_err_all, pitch_err_all = _nearest_visible_enemy_errors(next_state)
        sees_ctrl = sees_all[:, controlled_agent]
        no_vis_alive_ctrl = alive_ctrl & (~sees_ctrl)
        no_vis_extreme_ctrl = extreme_ctrl & (~sees_ctrl)
        next_streak_raw = jnp.where(
            alive_ctrl & sees_ctrl,
            carry.visible_enemy_streak + jnp.int32(1),
            jnp.int32(0),
        )
        aim_eligible = alive_ctrl & sees_ctrl & (next_streak_raw >= jnp.int32(min_visible_ticks))
        tick_aim_yaw = jnp.where(aim_eligible, yaw_err_all[:, controlled_agent], jnp.float32(0.0))
        tick_aim_pitch = jnp.where(aim_eligible, pitch_err_all[:, controlled_agent], jnp.float32(0.0))
        needs_empty_all, ordered_empty_all = _empty_mag_reload_flags(carry.state, action)
        empty_ctrl = active_lane & needs_empty_all[:, controlled_agent]
        empty_rel_ctrl = active_lane & ordered_empty_all[:, controlled_agent]
        prev_sees_ctrl = _sees_any_enemy(carry.state)[:, controlled_agent]
        fire_ctrl = alive_ctrl & action.combat.fire[:, controlled_agent].astype(jnp.bool_)
        no_vis_fire_ctrl = fire_ctrl & (~prev_sees_ctrl)
        loaded_reload_ctrl = alive_ctrl & _loaded_reload_flags(carry.state, action)[:, controlled_agent]
        tick_no_vis_pitch_hist = _no_vis_pitch_hist_increment(
            next_state.agents.pitch[:, controlled_agent],
            no_vis_alive_ctrl,
        )
        crouch_ctrl = alive_ctrl & (next_state.agents.stance[:, controlled_agent] == jnp.int8(STANCE_CROUCH))
        no_vis_crouch_ctrl = no_vis_alive_ctrl & (
            next_state.agents.stance[:, controlled_agent] == jnp.int8(STANCE_CROUCH)
        )
        pistol_ctrl, knife_ctrl, tick_fire_aim_yaw, tick_fire_aim_pitch, fire_aim_ctrl = (
            _combat_tick_weapon_and_fire_aim(
                next_state,
                controlled_agent=controlled_agent,
                alive_ctrl=alive_ctrl,
                fire_ctrl=fire_ctrl,
                sees_ctrl=sees_ctrl,
                yaw_err_all=yaw_err_all,
                pitch_err_all=pitch_err_all,
            )
        )
        tick_won = duel_out.duel_win | (out.terminated & (duel_out.outcome_reward > jnp.float32(0.0)))
        next_won = carry.won | (active_lane & tick_won)
        next_done = carry.done | duel_out.duel_terminated | duel_out.duel_truncated

        def _freeze_lane(prev_leaf: jax.Array, next_leaf: jax.Array) -> jax.Array:
            mask = carry.done.reshape((episodes_per_map,) + (1,) * (prev_leaf.ndim - 1))
            return jnp.where(mask, prev_leaf, next_leaf)

        frozen_state = jax.tree.map(_freeze_lane, carry.state, next_state)
        frozen_dir = jax.tree.map(_freeze_lane, carry.active_directive, next_dir)
        next_carry = _CombatExamCarry(
            state=frozen_state,
            policy_hidden=jnp.where(carry.done[:, None], carry.policy_hidden, next_pol_h),
            lower_hidden=jnp.where(carry.done[:, None], carry.lower_hidden, next_low_h),
            last_policy_action=jnp.where(carry.done[:, None], carry.last_policy_action, next_last_pol),
            active_directive=frozen_dir,
            done=next_done,
            won=next_won,
            total_reward=carry.total_reward + lane_f * duel_out.shaped_reward,
            kills=carry.kills + lane_f * out.info["kills"][:, controlled_agent].astype(jnp.float32),
            team_kills=carry.team_kills + lane_f * out.info["team_kills"][:, controlled_agent].astype(jnp.float32),
            deaths=carry.deaths + lane_f * tick_deaths.astype(jnp.float32),
            objectives=carry.objectives + lane_f * out.info["stage_captured"].astype(jnp.float32),
            damage_dealt=carry.damage_dealt
            + lane_f * out.info["damage_dealt"][:, controlled_agent].astype(jnp.float32),
            extreme_pitch_ticks=carry.extreme_pitch_ticks + extreme_ctrl.astype(jnp.float32),
            alive_ticks=carry.alive_ticks + alive_ctrl.astype(jnp.float32),
            no_vis_extreme_pitch_ticks=carry.no_vis_extreme_pitch_ticks + no_vis_extreme_ctrl.astype(jnp.float32),
            no_vis_alive_ticks=carry.no_vis_alive_ticks + no_vis_alive_ctrl.astype(jnp.float32),
            visible_enemy_streak=jnp.where(carry.done, carry.visible_enemy_streak, next_streak_raw),
            aim_yaw_error_sum=carry.aim_yaw_error_sum + tick_aim_yaw,
            aim_pitch_error_sum=carry.aim_pitch_error_sum + tick_aim_pitch,
            aim_visible_ticks=carry.aim_visible_ticks + aim_eligible.astype(jnp.float32),
            empty_mag_reload_ticks=carry.empty_mag_reload_ticks + empty_rel_ctrl.astype(jnp.float32),
            empty_mag_ticks=carry.empty_mag_ticks + empty_ctrl.astype(jnp.float32),
            fire_order_ticks=carry.fire_order_ticks + fire_ctrl.astype(jnp.float32),
            no_vis_fire_ticks=carry.no_vis_fire_ticks + no_vis_fire_ctrl.astype(jnp.float32),
            loaded_reload_ticks=carry.loaded_reload_ticks + loaded_reload_ctrl.astype(jnp.float32),
            no_vis_pitch_hist=carry.no_vis_pitch_hist + tick_no_vis_pitch_hist,
            crouch_ticks=carry.crouch_ticks + crouch_ctrl.astype(jnp.float32),
            no_vis_crouch_ticks=carry.no_vis_crouch_ticks + no_vis_crouch_ctrl.astype(jnp.float32),
            pistol_ticks=carry.pistol_ticks + pistol_ctrl.astype(jnp.float32),
            knife_ticks=carry.knife_ticks + knife_ctrl.astype(jnp.float32),
            fire_aim_yaw_error_sum=carry.fire_aim_yaw_error_sum + tick_fire_aim_yaw,
            fire_aim_pitch_error_sum=carry.fire_aim_pitch_error_sum + tick_fire_aim_pitch,
            fire_aim_ticks=carry.fire_aim_ticks + fire_aim_ctrl.astype(jnp.float32),
        )
        return next_carry

    final_carry = _chunked_while_loop(
        lambda c: jnp.any(~c.done),
        _body,
        init_carry,
        max_ticks=max_ticks,
        chunk_size=while_chunk_size,
    )
    return _ExamBatchOut(
        won=final_carry.won.astype(jnp.float32),
        total_reward=final_carry.total_reward,
        kills=final_carry.kills,
        team_kills=final_carry.team_kills,
        deaths=final_carry.deaths,
        objectives=final_carry.objectives,
        damage_dealt=final_carry.damage_dealt,
        extreme_pitch_ticks=final_carry.extreme_pitch_ticks,
        alive_ticks=final_carry.alive_ticks,
        no_vis_extreme_pitch_ticks=final_carry.no_vis_extreme_pitch_ticks,
        no_vis_alive_ticks=final_carry.no_vis_alive_ticks,
        aim_yaw_error_sum=final_carry.aim_yaw_error_sum,
        aim_pitch_error_sum=final_carry.aim_pitch_error_sum,
        aim_visible_ticks=final_carry.aim_visible_ticks,
        empty_mag_reload_ticks=final_carry.empty_mag_reload_ticks,
        empty_mag_ticks=final_carry.empty_mag_ticks,
        fire_order_ticks=final_carry.fire_order_ticks,
        no_vis_fire_ticks=final_carry.no_vis_fire_ticks,
        loaded_reload_ticks=final_carry.loaded_reload_ticks,
        no_vis_pitch_hist=final_carry.no_vis_pitch_hist,
        crouch_ticks=final_carry.crouch_ticks,
        no_vis_crouch_ticks=final_carry.no_vis_crouch_ticks,
        pistol_ticks=final_carry.pistol_ticks,
        knife_ticks=final_carry.knife_ticks,
        fire_aim_yaw_error_sum=final_carry.fire_aim_yaw_error_sum,
        fire_aim_pitch_error_sum=final_carry.fire_aim_pitch_error_sum,
        fire_aim_ticks=final_carry.fire_aim_ticks,
    )


def _dispatch_l0_combat_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy | None,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    lower_policy: LoadedCorePolicy | None = None,
    mode: ExamMode = "policy",
    controlled_agent: int = 0,
    num_allies: int | None = 0,
    num_enemies: int | None = 1,
    engagement_range: tuple[float, float] = _DEFAULT_ENGAGEMENT_RANGE,
    max_ticks: int = 300,
    damage_reward_scale: float = 0.01,
    kill_reward: float = 1.0,
    death_penalty: float = -0.25,
    team_damage_penalty: float = -0.01,
    team_kill_penalty: float = -0.5,
    aim_jitter_deg: float = 20.0,
    enemy_spawn_jitter: float = 16.0,
    off_axis_prob: float = 0.5,
    occluded_prob: float = 0.25,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    elevated_prob: float = _DEFAULT_ELEVATED_PROB,
    pitch_stop_prob: float = 0.0,
    pad_target: CommonMapPadTarget | None = None,
) -> _ExamBatchOut:
    """Enqueue one L0 1v1 combat duel rollout asynchronously on device without blocking on D2H."""
    if mode not in _VALID_EXAM_MODES:
        raise ValueError(f"Unsupported exam mode {mode!r}; expected one of {sorted(_VALID_EXAM_MODES)}")
    _validate_controlled_agent(controlled_agent, map_spec.config.caps.agents)
    lo, hi = _validate_combat_env_args(
        map_spec,
        engagement_range=engagement_range,
        max_ticks=max_ticks,
        aim_jitter_deg=aim_jitter_deg,
        enemy_spawn_jitter=enemy_spawn_jitter,
        num_allies=num_allies,
        num_enemies=num_enemies,
        off_axis_prob=off_axis_prob,
        occluded_prob=occluded_prob,
        low_ammo_prob=low_ammo_prob,
        long_range_prob=long_range_prob,
        elevated_prob=elevated_prob,
        pitch_stop_prob=pitch_stop_prob,
        team_damage_penalty=team_damage_penalty,
        team_kill_penalty=team_kill_penalty,
    )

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

    key = jax.random.PRNGKey(int(cfg.seed))
    is_baseline = mode != "policy"
    staged_spec = stage_map_spec_for_device(map_spec, pad_target)
    try:
        return _eval_l0_combat_rollout_jit(
            key,
            staged_spec.tables,
            policy_params,
            policy_obs_norm,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            config=staged_spec.config,
            rules=staged_spec.rules,
            mode="baseline" if is_baseline else mode,
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=jnp.int32(max_ticks),
            controlled_agent=controlled_agent,
            lo=jnp.float32(lo),
            hi=jnp.float32(hi),
            aim_jitter_deg=jnp.float32(aim_jitter_deg),
            enemy_spawn_jitter=jnp.float32(enemy_spawn_jitter),
            num_allies=num_allies,
            num_enemies=num_enemies,
            off_axis_prob=jnp.float32(off_axis_prob),
            occluded_prob=jnp.float32(occluded_prob),
            low_ammo_prob=jnp.float32(low_ammo_prob),
            long_range_prob=jnp.float32(long_range_prob),
            elevated_prob=jnp.float32(elevated_prob),
            pitch_stop_prob=jnp.float32(pitch_stop_prob),
            damage_reward_scale=jnp.float32(damage_reward_scale),
            kill_reward=jnp.float32(kill_reward),
            death_penalty=jnp.float32(death_penalty),
            team_damage_penalty=jnp.float32(team_damage_penalty),
            team_kill_penalty=jnp.float32(team_kill_penalty),
            policy_meta=policy_meta,
            lower_meta=lower_meta,
            deterministic=True if is_baseline else cfg.deterministic,
            baseline_kind=jnp.int32(_BASELINE_KIND_MAP[mode]) if is_baseline else None,
        )
    finally:
        del staged_spec


def evaluate_l0_combat_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy | None,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    lower_policy: LoadedCorePolicy | None = None,
    mode: ExamMode = "policy",
    controlled_agent: int = 0,
    num_allies: int | None = 0,
    num_enemies: int | None = 1,
    engagement_range: tuple[float, float] = _DEFAULT_ENGAGEMENT_RANGE,
    max_ticks: int = 300,
    damage_reward_scale: float = 0.01,
    kill_reward: float = 1.0,
    death_penalty: float = -0.25,
    team_damage_penalty: float = -0.01,
    team_kill_penalty: float = -0.5,
    aim_jitter_deg: float = 20.0,
    enemy_spawn_jitter: float = 16.0,
    off_axis_prob: float = 0.5,
    occluded_prob: float = 0.25,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    elevated_prob: float = _DEFAULT_ELEVATED_PROB,
    pitch_stop_prob: float = 0.0,
    pad_target: CommonMapPadTarget | None = None,
) -> CoreExamMetrics:
    """Evaluate a policy or baseline in the pure-JAX L0 1v1 combat duel env on ``map_spec``."""
    batch_out = _dispatch_l0_combat_on_map(
        map_spec,
        policy,
        cfg=cfg,
        lower_policy=lower_policy,
        mode=mode,
        controlled_agent=controlled_agent,
        num_allies=num_allies,
        num_enemies=num_enemies,
        engagement_range=engagement_range,
        max_ticks=max_ticks,
        damage_reward_scale=damage_reward_scale,
        kill_reward=kill_reward,
        death_penalty=death_penalty,
        team_damage_penalty=team_damage_penalty,
        team_kill_penalty=team_kill_penalty,
        aim_jitter_deg=aim_jitter_deg,
        enemy_spawn_jitter=enemy_spawn_jitter,
        off_axis_prob=off_axis_prob,
        occluded_prob=occluded_prob,
        low_ammo_prob=low_ammo_prob,
        long_range_prob=long_range_prob,
        elevated_prob=elevated_prob,
        pitch_stop_prob=pitch_stop_prob,
        pad_target=pad_target,
    )
    return _metrics_from_batch_out(batch_out, cfg.episodes_per_map)


def evaluate_l0_directive_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    controlled_agent: int = 0,
    control_full_team: bool = True,
    pad_target: CommonMapPadTarget | None = None,
) -> CoreExamMetrics:
    """Evaluate a standalone L0 policy under a fixed world-anchored L1 directive toward the active objective."""
    return evaluate_policy_on_map(
        map_spec,
        policy,
        cfg=cfg,
        mode="policy",
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        fixed_objective_directive=True,
        pad_target=pad_target,
    )


@dataclass(frozen=True, slots=True)
class L0ObedienceMetrics:
    """Aggregated standalone L0 obedience metrics over mid-episode synthetic L1 directives."""

    directive_move_progress_u: float
    directive_move_angle_deg: float
    directive_watch_yaw_error_deg: float
    utility_exact_compliance_rate: float
    utility_wrong_kind_rate: float
    utility_uncommanded_rate: float
    pickup_completion_rate: float
    episodes: int
    active_windows: int = 0
    utility_order_windows: int = 0
    pickup_orders: int = 0
    directive_route_progress_u: float = 0.0


class _L0ObedienceCarry(NamedTuple):
    """Pure-JAX ``jax.lax.scan`` carry for a batched L0 obedience exam rollout."""

    state: SimState
    policy_hidden: jax.Array  # float32[B, H_pol]
    active_directive: L1Directive
    move_progress_u: jax.Array  # float32[B]
    route_progress_u: jax.Array  # float32[B]
    move_angle_hist: jax.Array  # int32[B, 181]
    watch_yaw_hist: jax.Array  # int32[B, 181]
    active_windows: jax.Array  # float32[B]
    window_has_util_order: jax.Array  # bool[B]
    window_no_util_order: jax.Array  # bool[B]
    window_exact_hit: jax.Array  # bool[B]
    window_wrong_hit: jax.Array  # bool[B]
    window_uncommanded_hit: jax.Array  # bool[B]
    util_order_windows: jax.Array  # float32[B]
    util_exact_windows: jax.Array  # float32[B]
    util_wrong_windows: jax.Array  # float32[B]
    no_util_order_windows: jax.Array  # float32[B]
    util_uncommanded_windows: jax.Array  # float32[B]
    pickup_completed: jax.Array  # bool[B]


class _L0ObedienceBatchOut(NamedTuple):
    """Per-lane raw rollout summaries returned by :func:`_eval_l0_obedience_rollout_jit`."""

    move_progress_u: jax.Array  # float32[B]
    move_angle_hist: jax.Array  # int32[B, 181]
    watch_yaw_hist: jax.Array  # int32[B, 181]
    active_windows: jax.Array  # float32[B]
    util_order_windows: jax.Array  # float32[B]
    util_exact_windows: jax.Array  # float32[B]
    util_wrong_windows: jax.Array  # float32[B]
    no_util_order_windows: jax.Array  # float32[B]
    util_uncommanded_windows: jax.Array  # float32[B]
    pickup_ordered: jax.Array  # float32[B]
    pickup_completed: jax.Array  # float32[B]
    route_progress_u: jax.Array | None = None  # float32[B]


def _l0_obedience_window_flags(
    state: SimState,
    directive: L1Directive,
    *,
    controlled_agent: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(has_dir[B], has_util_order[B], has_no_util_order[B])`` for a newly started directive window."""
    alive = (state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)) & state.agents.alive[:, controlled_agent]
    has_dir = alive & directive.has_directive[:, controlled_agent].astype(jnp.bool_)
    req_kind = directive.utility_kind[:, controlled_agent].astype(jnp.int32)
    ctrl_stock = agent_ordnance_stock(state.agents, state.pickups)[:, controlled_agent, :]
    safe_req = jnp.clip(req_kind, 0, NUM_ORD_KINDS - 1)
    has_stock = jnp.take_along_axis(ctrl_stock, safe_req[:, None], axis=-1)[:, 0] > jnp.int16(0)
    has_util_order = has_dir & (req_kind > jnp.int32(ORD_NONE)) & has_stock
    has_no_util_order = has_dir & (req_kind == jnp.int32(ORD_NONE))
    return has_dir, has_util_order, has_no_util_order


def _l0_obedience_tick_metrics(
    prev_state: SimState,
    next_state: SimState,
    directive: L1Directive,
    raw_act: jax.Array,
    *,
    controlled_agent: int,
    tables: SimStaticTables | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute per-tick straight/route move progress, move/watch angle histograms, and utility hit flags."""
    was_ongoing = prev_state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)
    prev_alive = was_ongoing & prev_state.agents.alive[:, controlled_agent]
    next_alive = was_ongoing & next_state.agents.alive[:, controlled_agent]
    has_dir = directive.has_directive[:, controlled_agent].astype(jnp.bool_)
    target_xy = directive.target_xy[:, controlled_agent, :].astype(jnp.float32)
    prev_xy = prev_state.agents.pos[:, controlled_agent, :2].astype(jnp.float32)
    next_xy = next_state.agents.pos[:, controlled_agent, :2].astype(jnp.float32)

    prev_dist = jnp.hypot(prev_xy[:, 0] - target_xy[:, 0], prev_xy[:, 1] - target_xy[:, 1])
    next_dist = jnp.hypot(next_xy[:, 0] - target_xy[:, 0], next_xy[:, 1] - target_xy[:, 1])
    active_move = prev_alive & next_alive & has_dir
    tick_move_prog = jnp.where(active_move, prev_dist - next_dist, jnp.float32(0.0))
    route_delta, _, _ = _order_route_progress(
        prev_xy,
        next_xy,
        prev_state.agents.area_idx[:, controlled_agent],
        next_state.agents.area_idx[:, controlled_agent],
        target_xy,
        tables=tables,
        delta_clip=_DIRECTIVE_MOVE_DELTA_CLIP,
    )
    tick_route_prog = jnp.where(active_move, route_delta, jnp.float32(0.0))

    vel_xy = next_state.agents.vel[:, controlled_agent, :2].astype(jnp.float32)
    speed = jnp.hypot(vel_xy[:, 0], vel_xy[:, 1])
    to_target = target_xy - prev_xy
    to_dist = jnp.hypot(to_target[:, 0], to_target[:, 1])
    dot = vel_xy[:, 0] * to_target[:, 0] + vel_xy[:, 1] * to_target[:, 1]
    cos_move = jnp.clip(
        dot / jnp.maximum(speed * to_dist, jnp.float32(1e-6)),
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    move_angle = jnp.rad2deg(jnp.arccos(cos_move)).astype(jnp.float32)
    move_valid = next_alive & has_dir & (speed > jnp.float32(20.0)) & (to_dist >= jnp.float32(1.0))
    tick_move_angle_hist = _angle_hist_increment(move_angle, move_valid)

    sees_ctrl = _sees_any_enemy(next_state)[:, controlled_agent]
    watch_err = jnp.abs(
        wrap_yaw(
            next_state.agents.yaw[:, controlled_agent].astype(jnp.float32)
            - directive.watch_yaw[:, controlled_agent].astype(jnp.float32)
        )
    ).astype(jnp.float32)
    tick_watch_yaw_hist = _angle_hist_increment(watch_err, next_alive & has_dir & (~sees_ctrl))

    deployed_kind = detect_deployed_ordnance_kind(
        prev_state,
        next_state,
        action=raw_act[:, :FLAT_ACTION_DIM],
        controlled_agent=controlled_agent,
    )[:, controlled_agent]
    req_kind = directive.utility_kind[:, controlled_agent]
    next_pitch = next_state.agents.pitch[:, controlled_agent].astype(jnp.float32)
    next_yaw = next_state.agents.yaw[:, controlled_agent].astype(jnp.float32)
    diff_next = target_xy - next_xy
    dist_next = jnp.hypot(diff_next[:, 0], diff_next[:, 1])
    to_target_yaw = jnp.rad2deg(jnp.arctan2(diff_next[:, 1], diff_next[:, 0]))
    throw_yaw_err = jnp.abs(wrap_yaw(next_yaw - to_target_yaw))
    aim_ok = (next_pitch >= jnp.float32(-45.0)) & (
        (dist_next < jnp.float32(1e-3)) | (throw_yaw_err < jnp.float32(90.0))
    )
    exact_hit = prev_alive & has_dir & (req_kind > jnp.int8(ORD_NONE)) & (deployed_kind == req_kind) & aim_ok
    wrong_hit = (
        prev_alive
        & has_dir
        & (req_kind > jnp.int8(ORD_NONE))
        & (deployed_kind > jnp.int8(ORD_NONE))
        & (deployed_kind != req_kind)
    )
    uncommanded_hit = prev_alive & has_dir & (req_kind == jnp.int8(ORD_NONE)) & (deployed_kind > jnp.int8(ORD_NONE))
    return (
        tick_move_prog,
        tick_route_prog,
        tick_move_angle_hist,
        tick_watch_yaw_hist,
        exact_hit,
        wrong_hit,
        uncommanded_hit,
    )


def _l0_obedience_renew_window(
    carry: _L0ObedienceCarry,
    next_state: SimState,
    renew_key: PRNGKey,
    tables: SimStaticTables,
    *,
    cur_exact: jax.Array,
    cur_wrong: jax.Array,
    cur_uncommanded: jax.Array,
    directive_renew_ticks: int | jax.Array,
    controlled_agent: int,
) -> tuple[
    L1Directive,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Flush completed directive windows and sample fresh synthetic directives on renewal ticks."""
    renew_ticks = jnp.asarray(directive_renew_ticks, dtype=jnp.int32)
    safe_renew_ticks = jnp.maximum(renew_ticks, jnp.int32(1))
    renew = (
        (renew_ticks > jnp.int32(0))
        & (next_state.objectives.outcome == jnp.int8(OUTCOME_ONGOING))
        & (next_state.tick > jnp.int32(0))
        & ((next_state.tick % safe_renew_ticks) == jnp.int32(0))
    )

    def _do_renew(
        _: None,
    ) -> tuple[
        L1Directive,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        flushed_util_ord = jnp.where(renew & carry.window_has_util_order, jnp.float32(1.0), jnp.float32(0.0))
        flushed_exact = jnp.where(renew & carry.window_has_util_order & cur_exact, jnp.float32(1.0), jnp.float32(0.0))
        flushed_wrong = jnp.where(renew & carry.window_has_util_order & cur_wrong, jnp.float32(1.0), jnp.float32(0.0))
        flushed_no_util = jnp.where(renew & carry.window_no_util_order, jnp.float32(1.0), jnp.float32(0.0))
        flushed_uncomm = jnp.where(
            renew & carry.window_no_util_order & cur_uncommanded, jnp.float32(1.0), jnp.float32(0.0)
        )
        fresh_dir = sample_synthetic_l1_directives(renew_key, next_state, tables)
        fresh_has_dir, fresh_has_util, fresh_no_util = _l0_obedience_window_flags(
            next_state,
            fresh_dir,
            controlled_agent=controlled_agent,
        )
        return (
            _select_lane_mask(renew, fresh_dir, carry.active_directive),
            jnp.where(renew & fresh_has_dir, jnp.float32(1.0), jnp.float32(0.0)),
            jnp.where(renew, fresh_has_util, carry.window_has_util_order),
            jnp.where(renew, fresh_no_util, carry.window_no_util_order),
            jnp.where(renew, jnp.bool_(False), cur_exact),
            jnp.where(renew, jnp.bool_(False), cur_wrong),
            jnp.where(renew, jnp.bool_(False), cur_uncommanded),
            flushed_util_ord,
            flushed_exact,
            flushed_wrong,
            flushed_no_util,
            flushed_uncomm,
        )

    def _skip_renew(
        _: None,
    ) -> tuple[
        L1Directive,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
        jax.Array,
    ]:
        zero_f = jnp.zeros(renew.shape, dtype=jnp.float32)
        return (
            carry.active_directive,
            zero_f,
            carry.window_has_util_order,
            carry.window_no_util_order,
            cur_exact,
            cur_wrong,
            cur_uncommanded,
            zero_f,
            zero_f,
            zero_f,
            zero_f,
            zero_f,
        )

    return jax.lax.cond(jnp.any(renew), _do_renew, _skip_renew, None)


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "episodes_per_map",
        "controlled_agent",
        "enable_pickups",
        "deterministic",
        "policy_meta",
        "while_chunk_size",
    ),
)
def _eval_l0_obedience_rollout_jit(
    key: PRNGKey,
    tables: SimStaticTables,
    policy_params: ActorCriticParams,
    policy_obs_norm: RunningStats,
    *,
    config: SimConfig,
    rules: ObjectiveRules,
    episodes_per_map: int,
    max_ticks: jax.Array,
    obs_max_ticks: jax.Array,
    directive_renew_ticks: jax.Array,
    controlled_agent: int,
    enable_pickups: bool,
    pickup_order_prob: jax.Array,
    deterministic: bool,
    policy_meta: _PolicyStaticMeta,
    while_chunk_size: int = _EXAM_WHILE_CHUNK_SIZE,
) -> _L0ObedienceBatchOut:
    """Module-level compiled batched L0 directive obedience rollout (zero nested ``jax.jit``)."""
    k_reset, k_pickup, k_loadout, k_dir0, k_scan = jax.random.split(key, 5)
    obed_scripted_mask = jnp.broadcast_to(
        (jnp.arange(config.caps.agents, dtype=jnp.int32) != jnp.int32(controlled_agent))[None, :],
        (episodes_per_map, config.caps.agents),
    )
    init_state, _ = sim_reset(
        k_reset,
        tables,
        config,
        batch_size=episodes_per_map,
        rules=rules,
        skip_obs=True,
        scripted_viewer_mask=obed_scripted_mask,
    )
    if enable_pickups:
        pickups = _sample_l0_pickup_state(
            k_pickup,
            init_state,
            config.caps,
            controlled_agent=controlled_agent,
            pickup_order_prob=pickup_order_prob,
            pickup_grenade_prob=DEFAULT_PICKUP_GRENADE_PROB,
            pickup_spawn_radius=DEFAULT_PICKUP_SPAWN_RADIUS,
        )
        init_state = init_state._replace(pickups=pickups)
    init_state = _randomize_controlled_ordnance_loadout(
        k_loadout, init_state, config.caps, controlled_agent=controlled_agent
    )
    init_dir = sample_synthetic_l1_directives(k_dir0, init_state, tables)
    init_has_dir, init_has_util, init_no_util = _l0_obedience_window_flags(
        init_state, init_dir, controlled_agent=controlled_agent
    )
    pickup_ordered = (
        init_state.pickups.order_active.astype(jnp.float32)
        if enable_pickups and init_state.pickups is not None
        else jnp.zeros((episodes_per_map,), dtype=jnp.float32)
    )
    flat_dim = flat_action_dim_for_layout(policy_meta.action_layout_version)
    step_action_dim = flat_dim + (1 if enable_pickups else 0)
    num_agents = config.caps.agents
    zero_f = jnp.zeros((episodes_per_map,), dtype=jnp.float32)
    zero_b = jnp.zeros((episodes_per_map,), dtype=jnp.bool_)

    init_carry = _L0ObedienceCarry(
        state=init_state,
        policy_hidden=jnp.zeros((episodes_per_map, policy_meta.hidden_dim), dtype=jnp.float32),
        active_directive=init_dir,
        move_progress_u=zero_f,
        route_progress_u=zero_f,
        move_angle_hist=jnp.zeros((episodes_per_map, _ANGLE_HIST_BINS), dtype=jnp.int32),
        watch_yaw_hist=jnp.zeros((episodes_per_map, _ANGLE_HIST_BINS), dtype=jnp.int32),
        active_windows=init_has_dir.astype(jnp.float32),
        window_has_util_order=init_has_util,
        window_no_util_order=init_no_util,
        window_exact_hit=zero_b,
        window_wrong_hit=zero_b,
        window_uncommanded_hit=zero_b,
        util_order_windows=zero_f,
        util_exact_windows=zero_f,
        util_wrong_windows=zero_f,
        no_util_order_windows=zero_f,
        util_uncommanded_windows=zero_f,
        pickup_completed=zero_b,
    )

    use_l0_only = enable_pickups or _can_use_l0_only_obs(policy_meta, None, config.caps)

    def _body(t: jax.Array, carry: _L0ObedienceCarry) -> _L0ObedienceCarry:
        tick_key = jax.random.fold_in(k_scan, t)
        npc_key, pol_key, step_key, renew_key = jax.random.split(tick_key, 4)
        base_ctrl_obs = build_obs_single(
            carry.state,
            config,
            agent_idx=controlled_agent,
            max_ticks=obs_max_ticks,
            tables=tables,
            l0_only=use_l0_only,
        )
        ctrl_obs = (
            extract_commander_obs(
                base_ctrl_obs,
                carry.state,
                controlled_agent=controlled_agent,
                controlled_mask=None,
                include_pickup_obs=True,
            )
            if enable_pickups
            else base_ctrl_obs
        )
        is_cooking = (carry.state.agents.cooking_kind > jnp.int8(ORD_NONE)) & (
            carry.state.agents.cooking_kind < jnp.int8(NUM_ORD_KINDS)
        )
        mask_util_obs = carry.window_exact_hit[:, None] | is_cooking
        obs_dir = carry.active_directive._replace(
            utility_kind=jnp.where(mask_util_obs, jnp.int8(ORD_NONE), carry.active_directive.utility_kind).astype(
                jnp.int8
            ),
            utility_intent=carry.active_directive.utility_intent & (~mask_util_obs),
        )
        dir_obs = project_l1_directive_obs_agent(obs_dir, carry.state.agents, controlled_agent, tables=tables)
        ord_mask_ctrl = ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world)[
            :, controlled_agent, :
        ]
        pol_cat_masks: tuple[jax.Array | None, ...] = (
            (ord_mask_ctrl,)
            if (
                policy_meta.categorical_action_slices
                and policy_meta.action_layout_version == LEGACY_V2_ACTION_LAYOUT_VERSION
            )
            else ()
        )
        raw_act, next_h = _eval_policy_step(
            policy_params,
            policy_obs_norm,
            ctrl_obs,
            carry.policy_hidden,
            done_b=carry.state.objectives.outcome != jnp.int8(OUTCOME_ONGOING),
            p_meta=policy_meta,
            suffix_b=dir_obs,
            clip_to_flat=not enable_pickups,
            deterministic=deterministic,
            key=pol_key,
            categorical_masks=pol_cat_masks,
        )
        unfulfilled_util = jnp.where(
            carry.window_exact_hit,
            jnp.int8(ORD_NONE),
            carry.active_directive.utility_kind[:, controlled_agent],
        ).astype(jnp.int8)
        ctrl_action = _decode_step_action(
            raw_act,
            resolved_batch=episodes_per_map,
            step_action_dim=step_action_dim,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            active_mask=None,
            enable_pickups=enable_pickups,
            enable_gear_toggles=False,
            has_gear=carry.state.gear is not None,
            ordered_utility_kind=latch_ordered_utility_kind(
                unfulfilled_util,
                carry.state.agents.cooking_kind[:, controlled_agent],
            ),
            action_layout_version=policy_meta.action_layout_version,
        )
        npc_action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)
        action = _merge_controlled_action(ctrl_action, npc_action, num_agents, controlled_agent)
        next_state, out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
            scripted_viewer_mask=obed_scripted_mask,
            skip_obs=True,
        )

        (
            tick_move_prog,
            tick_route_prog,
            tick_move_angle_hist,
            tick_watch_yaw_hist,
            exact_hit,
            wrong_hit,
            uncomm_hit,
        ) = _l0_obedience_tick_metrics(
            carry.state,
            next_state,
            carry.active_directive,
            raw_act,
            controlled_agent=controlled_agent,
            tables=tables,
        )
        raw_pickup_comp = out.info.get("pickup_completed")
        was_ongoing = carry.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)
        next_pickup_completed = carry.pickup_completed | (
            (was_ongoing & raw_pickup_comp.astype(jnp.bool_)) if raw_pickup_comp is not None else zero_b
        )
        (
            next_dir,
            added_windows,
            next_win_util,
            next_win_no_util,
            next_win_exact,
            next_win_wrong,
            next_win_uncomm,
            flushed_util_ord,
            flushed_exact,
            flushed_wrong,
            flushed_no_util,
            flushed_uncomm,
        ) = _l0_obedience_renew_window(
            carry,
            next_state,
            renew_key,
            tables,
            cur_exact=carry.window_exact_hit | exact_hit,
            cur_wrong=carry.window_wrong_hit | wrong_hit,
            cur_uncommanded=carry.window_uncommanded_hit | uncomm_hit,
            directive_renew_ticks=directive_renew_ticks,
            controlled_agent=controlled_agent,
        )
        next_carry = _L0ObedienceCarry(
            state=next_state,
            policy_hidden=next_h,
            active_directive=next_dir,
            move_progress_u=carry.move_progress_u + tick_move_prog,
            route_progress_u=carry.route_progress_u + tick_route_prog,
            move_angle_hist=carry.move_angle_hist + tick_move_angle_hist,
            watch_yaw_hist=carry.watch_yaw_hist + tick_watch_yaw_hist,
            active_windows=carry.active_windows + added_windows,
            window_has_util_order=next_win_util,
            window_no_util_order=next_win_no_util,
            window_exact_hit=next_win_exact,
            window_wrong_hit=next_win_wrong,
            window_uncommanded_hit=next_win_uncomm,
            util_order_windows=carry.util_order_windows + flushed_util_ord,
            util_exact_windows=carry.util_exact_windows + flushed_exact,
            util_wrong_windows=carry.util_wrong_windows + flushed_wrong,
            no_util_order_windows=carry.no_util_order_windows + flushed_no_util,
            util_uncommanded_windows=carry.util_uncommanded_windows + flushed_uncomm,
            pickup_completed=next_pickup_completed,
        )
        return next_carry

    final_carry = _chunked_while_loop(
        lambda c: jnp.any(c.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)),
        _body,
        init_carry,
        max_ticks=max_ticks,
        chunk_size=while_chunk_size,
    )
    return _L0ObedienceBatchOut(
        move_progress_u=final_carry.move_progress_u,
        move_angle_hist=final_carry.move_angle_hist,
        watch_yaw_hist=final_carry.watch_yaw_hist,
        active_windows=final_carry.active_windows,
        util_order_windows=final_carry.util_order_windows + final_carry.window_has_util_order.astype(jnp.float32),
        util_exact_windows=final_carry.util_exact_windows
        + (final_carry.window_has_util_order & final_carry.window_exact_hit).astype(jnp.float32),
        util_wrong_windows=final_carry.util_wrong_windows
        + (final_carry.window_has_util_order & final_carry.window_wrong_hit).astype(jnp.float32),
        no_util_order_windows=final_carry.no_util_order_windows + final_carry.window_no_util_order.astype(jnp.float32),
        util_uncommanded_windows=final_carry.util_uncommanded_windows
        + (final_carry.window_no_util_order & final_carry.window_uncommanded_hit).astype(jnp.float32),
        pickup_ordered=pickup_ordered,
        pickup_completed=final_carry.pickup_completed.astype(jnp.float32) if enable_pickups else zero_f,
        route_progress_u=final_carry.route_progress_u,
    )


def _dispatch_l0_obedience_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy,
    *,
    cfg: CoreExamConfig | None = None,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    directive_renew_ticks: int = 60,
    pickup_order_prob: float = 0.25,
    controlled_agent: int = 0,
    seed: int = 42,
    deterministic: bool = True,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[_L0ObedienceBatchOut, int, bool]:
    """Enqueue one L0 obedience rollout asynchronously on device without blocking on D2H."""
    _validate_controlled_agent(controlled_agent, map_spec.config.caps.agents)
    resolved_ep = cfg.episodes_per_map if cfg is not None else int(episodes_per_map)
    resolved_ticks = cfg.max_ticks if cfg is not None else int(max_ticks)
    resolved_seed = cfg.seed if cfg is not None else int(seed)
    resolved_det = cfg.deterministic if cfg is not None else bool(deterministic)
    if resolved_ep < 1:
        raise ValueError(f"episodes_per_map must be >= 1, got {resolved_ep}")
    if resolved_ticks < 1:
        raise ValueError(f"max_ticks must be >= 1, got {resolved_ticks}")
    if directive_renew_ticks < 0:
        raise ValueError(f"directive_renew_ticks must be >= 0, got {directive_renew_ticks}")
    if not (0.0 <= pickup_order_prob <= 1.0):
        raise ValueError(f"pickup_order_prob must be in [0.0, 1.0], got {pickup_order_prob}")

    policy_meta = _extract_policy_meta(policy)
    obs_max_ticks = _resolve_obs_max_ticks(policy, map_spec.rules)
    staged_spec = stage_map_spec_for_device(map_spec, pad_target)
    config = replace(staged_spec.config, enable_gear_toggles=True)
    enable_pickups = (
        bool(policy_meta.allow_pickup_pad)
        and int(policy_meta.action_dim) >= PICKUP_ACTION_DIM
        and config.caps.pickups >= 1
        and pickup_order_prob > 0.0
    )
    try:
        batch_out = _eval_l0_obedience_rollout_jit(
            jax.random.PRNGKey(resolved_seed),
            staged_spec.tables,
            policy.params,
            policy.obs_norm,
            config=config,
            rules=staged_spec.rules,
            episodes_per_map=resolved_ep,
            max_ticks=jnp.int32(resolved_ticks),
            obs_max_ticks=jnp.int32(obs_max_ticks),
            directive_renew_ticks=jnp.int32(directive_renew_ticks),
            controlled_agent=controlled_agent,
            enable_pickups=enable_pickups,
            pickup_order_prob=jnp.float32(pickup_order_prob),
            deterministic=resolved_det,
            policy_meta=policy_meta,
        )
        return batch_out, resolved_ep, enable_pickups
    finally:
        del staged_spec


def _l0_obedience_metrics_from_host_out(
    host_out: _L0ObedienceBatchOut,
    *,
    episodes: int,
    enable_pickups: bool,
) -> L0ObedienceMetrics:
    """Summarize one host-transferred ``_L0ObedienceBatchOut`` into :class:`L0ObedienceMetrics`."""
    move_prog = float(np.sum(np.asarray(host_out.move_progress_u, dtype=np.float32)))
    route_prog = (
        float(np.sum(np.asarray(host_out.route_progress_u, dtype=np.float32)))
        if host_out.route_progress_u is not None
        else move_prog
    )
    active_win = float(np.sum(np.asarray(host_out.active_windows, dtype=np.float32)))
    move_hist = np.asarray(host_out.move_angle_hist, dtype=np.int32)
    watch_hist = np.asarray(host_out.watch_yaw_hist, dtype=np.int32)
    util_ord = float(np.sum(np.asarray(host_out.util_order_windows, dtype=np.float32)))
    util_exact = float(np.sum(np.asarray(host_out.util_exact_windows, dtype=np.float32)))
    util_wrong = float(np.sum(np.asarray(host_out.util_wrong_windows, dtype=np.float32)))
    no_util_ord = float(np.sum(np.asarray(host_out.no_util_order_windows, dtype=np.float32)))
    util_uncomm = float(np.sum(np.asarray(host_out.util_uncommanded_windows, dtype=np.float32)))
    pk_ord = float(np.sum(np.asarray(host_out.pickup_ordered, dtype=np.float32)))
    pk_comp = float(np.sum(np.asarray(host_out.pickup_completed, dtype=np.float32)))

    return L0ObedienceMetrics(
        directive_move_progress_u=move_prog / active_win if active_win > 0.0 else 0.0,
        directive_move_angle_deg=_median_angle_from_hist(move_hist),
        directive_watch_yaw_error_deg=_median_angle_from_hist(watch_hist),
        utility_exact_compliance_rate=util_exact / util_ord if util_ord > 0.0 else 0.0,
        utility_wrong_kind_rate=util_wrong / util_ord if util_ord > 0.0 else 0.0,
        utility_uncommanded_rate=util_uncomm / no_util_ord if no_util_ord > 0.0 else 0.0,
        pickup_completion_rate=pk_comp / pk_ord if (enable_pickups and pk_ord > 0.0) else 0.0,
        episodes=int(episodes),
        active_windows=round(active_win),
        utility_order_windows=round(util_ord),
        pickup_orders=round(pk_ord),
        directive_route_progress_u=route_prog / active_win if active_win > 0.0 else 0.0,
    )


def evaluate_l0_obedience_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy,
    *,
    cfg: CoreExamConfig | None = None,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    directive_renew_ticks: int = 60,
    pickup_order_prob: float = 0.25,
    controlled_agent: int = 0,
    seed: int = 42,
    deterministic: bool = True,
    pad_target: CommonMapPadTarget | None = None,
) -> L0ObedienceMetrics:
    """Evaluate standalone L0 directive, typed-utility, and pickup obedience on one ``MapSpec``."""
    batch_out, resolved_ep, enable_pickups = _dispatch_l0_obedience_on_map(
        map_spec,
        policy,
        cfg=cfg,
        episodes_per_map=episodes_per_map,
        max_ticks=max_ticks,
        directive_renew_ticks=directive_renew_ticks,
        pickup_order_prob=pickup_order_prob,
        controlled_agent=controlled_agent,
        seed=seed,
        deterministic=deterministic,
        pad_target=pad_target,
    )
    host_out: _L0ObedienceBatchOut = jax.device_get(batch_out)
    return _l0_obedience_metrics_from_host_out(host_out, episodes=resolved_ep, enable_pickups=enable_pickups)


def _aggregate_l0_obedience_metrics(per_map: Sequence[L0ObedienceMetrics]) -> L0ObedienceMetrics:
    """Aggregate per-map :class:`L0ObedienceMetrics` into a single combined exam summary."""
    total_ep = sum(m.episodes for m in per_map)
    total_win = sum(m.active_windows for m in per_map)
    total_util = sum(m.utility_order_windows for m in per_map)
    total_pk = sum(m.pickup_orders for m in per_map)

    move_prog = (
        sum(m.directive_move_progress_u * m.active_windows for m in per_map) / total_win if total_win > 0 else 0.0
    )
    route_prog = (
        sum(m.directive_route_progress_u * m.active_windows for m in per_map) / total_win if total_win > 0 else 0.0
    )
    move_ang = sum(m.directive_move_angle_deg * m.episodes for m in per_map) / total_ep if total_ep > 0 else 0.0
    watch_err = sum(m.directive_watch_yaw_error_deg * m.episodes for m in per_map) / total_ep if total_ep > 0 else 0.0
    exact_rate = (
        sum(m.utility_exact_compliance_rate * m.utility_order_windows for m in per_map) / total_util
        if total_util > 0
        else 0.0
    )
    wrong_rate = (
        sum(m.utility_wrong_kind_rate * m.utility_order_windows for m in per_map) / total_util
        if total_util > 0
        else 0.0
    )
    uncomm_rate = sum(m.utility_uncommanded_rate * m.episodes for m in per_map) / total_ep if total_ep > 0 else 0.0
    pk_rate = sum(m.pickup_completion_rate * m.pickup_orders for m in per_map) / total_pk if total_pk > 0 else 0.0
    return L0ObedienceMetrics(
        directive_move_progress_u=float(move_prog),
        directive_move_angle_deg=float(move_ang),
        directive_watch_yaw_error_deg=float(watch_err),
        utility_exact_compliance_rate=float(exact_rate),
        utility_wrong_kind_rate=float(wrong_rate),
        utility_uncommanded_rate=float(uncomm_rate),
        pickup_completion_rate=float(pk_rate),
        episodes=int(total_ep),
        active_windows=int(total_win),
        utility_order_windows=int(total_util),
        pickup_orders=int(total_pk),
        directive_route_progress_u=float(route_prog),
    )


def evaluate_l0_obedience_exam(
    policy: LoadedCorePolicy | Path,
    map_specs: Sequence[MapSpec],
    *,
    episodes_per_map: int = 16,
    max_ticks: int = 300,
    directive_renew_ticks: int = 60,
    pickup_order_prob: float = 0.25,
    controlled_agent: int = 0,
    seed: int = 42,
    deterministic: bool = True,
    pad_target: CommonMapPadTarget | None = None,
) -> L0ObedienceMetrics:
    """Run a deterministic L0 directive obedience exam across ``map_specs`` and aggregate metrics."""
    if len(map_specs) == 0:
        raise ValueError("map_specs must be non-empty")
    resolved_policy = load_core_policy(policy) if isinstance(policy, Path) else policy
    resolved_pad_target = (
        pad_target
        if pad_target is not None
        else (compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None)
    )
    dispatched = [
        _dispatch_l0_obedience_on_map(
            map_spec,
            resolved_policy,
            episodes_per_map=episodes_per_map,
            max_ticks=max_ticks,
            directive_renew_ticks=directive_renew_ticks,
            pickup_order_prob=pickup_order_prob,
            controlled_agent=controlled_agent,
            seed=seed + idx,
            deterministic=deterministic,
            pad_target=resolved_pad_target,
        )
        for idx, map_spec in enumerate(map_specs)
    ]
    host_outs: list[_L0ObedienceBatchOut] = jax.device_get([batch_out for batch_out, _, _ in dispatched])
    per_map = [
        _l0_obedience_metrics_from_host_out(host_out, episodes=ep, enable_pickups=en_pk)
        for host_out, (_, ep, en_pk) in zip(host_outs, dispatched, strict=True)
    ]
    return _aggregate_l0_obedience_metrics(per_map)


from mapgen.sim.core.exams_l0_multi_threat import (  # noqa: E402, F401
    MULTI_THREAT_MATCHUPS,
    MULTI_THREAT_MAX_AGENTS,
    L0MultiThreatMetrics,
    _dispatch_l0_multi_threat_on_map,
    evaluate_l0_multi_threat_exam,
    evaluate_l0_multi_threat_on_map,
)
