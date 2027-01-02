"""Fused pure-JAX simulator step pipeline and ``env_contract`` adapter.

Composes movement, perception, ballistics, explosives, and checkpoint objectives into a
single branchless step function compatible with ``jax.jit(..., donate_argnums=...)``,
``jax.lax.scan``, and ``mapgen.sim.env_contract``.

This module performs no JAX array allocation at import time, uses strictly 32-bit or
narrower numeric dtypes (``float32``, ``int32``, ``int16``, ``int8``, ``bool``), and
serves as the stable public facade over :mod:`mapgen.sim.core.step_waypoints`,
:mod:`mapgen.sim.core.step_actions`, :mod:`mapgen.sim.core.step_obs`, and
:mod:`mapgen.sim.core.step_reset`.
"""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_sim_step import cuda_outcome_reward_step, cuda_post_step_pipeline
from mapgen.sim.core.ballistics import CombatStepOut, step_ballistics
from mapgen.sim.core.doors import step_doors_and_breakables
from mapgen.sim.core.explosives import ExplosivesStepOut, step_explosives
from mapgen.sim.core.extensions import (
    ComposedExtensions,
    DamageEvent,
    DeathEvent,
    ExtensionState,
    PluginExtensionSpec,
    SpawnEvent,
    TickEvent,
    apply_damage_event,
    compose_extensions,
    ensure_extension_state,
    run_on_damage,
    run_on_death,
    run_on_spawn,
    run_on_tick,
)
from mapgen.sim.core.movement import step_movement
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    TEAM_NONE,
    AgentState,
    GearToggleState,
    ObjectiveState,
    PerceptionState,
    SimConfig,
    SimState,
    SimStaticTables,
    WorldDynamicState,
    init_gear_state,
)
from mapgen.sim.core.step_actions import (
    DEFAULT_GRENADE_CARRY_LIMITS,
    PickupStepOut,
    SimAction,
    _apply_frag_pickup_stock,  # noqa: F401
    _mask_fire_on_throw_start,
    _sim_action_spec,
    _step_optional_pickups,
    idle_sim_action,
    step_gear_toggles,
    step_pickups,
)
from mapgen.sim.core.step_obs import (
    BASE_OBS_DIM,
    COOKING_OBS_DIM,
    ENEMY_COUNT_TANH_SCALE,
    ENEMY_DIST_SCALE,
    ENEMY_LIGHT_SPOT_DIM,
    ENEMY_LIGHT_SPOT_K,
    ENEMY_LIGHT_SPOT_STRIDE,
    ENEMY_OBS_DIM,
    ENEMY_SET_DIM,
    ENEMY_SET_K,
    ENEMY_SLOT_DIM,
    ENEMY_WEAPON_PROP_DIM,
    ENEMY_WEAPON_RANGE_SCALE,
    FOOTSTEP_ATTEN_EXP,
    FOOTSTEP_HALF_DIST,
    FOOTSTEP_MAX_DIST,
    FOOTSTEP_MIN_SPEED,
    GUNSHOT_MAX_DIST,
    GUNSHOT_SUPPRESSED_SCALE,
    HEARING_OBS_DIM,
    L0_CONSTANT_FLAG_OBS_INDICES,
    L1_C4_ACTIVE_OBS_DIM,
    LEGACY_OBS_LAYOUT_VERSION,
    LEGACY_V6_OBS_LAYOUT_VERSION,
    LEGACY_V7_ENEMY_OBS_DIM,
    LEGACY_V7_OBS_LAYOUT_VERSION,
    MACRO_OBS_DIM,
    MAX_VISIBLE_ENEMY_SLOTS,
    OBJECTIVE_OBS_DIM,
    OBS_FLAG_MIN_STD,
    OBS_FRAG_STOCK_IDX,
    OBS_LAYOUT_VERSION,
    OBS_RAY_CROUCH_MIN_STD,
    OBS_THROW_BUSY_IDX,
    OBS_VIS_ENEMIES_COUNT_IDX,
    ORDNANCE_STOCK_OBS_DIM,
    TACTICAL_OBS_DIM,
    TEAMMATE_OBS_DIM,
    TEAMMATE_OBS_K,
    WEAPON_OBS_COLUMNS,
    WEAPON_OBS_DIM,
    _build_hearing_obs,  # noqa: F401
    _build_obs,
    _build_teammate_obs,  # noqa: F401
    _build_visible_enemy_obs,  # noqa: F401
    _build_weapon_obs,  # noqa: F401
    _weapon_posture_obs_features,  # noqa: F401
    agent_enemy_weapon_props,
    build_obs,
    build_obs_agents,
    build_obs_single,
    build_visible_enemy_set_obs,
    default_core_obs_min_std,
    enemy_launcher_props_for_tables,
    enemy_set_obs_start,
    enemy_weapon_props_for_tables,
    l0_obs_dim,
    obs_dim,
    slice_l0_obs,
    v8_count_tanh_to_legacy_norm,
    v8_enemy_set_to_v7_nearest,
    v8_obs_to_v7_obs,
)
from mapgen.sim.core.step_reset import (
    _DEFAULT_COUNTERATTACK_RESET_PROB,  # noqa: F401
    _init_agent_weapons,  # noqa: F401
    _initial_spawn_positions,  # noqa: F401
    _nearest_area_indices,  # noqa: F401
    _reposition_agents_for_stage,  # noqa: F401
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    _select_spawn_centers,  # noqa: F401
    randomize_episode_round_clock,
    randomize_episode_stage,
    sim_reset,
)
from mapgen.sim.core.step_waypoints import (
    _Z_DISTANCE_WEIGHT,  # noqa: F401
    WAYPOINT_MAX_XY_DIST,
    WAYPOINT_MAX_Z_DIFF,
    WAYPOINT_REACH_RADIUS,
    WAYPOINT_SEGMENT_MAX_XY_STEP,
    WAYPOINT_STUCK_MIN_MOVE_CMD,
    WAYPOINT_STUCK_MIN_PROGRESS,
    WAYPOINT_STUCK_RECOVERED,
    WAYPOINT_STUCK_TICKS,
    WaypointStepOut,
    _build_objective_waypoint_obs,  # noqa: F401
    _ego_dir_and_dist,  # noqa: F401
    _next_waypoint_obs,  # noqa: F401
    _objective_zone_obs_flags,  # noqa: F401
    _resolve_stage_goal_area,  # noqa: F401
    _update_step_waypoints,
    _waypoint_segment_reach_xy,  # noqa: F401
    advance_waypoint_area_idx,
    advance_waypoint_state,
)
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    ResetFn,
    StepFn,
    StepOut,
    make_step_out,
)
from mapgen.sim.jaxsuppression import HOLD_SECONDS, MAX_LEVEL


def _freeze_terminal_lanes[TreeT](was_terminal: jax.Array, prev_tree: TreeT, next_tree: TreeT) -> TreeT:
    """Keep leaves unchanged on lanes that were already terminal before this step."""
    batch_shape = was_terminal.shape

    def _pick(prev_leaf: jax.Array, next_leaf: jax.Array) -> jax.Array:
        mask = was_terminal.reshape(batch_shape + (1,) * (prev_leaf.ndim - 1))
        return jnp.where(mask, prev_leaf, next_leaf)

    return jax.tree.map(_pick, prev_tree, next_tree)


def _outcome_reward(
    *,
    was_terminal: jax.Array,
    next_outcome: jax.Array,
    just_truncated: jax.Array,
    active_mask: jax.Array,
    team: jax.Array,
    attacking_team: int,
) -> jax.Array:
    """Compute strictly outcome-only sparse terminal reward in ``{-1.0, 0.0, +1.0}``.

    Round clock expiration (``OUTCOME_TIMEOUT`` or ``max_ticks`` truncation without
    termination) is scored as a defender win (``+1.0`` defenders, ``-1.0`` attackers).
    """
    just_terminated = (~was_terminal) & (next_outcome != OUTCOME_ONGOING)
    att_team = jnp.int8(attacking_team)
    is_att = active_mask & (team == att_team)
    is_def = active_mask & (team != att_team) & (team != TEAM_NONE)
    att_won = just_terminated & (next_outcome == OUTCOME_ATTACK_WIN)
    def_won = (
        just_terminated & ((next_outcome == OUTCOME_DEFEND_WIN) | (next_outcome == OUTCOME_TIMEOUT))
    ) | just_truncated
    att_rew = jnp.where(is_att, jnp.float32(1.0), jnp.where(is_def, jnp.float32(-1.0), jnp.float32(0.0)))
    def_rew = jnp.where(is_def, jnp.float32(1.0), jnp.where(is_att, jnp.float32(-1.0), jnp.float32(0.0)))
    return (
        jnp.where(att_won[:, None], att_rew, jnp.float32(0.0)) + jnp.where(def_won[:, None], def_rew, jnp.float32(0.0))
    ).astype(jnp.float32)


def _freeze_base_state(
    state: SimState,
    *,
    gear_before: GearToggleState | None,
    ext_before: ExtensionState | None,
) -> SimState:
    """Ensure ``state`` shares PyTree structure with ``stepped_state`` before freezing terminal lanes."""
    base = state if (state.gear is not None or gear_before is None) else state._replace(gear=gear_before)
    if base.ext_state is None and ext_before is not None:
        base = base._replace(ext_state=ext_before)
    return base


def _prepare_step_extensions(
    extensions: tuple[PluginExtensionSpec, ...],
    state_ext: ExtensionState | None,
    k_next: jax.Array,
    batch_size: int,
    *,
    config: SimConfig,
    tables: SimStaticTables,
) -> tuple[ComposedExtensions | None, ExtensionState | None, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Compose optional extensions and prepare initial state and phase PRNG subkeys."""
    if not extensions:
        return None, state_ext, (k_next, k_next, k_next, k_next)
    composed = compose_extensions(extensions)
    k_init, k_dmg, k_death, k_spawn, k_tick = jax.random.split(jax.random.split(k_next, 2)[1], 5)
    ext_before = ensure_extension_state(state_ext, composed, k_init, batch_size, config=config, tables=tables)
    return composed, ext_before, (k_dmg, k_death, k_spawn, k_tick)


def _run_post_combat_ext_hooks(
    composed_ext: ComposedExtensions | None,
    *,
    k_dmg: jax.Array,
    k_death: jax.Array,
    state: SimState,
    agents_moved: AgentState,
    combat_out: CombatStepOut,
    expl_out: ExplosivesStepOut,
    gear_before: GearToggleState | None,
    cur_ext: ExtensionState | None,
    next_rng_keys: jax.Array,
    was_terminal: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[AgentState, PerceptionState, WorldDynamicState, ObjectiveState, jax.Array, ExtensionState | None]:
    """Run ``on_damage`` and ``on_death`` hooks and return reconciled post-combat state."""
    if composed_ext is None or not (composed_ext.has_on_damage or composed_ext.has_on_death):
        return expl_out.agents, expl_out.perception, expl_out.world, state.objectives, expl_out.cache_damage, cur_ext
    work_state = SimState(
        tick=state.tick,
        episode_return=state.episode_return,
        rng_key=next_rng_keys,
        agents=expl_out.agents,
        perception=expl_out.perception,
        world=expl_out.world,
        objectives=state.objectives,
        controlled_mask=state.controlled_mask,
        pickups=state.pickups,
        gear=gear_before,
        ext_state=cur_ext,
        scripted_viewer_mask=state.scripted_viewer_mask,
    )
    eff_cache_damage = expl_out.cache_damage
    if composed_ext.has_on_damage:
        orig_total_damage = combat_out.damage_taken + expl_out.blast_damage
        dmg_ev = DamageEvent(
            damage=orig_total_damage,
            bullet_damage=combat_out.damage_taken,
            blast_damage=expl_out.blast_damage,
            cache_damage=eff_cache_damage,
            pre_health=agents_moved.health,
            team_damage=combat_out.team_damage + expl_out.team_damage,
            damage_dealt=combat_out.damage_dealt + expl_out.damage_dealt,
        )
        dmg_ev, cur_ext = run_on_damage(composed_ext, k_dmg, work_state, dmg_ev, cur_ext, tables=tables, config=config)
        agents_reconciled = apply_damage_event(
            work_state.agents,
            dmg_ev,
            orig_total_damage=orig_total_damage,
            pre_alive=agents_moved.alive,
        )
        work_state = work_state._replace(agents=agents_reconciled, ext_state=cur_ext)
        eff_cache_damage = jnp.maximum(dmg_ev.cache_damage.astype(jnp.float32), jnp.float32(0.0))
    if composed_ext.has_on_death:
        died_mask = (
            (~was_terminal)[:, None] & state.agents.alive & work_state.agents.active_mask & (~work_state.agents.alive)
        )
        death_ev = DeathEvent(
            died=died_mask,
            bullet_kills=combat_out.kills,
            bullet_damage=combat_out.damage_taken,
            blast_damage=expl_out.blast_damage,
        )
        work_state, cur_ext = run_on_death(
            composed_ext, k_death, work_state, death_ev, cur_ext, tables=tables, config=config
        )
    return (
        work_state.agents,
        work_state.perception,
        work_state.world,
        work_state.objectives,
        eff_cache_damage,
        cur_ext,
    )


def _run_post_step_ext_hooks(
    composed_ext: ComposedExtensions,
    *,
    k_spawn: jax.Array,
    k_tick: jax.Array,
    work_state: SimState,
    pre_obj_alive: jax.Array,
    active_lane: jax.Array,
    stage_captured: jax.Array,
    eff_cache_damage: jax.Array,
    active_fired: jax.Array,
    cur_ext: ExtensionState | None,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[SimState, ExtensionState | None]:
    """Run ``on_spawn`` and ``on_tick`` hooks after objective, door, pickup, and gear updates."""
    batch_size = int(work_state.tick.shape[0])
    if composed_ext.has_on_spawn:
        spawned_mask = active_lane[:, None] & (~pre_obj_alive) & work_state.agents.active_mask & work_state.agents.alive
        spawn_ev = SpawnEvent(
            spawned=spawned_mask,
            is_round_start=jnp.zeros((batch_size,), dtype=jnp.bool_),
            stage=work_state.objectives.stage,
            counterattack=work_state.objectives.counterattack,
        )
        work_state, cur_ext = run_on_spawn(
            composed_ext, k_spawn, work_state, spawn_ev, cur_ext, tables=tables, config=config
        )
    if composed_ext.has_on_tick:
        tick_ev = TickEvent(
            tick=work_state.tick,
            dt=config.dt,
            active_lane=active_lane,
            stage_captured=active_lane & stage_captured,
            cache_damage=jnp.where(active_lane, eff_cache_damage, jnp.float32(0.0)),
            fired=active_fired,
        )
        work_state, cur_ext = run_on_tick(
            composed_ext, k_tick, work_state, tick_ev, cur_ext, tables=tables, config=config
        )
    return work_state, cur_ext


def _step_optional_explosives(
    *,
    k_expl: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    ordnance_action: Any,
    tables: SimStaticTables,
    config: SimConfig,
    stage_idx: jax.Array,
    attacking_team: int,
    pickups: Any,
) -> ExplosivesStepOut:
    """Run ``step_explosives`` when enabled on ``config``, or return zero outputs at trace time."""
    if config.enable_explosives:
        return step_explosives(
            k_expl,
            agents,
            perception,
            world,
            ordnance_action,
            tables,
            config,
            decay_timers=False,
            stage_idx=stage_idx,
            attacking_team=attacking_team,
            pickups=pickups,
            enforce_all_stocks=True,
        )
    batch_size, num_agents = agents.alive.shape
    zeros_ba_f32 = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
    zeros_ba_i32 = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
    return ExplosivesStepOut(
        agents=agents,
        perception=perception,
        world=world,
        blast_damage=zeros_ba_f32,
        cache_damage=jnp.zeros((batch_size,), dtype=jnp.float32),
        damage_dealt=zeros_ba_f32,
        team_damage=zeros_ba_f32,
        kills=zeros_ba_i32,
        team_kills=zeros_ba_i32,
        breakable_damage=None,
        pickups=pickups,
        deployed_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )


def _step_optional_world_subsystems(
    *,
    k_obj: jax.Array,
    agents: AgentState,
    objectives: ObjectiveState,
    perception: PerceptionState,
    world: WorldDynamicState,
    eff_cache_damage: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    active_rules: ObjectiveRules,
    combat_breakable_damage: jax.Array | None,
    blast_breakable_damage: jax.Array | None,
    pickups_in: Any,
    pickup_action: Any,
) -> tuple[AgentState, ObjectiveState, PerceptionState, WorldDynamicState, Any, PickupStepOut | None, jax.Array]:
    """Run objectives, doors/breakables, and pickups gated by ``SimConfig`` flags at trace time."""
    batch_size = int(agents.alive.shape[0])
    if config.enable_objectives:
        obj_out = step_objectives(
            agents,
            objectives,
            eff_cache_damage,
            tables,
            config,
            active_rules,
            key=k_obj,
            perception=perception,
        )
        agents_post_obj = obj_out.agents
        objectives_post_obj = obj_out.objectives
        stage_captured = obj_out.stage_captured
        perc_post_obj = perception if obj_out.perception is None else obj_out.perception
    else:
        agents_post_obj = agents
        objectives_post_obj = objectives
        stage_captured = jnp.zeros((batch_size,), dtype=jnp.bool_)
        perc_post_obj = perception

    if config.enable_doors:
        next_world = step_doors_and_breakables(
            agents_post_obj,
            world,
            tables,
            stage_advanced=stage_captured,
            bullet_breakable_damage=combat_breakable_damage,
            blast_breakable_damage=blast_breakable_damage,
        )
    else:
        next_world = world

    if config.enable_pickups:
        agents_post_pickup, next_pickups, pickup_out = _step_optional_pickups(
            agents_post_obj, pickups_in, pickup_action
        )
    else:
        agents_post_pickup = agents_post_obj
        next_pickups = pickups_in
        pickup_out = None

    return (
        agents_post_pickup,
        objectives_post_obj,
        perc_post_obj,
        next_world,
        next_pickups,
        pickup_out,
        stage_captured,
    )


def _finalize_tick_and_outcome(
    state: SimState,
    work_state: SimState,
    *,
    was_terminal: jax.Array,
    resolved_max: int | jax.Array,
    attacking_team: int,
    next_rng_keys: jax.Array,
    gear_before: GearToggleState | None,
    ext_before: ExtensionState | None,
    cur_ext: ExtensionState | None,
) -> tuple[SimState, jax.Array, jax.Array, jax.Array]:
    """Increment tick, compute sparse outcome reward, and freeze already-terminal lanes."""
    prev_for_freeze = _freeze_base_state(state, gear_before=gear_before, ext_before=ext_before)
    if (
        isinstance(resolved_max, int)
        and int(work_state.agents.alive.size) > 0
        and (not bool(jax.config.jax_disable_jit))
        and cuda_ffi_available()
    ):
        reward, ep_return, final_tick, terminated, truncated = cuda_outcome_reward_step(
            prev_tick=state.tick,
            prev_outcome=state.objectives.outcome,
            next_outcome=work_state.objectives.outcome,
            prev_episode_return=state.episode_return,
            active_mask=work_state.agents.active_mask,
            team=work_state.agents.team,
            max_ticks=resolved_max,
            attacking_team=attacking_team,
        )
        stepped_state = work_state._replace(
            tick=final_tick,
            episode_return=ep_return,
            rng_key=next_rng_keys,
            ext_state=cur_ext,
        )
        next_state = jax.lax.cond(
            jnp.any(was_terminal),
            lambda ops: _freeze_terminal_lanes(was_terminal, ops[0], ops[1]),
            lambda ops: ops[1],
            (prev_for_freeze, stepped_state),
        )
        return next_state, reward, terminated, truncated

    next_tick = state.tick + jnp.int32(1)
    just_truncated = (
        (~was_terminal)
        & (work_state.objectives.outcome == OUTCOME_ONGOING)
        & (state.tick < jnp.int32(resolved_max))
        & (next_tick >= jnp.int32(resolved_max))
    )
    reward = _outcome_reward(
        was_terminal=was_terminal,
        next_outcome=work_state.objectives.outcome,
        just_truncated=just_truncated,
        active_mask=work_state.agents.active_mask,
        team=work_state.agents.team,
        attacking_team=attacking_team,
    )
    stepped_state = work_state._replace(
        tick=next_tick,
        episode_return=state.episode_return + reward,
        rng_key=next_rng_keys,
        ext_state=cur_ext,
    )
    next_state = jax.lax.cond(
        jnp.any(was_terminal),
        lambda ops: _freeze_terminal_lanes(was_terminal, ops[0], ops[1]),
        lambda ops: ops[1],
        (prev_for_freeze, stepped_state),
    )
    terminated = next_state.objectives.outcome != OUTCOME_ONGOING
    truncated = (~terminated) & (next_state.tick >= jnp.int32(resolved_max))
    return next_state, reward, terminated, truncated


def _run_fused_post_step(  # noqa: PLR0917
    state: SimState,
    agents_post_combat: AgentState,
    obj_post_combat: ObjectiveState,
    perc_post_combat: PerceptionState,
    world_post_combat: WorldDynamicState,
    eff_cache_damage: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    active_rules: ObjectiveRules,
    *,
    k_obj: jax.Array,
    combat_out: CombatStepOut,
    expl_out: ExplosivesStepOut,
    move_xy: jax.Array | None,
    resolved_max: int,
    was_terminal: jax.Array,
    next_rng_keys: jax.Array,
    gear_before: GearToggleState | None,
    gear_toggles: Any,
    ext_before: ExtensionState | None,
    cur_ext: ExtensionState | None,
    effective_scripted_viewers: jax.Array | None,
) -> tuple[SimState, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run objectives + chained ``doors -> waypoints -> outcome_reward`` CUDA FFI pipeline."""
    batch_size = int(state.tick.shape[0])
    if config.enable_objectives:
        obj_out = step_objectives(
            agents_post_combat,
            obj_post_combat,
            eff_cache_damage,
            tables,
            config,
            active_rules,
            key=k_obj,
            perception=perc_post_combat,
        )
        agents_post_obj = obj_out.agents
        objectives_post_obj = obj_out.objectives
        stage_captured = obj_out.stage_captured
        perc_post_obj = perc_post_combat if obj_out.perception is None else obj_out.perception
    else:
        agents_post_obj = agents_post_combat
        objectives_post_obj = obj_post_combat
        stage_captured = jnp.zeros((batch_size,), dtype=jnp.bool_)
        perc_post_obj = perc_post_combat

    (
        next_world,
        wp_area,
        wp_anchor,
        wp_stuck,
        reward,
        ep_return,
        final_tick,
        terminated,
        truncated,
    ) = cuda_post_step_pipeline(
        state.agents,
        agents_post_obj,
        world_post_combat,
        tables,
        prev_tick=state.tick,
        prev_outcome=state.objectives.outcome,
        next_outcome=objectives_post_obj.outcome,
        prev_stage=state.objectives.stage,
        next_stage=objectives_post_obj.stage,
        prev_episode_return=state.episode_return,
        stage_captured=stage_captured,
        bullet_breakable_damage=combat_out.breakable_damage,
        blast_breakable_damage=expl_out.breakable_damage,
        move_xy=move_xy,
        enable_doors=config.enable_doors,
        max_ticks=resolved_max,
        attacking_team=active_rules.attacking_team,
    )
    agents_post_wp = agents_post_obj._replace(
        waypoint_area_idx=wp_area,
        waypoint_anchor_pos=wp_anchor,
        waypoint_stuck_ticks=wp_stuck,
    )
    next_gear: GearToggleState | None = (
        step_gear_toggles(agents_post_wp, gear_before, gear_toggles) if gear_before is not None else None
    )
    stepped_state = SimState(
        tick=final_tick,
        episode_return=ep_return,
        rng_key=next_rng_keys,
        agents=agents_post_wp,
        perception=perc_post_obj,
        world=next_world,
        objectives=objectives_post_obj,
        controlled_mask=state.controlled_mask,
        pickups=state.pickups if expl_out.pickups is None else expl_out.pickups,
        gear=next_gear,
        ext_state=cur_ext,
        scripted_viewer_mask=None if state.scripted_viewer_mask is None else effective_scripted_viewers,
    )
    prev_for_freeze = _freeze_base_state(state, gear_before=gear_before, ext_before=ext_before)
    next_state = jax.lax.cond(
        jnp.any(was_terminal),
        lambda ops: _freeze_terminal_lanes(was_terminal, ops[0], ops[1]),
        lambda ops: ops[1],
        (prev_for_freeze, stepped_state),
    )
    return next_state, reward, terminated, truncated, stage_captured


def sim_step(
    key: jax.Array,
    state: SimState,
    action: SimAction,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    rules: ObjectiveRules | None = None,
    max_ticks: int | jax.Array | None = None,
    extensions: tuple[PluginExtensionSpec, ...] = (),
    full_refresh_mask: jax.Array | None = None,
    scripted_viewer_mask: jax.Array | None = None,
    obs_agent_idx: int | None = None,
    obs_l0_only: bool = False,
    skip_obs: bool = False,
) -> tuple[SimState, StepOut]:
    """Advance all parallel lanes by one fused tick and return ``(next_state, StepOut)``.

    Executes movement, perception, ballistics, explosives, and objectives in sequence
    without ``while_loop``, ``lax.cond``, 64-bit arithmetic, or host callbacks. Lanes
    whose ``objectives.outcome`` was already non-zero before the step remain frozen.
    When ``extensions`` is empty, an exact zero-overhead fast path runs with no extra
    extension buffers, RNG splits, or operations. When ``obs_agent_idx`` is set,
    builds observations only for that observer (``float32[B, obs_dim]`` or ``l0_obs_dim``
    when ``obs_l0_only=True``). When ``skip_obs=True``, skips observation construction
    entirely and returns an empty ``float32[B, 0]`` placeholder.
    """
    active_rules, resolved_max = _resolve_rules_and_max_ticks(rules, max_ticks)
    batch_size = int(state.tick.shape[0])
    k_perc, k_ball, k_expl, k_obj, k_next = jax.random.split(key, 5)
    next_rng_keys = jax.random.split(k_next, batch_size)

    was_terminal = state.objectives.outcome != OUTCOME_ONGOING
    if state.gear is not None:
        gear_before: GearToggleState | None = state.gear
    elif action.gear_toggles is not None:
        gear_before = init_gear_state(batch_size, config.caps)
    else:
        gear_before = None

    composed_ext, ext_before, (k_ext_dmg, k_ext_death, k_ext_spawn, k_ext_tick) = _prepare_step_extensions(
        extensions, state.ext_state, k_next, batch_size, config=config, tables=tables
    )
    cur_ext: ExtensionState | None = ext_before

    # 1. Kinematic movement and wall-slide collision (including closed doors and intact breakables).
    effective_scripted_viewers = state.scripted_viewer_mask if scripted_viewer_mask is None else scripted_viewer_mask
    agents_moved = step_movement(
        state.agents,
        action.move,
        tables,
        config,
        world=state.world,
        firing=action.combat.fire,
        teammate_push_mask=effective_scripted_viewers,
    )

    # 2. Visibility matrix, obscurants, sight memory, and optional SDF ray ring.
    effective_full_refresh = state.controlled_mask if full_refresh_mask is None else full_refresh_mask
    perc_updated = step_perception(
        k_perc,
        agents_moved,
        state.perception,
        state.world,
        tables,
        config,
        tick=state.tick,
        gear=gear_before,
        full_refresh_mask=effective_full_refresh,
        scripted_viewer_mask=effective_scripted_viewers,
    )

    # 3. Weapon lifecycle and pairwise hit resolution.
    combat_action, will_start_throw = (
        _mask_fire_on_throw_start(
            agents_moved, action, config, pickups=state.pickups, world=state.world, enforce_all_stocks=True
        )
        if config.enable_explosives
        else (action.combat, jnp.zeros(state.agents.alive.shape, dtype=jnp.bool_))
    )
    combat_out = step_ballistics(
        k_ball,
        agents_moved,
        perc_updated,
        combat_action,
        tables,
        config,
        world=state.world,
        attacking_team=active_rules.attacking_team,
        stage_idx=state.objectives.stage,
        will_start_throw=will_start_throw,
    )
    bullet_suppressed = combat_out.suppression_added > jnp.float32(0.0)
    perc_after_combat = perc_updated._replace(
        suppression=jnp.minimum(perc_updated.suppression + combat_out.suppression_added, jnp.float32(MAX_LEVEL)),
        suppression_hold_timer=jnp.where(
            bullet_suppressed,
            jnp.maximum(perc_updated.suppression_hold_timer, jnp.float32(HOLD_SECONDS)),
            perc_updated.suppression_hold_timer,
        ).astype(jnp.float32),
    )

    # 4. Ordnance pools, smoke/fire clouds, blasts, flashes, and cache damage.
    # Flash timers were already decremented once by step_perception this tick.
    expl_out = _step_optional_explosives(
        k_expl=k_expl,
        agents=combat_out.agents,
        perception=perc_after_combat,
        world=state.world,
        ordnance_action=action.ordnance,
        tables=tables,
        config=config,
        stage_idx=state.objectives.stage,
        attacking_team=active_rules.attacking_team,
        pickups=state.pickups,
    )

    # 4a. Optional plugin damage and death hooks (zero overhead when extensions is empty).
    agents_post_combat, perc_post_combat, world_post_combat, obj_post_combat, eff_cache_damage, cur_ext = (
        _run_post_combat_ext_hooks(
            composed_ext,
            k_dmg=k_ext_dmg,
            k_death=k_ext_death,
            state=state,
            agents_moved=agents_moved,
            combat_out=combat_out,
            expl_out=expl_out,
            gear_before=gear_before,
            cur_ext=cur_ext,
            next_rng_keys=next_rng_keys,
            was_terminal=was_terminal,
            tables=tables,
            config=config,
        )
    )

    # 5. Checkpoint objectives, doors/breakables, pickups, waypoints, and outcome/reward.
    use_fused_post = (
        composed_ext is None
        and (not config.enable_pickups)
        and isinstance(resolved_max, int)
        and int(agents_post_combat.alive.size) > 0
        and (not bool(jax.config.jax_disable_jit))
        and cuda_ffi_available()
    )
    active_lane = ~was_terminal
    active_fired = jnp.where(active_lane[:, None], combat_out.fired, jnp.bool_(False))
    if use_fused_post:
        assert isinstance(resolved_max, int)
        next_state, reward, terminated, truncated, stage_captured = _run_fused_post_step(
            state,
            agents_post_combat,
            obj_post_combat,
            perc_post_combat,
            world_post_combat,
            eff_cache_damage,
            tables,
            config,
            active_rules,
            k_obj=k_obj,
            combat_out=combat_out,
            expl_out=expl_out,
            move_xy=action.move.move_xy,
            resolved_max=resolved_max,
            was_terminal=was_terminal,
            next_rng_keys=next_rng_keys,
            gear_before=gear_before,
            gear_toggles=action.gear_toggles,
            ext_before=ext_before,
            cur_ext=cur_ext,
            effective_scripted_viewers=effective_scripted_viewers,
        )
        pickup_out = None
    else:
        (
            agents_post_pickup,
            objectives_post_obj,
            perc_post_obj,
            next_world,
            next_pickups,
            pickup_out,
            stage_captured,
        ) = _step_optional_world_subsystems(
            k_obj=k_obj,
            agents=agents_post_combat,
            objectives=obj_post_combat,
            perception=perc_post_combat,
            world=world_post_combat,
            eff_cache_damage=eff_cache_damage,
            tables=tables,
            config=config,
            active_rules=active_rules,
            combat_breakable_damage=combat_out.breakable_damage,
            blast_breakable_damage=expl_out.breakable_damage,
            pickups_in=state.pickups if expl_out.pickups is None else expl_out.pickups,
            pickup_action=action.pickup,
        )
        next_gear: GearToggleState | None = (
            step_gear_toggles(agents_post_pickup, gear_before, action.gear_toggles) if gear_before is not None else None
        )
        work_state = SimState(
            tick=state.tick,
            episode_return=state.episode_return,
            rng_key=next_rng_keys,
            agents=agents_post_pickup,
            perception=perc_post_obj,
            world=next_world,
            objectives=objectives_post_obj,
            controlled_mask=state.controlled_mask,
            pickups=next_pickups,
            gear=next_gear,
            ext_state=cur_ext,
            scripted_viewer_mask=None if state.scripted_viewer_mask is None else effective_scripted_viewers,
        )
        if composed_ext is not None and (composed_ext.has_on_spawn or composed_ext.has_on_tick):
            work_state, cur_ext = _run_post_step_ext_hooks(
                composed_ext,
                k_spawn=k_ext_spawn,
                k_tick=k_ext_tick,
                work_state=work_state,
                pre_obj_alive=agents_post_combat.alive,
                active_lane=active_lane,
                stage_captured=stage_captured,
                eff_cache_damage=eff_cache_damage,
                active_fired=active_fired,
                cur_ext=cur_ext,
                tables=tables,
                config=config,
            )
        work_state = _update_step_waypoints(state, work_state, tables, move_xy=action.move.move_xy)
        next_state, reward, terminated, truncated = _finalize_tick_and_outcome(
            state,
            work_state,
            was_terminal=was_terminal,
            resolved_max=resolved_max,
            attacking_team=active_rules.attacking_team,
            next_rng_keys=next_rng_keys,
            gear_before=gear_before,
            ext_before=ext_before,
            cur_ext=cur_ext,
        )
    obs = (
        jnp.zeros((batch_size, 0), dtype=jnp.float32)
        if skip_obs
        else (
            build_obs_single(
                next_state,
                config,
                agent_idx=obs_agent_idx,
                max_ticks=resolved_max,
                tables=tables,
                fired=active_fired,
                l0_only=obs_l0_only,
            )
            if obs_agent_idx is not None
            else _build_obs(next_state, config, max_ticks=resolved_max, tables=tables, fired=active_fired)
        )
    )
    died_any = active_lane[:, None] & state.agents.active_mask & state.agents.alive & (~agents_post_combat.alive)
    all_deaths = jnp.maximum(
        jnp.where(active_lane[:, None], combat_out.deaths, jnp.int32(0)),
        died_any.astype(jnp.int32),
    )
    info = {
        "outcome": next_state.objectives.outcome,
        "tick": next_state.tick,
        "stage_captured": active_lane & stage_captured,
        "kills": jnp.where(active_lane[:, None], combat_out.kills + expl_out.kills, jnp.int32(0)),
        "team_kills": jnp.where(active_lane[:, None], combat_out.team_kills + expl_out.team_kills, jnp.int32(0)),
        "deaths": all_deaths,
        "damage_dealt": jnp.where(
            active_lane[:, None], combat_out.damage_dealt + expl_out.damage_dealt, jnp.float32(0.0)
        ),
        "team_damage": jnp.where(active_lane[:, None], combat_out.team_damage + expl_out.team_damage, jnp.float32(0.0)),
        "blast_damage": jnp.where(active_lane[:, None], expl_out.blast_damage, jnp.float32(0.0)),
        "cache_damage": jnp.where(active_lane, eff_cache_damage, jnp.float32(0.0)),
        "episode_return": next_state.episode_return,
        "terminal_timeout": truncated,
    }
    if pickup_out is not None:
        info["pickup_ordered"] = active_lane & pickup_out.pickup_ordered
        info["pickup_completed"] = active_lane & pickup_out.pickup_completed
        info["item_picked_up"] = active_lane[:, None] & pickup_out.picked_up
    step_out = make_step_out(obs=obs, reward=reward, terminated=terminated, truncated=truncated, info=info)
    return next_state, step_out


def make_sim_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, SimAction, SimStaticTables]]:
    """Build ``(EnvSpec, ResetFn, StepFn)`` conforming to ``mapgen.sim.env_contract``.

    The returned functions accept ``tables: SimStaticTables`` as the environment params
    argument and work directly with ``auto_reset_step``, ``rollout_scan``, and
    ``make_jitted_rollout(..., donate_carry=True)``.
    """
    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_raw = _resolve_rules_and_max_ticks(rules, max_ticks)
    assert isinstance(resolved_max_raw, int)
    resolved_max = resolved_max_raw
    num_agents = config.caps.agents

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(num_agents, obs_dim(config.caps)), dtype=jnp.float32),
        action_spec=_sim_action_spec(num_agents),
        batch_size=resolved_batch,
        num_agents=num_agents,
        max_episode_steps=resolved_max,
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        return sim_reset(key, params, config, batch_size=resolved_batch, rules=active_rules)

    def step_fn(
        key: PRNGKey,
        state: SimState,
        action: SimAction,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        return sim_step(key, state, action, params, config, rules=active_rules, max_ticks=resolved_max)

    return spec, reset_fn, step_fn


__all__ = [
    "BASE_OBS_DIM",
    "COOKING_OBS_DIM",
    "DEFAULT_GRENADE_CARRY_LIMITS",
    "ENEMY_COUNT_TANH_SCALE",
    "ENEMY_DIST_SCALE",
    "ENEMY_LIGHT_SPOT_DIM",
    "ENEMY_LIGHT_SPOT_K",
    "ENEMY_LIGHT_SPOT_STRIDE",
    "ENEMY_OBS_DIM",
    "ENEMY_SET_DIM",
    "ENEMY_SET_K",
    "ENEMY_SLOT_DIM",
    "ENEMY_WEAPON_PROP_DIM",
    "ENEMY_WEAPON_RANGE_SCALE",
    "FOOTSTEP_ATTEN_EXP",
    "FOOTSTEP_HALF_DIST",
    "FOOTSTEP_MAX_DIST",
    "FOOTSTEP_MIN_SPEED",
    "GUNSHOT_MAX_DIST",
    "GUNSHOT_SUPPRESSED_SCALE",
    "HEARING_OBS_DIM",
    "L0_CONSTANT_FLAG_OBS_INDICES",
    "L1_C4_ACTIVE_OBS_DIM",
    "LEGACY_OBS_LAYOUT_VERSION",
    "LEGACY_V6_OBS_LAYOUT_VERSION",
    "LEGACY_V7_ENEMY_OBS_DIM",
    "LEGACY_V7_OBS_LAYOUT_VERSION",
    "MACRO_OBS_DIM",
    "MAX_VISIBLE_ENEMY_SLOTS",
    "OBJECTIVE_OBS_DIM",
    "OBS_FLAG_MIN_STD",
    "OBS_FRAG_STOCK_IDX",
    "OBS_LAYOUT_VERSION",
    "OBS_RAY_CROUCH_MIN_STD",
    "OBS_THROW_BUSY_IDX",
    "OBS_VIS_ENEMIES_COUNT_IDX",
    "ORDNANCE_STOCK_OBS_DIM",
    "TACTICAL_OBS_DIM",
    "TEAMMATE_OBS_DIM",
    "TEAMMATE_OBS_K",
    "WAYPOINT_MAX_XY_DIST",
    "WAYPOINT_MAX_Z_DIFF",
    "WAYPOINT_REACH_RADIUS",
    "WAYPOINT_SEGMENT_MAX_XY_STEP",
    "WAYPOINT_STUCK_MIN_MOVE_CMD",
    "WAYPOINT_STUCK_MIN_PROGRESS",
    "WAYPOINT_STUCK_RECOVERED",
    "WAYPOINT_STUCK_TICKS",
    "WEAPON_OBS_COLUMNS",
    "WEAPON_OBS_DIM",
    "PickupStepOut",
    "SimAction",
    "WaypointStepOut",
    "advance_waypoint_area_idx",
    "advance_waypoint_state",
    "agent_enemy_weapon_props",
    "build_obs",
    "build_obs_agents",
    "build_obs_single",
    "build_visible_enemy_set_obs",
    "default_core_obs_min_std",
    "enemy_launcher_props_for_tables",
    "enemy_set_obs_start",
    "enemy_weapon_props_for_tables",
    "idle_sim_action",
    "l0_obs_dim",
    "make_sim_env",
    "obs_dim",
    "randomize_episode_round_clock",
    "randomize_episode_stage",
    "sim_reset",
    "sim_step",
    "slice_l0_obs",
    "step_doors_and_breakables",
    "step_gear_toggles",
    "step_pickups",
    "v8_count_tanh_to_legacy_norm",
    "v8_enemy_set_to_v7_nearest",
    "v8_obs_to_v7_obs",
]
