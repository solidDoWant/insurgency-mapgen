"""Flat continuous-action L0/L1/L2 ``env_contract`` adapters over the unified JAX core.

Maps flat ``float32[B, FLAT_ACTION_DIM]`` policy outputs in ``[-1.0, 1.0]`` into batched
:class:`~mapgen.sim.core.step.SimAction` PyTrees for controlled agent slots (leaving
uncontrolled slots to ``npc_policy`` or idle) and returns ``(EnvSpec, ResetFn, StepFn)`` tuples
compatible with :mod:`mapgen.sim.rl_trainer_core` without any legacy shim.

Tier wrappers:
- :func:`make_level0_env`: 1-tick control stride (0.1 s at default ``SimConfig.dt = 0.1`` s / 10 Hz)
  with ray ring required.
- :func:`make_level1_env`: multi-tick inner ``jax.lax.scan`` (default 6 ticks, 0.6 s at default
  ``SimConfig.dt = 0.1`` s / 10 Hz).
- :func:`make_level2_env`: multi-tick inner ``jax.lax.scan`` (default 10 ticks, 1.0 s at default
  ``SimConfig.dt = 0.1`` s / 10 Hz).

Optional extensions:
- Partial control (``partial_control=True``, ``controlled_mask``, or per-episode
  ``controlled_mask_fn``) masks commander actions onto controlled slots only, routes uncontrolled
  teammates through ``npc_policy`` (or idle when ``None``), emits ``info["controlled_mask"]``
  (``bool[B, A]``), and appends per-teammate ``[pos_x, pos_y, pos_z, alive, is_controlled]``
  blocks after ``obs_dim(caps)`` with non-teammate slots zeroed. Team outcome rewards stay
  strictly shared across the whole team.
- Optional ``throw_policy`` (:class:`ThrowPolicyFn`) delegates requested ordnance throws inside the
  pure-JAX tick loop so learned L0 throw policies override aim, velocity, kind, and release timing.

All wrappers preserve pre-reset observations in ``info["final_obs"]`` and avoid
``while_loop``, ``lax.cond``, 64-bit arithmetic, and host callbacks. This module performs no
JAX array allocation at import time.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, NamedTuple, Protocol

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from mapgen.sim.core.map_bridge import MapSpec
    from mapgen.sim.core.scripted_policy import ScriptedPolicyParams

from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FLASH,
    ORD_FRAG,
    ORD_INCENDIARY,
    ORD_NONE,
    ORD_SMOKE,
    OrdnanceAction,
    view_throw_velocity,
)
from mapgen.sim.core.movement import MoveAction, idle_move_action
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    NO_INDEX,
    OUTCOME_ONGOING,
    PICKUP_FIREARM,
    PICKUP_GRENADE,
    PICKUP_NONE,
    PICKUP_RANGE,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    TEAM_SECURITY,
    BucketCaps,
    PickupState,
    SimConfig,
    SimState,
    SimStaticTables,
    init_gear_state,
    init_pickup_state,
)
from mapgen.sim.core.step import (
    SimAction,
    _build_obs,
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    mask_l0_macro_obs,
    obs_dim,
    randomize_episode_round_clock,
    randomize_episode_stage,
    sim_reset,
    sim_step,
)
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

# Flat continuous action vector width in [-1.0, 1.0]:
#   0: move_x           [-1, 1] -> lateral/forward input x
#   1: move_y           [-1, 1] -> lateral/forward input y
#   2: yaw_delta        [-1, 1] -> scaled by MAX_YAW_DELTA_DEG
#   3: pitch_delta      [-1, 1] -> scaled by MAX_PITCH_DELTA_DEG
#   4: stance           < -1/3 crouch, > 1/3 prone, else stand
#   5: lean             < -1/3 left (-1), > 1/3 right (+1), else center (0)
#   6: sprint           > 0.0 -> True
#   7: jump             > 0.0 -> True
#   8: slide            > 0.0 -> True
#   9: fire             > 0.0 -> True
#  10: reload           > 0.0 -> True
#  11: sights_up        > 0.0 -> True
#  12: throw_frag       > 0.5 -> ORD_FRAG along the agent's 3D view direction (yaw, pitch)
#  13: detonate_c4      > 0.5 -> True
#  14: switch_slot      < -1/3 slot 0 (primary), > 1/3 slot 1 (secondary), else -1 (keep)
#  15: light_on         > 0.0 -> True (weapon flashlight desired state)
FLAT_ACTION_DIM: Final = 16

# Scaling constants for continuous view deltas and discrete action thresholds.
MAX_YAW_DELTA_DEG: Final = 15.0
MAX_PITCH_DELTA_DEG: Final = 10.0
_TERNARY_THRESHOLD: Final = 1.0 / 3.0
_THROW_THRESHOLD: Final = 0.5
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
# Action and observation widths appended when light/laser/NVG orders are enabled:
# action [light_on, laser_on, nvg_on] (> 0.5 sets ON if equipped, <= 0.5 sets OFF),
# obs [light_on, laser_on, nvg_on].
GEAR_TOGGLE_DIM: Final = 3
GEAR_OBS_DIM: Final = 3
# Action width when L0 pickup orders are enabled (index 14 triggers pickup when > 0.0).
PICKUP_ACTION_DIM: Final = FLAT_ACTION_DIM + 1
# Observation features appended when L0 pickup orders are enabled:
# [has_active_order, rel_x, rel_y, rel_z, is_grenade, ord_kind_norm, in_pickup_range].
PICKUP_ORDER_OBS_DIM: Final = 7
# Default L0 pickup-order sampling and outcome-only completion reward parameters.
DEFAULT_PICKUP_GRENADE_PROB: Final = 0.75
DEFAULT_PICKUP_SPAWN_RADIUS: Final = 160.0
DEFAULT_PICKUP_REWARD: Final = 1.0
_PICKUP_REL_POS_SCALE: Final = 512.0
_PICKUP_GRENADE_KINDS: Final[tuple[int, ...]] = (ORD_FRAG, ORD_SMOKE, ORD_FLASH, ORD_INCENDIARY, ORD_C4)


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
    area_ids = jnp.arange(area_cap, dtype=jnp.int32)
    if centers.ndim == 3:
        valid_area = area_ids[None, :] < tables.num_areas[:, None]
        diff = centers - obj_xyz[:, None, :]
    else:
        valid_area = area_ids[None, :] < jnp.broadcast_to(tables.num_areas, (batch_size,))[:, None]
        diff = centers[None, :, :] - obj_xyz[:, None, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    obj_area = jnp.argmin(jnp.where(valid_area, d2, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)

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


class _StrideCarry(NamedTuple):
    """Loop carry threaded across ticks inside a multi-tick decision ``jax.lax.scan``."""

    state: SimState
    final_obs: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    done: jax.Array
    stage_captured: jax.Array
    kills: jax.Array
    team_kills: jax.Array
    deaths: jax.Array
    damage_dealt: jax.Array
    team_damage: jax.Array
    blast_damage: jax.Array
    cache_damage: jax.Array


class NpcPolicyFn(Protocol):
    """Pure-JAX policy producing full multi-agent :class:`SimAction` for non-controlled slots."""

    def __call__(
        self,
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
        *,
        rules: ObjectiveRules | None = None,
    ) -> SimAction: ...


class ControlledMaskFn(Protocol):
    """Pure-JAX per-episode sampler returning a boolean control mask of shape ``bool[B, A]``."""

    def __call__(
        self,
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
    ) -> jax.Array: ...


class ThrowPolicyFn(Protocol):
    """Pure-JAX L0 throw policy overriding requested ordnance throws inside the tick loop.

    Receives ``(state, key, agent_indices, target_xy)`` where ``agent_indices`` has shape
    ``int32[A]`` and ``target_xy`` has shape ``float32[B, A, 2]``, and returns a per-agent
    :class:`OrdnanceAction` with shapes ``(int8[B, A], float32[B, A, 3], bool[B, A])``.
    """

    def __call__(
        self,
        state: SimState,
        key: PRNGKey,
        agent_indices: jax.Array,
        target_xy: jax.Array,
    ) -> OrdnanceAction: ...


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
    """Return observation width with L0 pickup-order target features appended after ``obs_dim(caps)``."""
    return obs_dim(caps) + PICKUP_ORDER_OBS_DIM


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


def _sample_l0_pickup_state(
    key: PRNGKey,
    state: SimState,
    caps: BucketCaps,
    *,
    controlled_agent: int,
    pickup_order_prob: float,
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
    max_ticks: int,
    attacking_team: int,
    tables: SimStaticTables | None,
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
        stage_denom = jnp.float32(max(num_stages, 1))
        obj_rel_x = (row[:, 0].astype(jnp.float32) - team_centroid[:, 0]) / pos_scale
        obj_rel_y = (row[:, 1].astype(jnp.float32) - team_centroid[:, 1]) / pos_scale
        if int(row.shape[-1]) >= 5:
            obj_is_cache = (row[:, 4] > jnp.float32(0.5)).astype(jnp.float32)

    clock_rem = jnp.clip(
        jnp.float32(1.0) - state.tick.astype(jnp.float32) / jnp.float32(max(max_ticks, 1)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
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
    max_ticks: int,
    attacking_team: int,
    tables: SimStaticTables | None = None,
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
    max_ticks: int = 1,
    attacking_team: int = TEAM_SECURITY,
    tables: SimStaticTables | None = None,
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
        )
    parts = [full_obs[:, controlled_agent, :]]
    if controlled_mask is not None:
        parts.append(_build_teammate_obs(state, controlled_agent, controlled_mask))
    if include_pickup_obs:
        parts.append(_build_pickup_order_obs(state, controlled_agent))
    if include_gear_obs:
        parts.append(_build_gear_obs(state, controlled_agent))
    return parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)


_extract_commander_obs = extract_commander_obs


def decode_flat_action(
    flat_action: jax.Array,
    batch_size: int,
    num_agents: int,
    controlled_agent: int = 0,
    *,
    controlled_mask: jax.Array | None = None,
    yaw_deg: jax.Array | None = None,
    pitch_deg: jax.Array | None = None,
) -> SimAction:
    """Decode ``float32[B, FLAT_ACTION_DIM]`` into a ``SimAction`` for controlled agent slots.

    Values outside ``[-1.0, 1.0]`` are clipped safely before decoding. When ``controlled_mask``
    is provided (shape ``(A,)`` or ``(B, A)``), all True slots receive the decoded action and
    False slots stay idle; otherwise only ``controlled_agent`` receives the decoded action.
    When ``yaw_deg`` or ``pitch_deg`` is provided, frag throw velocity is computed along that
    3D view direction; otherwise ``throw_vel`` is left zero so ``step_explosives`` derives it
    from the thrower's post-movement view direction.
    """
    _validate_controlled_agent(controlled_agent, num_agents)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    act = jnp.clip(jnp.asarray(flat_action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.shape != (batch_size, FLAT_ACTION_DIM):
        raise ValueError(f"Expected flat_action shape {(batch_size, FLAT_ACTION_DIM)}, got {act.shape}")

    if controlled_mask is None:
        slot_mask = (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]
    else:
        slot_mask = _resolve_controlled_mask_tensor(controlled_mask, batch_size, num_agents)

    move_xy_one = act[:, 0:2]
    yaw_one = act[:, 2] * jnp.float32(MAX_YAW_DELTA_DEG)
    pitch_one = act[:, 3] * jnp.float32(MAX_PITCH_DELTA_DEG)
    stance_raw = act[:, 4]
    stance_one = jnp.where(
        stance_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(STANCE_CROUCH),
        jnp.where(
            stance_raw > jnp.float32(_TERNARY_THRESHOLD),
            jnp.int8(STANCE_PRONE),
            jnp.int8(STANCE_STAND),
        ),
    )
    lean_raw = act[:, 5]
    lean_one = jnp.where(
        lean_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(-1),
        jnp.where(lean_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(0)),
    )
    sprint_one = act[:, 6] > jnp.float32(0.0)
    jump_one = act[:, 7] > jnp.float32(0.0)
    slide_one = act[:, 8] > jnp.float32(0.0)
    fire_one = act[:, 9] > jnp.float32(0.0)
    reload_one = act[:, 10] > jnp.float32(0.0)
    sights_one = act[:, 11] > jnp.float32(0.0)
    throw_on = act[:, 12] > jnp.float32(_THROW_THRESHOLD)
    throw_kind_one = jnp.where(throw_on, jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE))
    if yaw_deg is not None or pitch_deg is not None:
        yaw_arr = (
            jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
            if yaw_deg is None
            else jnp.broadcast_to(jnp.asarray(yaw_deg, dtype=jnp.float32), (batch_size, num_agents))
        )
        pitch_arr = (
            jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
            if pitch_deg is None
            else jnp.broadcast_to(jnp.asarray(pitch_deg, dtype=jnp.float32), (batch_size, num_agents))
        )
        view_vel = view_throw_velocity(yaw_arr, pitch_arr)
        throw_vel_grid = jnp.where(
            (slot_mask & throw_on[:, None])[..., None],
            view_vel,
            jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        )
    else:
        throw_vel_grid = jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32)
    detonate_one = act[:, 13] > jnp.float32(_THROW_THRESHOLD)
    switch_raw = act[:, 14]
    switch_one = jnp.where(
        switch_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(0),
        jnp.where(switch_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(NO_INDEX)),
    )
    light_one = act[:, 15] > jnp.float32(0.0)

    base_move = idle_move_action(batch_size, num_agents)
    move = MoveAction(
        move_xy=jnp.where(slot_mask[..., None], move_xy_one[:, None, :], base_move.move_xy),
        yaw_delta=jnp.where(slot_mask, yaw_one[:, None], base_move.yaw_delta),
        pitch_delta=jnp.where(slot_mask, pitch_one[:, None], base_move.pitch_delta),
        want_stance=jnp.where(slot_mask, stance_one[:, None], base_move.want_stance),
        want_sprint=jnp.where(slot_mask, sprint_one[:, None], base_move.want_sprint),
        want_jump=jnp.where(slot_mask, jump_one[:, None], base_move.want_jump),
        want_slide=jnp.where(slot_mask, slide_one[:, None], base_move.want_slide),
        want_lean=jnp.where(slot_mask, lean_one[:, None], base_move.want_lean),
    )
    combat = CombatAction(
        fire=jnp.where(slot_mask, fire_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
        reload=jnp.where(slot_mask, reload_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
        switch_slot=jnp.where(
            slot_mask,
            switch_one[:, None],
            jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
        ),
        sights_up=jnp.where(slot_mask, sights_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )
    ordnance = OrdnanceAction(
        throw_kind=jnp.where(slot_mask, throw_kind_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.int8)),
        throw_vel=throw_vel_grid,
        detonate_c4=jnp.where(slot_mask, detonate_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
    )
    light_grid = jnp.where(slot_mask, light_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_))
    gear_toggles = jnp.zeros((batch_size, num_agents, GEAR_TOGGLE_DIM), dtype=jnp.bool_).at[..., 0].set(light_grid)
    return SimAction(move=move, combat=combat, ordnance=ordnance, gear_toggles=gear_toggles)


def decode_per_agent_flat_actions(
    flat_actions: jax.Array,
    *,
    gear_toggles: jax.Array | None = None,
) -> SimAction:
    """Decode ``float32[B, A, FLAT_ACTION_DIM]`` into a batched multi-agent :class:`SimAction`."""
    act = jnp.clip(jnp.asarray(flat_actions, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.ndim != 3 or act.shape[-1] != FLAT_ACTION_DIM:
        raise ValueError(f"Expected flat_actions shape (B, A, {FLAT_ACTION_DIM}), got {act.shape}")
    batch_size, num_agents, _ = act.shape
    stance_raw = act[..., 4]
    want_stance = jnp.where(
        stance_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(STANCE_CROUCH),
        jnp.where(
            stance_raw > jnp.float32(_TERNARY_THRESHOLD),
            jnp.int8(STANCE_PRONE),
            jnp.int8(STANCE_STAND),
        ),
    )
    lean_raw = act[..., 5]
    want_lean = jnp.where(
        lean_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(-1),
        jnp.where(lean_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(0)),
    )
    throw_on = act[..., 12] > jnp.float32(_THROW_THRESHOLD)
    switch_raw = act[..., 14]
    switch_slot = jnp.where(
        switch_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(0),
        jnp.where(switch_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(NO_INDEX)),
    )
    move = MoveAction(
        move_xy=act[..., 0:2],
        yaw_delta=act[..., 2] * jnp.float32(MAX_YAW_DELTA_DEG),
        pitch_delta=act[..., 3] * jnp.float32(MAX_PITCH_DELTA_DEG),
        want_stance=want_stance,
        want_sprint=act[..., 6] > jnp.float32(0.0),
        want_jump=act[..., 7] > jnp.float32(0.0),
        want_slide=act[..., 8] > jnp.float32(0.0),
        want_lean=want_lean,
    )
    combat = CombatAction(
        fire=act[..., 9] > jnp.float32(0.0),
        reload=act[..., 10] > jnp.float32(0.0),
        switch_slot=switch_slot,
        sights_up=act[..., 11] > jnp.float32(0.0),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )
    ordnance = OrdnanceAction(
        throw_kind=jnp.where(throw_on, jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE)),
        throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        detonate_c4=act[..., 13] > jnp.float32(_THROW_THRESHOLD),
    )
    if gear_toggles is None:
        light_on = act[..., 15] > jnp.float32(0.0)
        resolved_gear: jax.Array | None = (
            jnp.zeros((batch_size, num_agents, GEAR_TOGGLE_DIM), dtype=jnp.bool_).at[..., 0].set(light_on)
        )
    else:
        resolved_gear = gear_toggles
    return SimAction(move=move, combat=combat, ordnance=ordnance, gear_toggles=resolved_gear)


def _select_lane_mask[TreeT](mask: jax.Array, on_true: TreeT, on_false: TreeT) -> TreeT:
    """Broadcast lane mask ``bool[B]`` over leading axis of every leaf in ``on_true``/``on_false``."""
    batch_shape = mask.shape

    def _pick(true_leaf: jax.Array, false_leaf: jax.Array) -> jax.Array:
        expanded = mask.reshape(batch_shape + (1,) * (true_leaf.ndim - 1))
        return jnp.where(expanded, true_leaf, false_leaf)

    return jax.tree.map(_pick, on_true, on_false)


def _merge_controlled_action(
    ctrl_action: SimAction,
    npc_action: SimAction,
    num_agents: int,
    controlled_agent: int,
    controlled_mask: jax.Array | None = None,
) -> SimAction:
    """Select ``ctrl_action`` for controlled slots and ``npc_action`` for all other slots."""
    if controlled_mask is None:
        slot_mask = (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]
        lead_shape = (1, num_agents)
    else:
        slot_mask = controlled_mask
        lead_shape = controlled_mask.shape

    def _pick_slot(ctrl_leaf: jax.Array, npc_leaf: jax.Array) -> jax.Array:
        expanded = slot_mask.reshape(lead_shape + (1,) * (ctrl_leaf.ndim - 2))
        return jnp.where(expanded, ctrl_leaf, npc_leaf)

    merged_core = jax.tree.map(
        _pick_slot,
        ctrl_action._replace(pickup=None, gear_toggles=None),
        npc_action._replace(pickup=None, gear_toggles=None),
    )
    ctrl_pickup = ctrl_action.pickup
    npc_pickup = npc_action.pickup
    if ctrl_pickup is None and npc_pickup is None:
        merged_pickup: jax.Array | None = None
    else:
        ref = ctrl_pickup if ctrl_pickup is not None else npc_pickup
        assert ref is not None
        zeros = jnp.zeros_like(ref, dtype=jnp.bool_)
        c_p = zeros if ctrl_pickup is None else ctrl_pickup.astype(jnp.bool_)
        n_p = zeros if npc_pickup is None else npc_pickup.astype(jnp.bool_)
        merged_pickup = jnp.where(slot_mask, c_p, n_p)
    ctrl_gear = ctrl_action.gear_toggles
    npc_gear = npc_action.gear_toggles
    if ctrl_gear is None and npc_gear is None:
        merged_gear: jax.Array | None = None
    else:
        ref_g = ctrl_gear if ctrl_gear is not None else npc_gear
        assert ref_g is not None
        zeros_g = jnp.zeros_like(ref_g, dtype=jnp.bool_)
        c_g = zeros_g if ctrl_gear is None else ctrl_gear.astype(jnp.bool_)
        n_g = zeros_g if npc_gear is None else npc_gear.astype(jnp.bool_)
        merged_gear = jnp.where(slot_mask[..., None], c_g, n_g)
    return merged_core._replace(pickup=merged_pickup, gear_toggles=merged_gear)


def _apply_throw_policy(
    key: PRNGKey,
    state: SimState,
    action: SimAction,
    *,
    num_agents: int,
    throw_policy: ThrowPolicyFn,
) -> tuple[PRNGKey, SimAction]:
    """Delegate requested ordnance throws to ``throw_policy`` while keeping non-throw slots intact."""
    throw_key, step_key = jax.random.split(key)
    agent_indices = jnp.arange(num_agents, dtype=jnp.int32)
    default_vel = view_throw_velocity(
        state.agents.yaw,
        state.agents.pitch,
        state.agents.stance,
        thrower_vel=state.agents.vel,
    )
    vel_sq = jnp.sum(action.ordnance.throw_vel * action.ordnance.throw_vel, axis=-1)
    eff_vel = jnp.where((vel_sq > jnp.float32(1e-6))[..., None], action.ordnance.throw_vel, default_vel)
    target_xy = state.agents.pos[..., :2] + eff_vel[..., :2]
    override = throw_policy(state, throw_key, agent_indices, target_xy)
    wants_throw = action.ordnance.throw_kind > jnp.int8(ORD_NONE)
    new_ordnance = OrdnanceAction(
        throw_kind=jnp.where(wants_throw, override.throw_kind.astype(jnp.int8), action.ordnance.throw_kind),
        throw_vel=jnp.where(
            wants_throw[..., None],
            override.throw_vel.astype(jnp.float32),
            action.ordnance.throw_vel,
        ),
        detonate_c4=jnp.where(
            wants_throw,
            override.detonate_c4.astype(jnp.bool_),
            action.ordnance.detonate_c4,
        ),
    )
    return step_key, action._replace(ordnance=new_ordnance)


def _resolve_tick_action(
    key: PRNGKey,
    state: SimState,
    ctrl_action: SimAction,
    params: SimStaticTables,
    *,
    config: SimConfig,
    active_rules: ObjectiveRules | None,
    num_agents: int,
    controlled_agent: int,
    controlled_mask: jax.Array | None,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
) -> tuple[PRNGKey, SimAction]:
    """Return ``(step_key, merged_action)`` combining RL, optional NPC, and optional throw policy."""
    step_key = key
    merged_action = ctrl_action
    if npc_policy is not None:
        npc_key, step_key = jax.random.split(step_key)
        npc_action = npc_policy(npc_key, state, params, config, rules=active_rules)
        merged_action = _merge_controlled_action(
            ctrl_action,
            npc_action,
            num_agents,
            controlled_agent,
            controlled_mask=controlled_mask,
        )
    if throw_policy is not None:
        step_key, merged_action = _apply_throw_policy(
            step_key,
            state,
            merged_action,
            num_agents=num_agents,
            throw_policy=throw_policy,
        )
    return step_key, merged_action


def _resolve_static_control_mask(
    *,
    is_partial: bool,
    controlled_mask: jax.Array | None,
    controlled_mask_fn: ControlledMaskFn | None,
    resolved_batch: int,
    num_agents: int,
    controlled_agent: int,
) -> jax.Array | None:
    """Resolve the static ``bool[B, A]`` control mask when no dynamic sampler is used."""
    if not is_partial or controlled_mask_fn is not None:
        return None
    if controlled_mask is not None:
        return _resolve_controlled_mask_tensor(controlled_mask, resolved_batch, num_agents)
    default_row = jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent)
    return jnp.broadcast_to(default_row[None, :], (resolved_batch, num_agents))


def _resolve_step_control_mask(
    state: SimState,
    *,
    is_partial: bool,
    uses_mask_fn: bool,
    static_mask: jax.Array | None,
) -> jax.Array | None:
    """Return the active ``bool[B, A]`` control mask for a step, or ``None`` when disabled."""
    if not is_partial:
        return None
    if uses_mask_fn:
        if state.controlled_mask is None:
            raise ValueError("state.controlled_mask is None; reset state via reset_fn when using controlled_mask_fn")
        return state.controlled_mask & state.agents.active_mask
    return None if static_mask is None else (static_mask & state.agents.active_mask)


def _finalize_step_info(
    base_info: dict[str, Any],
    final_obs: jax.Array,
    active_mask: jax.Array | None,
) -> dict[str, Any]:
    """Attach ``final_obs`` and optional ``controlled_mask`` to step info."""
    info = dict(base_info)
    info["final_obs"] = final_obs
    if active_mask is not None:
        info["controlled_mask"] = active_mask
    return info


def _validate_defender_range(
    min_defenders: int | None,
    max_defenders: int | None,
) -> bool:
    """Validate optional variable defender bounds and return True when randomization is enabled."""
    if min_defenders is None and max_defenders is None:
        return False
    if min_defenders is not None and min_defenders < 1:
        raise ValueError(f"min_defenders must be >= 1, got {min_defenders}")
    if max_defenders is not None and max_defenders < 1:
        raise ValueError(f"max_defenders must be >= 1, got {max_defenders}")
    if min_defenders is not None and max_defenders is not None and min_defenders > max_defenders:
        raise ValueError(f"min_defenders ({min_defenders}) must be <= max_defenders ({max_defenders})")
    return True


def _apply_variable_defenders(
    key: PRNGKey,
    state: SimState,
    *,
    attacking_team: int,
    min_defenders: int | None,
    max_defenders: int | None,
) -> SimState:
    """Randomize active defender count per lane by masking excess defender slots on reset.

    Keeps the fixed padded agent axis ``A`` unchanged so XLA never recompiles across counts.
    """
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    is_def = agents.active_mask & (agents.team != jnp.int8(attacking_team)) & (agents.team != jnp.int8(TEAM_NONE))
    def_rank = jnp.cumsum(is_def.astype(jnp.int32), axis=1) - jnp.int32(1)
    avail_def = jnp.sum(is_def.astype(jnp.int32), axis=1)

    lo_raw = jnp.int32(1) if min_defenders is None else jnp.int32(min_defenders)
    hi_raw = avail_def if max_defenders is None else jnp.minimum(jnp.int32(max_defenders), avail_def)
    hi = jnp.maximum(hi_raw, jnp.int32(1))
    lo = jnp.minimum(jnp.maximum(lo_raw, jnp.int32(1)), hi)
    span = jnp.maximum(hi - lo + jnp.int32(1), jnp.int32(1))
    u = jax.random.uniform(key, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
    sampled = lo + jnp.floor(u * span.astype(jnp.float32)).astype(jnp.int32)
    target_count = jnp.minimum(jnp.minimum(sampled, hi), avail_def)

    drop_def = is_def & (def_rank >= target_count[:, None])
    new_active = agents.active_mask & (~drop_def)
    new_alive = agents.alive & new_active
    return state._replace(agents=agents._replace(active_mask=new_active, alive=new_alive))


def _resolve_level1_npc_policy(
    npc_policy: NpcPolicyFn | None,
    opponent_mix: Sequence[ScriptedPolicyParams] | None,
    opponent_mix_weights: Sequence[float] | None,
) -> NpcPolicyFn | None:
    """Resolve an L1 ``npc_policy`` from an explicit callable or optional ``opponent_mix`` profiles."""
    if opponent_mix is None:
        return npc_policy
    if npc_policy is not None:
        raise ValueError("Provide at most one of npc_policy and opponent_mix")
    from mapgen.sim.core.scripted_policy import make_opponent_mix_npc_policy  # noqa: PLC0415

    return make_opponent_mix_npc_policy(opponent_mix, weights=opponent_mix_weights)


def _make_reset_fn(
    config: SimConfig,
    *,
    resolved_batch: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    num_agents: int,
    controlled_agent: int,
    static_mask: jax.Array | None,
    controlled_mask_fn: ControlledMaskFn | None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    mask_l0_macro: bool = False,
) -> ResetFn[SimState, jax.Array, SimStaticTables]:
    """Build the flat-adapter reset closure handling mask, pickup, gear, and defender-count setup."""
    enable_pickups = pickup_order_prob > 0.0
    var_defenders = _validate_defender_range(min_defenders, max_defenders)

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        k_reset, k_def, k_mask, k_pickup = jax.random.split(key, 4)
        state, full_obs = sim_reset(k_reset, params, config, batch_size=resolved_batch, rules=active_rules)
        obs_dirty = False
        if randomize_stage and active_rules.num_stages > 1:
            k_stage = jax.random.fold_in(key, 7)
            state = randomize_episode_stage(k_stage, state, params, active_rules, config=config)
            obs_dirty = True
        if randomize_round_clock:
            k_clock = jax.random.fold_in(key, 8)
            state = randomize_episode_round_clock(k_clock, state, active_rules, max_ticks=resolved_max_ticks)
            obs_dirty = True
        if var_defenders:
            state = _apply_variable_defenders(
                k_def,
                state,
                attacking_team=active_rules.attacking_team,
                min_defenders=min_defenders,
                max_defenders=max_defenders,
            )
            obs_dirty = True
        if obs_dirty:
            full_obs = _build_obs(state, config, max_ticks=resolved_max_ticks, tables=params)
        if controlled_mask_fn is not None:
            sampled = _resolve_controlled_mask_tensor(
                controlled_mask_fn(k_mask, state, params, config),
                resolved_batch,
                num_agents,
            )
            mask: jax.Array | None = sampled & state.agents.active_mask
            state = state._replace(controlled_mask=mask)
        else:
            mask = None if static_mask is None else (static_mask & state.agents.active_mask)
        if enable_pickups:
            pickups = _sample_l0_pickup_state(
                k_pickup,
                state,
                config.caps,
                controlled_agent=controlled_agent,
                pickup_order_prob=pickup_order_prob,
                pickup_grenade_prob=pickup_grenade_prob,
                pickup_spawn_radius=pickup_spawn_radius,
            )
            state = state._replace(pickups=pickups)
        if gear_toggles:
            state = state._replace(gear=init_gear_state(resolved_batch, config.caps))
        obs = _extract_commander_obs(
            full_obs,
            state,
            controlled_agent=controlled_agent,
            controlled_mask=mask,
            include_pickup_obs=enable_pickups,
            include_gear_obs=gear_toggles,
        )
        if mask_l0_macro:
            obs = mask_l0_macro_obs(obs)
        return state, obs

    return reset_fn


def _validate_pickup_config(
    config: SimConfig,
    *,
    decision_stride: int,
    pickup_order_prob: float,
    pickup_grenade_prob: float,
    pickup_spawn_radius: float,
) -> bool:
    """Validate pickup-order arguments and return True when pickup orders are enabled."""
    if not (0.0 <= pickup_order_prob <= 1.0):
        raise ValueError(f"pickup_order_prob must be in [0.0, 1.0], got {pickup_order_prob}")
    if not (0.0 <= pickup_grenade_prob <= 1.0):
        raise ValueError(f"pickup_grenade_prob must be in [0.0, 1.0], got {pickup_grenade_prob}")
    if pickup_spawn_radius < 0.0:
        raise ValueError(f"pickup_spawn_radius must be >= 0.0, got {pickup_spawn_radius}")
    enabled = pickup_order_prob > 0.0
    if enabled and decision_stride != 1:
        raise ValueError(f"pickup_order_prob > 0 requires decision_stride=1, got {decision_stride}")
    if enabled and config.caps.pickups < 1:
        raise ValueError(f"pickup_order_prob > 0 requires caps.pickups >= 1, got {config.caps.pickups}")
    return enabled


def _attach_pickup_reward_and_info(
    ctrl_reward: jax.Array,
    info: dict[str, Any],
    *,
    step_info: dict[str, Any],
    pre_state: SimState,
    next_state: SimState,
    resolved_batch: int,
    pickup_reward: float,
) -> jax.Array:
    """Add outcome-only pickup completion reward and emit pickup metrics in ``info``."""
    pickup_ordered = step_info.get("pickup_ordered", jnp.zeros((resolved_batch,), dtype=jnp.bool_))
    pickup_completed = step_info.get("pickup_completed", jnp.zeros((resolved_batch,), dtype=jnp.bool_))
    updated_reward = ctrl_reward + jnp.where(pickup_completed, jnp.float32(pickup_reward), jnp.float32(0.0)).astype(
        jnp.float32
    )
    pre_pickups = pre_state.pickups
    is_grenade_order = (
        (pre_pickups.order_item_kind == jnp.int8(PICKUP_GRENADE))
        if pre_pickups is not None
        else jnp.zeros((resolved_batch,), dtype=jnp.bool_)
    )
    next_pickups = next_state.pickups
    pickup_active = (
        (next_pickups.order_active & (~next_pickups.order_completed))
        if next_pickups is not None
        else jnp.zeros((resolved_batch,), dtype=jnp.bool_)
    )
    info["pickup_ordered"] = pickup_ordered
    info["pickup_completed"] = pickup_completed
    info["pickup_active"] = pickup_active
    info["pickup_grenade_ordered"] = pickup_ordered & is_grenade_order
    info["pickup_grenade_completed"] = pickup_completed & is_grenade_order
    return updated_reward


def _decode_step_action(
    action: jax.Array,
    *,
    resolved_batch: int,
    step_action_dim: int,
    num_agents: int,
    controlled_agent: int,
    active_mask: jax.Array | None,
    enable_pickups: bool,
    enable_gear_toggles: bool = False,
    has_gear: bool = True,
) -> SimAction:
    """Validate and decode a flat policy action (with optional pickup and gear toggles) into ``SimAction``."""
    act_arr = jnp.asarray(action, dtype=jnp.float32)
    if act_arr.shape != (resolved_batch, step_action_dim):
        raise ValueError(f"Expected action shape {(resolved_batch, step_action_dim)}, got {act_arr.shape}")
    ctrl_action = decode_flat_action(
        act_arr[:, :FLAT_ACTION_DIM],
        resolved_batch,
        num_agents,
        controlled_agent=controlled_agent,
        controlled_mask=active_mask,
    )
    if not enable_gear_toggles and not has_gear:
        ctrl_action = ctrl_action._replace(gear_toggles=None)
    if not enable_pickups and not enable_gear_toggles:
        return ctrl_action
    slot_mask = (
        (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]
        if active_mask is None
        else active_mask
    )
    offset = FLAT_ACTION_DIM
    if enable_pickups:
        pickup_flag = jnp.clip(act_arr[:, offset], jnp.float32(-1.0), jnp.float32(1.0)) > jnp.float32(0.0)
        pickup_mask = jnp.where(slot_mask, pickup_flag[:, None], jnp.zeros((resolved_batch, num_agents), jnp.bool_))
        ctrl_action = ctrl_action._replace(pickup=pickup_mask)
        offset += 1
    if enable_gear_toggles:
        gear_flags = act_arr[:, offset : offset + GEAR_TOGGLE_DIM] > jnp.float32(0.5)
        gear_mask = jnp.where(
            slot_mask[..., None],
            gear_flags[:, None, :],
            jnp.zeros((resolved_batch, num_agents, GEAR_TOGGLE_DIM), dtype=jnp.bool_),
        )
        ctrl_action = ctrl_action._replace(gear_toggles=gear_mask)
    return ctrl_action


def _make_single_step_fn(
    config: SimConfig,
    *,
    resolved_batch: int,
    step_action_dim: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    num_agents: int,
    controlled_agent: int,
    is_partial: bool,
    uses_mask_fn: bool,
    static_mask: jax.Array | None,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
    enable_pickups: bool,
    pickup_reward: float,
    enable_gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = None,
    mask_l0_macro: bool = False,
) -> StepFn[SimState, jax.Array, SimStaticTables]:
    """Build the single-tick flat step closure with optional pickup-order and gear-toggle tracking."""

    def _raw_single_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        active_mask = _resolve_step_control_mask(
            state, is_partial=is_partial, uses_mask_fn=uses_mask_fn, static_mask=static_mask
        )
        ctrl_action = _decode_step_action(
            action,
            resolved_batch=resolved_batch,
            step_action_dim=step_action_dim,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            active_mask=active_mask,
            enable_pickups=enable_pickups,
            enable_gear_toggles=enable_gear_toggles,
            has_gear=state.gear is not None,
        )
        step_key, sim_action = _resolve_tick_action(
            key,
            state,
            ctrl_action,
            params,
            config=config,
            active_rules=active_rules,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            controlled_mask=active_mask,
            npc_policy=npc_policy,
            throw_policy=throw_policy,
        )
        next_state, out = sim_step(
            step_key,
            state,
            sim_action,
            params,
            config,
            rules=active_rules,
            max_ticks=resolved_max_ticks,
        )
        ctrl_obs = _extract_commander_obs(
            out.obs,
            next_state,
            controlled_agent=controlled_agent,
            controlled_mask=active_mask,
            include_pickup_obs=enable_pickups,
            include_gear_obs=enable_gear_toggles,
        )
        if mask_l0_macro:
            ctrl_obs = mask_l0_macro_obs(ctrl_obs)
        ctrl_reward = out.reward[:, controlled_agent].astype(jnp.float32)
        if reward_shaping is not None:
            ctrl_reward = ctrl_reward + compute_dense_step_shaping(
                state,
                next_state,
                out.info,
                controlled_agent=controlled_agent,
                attacking_team=active_rules.attacking_team,
                shaping=reward_shaping,
                controlled_mask=active_mask,
            )
        info = _finalize_step_info(out.info, ctrl_obs, active_mask)
        if enable_pickups:
            ctrl_reward = _attach_pickup_reward_and_info(
                ctrl_reward,
                info,
                step_info=out.info,
                pre_state=state,
                next_state=next_state,
                resolved_batch=resolved_batch,
                pickup_reward=pickup_reward,
            )
        return next_state, make_step_out(ctrl_obs, ctrl_reward, out.terminated, out.truncated, info=info)

    return _raw_single_step


def _make_flat_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int,
    batch_size: int | None,
    rules: ObjectiveRules | None,
    max_ticks: int | None,
    controlled_agent: int,
    auto_reset: bool,
    npc_policy: NpcPolicyFn | None = None,
    partial_control: bool = False,
    controlled_mask: jax.Array | None = None,
    controlled_mask_fn: ControlledMaskFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = None,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
    mask_l0_macro: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a flat continuous-action ``env_contract`` wrapper with arbitrary tick stride."""
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    if controlled_mask is not None and controlled_mask_fn is not None:
        raise ValueError("Provide at most one of controlled_mask and controlled_mask_fn")
    _validate_defender_range(min_defenders, max_defenders)
    enable_pickups = _validate_pickup_config(
        config,
        decision_stride=decision_stride,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
    )
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)

    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    is_partial = partial_control or (controlled_mask is not None) or (controlled_mask_fn is not None)
    uses_mask_fn = controlled_mask_fn is not None
    static_mask = _resolve_static_control_mask(
        is_partial=is_partial,
        controlled_mask=controlled_mask,
        controlled_mask_fn=controlled_mask_fn,
        resolved_batch=resolved_batch,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
    )
    step_obs_dim = partial_control_obs_dim(config.caps) if is_partial else obs_dim(config.caps)
    if enable_pickups:
        step_obs_dim += PICKUP_ORDER_OBS_DIM
    if gear_toggles:
        step_obs_dim += GEAR_OBS_DIM
    step_action_dim = FLAT_ACTION_DIM + (1 if enable_pickups else 0) + (GEAR_TOGGLE_DIM if gear_toggles else 0)
    max_decision_steps = max(1, math.ceil(resolved_max_ticks / decision_stride))

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(step_action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=resolved_batch,
        num_agents=1,
        max_episode_steps=max_decision_steps,
        feature_mask_dims=config.caps.feature_mask_dims(),
    )
    reset_fn = _make_reset_fn(
        config,
        resolved_batch=resolved_batch,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
        static_mask=static_mask,
        controlled_mask_fn=controlled_mask_fn,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
        gear_toggles=gear_toggles,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        mask_l0_macro=mask_l0_macro,
    )

    _raw_single_step = _make_single_step_fn(
        config,
        resolved_batch=resolved_batch,
        step_action_dim=step_action_dim,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        num_agents=num_agents,
        controlled_agent=controlled_agent,
        is_partial=is_partial,
        uses_mask_fn=uses_mask_fn,
        static_mask=static_mask,
        npc_policy=npc_policy,
        throw_policy=throw_policy,
        enable_pickups=enable_pickups,
        pickup_reward=pickup_reward,
        enable_gear_toggles=gear_toggles,
        reward_shaping=reward_shaping,
        mask_l0_macro=mask_l0_macro,
    )

    def _raw_strided_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        active_mask = _resolve_step_control_mask(
            state, is_partial=is_partial, uses_mask_fn=uses_mask_fn, static_mask=static_mask
        )
        ctrl_action = _decode_step_action(
            action,
            resolved_batch=resolved_batch,
            step_action_dim=step_action_dim,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            active_mask=active_mask,
            enable_pickups=enable_pickups,
            enable_gear_toggles=gear_toggles,
            has_gear=state.gear is not None,
        )
        sub_keys = jax.random.split(key, decision_stride)

        init_carry = _StrideCarry(
            state=state,
            final_obs=jnp.zeros((resolved_batch, step_obs_dim), dtype=jnp.float32),
            reward=jnp.zeros((resolved_batch,), dtype=jnp.float32),
            terminated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            truncated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            done=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            stage_captured=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
            team_kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
            deaths=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
            damage_dealt=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
            team_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
            blast_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
            cache_damage=jnp.zeros((resolved_batch,), dtype=jnp.float32),
        )

        def _body(carry: _StrideCarry, tick_key: PRNGKey) -> tuple[_StrideCarry, None]:
            step_key, tick_action = _resolve_tick_action(
                tick_key,
                carry.state,
                ctrl_action,
                params,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                controlled_mask=active_mask,
                npc_policy=npc_policy,
                throw_policy=throw_policy,
            )
            stepped_state, out = sim_step(
                step_key,
                carry.state,
                tick_action,
                params,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
            )
            was_done = carry.done
            active = ~was_done
            step_obs = (
                mask_l0_macro_obs(
                    _extract_commander_obs(
                        out.obs,
                        stepped_state,
                        controlled_agent=controlled_agent,
                        controlled_mask=active_mask,
                        include_gear_obs=gear_toggles,
                    )
                )
                if mask_l0_macro
                else _extract_commander_obs(
                    out.obs,
                    stepped_state,
                    controlled_agent=controlled_agent,
                    controlled_mask=active_mask,
                    include_gear_obs=gear_toggles,
                )
            )
            step_reward = out.reward[:, controlled_agent].astype(jnp.float32)
            if reward_shaping is not None:
                step_reward = step_reward + compute_dense_step_shaping(
                    carry.state,
                    stepped_state,
                    out.info,
                    controlled_agent=controlled_agent,
                    attacking_team=active_rules.attacking_team,
                    shaping=reward_shaping,
                    controlled_mask=active_mask,
                )
            next_state = _select_lane_mask(was_done, carry.state, stepped_state)
            next_obs = jnp.where(was_done[:, None], carry.final_obs, step_obs)
            next_reward = jnp.where(was_done, carry.reward, carry.reward + step_reward)
            next_term = jnp.where(was_done, carry.terminated, out.terminated)
            next_trunc = jnp.where(was_done, carry.truncated, out.truncated)
            next_done = jnp.logical_or(was_done, jnp.logical_or(out.terminated, out.truncated))
            next_carry = _StrideCarry(
                state=next_state,
                final_obs=next_obs,
                reward=next_reward,
                terminated=next_term,
                truncated=next_trunc,
                done=next_done,
                stage_captured=carry.stage_captured | (active & out.info["stage_captured"]),
                kills=jnp.where(active[:, None], carry.kills + out.info["kills"], carry.kills),
                team_kills=jnp.where(active[:, None], carry.team_kills + out.info["team_kills"], carry.team_kills),
                deaths=jnp.where(active[:, None], carry.deaths + out.info["deaths"], carry.deaths),
                damage_dealt=jnp.where(
                    active[:, None],
                    carry.damage_dealt + out.info["damage_dealt"],
                    carry.damage_dealt,
                ),
                team_damage=jnp.where(
                    active[:, None],
                    carry.team_damage + out.info["team_damage"],
                    carry.team_damage,
                ),
                blast_damage=jnp.where(
                    active[:, None],
                    carry.blast_damage + out.info["blast_damage"],
                    carry.blast_damage,
                ),
                cache_damage=jnp.where(active, carry.cache_damage + out.info["cache_damage"], carry.cache_damage),
            )
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, sub_keys)
        base_info: dict[str, Any] = {
            "outcome": final_carry.state.objectives.outcome,
            "tick": final_carry.state.tick,
            "stage_captured": final_carry.stage_captured,
            "kills": final_carry.kills,
            "team_kills": final_carry.team_kills,
            "deaths": final_carry.deaths,
            "damage_dealt": final_carry.damage_dealt,
            "team_damage": final_carry.team_damage,
            "blast_damage": final_carry.blast_damage,
            "cache_damage": final_carry.cache_damage,
            "episode_return": final_carry.state.episode_return,
            "terminal_timeout": final_carry.truncated,
        }
        info = _finalize_step_info(base_info, final_carry.final_obs, active_mask)
        return final_carry.state, make_step_out(
            final_carry.final_obs,
            final_carry.reward,
            final_carry.terminated,
            final_carry.truncated,
            info=info,
        )

    raw_step_fn = _raw_single_step if decision_stride == 1 else _raw_strided_step
    step_fn: StepFn[SimState, jax.Array, SimStaticTables] = (
        auto_reset_step(raw_step_fn, reset_fn) if auto_reset else raw_step_fn
    )
    return spec, reset_fn, step_fn


def make_level0_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    gear_toggles: bool = False,
    include_l1_directive: bool = False,
    directive_renew_ticks: int = 0,
    randomize_round_clock: bool = False,
) -> tuple[EnvSpec, ResetFn[Any, jax.Array, SimStaticTables], StepFn[Any, jax.Array, SimStaticTables]]:
    """Build a single-tick flat-action environment with local ray ring enabled."""
    if not config.enable_rays or config.caps.rays < 1:
        raise ValueError(
            f"make_level0_env requires enable_rays=True and caps.rays >= 1, "
            f"got enable_rays={config.enable_rays}, rays={config.caps.rays}"
        )
    if include_l1_directive:
        from mapgen.sim.core.hierarchy import wrap_level0_env_with_synthetic_directives  # noqa: PLC0415

        base_spec, base_reset, base_step = _make_flat_env(
            tables,
            config,
            decision_stride=1,
            batch_size=batch_size,
            rules=rules,
            max_ticks=max_ticks,
            controlled_agent=controlled_agent,
            auto_reset=False,
            npc_policy=npc_policy,
            pickup_order_prob=pickup_order_prob,
            pickup_grenade_prob=pickup_grenade_prob,
            pickup_spawn_radius=pickup_spawn_radius,
            pickup_reward=pickup_reward,
            gear_toggles=gear_toggles,
            randomize_round_clock=randomize_round_clock,
            mask_l0_macro=True,
        )
        return wrap_level0_env_with_synthetic_directives(
            base_spec,
            base_reset,
            base_step,
            controlled_agent=controlled_agent,
            auto_reset=auto_reset,
            directive_renew_ticks=directive_renew_ticks,
        )
    return _make_flat_env(
        tables,
        config,
        decision_stride=1,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
        pickup_reward=pickup_reward,
        gear_toggles=gear_toggles,
        randomize_round_clock=randomize_round_clock,
        mask_l0_macro=True,
    )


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


def _decode_team_step_action(
    action: jax.Array,
    *,
    resolved_batch: int,
    n_att: int,
    num_agents: int,
    step_action_dim: int,
    enable_gear_toggles: bool = False,
) -> SimAction:
    """Decode ``float32[B * N_att, step_action_dim]`` into a multi-agent ``SimAction`` over ``[B, A]``."""
    policy_batch = resolved_batch * n_att
    act_arr = jnp.asarray(action, dtype=jnp.float32)
    if act_arr.shape != (policy_batch, step_action_dim):
        raise ValueError(f"Expected action shape {(policy_batch, step_action_dim)}, got {act_arr.shape}")
    att_act = act_arr.reshape((resolved_batch, n_att, step_action_dim))
    pad_slots = num_agents - n_att
    full_flat = jnp.pad(att_act[..., :FLAT_ACTION_DIM], [(0, 0), (0, pad_slots), (0, 0)])
    gear_mask: jax.Array | None = None
    if enable_gear_toggles:
        att_gear = att_act[..., FLAT_ACTION_DIM : FLAT_ACTION_DIM + GEAR_TOGGLE_DIM] > jnp.float32(0.5)
        gear_mask = jnp.pad(att_gear, [(0, 0), (0, pad_slots), (0, 0)], constant_values=False)
    return decode_per_agent_flat_actions(full_flat, gear_toggles=gear_mask)


def _init_team_stride_carry(
    state: SimState,
    *,
    resolved_batch: int,
    n_att: int,
    step_obs_dim: int,
    num_agents: int,
) -> _StrideCarry:
    """Create initial zeroed :class:`_StrideCarry` for a full-team decision stride."""
    return _StrideCarry(
        state=state,
        final_obs=jnp.zeros((resolved_batch, n_att, step_obs_dim), dtype=jnp.float32),
        reward=jnp.zeros((resolved_batch, n_att), dtype=jnp.float32),
        terminated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        truncated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        done=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        stage_captured=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
        kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        team_kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        deaths=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
        damage_dealt=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        team_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        blast_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
        cache_damage=jnp.zeros((resolved_batch,), dtype=jnp.float32),
    )


def _finalize_team_step_out[StateT](
    final_carry: _StrideCarry,
    post_state: StateT,
    *,
    resolved_batch: int,
    n_att: int,
    step_obs_dim: int,
    valid_mask: jax.Array,
    auto_reset: bool,
    reset_key: PRNGKey,
    reset_fn: ResetFn[StateT, jax.Array, SimStaticTables],
    params: SimStaticTables,
) -> tuple[StateT, StepOut]:
    """Flatten full-team stride outputs to ``B * N_att`` lanes and apply optional auto-reset."""
    policy_batch = resolved_batch * n_att
    final_obs_flat = final_carry.final_obs.reshape((policy_batch, step_obs_dim))
    reward_flat = final_carry.reward.reshape((policy_batch,))
    term_flat = jnp.broadcast_to(final_carry.terminated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))
    trunc_flat = jnp.broadcast_to(final_carry.truncated[:, None], (resolved_batch, n_att)).reshape((policy_batch,))

    if auto_reset:
        done_b = jnp.logical_or(final_carry.terminated, final_carry.truncated)
        done_flat = jnp.logical_or(term_flat, trunc_flat)
        reset_state, reset_obs_flat = reset_fn(reset_key, params)
        next_state = _select_lane_mask(done_b, reset_state, post_state)
        next_obs_flat = jnp.where(done_flat[:, None], reset_obs_flat, final_obs_flat)
    else:
        next_state = post_state
        next_obs_flat = final_obs_flat

    base_info: dict[str, Any] = {
        "outcome": final_carry.state.objectives.outcome,
        "tick": final_carry.state.tick,
        "stage_captured": final_carry.stage_captured,
        "kills": final_carry.kills,
        "team_kills": final_carry.team_kills,
        "deaths": final_carry.deaths,
        "damage_dealt": final_carry.damage_dealt,
        "team_damage": final_carry.team_damage,
        "blast_damage": final_carry.blast_damage,
        "cache_damage": final_carry.cache_damage,
        "episode_return": final_carry.state.episode_return,
        "valid_mask": valid_mask,
        "terminal_timeout": trunc_flat,
    }
    info = _finalize_step_info(base_info, final_obs_flat, None)
    return next_state, make_step_out(next_obs_flat, reward_flat, term_flat, trunc_flat, info=info)


def _make_flat_team_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int,
    batch_size: int | None,
    rules: ObjectiveRules | None,
    max_ticks: int | None,
    auto_reset: bool,
    npc_policy: NpcPolicyFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = None,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a parameter-shared full-team attacking-side flat-action environment.

    Exposes all ``N_att = A // 2`` attacking-team slots as ``B * N_att`` policy lanes so
    standard single-agent PPO trains one shared policy across the entire attacking team
    while ``npc_policy`` drives defending-team slots only.
    """
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    num_agents = config.caps.agents
    n_att = num_agents // 2
    if n_att < 1:
        raise ValueError(f"control_full_team requires num_agents >= 2, got {num_agents}")

    resolved_batch = _resolve_batch_size(tables, batch_size)
    policy_batch = resolved_batch * n_att
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    step_obs_dim = obs_dim(config.caps) + (GEAR_OBS_DIM if gear_toggles else 0)
    step_action_dim = FLAT_ACTION_DIM + (GEAR_TOGGLE_DIM if gear_toggles else 0)

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(step_action_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=policy_batch,
        num_agents=1,
        max_episode_steps=max(1, math.ceil(resolved_max_ticks / decision_stride)),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def _extract_team_obs(full_obs: jax.Array, state: SimState) -> jax.Array:
        att_obs = full_obs[:, :n_att, :]
        return att_obs if not gear_toggles else jnp.concatenate([att_obs, _build_team_gear_obs(state, n_att)], axis=-1)

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        state, full_obs = sim_reset(key, params, config, batch_size=resolved_batch, rules=active_rules)
        obs_dirty = False
        if randomize_stage and active_rules.num_stages > 1:
            k_stage = jax.random.fold_in(key, 7)
            state = randomize_episode_stage(k_stage, state, params, active_rules, config=config)
            obs_dirty = True
        if randomize_round_clock:
            k_clock = jax.random.fold_in(key, 8)
            state = randomize_episode_round_clock(k_clock, state, active_rules, max_ticks=resolved_max_ticks)
            obs_dirty = True
        if obs_dirty:
            full_obs = _build_obs(state, config, max_ticks=resolved_max_ticks, tables=params)
        if gear_toggles:
            state = state._replace(gear=init_gear_state(resolved_batch, config.caps))
        return state, _extract_team_obs(full_obs, state).reshape((policy_batch, step_obs_dim))

    def step_fn(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        scan_key, reset_key = jax.random.split(key) if auto_reset else (key, key)
        valid_mask = (state.agents.active_mask[:, :n_att] & state.agents.alive[:, :n_att]).reshape((policy_batch,))
        ctrl_action = _decode_team_step_action(
            action,
            resolved_batch=resolved_batch,
            n_att=n_att,
            num_agents=num_agents,
            step_action_dim=step_action_dim,
            enable_gear_toggles=gear_toggles,
        )
        if state.gear is None and not gear_toggles:
            ctrl_action = ctrl_action._replace(gear_toggles=None)
        init_carry = _init_team_stride_carry(
            state,
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )

        def _body(carry: _StrideCarry, tick_key: PRNGKey) -> tuple[_StrideCarry, None]:
            att_mask = carry.state.agents.active_mask & (
                carry.state.agents.team == jnp.int8(active_rules.attacking_team)
            )
            step_key, tick_action = _resolve_tick_action(
                tick_key,
                carry.state,
                ctrl_action,
                params,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=0,
                controlled_mask=att_mask,
                npc_policy=npc_policy,
                throw_policy=throw_policy,
            )
            stepped_state, out = sim_step(
                step_key, carry.state, tick_action, params, config, rules=active_rules, max_ticks=resolved_max_ticks
            )
            was_done = carry.done
            active = ~was_done
            step_obs = _extract_team_obs(out.obs, stepped_state)
            step_reward = out.reward[:, :n_att].astype(jnp.float32)
            if reward_shaping is not None:
                step_reward = (
                    step_reward
                    + compute_dense_step_shaping_per_agent(
                        carry.state,
                        stepped_state,
                        out.info,
                        attacking_team=active_rules.attacking_team,
                        shaping=reward_shaping,
                    )[:, :n_att]
                )
            next_carry = _StrideCarry(
                state=_select_lane_mask(was_done, carry.state, stepped_state),
                final_obs=jnp.where(was_done[:, None, None], carry.final_obs, step_obs),
                reward=jnp.where(was_done[:, None], carry.reward, carry.reward + step_reward),
                terminated=jnp.where(was_done, carry.terminated, out.terminated),
                truncated=jnp.where(was_done, carry.truncated, out.truncated),
                done=jnp.logical_or(was_done, jnp.logical_or(out.terminated, out.truncated)),
                stage_captured=carry.stage_captured | (active & out.info["stage_captured"]),
                kills=jnp.where(active[:, None], carry.kills + out.info["kills"], carry.kills),
                team_kills=jnp.where(active[:, None], carry.team_kills + out.info["team_kills"], carry.team_kills),
                deaths=jnp.where(active[:, None], carry.deaths + out.info["deaths"], carry.deaths),
                damage_dealt=jnp.where(
                    active[:, None], carry.damage_dealt + out.info["damage_dealt"], carry.damage_dealt
                ),
                team_damage=jnp.where(active[:, None], carry.team_damage + out.info["team_damage"], carry.team_damage),
                blast_damage=jnp.where(
                    active[:, None], carry.blast_damage + out.info["blast_damage"], carry.blast_damage
                ),
                cache_damage=jnp.where(active, carry.cache_damage + out.info["cache_damage"], carry.cache_damage),
            )
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, jax.random.split(scan_key, decision_stride))
        return _finalize_team_step_out(
            final_carry,
            final_carry.state,
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            valid_mask=valid_mask,
            auto_reset=auto_reset,
            reset_key=reset_key,
            reset_fn=reset_fn,
            params=params,
        )

    return spec, reset_fn, step_fn


def make_level1_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int = 6,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    control_full_team: bool = False,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a multi-tick (default 6-tick stride, 0.6 s at dt=0.1 s) flat-action environment with inner ``lax.scan``."""
    resolved_npc = _resolve_level1_npc_policy(npc_policy, opponent_mix, opponent_mix_weights)
    if control_full_team:
        return _make_flat_team_env(
            tables,
            config,
            decision_stride=decision_stride,
            batch_size=batch_size,
            rules=rules,
            max_ticks=max_ticks,
            auto_reset=auto_reset,
            npc_policy=resolved_npc,
            throw_policy=throw_policy,
            gear_toggles=gear_toggles,
            reward_shaping=reward_shaping,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
        )
    return _make_flat_env(
        tables,
        config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=resolved_npc,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
    )


def make_level2_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int = 10,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    partial_control: bool = False,
    controlled_mask: jax.Array | None = None,
    controlled_mask_fn: ControlledMaskFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a multi-tick (default 10 ticks, 1.0 s at dt=0.1 s) flat-action environment with inner ``lax.scan``."""
    return _make_flat_env(
        tables,
        config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        partial_control=partial_control,
        controlled_mask=controlled_mask,
        controlled_mask_fn=controlled_mask_fn,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
    )


def make_level0_env_from_map_spec(
    spec: MapSpec,
    *,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    pickup_order_prob: float = 0.0,
    pickup_grenade_prob: float = DEFAULT_PICKUP_GRENADE_PROB,
    pickup_spawn_radius: float = DEFAULT_PICKUP_SPAWN_RADIUS,
    pickup_reward: float = DEFAULT_PICKUP_REWARD,
    gear_toggles: bool = False,
    include_l1_directive: bool = False,
    directive_renew_ticks: int = 0,
    randomize_round_clock: bool = False,
) -> tuple[EnvSpec, ResetFn[Any, jax.Array, SimStaticTables], StepFn[Any, jax.Array, SimStaticTables]]:
    """Build a level-0 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level0_env(
        spec.tables,
        replace(spec.config, enable_gear_toggles=True),
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        pickup_order_prob=pickup_order_prob,
        pickup_grenade_prob=pickup_grenade_prob,
        pickup_spawn_radius=pickup_spawn_radius,
        pickup_reward=pickup_reward,
        gear_toggles=gear_toggles,
        include_l1_directive=include_l1_directive,
        directive_renew_ticks=directive_renew_ticks,
        randomize_round_clock=randomize_round_clock,
    )


def make_level1_env_from_map_spec(
    spec: MapSpec,
    *,
    decision_stride: int = 6,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    control_full_team: bool = False,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a level-1 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level1_env(
        spec.tables,
        replace(spec.config, enable_gear_toggles=True),
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        opponent_mix=opponent_mix,
        opponent_mix_weights=opponent_mix_weights,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        reward_shaping=reward_shaping,
        control_full_team=control_full_team,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
    )


def make_level2_env_from_map_spec(
    spec: MapSpec,
    *,
    decision_stride: int = 10,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
    partial_control: bool = False,
    controlled_mask: jax.Array | None = None,
    controlled_mask_fn: ControlledMaskFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    gear_toggles: bool = False,
    min_defenders: int | None = None,
    max_defenders: int | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
    randomize_stage: bool = False,
    randomize_round_clock: bool = False,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a level-2 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level2_env(
        spec.tables,
        replace(spec.config, enable_gear_toggles=True),
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
        partial_control=partial_control,
        controlled_mask=controlled_mask,
        controlled_mask_fn=controlled_mask_fn,
        throw_policy=throw_policy,
        gear_toggles=gear_toggles,
        min_defenders=min_defenders,
        max_defenders=max_defenders,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
    )


__all__ = [
    "COMMANDER_ENEMY_SUMMARY_DIM",
    "COMMANDER_GLOBAL_DIM",
    "COMMANDER_TEAMMATE_STRIDE",
    "DEFAULT_DENSE_SHAPING",
    "DEFAULT_PICKUP_GRENADE_PROB",
    "DEFAULT_PICKUP_REWARD",
    "DEFAULT_PICKUP_SPAWN_RADIUS",
    "FLAT_ACTION_DIM",
    "GEAR_OBS_DIM",
    "GEAR_TOGGLE_DIM",
    "MAX_PITCH_DELTA_DEG",
    "MAX_YAW_DELTA_DEG",
    "PICKUP_ACTION_DIM",
    "PICKUP_ORDER_OBS_DIM",
    "TEAMMATE_OBS_STRIDE",
    "ControlledMaskFn",
    "DenseRewardShaping",
    "NpcPolicyFn",
    "ThrowPolicyFn",
    "commander_obs_dim",
    "compute_dense_step_shaping",
    "compute_dense_step_shaping_per_agent",
    "decode_flat_action",
    "decode_per_agent_flat_actions",
    "extract_commander_obs",
    "gear_toggle_obs_dim",
    "make_level0_env",
    "make_level0_env_from_map_spec",
    "make_level1_env",
    "make_level1_env_from_map_spec",
    "make_level2_env",
    "make_level2_env_from_map_spec",
    "partial_control_obs_dim",
    "pickup_order_obs_dim",
]
