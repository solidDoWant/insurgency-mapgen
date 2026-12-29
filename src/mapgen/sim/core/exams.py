"""Pure-JAX hold-out exam evaluator and engagement-distance combat reset helper.

Provides two standalone utilities over the unified GPU simulator core with zero legacy
simulator imports, zero nested ``jax.jit`` calls, zero ``while_loop`` or ``lax.cond``
primitives, strictly 32-bit or narrower numeric dtypes, and zero host callbacks inside
compiled rollouts:

- :func:`evaluate_policy_on_map` and :func:`run_core_exam`: batched ``jax.lax.scan``
  rollouts comparing a saved core policy (single-level or hierarchical L1+L0) against
  the scripted benchmark and an untrained uniform-random baseline, reporting per-episode
  win rate, mean reward, kills, deaths, lives ratio, objectives captured, damage dealt,
  and writing dashboard-compatible ``exams.json`` entries.
- :func:`make_l0_combat_env_from_map_spec`: pure-JAX L0 environment wrapper that spawns
  active enemies on valid walkable nav areas within ``engagement_range`` of the controlled
  agent on reset (using ``tables.area_centers`` and ``tables.walk_dist``) and provides
  optional dense-to-sparse combat reward shaping.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import functools
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.adapters import (
    _TERNARY_THRESHOLD,
    _THROW_THRESHOLD,
    FLAT_ACTION_DIM,
    MAX_PITCH_DELTA_DEG,
    MAX_YAW_DELTA_DEG,
    NpcPolicyFn,
    _finalize_step_info,
    _merge_controlled_action,
    _resolve_tick_action,
    _validate_controlled_agent,
    decode_flat_action,
    extract_commander_obs,
)
from mapgen.sim.core.ballistics import (
    RELOAD_NONE,
    BallisticsTables,
    CombatAction,
    agent_eye_heights,
    default_ballistics_tables,
    stance_chest_heights,
)
from mapgen.sim.core.checkpoint import LoadedCorePolicy, load_core_policy
from mapgen.sim.core.explosives import ORD_FRAG, ORD_NONE, OrdnanceAction
from mapgen.sim.core.hierarchy import (
    L1_ACTION_DIM,
    L1Directive,
    _align_lower_obs,
    decode_l1_directive,
    empty_l1_directive,
    project_l1_directive_obs,
)
from mapgen.sim.core.map_bridge import MapSpec
from mapgen.sim.core.movement import (
    CRAWL_LOWER_SECONDS,
    CROUCH_EYE_HEIGHT,
    MAX_PRONE_ENTER_PITCH,
    MAX_VIEW_PITCH,
    PRONE_EYE_HEIGHT,
    STAND_EYE_HEIGHT,
    WEAPON_RAISE_SECONDS,
    MoveAction,
    _sample_hullfield_floor,
    wrap_yaw,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import scripted_sim_action
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    MAX_SPARE_MAGS,
    NO_INDEX,
    OUTCOME_ATTACK_WIN,
    OUTCOME_ONGOING,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    TEAM_NONE,
    AgentState,
    SimConfig,
    SimState,
    SimStaticTables,
    init_spare_mags,
    valid_mask,
)
from mapgen.sim.core.step import (
    SimAction,
    _build_obs,
    _resolve_batch_size,
    idle_sim_action,
    obs_dim,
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
from mapgen.sim.hullfield import CELL, HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.jaxsuppression import HOLD_SECONDS, MAX_LEVEL
from mapgen.sim.limits import MAX_CROUCH_SPEED, MAX_SPEED
from mapgen.sim.movement import PRONE_SPEED
from mapgen.sim.rl_dist import tanh_gaussian_mode
from mapgen.sim.rl_norm import RunningStats, normalize_obs
from mapgen.sim.rl_rnn import GRUCellBlock
from mapgen.sim.rl_trainer_core import ActorCriticParams

type ExamMode = Literal["policy", "scripted", "random", "idle"]

_VALID_EXAM_MODES: Final[frozenset[str]] = frozenset({"policy", "scripted", "random", "idle"})
_LIVES_RATIO_EPS: Final[float] = 1e-6
_ELO_BASE: Final[float] = 1000.0
_ELO_SCALE: Final[float] = 400.0
_ELO_PROB_CLIP: Final[float] = 0.01
_DEFAULT_LEVEL1_STRIDE: Final[int] = 6
_COMBAT_RECT_MARGIN: Final[float] = 16.0
_COMBAT_MIN_DIST_XY: Final[float] = 1e-3
_EXTREME_PITCH_DEG: Final[float] = 60.0
_OFF_AXIS_MAX_PITCH_DEG: Final[float] = 85.0
_PITCH_STOP_DEG: Final[float] = 85.0
_AIM_VISIBLE_MIN_SECONDS: Final[float] = 1.0
_LONG_RANGE_MIN_DIST: Final[float] = 900.0
_LONG_RANGE_MAX_DIST: Final[float] = 1600.0
_LOW_AMMO_MAX_ROUNDS: Final[int] = 4
_DEFAULT_ENGAGEMENT_RANGE: Final[tuple[float, float]] = (200.0, 1600.0)
_DEFAULT_LONG_RANGE_PROB: Final[float] = 0.30
_DEFAULT_LOW_AMMO_PROB: Final[float] = 0.25
_STUCK_WALK_CMD_THRESHOLD: Final[float] = 0.25
_STUCK_WALK_SPEED_FRAC: Final[float] = 0.25
_STUCK_WALK_BASE_SPEED: Final[float] = 145.0
_STUCK_WALK_MIN_SPEED: Final[float] = 20.0
_DRY_FIRE_PENALTY: Final[float] = -0.002
_EMPTY_RELOAD_COMPLETE_BONUS: Final[float] = 0.05
DEFAULT_EXAM_MAX_TICKS: Final[int] = 1800


@dataclass(frozen=True, slots=True)
class CoreExamConfig:
    """Configuration for hold-out exam rollouts and pass thresholds."""

    episodes_per_map: int = 32
    max_ticks: int = DEFAULT_EXAM_MAX_TICKS
    seed: int = 42
    pass_win_margin: float = 0.05
    pass_reward_margin: float = 0.01
    min_kill_margin: float = 0.25
    min_objective_margin: float = 0.05

    def __post_init__(self) -> None:
        if self.episodes_per_map < 1:
            raise ValueError(f"episodes_per_map must be >= 1, got {self.episodes_per_map}")
        if self.max_ticks < 1:
            raise ValueError(f"max_ticks must be >= 1, got {self.max_ticks}")
        if self.pass_win_margin < 0.0:
            raise ValueError(f"pass_win_margin must be >= 0.0, got {self.pass_win_margin}")
        if self.pass_reward_margin < 0.0:
            raise ValueError(f"pass_reward_margin must be >= 0.0, got {self.pass_reward_margin}")
        if self.min_kill_margin < 0.0 or not math.isfinite(self.min_kill_margin):
            raise ValueError(f"min_kill_margin must be finite and >= 0.0, got {self.min_kill_margin}")
        if self.min_objective_margin < 0.0 or not math.isfinite(self.min_objective_margin):
            raise ValueError(f"min_objective_margin must be finite and >= 0.0, got {self.min_objective_margin}")


DEFAULT_EXAM_CONFIG: Final = CoreExamConfig()


@dataclass(frozen=True, slots=True)
class CoreExamMetrics:
    """Aggregated episode metrics returned by hold-out exam evaluation."""

    win_rate: float
    mean_reward: float
    kills_per_episode: float
    deaths_per_episode: float
    lives_ratio: float
    objectives_per_round: float
    damage_dealt_per_episode: float
    episodes: int
    extreme_pitch_frac: float = 0.0
    no_vis_extreme_pitch_frac: float = 0.0
    aim_yaw_error_deg: float = 0.0
    aim_pitch_error_deg: float = 0.0
    empty_mag_reload_frac: float = 0.0
    team_kills_per_episode: float = 0.0
    stuck_walk_frac: float = 0.0
    directive_progress_u: float = 0.0


@dataclass(frozen=True, slots=True)
class EarlyStopConfig:
    """Configuration for exam-gated early stopping across multi-pass training loops."""

    patience_exams: int = 2
    min_reward_delta: float = 0.01
    stop_on_pass_and_plateau: bool = True
    min_steps: int = 0
    min_win_rate_delta: float = 0.0

    def __post_init__(self) -> None:
        if self.patience_exams < 1:
            raise ValueError(f"patience_exams must be >= 1, got {self.patience_exams}")
        if self.min_reward_delta < 0.0 or not math.isfinite(self.min_reward_delta):
            raise ValueError(f"min_reward_delta must be finite and >= 0.0, got {self.min_reward_delta}")
        if self.min_steps < 0:
            raise ValueError(f"min_steps must be >= 0, got {self.min_steps}")
        if self.min_win_rate_delta < 0.0 or not math.isfinite(self.min_win_rate_delta):
            raise ValueError(f"min_win_rate_delta must be finite and >= 0.0, got {self.min_win_rate_delta}")


DEFAULT_EARLY_STOP_CONFIG: Final = EarlyStopConfig()


@dataclass(frozen=True, slots=True)
class EarlyStopDecision:
    """Structured outcome returned after evaluating one hold-out exam."""

    should_stop: bool
    reason: str
    exams_seen: int
    stale_exams: int
    passed: bool
    best_mean_reward: float
    best_win_rate: float
    step: int


class EarlyStopTracker:
    """Stateful exam-gated early-stopping tracker for multi-pass training loops.

    Tracks the best hold-out exam ``mean_reward`` (and optional ``win_rate``) across
    consecutive exams. When ``stop_on_pass_and_plateau=True``, training stops once the
    latest exam passes AND ``patience_exams`` consecutive exams fail to improve by at
    least ``min_reward_delta`` (after reaching ``min_steps``). When
    ``stop_on_pass_and_plateau=False``, training stops after ``patience_exams``
    consecutive non-improving exams regardless of pass status (after ``min_steps``).
    """

    def __init__(self, config: EarlyStopConfig | None = None) -> None:
        self._config: EarlyStopConfig = DEFAULT_EARLY_STOP_CONFIG if config is None else config
        self._exams_seen: int = 0
        self._stale_exams: int = 0
        self._best_mean_reward: float = -math.inf
        self._best_win_rate: float = -math.inf
        self._last_decision: EarlyStopDecision | None = None

    @property
    def config(self) -> EarlyStopConfig:
        """Return the immutable :class:`EarlyStopConfig` governing this tracker."""
        return self._config

    @property
    def exams_seen(self) -> int:
        """Return the number of hold-out exams recorded so far."""
        return self._exams_seen

    @property
    def stale_exams(self) -> int:
        """Return the count of consecutive exams without sufficient improvement."""
        return self._stale_exams

    @property
    def best_mean_reward(self) -> float:
        """Return the best ``mean_reward`` observed so far (``-inf`` before the first exam)."""
        return self._best_mean_reward

    @property
    def best_win_rate(self) -> float:
        """Return the best ``win_rate`` observed so far (``-inf`` before the first exam)."""
        return self._best_win_rate

    @property
    def last_decision(self) -> EarlyStopDecision | None:
        """Return the most recent :class:`EarlyStopDecision`, or ``None`` if no exam recorded."""
        return self._last_decision

    @property
    def should_stop(self) -> bool:
        """Return ``True`` if the most recent exam triggered early stopping."""
        return False if self._last_decision is None else self._last_decision.should_stop

    def reset(self) -> None:
        """Clear all accumulated exam state."""
        self._exams_seen = 0
        self._stale_exams = 0
        self._best_mean_reward = -math.inf
        self._best_win_rate = -math.inf
        self._last_decision = None

    def _is_improved(self, mean_reward: float, win_rate: float) -> bool:
        if self._exams_seen == 1:
            return True
        reward_improved = (
            mean_reward > self._best_mean_reward
            if self._config.min_reward_delta == 0.0
            else (mean_reward - self._best_mean_reward) >= self._config.min_reward_delta
        )
        win_rate_improved = (
            self._config.min_win_rate_delta > 0.0
            and (win_rate - self._best_win_rate) >= self._config.min_win_rate_delta
        )
        return reward_improved or win_rate_improved

    def record(
        self,
        *,
        passed: bool,
        mean_reward: float,
        win_rate: float = 0.0,
        step: int = 0,
    ) -> EarlyStopDecision:
        """Record one exam result and return the resulting :class:`EarlyStopDecision`."""
        if step < 0:
            raise ValueError(f"step must be >= 0, got {step}")
        reward_f = float(mean_reward)
        win_f = float(win_rate)
        passed_b = bool(passed)

        self._exams_seen += 1
        if self._is_improved(reward_f, win_f):
            self._best_mean_reward = max(self._best_mean_reward, reward_f)
            self._best_win_rate = max(self._best_win_rate, win_f)
            self._stale_exams = 0
        else:
            self._best_win_rate = max(self._best_win_rate, win_f)
            self._stale_exams += 1

        plateaued = self._stale_exams >= self._config.patience_exams
        if step < self._config.min_steps:
            should_stop = False
            reason = "below_min_steps"
        elif self._config.stop_on_pass_and_plateau:
            if passed_b and plateaued:
                should_stop = True
                reason = "passed_and_plateaued"
            elif passed_b:
                should_stop = False
                reason = "passed_improving" if self._stale_exams == 0 else "passed_waiting_patience"
            else:
                should_stop = False
                reason = "not_passed"
        elif plateaued:
            should_stop = True
            reason = "plateaued"
        else:
            should_stop = False
            reason = "improving" if self._stale_exams == 0 else "waiting_patience"

        decision = EarlyStopDecision(
            should_stop=should_stop,
            reason=reason,
            exams_seen=self._exams_seen,
            stale_exams=self._stale_exams,
            passed=passed_b,
            best_mean_reward=self._best_mean_reward,
            best_win_rate=self._best_win_rate,
            step=int(step),
        )
        self._last_decision = decision
        return decision

    def record_exam(self, exam_entry: Mapping[str, Any], *, step: int = 0) -> EarlyStopDecision:
        """Record an exam result dict returned by :func:`run_core_exam`."""
        scores = exam_entry.get("scores", {})
        if not isinstance(scores, Mapping):
            raise ValueError("exam_entry['scores'] must be a mapping")
        return self.record(
            passed=bool(exam_entry.get("passed", False)),
            mean_reward=float(scores.get("mean_reward", 0.0)),
            win_rate=float(scores.get("win_rate", 0.0)),
            step=step,
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of tracker state."""
        return {
            "exams_seen": self._exams_seen,
            "stale_exams": self._stale_exams,
            "best_mean_reward": None if not math.isfinite(self._best_mean_reward) else self._best_mean_reward,
            "best_win_rate": None if not math.isfinite(self._best_win_rate) else self._best_win_rate,
            "should_stop": self.should_stop,
            "reason": None if self._last_decision is None else self._last_decision.reason,
        }


@dataclass(frozen=True, slots=True)
class _PolicyStaticMeta:
    """Hashable non-array policy metadata passed as static args to the compiled rollout."""

    obs_dim: int
    action_dim: int
    hidden_dim: int
    use_obs_norm: bool
    obs_clip: float
    action_dist: str
    level: str
    decision_stride: int


class _ExamCarry(NamedTuple):
    """Pure-JAX ``jax.lax.scan`` carry for a batched hold-out exam rollout."""

    state: SimState
    policy_hidden: jax.Array  # float32[B, H_pol] or float32[B, A, H_pol]
    lower_hidden: jax.Array  # float32[B, H_low] or float32[B, A, H_low]
    last_policy_action: jax.Array  # float32[B, D_pol] or float32[B, A, D_pol]
    active_directive: L1Directive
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
    visible_enemy_streak: jax.Array  # int32[B, A]
    aim_yaw_error_sum: jax.Array  # float32[B]
    aim_pitch_error_sum: jax.Array  # float32[B]
    aim_visible_ticks: jax.Array  # float32[B]
    empty_mag_reload_ticks: jax.Array  # float32[B]
    empty_mag_ticks: jax.Array  # float32[B]
    stuck_walk_ticks: jax.Array  # float32[B]
    walk_cmd_ticks: jax.Array  # float32[B]


class _ExamBatchOut(NamedTuple):
    """Per-lane raw float32 vectors produced by one compiled exam rollout."""

    won: jax.Array  # float32[B]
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
    aim_yaw_error_sum: jax.Array  # float32[B]
    aim_pitch_error_sum: jax.Array  # float32[B]
    aim_visible_ticks: jax.Array  # float32[B]
    empty_mag_reload_ticks: jax.Array  # float32[B]
    empty_mag_ticks: jax.Array  # float32[B]
    stuck_walk_ticks: jax.Array | None = None  # float32[B]
    walk_cmd_ticks: jax.Array | None = None  # float32[B]
    directive_progress_u: jax.Array | None = None  # float32[B]


def _fixed_objective_l1_directive(state: SimState, tables: SimStaticTables) -> L1Directive:
    """Build a world-anchored :class:`L1Directive` pointing every agent at the active objective."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    pos_xy = agents.pos[..., :2].astype(jnp.float32)
    if tables.objective_zones is None:
        target_xy = pos_xy
    else:
        zones = tables.objective_zones
        if zones.ndim == 3:
            safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[1]) - 1)
            obj_xy_b = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :2].astype(jnp.float32)
        else:
            safe_stage = jnp.clip(state.objectives.stage.astype(jnp.int32), 0, int(zones.shape[0]) - 1)
            obj_xy_b = zones[safe_stage, :2].astype(jnp.float32)
        target_xy = jnp.broadcast_to(obj_xy_b[:, None, :], (batch_size, num_agents, 2))
    diff = target_xy - pos_xy
    watch_yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(diff[..., 1], diff[..., 0]))).astype(jnp.float32)
    shape = (batch_size, num_agents)
    return L1Directive(
        has_directive=jnp.ones(shape, dtype=jnp.bool_),
        target_xy=target_xy.astype(jnp.float32),
        watch_yaw=watch_yaw,
        urgency=jnp.ones(shape, dtype=jnp.float32),
        utility_intent=jnp.zeros(shape, dtype=jnp.bool_),
    )


def _mean_objective_dist_xy(state: SimState, tables: SimStaticTables, ctrl_mask: jax.Array) -> jax.Array:
    """Return per-lane mean XY distance from controlled agents to the active objective."""
    obj_dir = _fixed_objective_l1_directive(state, tables)
    pos_xy = state.agents.pos[..., :2].astype(jnp.float32)
    diff = obj_dir.target_xy - pos_xy
    dist = jnp.hypot(diff[..., 0], diff[..., 1])
    mask_f = ctrl_mask.astype(jnp.float32)
    return jnp.sum(dist * mask_f, axis=-1) / jnp.maximum(jnp.sum(mask_f, axis=-1), jnp.float32(1.0))


def _tick_stuck_walk_counts(
    next_state: SimState,
    action: SimAction,
    *,
    alive_ctrl: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(stuck_walk_ticks[B], walk_cmd_ticks[B])`` for alive controlled agents."""
    cmd_speed = jnp.hypot(action.move.move_xy[..., 0], action.move.move_xy[..., 1])
    actual_speed = jnp.hypot(next_state.agents.vel[..., 0], next_state.agents.vel[..., 1])
    ordered_speed = jnp.minimum(cmd_speed, jnp.float32(1.0)) * jnp.float32(_STUCK_WALK_BASE_SPEED)
    stuck_limit = jnp.maximum(
        ordered_speed * jnp.float32(_STUCK_WALK_SPEED_FRAC),
        jnp.float32(_STUCK_WALK_MIN_SPEED),
    )
    walk_cmd = alive_ctrl & (cmd_speed > jnp.float32(_STUCK_WALK_CMD_THRESHOLD))
    stuck_walk = walk_cmd & (actual_speed < stuck_limit)
    return (
        jnp.sum(stuck_walk.astype(jnp.float32), axis=-1),
        jnp.sum(walk_cmd.astype(jnp.float32), axis=-1),
    )


def _empty_reload_and_dry_fire_shaping(
    prev_state: SimState,
    next_state: SimState,
    action: jax.Array,
    *,
    controlled_agent: int,
) -> jax.Array:
    """Reward completing an empty-clip reload and lightly penalize dry-firing an empty weapon."""
    prev_w = prev_state.agents.weapon
    next_w = next_state.agents.weapon
    alive = prev_state.agents.alive[:, controlled_agent] & next_state.agents.alive[:, controlled_agent]
    prev_clip = prev_w.ammo_in_clip[:, controlled_agent]
    next_clip = next_w.ammo_in_clip[:, controlled_agent]
    same_slot = prev_w.slot[:, controlled_agent] == next_w.slot[:, controlled_agent]
    has_spare = (jnp.max(prev_w.spare_mags[:, controlled_agent, :], axis=-1) > jnp.int16(0)) | (
        prev_w.ammo_reserve[:, controlled_agent] > jnp.int16(0)
    )
    dry_fire = (
        alive
        & (prev_clip <= jnp.int16(0))
        & has_spare
        & (prev_w.reload_kind[:, controlled_agent] == jnp.int8(RELOAD_NONE))
        & (jnp.asarray(action, dtype=jnp.float32)[:, 9] > jnp.float32(0.0))
    )
    reload_done = alive & same_slot & (prev_clip <= jnp.int16(0)) & (next_clip > jnp.int16(0))
    return (
        jnp.where(dry_fire, jnp.float32(_DRY_FIRE_PENALTY), jnp.float32(0.0))
        + jnp.where(reload_done, jnp.float32(_EMPTY_RELOAD_COMPLETE_BONUS), jnp.float32(0.0))
    ).astype(jnp.float32)


def _nearest_visible_enemy_errors(state: SimState) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(sees_enemy[B, A], abs_yaw_err_deg[B, A], abs_pitch_err_deg[B, A])`` toward nearest visible enemy."""
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    enemy_pair = (
        state.perception.sight_matrix
        & (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
        & agents.alive[:, None, :]
    )
    diff_aa = agents.pos[:, None, :, :] - agents.pos[:, :, None, :]
    d2_aa = jnp.sum(diff_aa * diff_aa, axis=-1)
    nearest_idx = jnp.argmin(jnp.where(enemy_pair, d2_aa, jnp.float32(jnp.inf)), axis=-1).astype(jnp.int32)
    sees_enemy = jnp.any(enemy_pair, axis=-1)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    target_pos = agents.pos[b_idx, nearest_idx, :]
    target_stance = agents.stance[b_idx, nearest_idx]
    shooter_eye_z = agents.pos[..., 2] + agent_eye_heights(agents)
    target_chest_z = target_pos[..., 2] + stance_chest_heights(target_stance)
    to_enemy_xy = target_pos[..., :2] - agents.pos[..., :2]
    to_enemy_z = target_chest_z - shooter_eye_z
    dist_xy = jnp.maximum(jnp.hypot(to_enemy_xy[..., 0], to_enemy_xy[..., 1]), jnp.float32(_COMBAT_MIN_DIST_XY))
    target_yaw = jnp.rad2deg(jnp.arctan2(to_enemy_xy[..., 1], to_enemy_xy[..., 0]))
    target_pitch = jnp.clip(jnp.rad2deg(jnp.arctan2(to_enemy_z, dist_xy)), jnp.float32(-89.0), jnp.float32(89.0))
    abs_yaw_err = jnp.abs(wrap_yaw(agents.yaw.astype(jnp.float32) - target_yaw)).astype(jnp.float32)
    abs_pitch_err = jnp.abs(agents.pitch.astype(jnp.float32) - target_pitch).astype(jnp.float32)
    return sees_enemy, abs_yaw_err, abs_pitch_err


def _empty_mag_reload_flags(
    prev_state: SimState,
    action: SimAction,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(needs_empty_reload[B, A], ordered_empty_reload[B, A])`` for alive agents with empty clip."""
    w = prev_state.agents.weapon
    has_spare = (jnp.max(w.spare_mags, axis=-1) > jnp.int16(0)) | (w.ammo_reserve > jnp.int16(0))
    needs_reload = (
        prev_state.agents.active_mask
        & prev_state.agents.alive
        & (w.weapon_id >= jnp.int32(0))
        & (w.ammo_in_clip <= jnp.int16(0))
        & has_spare
        & (w.reload_kind == jnp.int8(RELOAD_NONE))
    )
    ordered_reload = needs_reload & action.combat.reload.astype(jnp.bool_)
    return needs_reload, ordered_reload


def _tick_aim_and_reload_diagnostics(
    prev_state: SimState,
    next_state: SimState,
    action: SimAction,
    prev_streak: jax.Array,
    *,
    active_ctrl: jax.Array,
    alive_ctrl: jax.Array,
    min_visible_ticks: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute per-agent streak update and per-lane aim, no-vis pitch, and empty-mag diagnostic increments."""
    sees_enemy, abs_yaw_err, abs_pitch_err = _nearest_visible_enemy_errors(next_state)
    no_vis_alive = alive_ctrl & (~sees_enemy)
    no_vis_extreme = no_vis_alive & (jnp.abs(next_state.agents.pitch) > jnp.float32(_EXTREME_PITCH_DEG))
    tick_no_vis_extreme = jnp.sum(no_vis_extreme.astype(jnp.float32), axis=-1)
    tick_no_vis_alive = jnp.sum(no_vis_alive.astype(jnp.float32), axis=-1)
    next_streak = jnp.where(alive_ctrl & sees_enemy, prev_streak + jnp.int32(1), jnp.int32(0))
    aim_eligible = alive_ctrl & sees_enemy & (next_streak >= jnp.int32(min_visible_ticks))
    tick_aim_yaw = jnp.sum(jnp.where(aim_eligible, abs_yaw_err, jnp.float32(0.0)), axis=-1)
    tick_aim_pitch = jnp.sum(jnp.where(aim_eligible, abs_pitch_err, jnp.float32(0.0)), axis=-1)
    tick_aim_vis = jnp.sum(aim_eligible.astype(jnp.float32), axis=-1)
    needs_empty_reload, ordered_empty_reload = _empty_mag_reload_flags(prev_state, action)
    tick_empty = jnp.sum((active_ctrl & needs_empty_reload).astype(jnp.float32), axis=-1)
    tick_empty_rel = jnp.sum((active_ctrl & ordered_empty_reload).astype(jnp.float32), axis=-1)
    return (
        next_streak,
        tick_aim_yaw,
        tick_aim_pitch,
        tick_aim_vis,
        tick_empty_rel,
        tick_empty,
        tick_no_vis_extreme,
        tick_no_vis_alive,
    )


def _metrics_from_batch_out(batch_out: _ExamBatchOut, episodes: int) -> CoreExamMetrics:
    """Transfer raw per-lane rollout vectors to host and summarize into :class:`CoreExamMetrics`."""
    won_np = np.asarray(jax.device_get(batch_out.won), dtype=np.float32)
    rew_np = np.asarray(jax.device_get(batch_out.total_reward), dtype=np.float32)
    kills_np = np.asarray(jax.device_get(batch_out.kills), dtype=np.float32)
    team_kills_np = np.asarray(jax.device_get(batch_out.team_kills), dtype=np.float32)
    deaths_np = np.asarray(jax.device_get(batch_out.deaths), dtype=np.float32)
    obj_np = np.asarray(jax.device_get(batch_out.objectives), dtype=np.float32)
    dmg_np = np.asarray(jax.device_get(batch_out.damage_dealt), dtype=np.float32)
    extreme_np = np.asarray(jax.device_get(batch_out.extreme_pitch_ticks), dtype=np.float32)
    alive_np = np.asarray(jax.device_get(batch_out.alive_ticks), dtype=np.float32)
    no_vis_extreme_np = np.asarray(jax.device_get(batch_out.no_vis_extreme_pitch_ticks), dtype=np.float32)
    no_vis_alive_np = np.asarray(jax.device_get(batch_out.no_vis_alive_ticks), dtype=np.float32)
    aim_yaw_np = np.asarray(jax.device_get(batch_out.aim_yaw_error_sum), dtype=np.float32)
    aim_pitch_np = np.asarray(jax.device_get(batch_out.aim_pitch_error_sum), dtype=np.float32)
    aim_vis_np = np.asarray(jax.device_get(batch_out.aim_visible_ticks), dtype=np.float32)
    empty_rel_np = np.asarray(jax.device_get(batch_out.empty_mag_reload_ticks), dtype=np.float32)
    empty_np = np.asarray(jax.device_get(batch_out.empty_mag_ticks), dtype=np.float32)

    kills_ep = float(np.mean(kills_np))
    deaths_ep = float(np.mean(deaths_np))
    lives_ratio = kills_ep / max(deaths_ep, _LIVES_RATIO_EPS)
    total_alive = float(np.sum(alive_np))
    extreme_pitch_frac = float(np.sum(extreme_np)) / total_alive if total_alive > 0.0 else 0.0
    total_no_vis_alive = float(np.sum(no_vis_alive_np))
    no_vis_extreme_pitch_frac = (
        float(np.sum(no_vis_extreme_np)) / total_no_vis_alive if total_no_vis_alive > 0.0 else 0.0
    )
    total_aim_vis = float(np.sum(aim_vis_np))
    aim_yaw_error_deg = float(np.sum(aim_yaw_np)) / total_aim_vis if total_aim_vis > 0.0 else 0.0
    aim_pitch_error_deg = float(np.sum(aim_pitch_np)) / total_aim_vis if total_aim_vis > 0.0 else 0.0
    total_empty = float(np.sum(empty_np))
    empty_mag_reload_frac = float(np.sum(empty_rel_np)) / total_empty if total_empty > 0.0 else 0.0
    if batch_out.stuck_walk_ticks is not None and batch_out.walk_cmd_ticks is not None:
        stuck_np = np.asarray(jax.device_get(batch_out.stuck_walk_ticks), dtype=np.float32)
        walk_np = np.asarray(jax.device_get(batch_out.walk_cmd_ticks), dtype=np.float32)
        total_walk = float(np.sum(walk_np))
        stuck_walk_frac = float(np.sum(stuck_np)) / total_walk if total_walk > 0.0 else 0.0
    else:
        stuck_walk_frac = 0.0
    directive_progress_u = (
        float(np.mean(np.asarray(jax.device_get(batch_out.directive_progress_u), dtype=np.float32)))
        if batch_out.directive_progress_u is not None
        else 0.0
    )
    return CoreExamMetrics(
        win_rate=float(np.mean(won_np)),
        mean_reward=float(np.mean(rew_np)),
        kills_per_episode=kills_ep,
        deaths_per_episode=deaths_ep,
        lives_ratio=float(lives_ratio),
        objectives_per_round=float(np.mean(obj_np)),
        damage_dealt_per_episode=float(np.mean(dmg_np)),
        episodes=int(episodes),
        extreme_pitch_frac=float(extreme_pitch_frac),
        no_vis_extreme_pitch_frac=float(no_vis_extreme_pitch_frac),
        aim_yaw_error_deg=float(aim_yaw_error_deg),
        aim_pitch_error_deg=float(aim_pitch_error_deg),
        empty_mag_reload_frac=float(empty_mag_reload_frac),
        team_kills_per_episode=float(np.mean(team_kills_np)),
        stuck_walk_frac=float(stuck_walk_frac),
        directive_progress_u=float(directive_progress_u),
    )


def _extract_policy_meta(policy: LoadedCorePolicy) -> _PolicyStaticMeta:
    """Extract static, hashable inference metadata from a :class:`LoadedCorePolicy`."""
    meta = policy.meta
    cfg = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    level = str(meta.get("level", "level0"))
    raw_stride = cfg.get("decision_stride")
    if isinstance(raw_stride, int) and raw_stride >= 1:
        stride = raw_stride
    elif level == "level1":
        stride = _DEFAULT_LEVEL1_STRIDE
    else:
        stride = 1
    return _PolicyStaticMeta(
        obs_dim=int(meta["obs_dim"]),
        action_dim=int(meta.get("action_dim", FLAT_ACTION_DIM)),
        hidden_dim=int(policy.params.enc_b1.shape[0]),
        use_obs_norm=bool(cfg.get("use_obs_norm", True)),
        obs_clip=float(cfg.get("obs_clip", 10.0)),
        action_dist=str(cfg.get("action_dist", "tanh_gaussian")),
        level=level,
        decision_stride=stride,
    )


def _eval_policy_step(
    params: ActorCriticParams,
    obs_norm: RunningStats,
    obs_b: jax.Array,
    hidden_b: jax.Array,
    *,
    done_b: jax.Array,
    p_meta: _PolicyStaticMeta,
    suffix_b: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Run one deterministic forward step of a frozen policy with ``stop_gradient``."""
    p = jax.lax.stop_gradient(params)
    norm_stats = jax.lax.stop_gradient(obs_norm)
    gru = GRUCellBlock(hidden_size=p_meta.hidden_dim)
    flat_obs = _align_lower_obs(obs_b, p_meta.obs_dim, suffix=suffix_b)
    normed = normalize_obs(flat_obs, norm_stats, clip=p_meta.obs_clip) if p_meta.use_obs_norm else flat_obs
    enc = jnp.tanh(jnp.tanh(normed @ p.enc_w1 + p.enc_b1) @ p.enc_w2 + p.enc_b2)
    next_hidden, feat = cast(tuple[jax.Array, jax.Array], gru.apply(p.gru, hidden_b, enc, done_b))
    pi_raw = (feat @ p.pi_w + p.pi_b).astype(jnp.float32)
    if p_meta.action_dist == "beta":
        a_raw, b_raw = jnp.split(pi_raw, 2, axis=-1)
        alpha = jax.nn.softplus(a_raw) + jnp.float32(1.0)
        beta = jax.nn.softplus(b_raw) + jnp.float32(1.0)
        act = jnp.float32(2.0) * (alpha / (alpha + beta)) - jnp.float32(1.0)
    else:
        act = tanh_gaussian_mode(pi_raw)
    if int(act.shape[-1]) > FLAT_ACTION_DIM:
        act = act[..., :FLAT_ACTION_DIM]
    return (
        jax.lax.stop_gradient(act.astype(jnp.float32)),
        jax.lax.stop_gradient(next_hidden.astype(jnp.float32)),
    )


def _decode_per_agent_flat_actions(flat_actions: jax.Array) -> SimAction:
    """Decode ``float32[B, A, FLAT_ACTION_DIM]`` into a batched per-agent ``SimAction``."""
    act = jnp.clip(jnp.asarray(flat_actions, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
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
    light_on = act[..., 15] > jnp.float32(0.0)
    gear_toggles = jnp.zeros((batch_size, num_agents, 3), dtype=jnp.bool_).at[..., 0].set(light_on)
    return SimAction(move=move, combat=combat, ordnance=ordnance, gear_toggles=gear_toggles)


def _team_control_mask(state: SimState, *, controlled_agent: int, control_full_team: bool) -> jax.Array:
    """Return ``bool[B, A]`` mask of agent slots steered by the tested mode."""
    batch_size, num_agents = state.agents.alive.shape
    if not control_full_team:
        slot = jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent)
        return jnp.broadcast_to(slot[None, :], (batch_size, num_agents))
    ctrl_team = state.agents.team[:, controlled_agent : controlled_agent + 1]
    return state.agents.active_mask & (state.agents.team == ctrl_team) & (state.agents.team != jnp.int8(TEAM_NONE))


def _resolve_obs_max_ticks(policy: LoadedCorePolicy | None, rules: ObjectiveRules) -> int:
    """Resolve the observation clock normalization denominator from policy metadata or round length."""
    if policy is not None:
        extra_meta = policy.meta.get("extra_meta")
        if isinstance(extra_meta, Mapping):
            raw_max_ticks = extra_meta.get("max_ticks")
            if isinstance(raw_max_ticks, int) and not isinstance(raw_max_ticks, bool) and raw_max_ticks >= 1:
                return int(raw_max_ticks)
    return max(1, int(rules.round_time_ticks))


def _select_full_team_flat_actions(
    carry: _ExamCarry,
    act_key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    mode: ExamMode,
    obs_max_ticks: int,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    policy_meta: _PolicyStaticMeta | None,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    lower_meta: _PolicyStaticMeta | None,
    fixed_objective_directive: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute ``(flat_ctrl[B, A, D], next_pol_h, next_low_h, next_last_pol, next_dir)`` for full-team mode."""
    batch_size = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    next_pol_h = carry.policy_hidden
    next_low_h = carry.lower_hidden
    next_last_pol = carry.last_policy_action
    next_dir = carry.active_directive

    if mode == "random":
        flat_ctrl_ba = jax.random.uniform(
            act_key,
            (batch_size, num_agents, FLAT_ACTION_DIM),
            dtype=jnp.float32,
            minval=-1.0,
            maxval=1.0,
        )
        return flat_ctrl_ba, next_pol_h, next_low_h, next_last_pol, next_dir
    if mode == "idle":
        flat_ctrl_ba = jnp.zeros((batch_size, num_agents, FLAT_ACTION_DIM), dtype=jnp.float32)
        return flat_ctrl_ba, next_pol_h, next_low_h, next_last_pol, next_dir

    assert policy_params is not None
    assert policy_obs_norm is not None
    assert policy_meta is not None
    obs_all = _build_obs(carry.state, config, max_ticks=obs_max_ticks, tables=tables)
    obs_flat = obs_all.reshape(batch_size * num_agents, -1)
    pol_h_flat = carry.policy_hidden.reshape(batch_size * num_agents, -1)
    done_b = carry.state.objectives.outcome != jnp.int8(0)
    done_flat = jnp.broadcast_to(done_b[:, None], (batch_size, num_agents)).reshape(batch_size * num_agents)
    fixed_suffix_flat: jax.Array | None = None
    if fixed_objective_directive and lower_params is None:
        obj_dir = _fixed_objective_l1_directive(carry.state, tables)
        fixed_suffix_flat = project_l1_directive_obs(obj_dir, carry.state.agents).reshape(batch_size * num_agents, -1)
    cand_pol_act_flat, cand_pol_h_flat = _eval_policy_step(
        policy_params,
        policy_obs_norm,
        obs_flat,
        pol_h_flat,
        done_b=done_flat,
        p_meta=policy_meta,
        suffix_b=fixed_suffix_flat,
    )
    pol_act_dim = int(cand_pol_act_flat.shape[-1])
    cand_pol_act = cand_pol_act_flat.reshape(batch_size, num_agents, pol_act_dim)
    cand_pol_h = cand_pol_h_flat.reshape(batch_size, num_agents, -1)
    stride = max(1, policy_meta.decision_stride)
    update_pol = (
        (carry.state.tick % jnp.int32(stride)) == jnp.int32(0)
        if stride > 1
        else jnp.ones((batch_size,), dtype=jnp.bool_)
    )
    if stride > 1:
        pol_act = jnp.where(update_pol[:, None, None], cand_pol_act, carry.last_policy_action)
        next_pol_h = jnp.where(update_pol[:, None, None], cand_pol_h, carry.policy_hidden)
    else:
        pol_act = cand_pol_act
        next_pol_h = cand_pol_h
    next_last_pol = pol_act

    if lower_params is not None and lower_obs_norm is not None and lower_meta is not None:
        cand_dir = decode_l1_directive(cand_pol_act[..., :L1_ACTION_DIM], carry.state.agents)
        next_dir = (
            jax.tree.map(
                lambda a, b: jnp.where(update_pol.reshape((batch_size,) + (1,) * (a.ndim - 1)), a, b),
                cand_dir,
                carry.active_directive,
            )
            if stride > 1
            else cand_dir
        )
        dir_obs_flat = project_l1_directive_obs(next_dir, carry.state.agents).reshape(batch_size * num_agents, -1)
        low_h_flat = carry.lower_hidden.reshape(batch_size * num_agents, -1)
        l0_act_flat, next_low_h_flat = _eval_policy_step(
            lower_params,
            lower_obs_norm,
            obs_flat,
            low_h_flat,
            done_b=done_flat,
            p_meta=lower_meta,
            suffix_b=dir_obs_flat,
        )
        flat_ctrl_ba = l0_act_flat[:, :FLAT_ACTION_DIM].reshape(batch_size, num_agents, FLAT_ACTION_DIM)
        next_low_h = next_low_h_flat.reshape(batch_size, num_agents, -1)
    else:
        flat_ctrl_ba = pol_act[..., :FLAT_ACTION_DIM]
    return flat_ctrl_ba, next_pol_h, next_low_h, next_last_pol, next_dir


def _select_single_agent_flat_actions(
    carry: _ExamCarry,
    act_key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    mode: ExamMode,
    obs_max_ticks: int,
    controlled_agent: int,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    policy_meta: _PolicyStaticMeta | None,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    lower_meta: _PolicyStaticMeta | None,
    fixed_objective_directive: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute ``(flat_ctrl[B, D], next_pol_h, next_low_h, next_last_pol, next_dir)`` for single-agent mode."""
    batch_size = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    next_pol_h = carry.policy_hidden
    next_low_h = carry.lower_hidden
    next_last_pol = carry.last_policy_action
    next_dir = carry.active_directive

    if mode == "random":
        flat_ctrl = jax.random.uniform(
            act_key,
            (batch_size, FLAT_ACTION_DIM),
            dtype=jnp.float32,
            minval=-1.0,
            maxval=1.0,
        )
        return flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir
    if mode == "idle":
        flat_ctrl = jnp.zeros((batch_size, FLAT_ACTION_DIM), dtype=jnp.float32)
        return flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir

    assert policy_params is not None
    assert policy_obs_norm is not None
    assert policy_meta is not None
    obs_all = _build_obs(carry.state, config, max_ticks=obs_max_ticks, tables=tables)
    ctrl_obs = obs_all[:, controlled_agent, :]
    done_b = carry.state.objectives.outcome != jnp.int8(0)
    fixed_suffix_ctrl: jax.Array | None = None
    if fixed_objective_directive and lower_params is None:
        obj_dir = _fixed_objective_l1_directive(carry.state, tables)
        fixed_suffix_ctrl = project_l1_directive_obs(obj_dir, carry.state.agents)[:, controlled_agent, :]
    cand_pol_act, cand_pol_h = _eval_policy_step(
        policy_params,
        policy_obs_norm,
        ctrl_obs,
        carry.policy_hidden,
        done_b=done_b,
        p_meta=policy_meta,
        suffix_b=fixed_suffix_ctrl,
    )
    stride = max(1, policy_meta.decision_stride)
    update_pol = (
        (carry.state.tick % jnp.int32(stride)) == jnp.int32(0)
        if stride > 1
        else jnp.ones((batch_size,), dtype=jnp.bool_)
    )
    if stride > 1:
        pol_act = jnp.where(update_pol[:, None], cand_pol_act, carry.last_policy_action)
        next_pol_h = jnp.where(update_pol[:, None], cand_pol_h, carry.policy_hidden)
    else:
        pol_act = cand_pol_act
        next_pol_h = cand_pol_h
    next_last_pol = pol_act

    if lower_params is not None and lower_obs_norm is not None and lower_meta is not None:
        l1_full = (
            jnp.zeros((batch_size, num_agents, L1_ACTION_DIM), dtype=jnp.float32)
            .at[:, controlled_agent, :]
            .set(cand_pol_act[:, :L1_ACTION_DIM])
        )
        cand_dir = decode_l1_directive(l1_full, carry.state.agents)
        next_dir = (
            jax.tree.map(
                lambda a, b: jnp.where(update_pol.reshape((batch_size,) + (1,) * (a.ndim - 1)), a, b),
                cand_dir,
                carry.active_directive,
            )
            if stride > 1
            else cand_dir
        )
        ctrl_dir_obs = project_l1_directive_obs(next_dir, carry.state.agents)[:, controlled_agent, :]
        l0_act, next_low_h = _eval_policy_step(
            lower_params,
            lower_obs_norm,
            ctrl_obs,
            carry.lower_hidden,
            done_b=done_b,
            p_meta=lower_meta,
            suffix_b=ctrl_dir_obs,
        )
        flat_ctrl = l0_act[:, :FLAT_ACTION_DIM]
    else:
        flat_ctrl = pol_act[:, :FLAT_ACTION_DIM]
    return flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir


def _select_exam_policy_action(
    carry: _ExamCarry,
    tick_key: PRNGKey,
    tables: SimStaticTables,
    config: SimConfig,
    rules: ObjectiveRules,
    *,
    mode: ExamMode,
    obs_max_ticks: int,
    controlled_agent: int,
    control_full_team: bool = True,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    policy_meta: _PolicyStaticMeta | None,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    lower_meta: _PolicyStaticMeta | None,
    fixed_objective_directive: bool = False,
) -> tuple[PRNGKey, Any, jax.Array, jax.Array, jax.Array, L1Directive]:
    """Compute merged multi-agent action and updated policy carries for one exam tick."""
    batch_size = int(carry.state.tick.shape[0])
    num_agents = config.caps.agents
    if mode == "scripted":
        npc_key, step_key = jax.random.split(tick_key)
        action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)
        return (
            step_key,
            action,
            carry.policy_hidden,
            carry.lower_hidden,
            carry.last_policy_action,
            carry.active_directive,
        )

    npc_key, act_key, step_key = jax.random.split(tick_key, 3)
    npc_action = scripted_sim_action(npc_key, carry.state, tables, config, rules=rules)

    if control_full_team:
        ctrl_mask = _team_control_mask(carry.state, controlled_agent=controlled_agent, control_full_team=True)
        flat_ctrl_ba, next_pol_h, next_low_h, next_last_pol, next_dir = _select_full_team_flat_actions(
            carry,
            act_key,
            tables,
            config,
            mode=mode,
            obs_max_ticks=obs_max_ticks,
            policy_params=policy_params,
            policy_obs_norm=policy_obs_norm,
            policy_meta=policy_meta,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            lower_meta=lower_meta,
            fixed_objective_directive=fixed_objective_directive,
        )
        ctrl_action = _decode_per_agent_flat_actions(flat_ctrl_ba)
        if carry.state.gear is None:
            ctrl_action = ctrl_action._replace(gear_toggles=None)
        merged = _merge_controlled_action(
            ctrl_action, npc_action, num_agents, controlled_agent, controlled_mask=ctrl_mask
        )
        return step_key, merged, next_pol_h, next_low_h, next_last_pol, next_dir

    flat_ctrl, next_pol_h, next_low_h, next_last_pol, next_dir = _select_single_agent_flat_actions(
        carry,
        act_key,
        tables,
        config,
        mode=mode,
        obs_max_ticks=obs_max_ticks,
        controlled_agent=controlled_agent,
        policy_params=policy_params,
        policy_obs_norm=policy_obs_norm,
        policy_meta=policy_meta,
        lower_params=lower_params,
        lower_obs_norm=lower_obs_norm,
        lower_meta=lower_meta,
        fixed_objective_directive=fixed_objective_directive,
    )
    ctrl_action = decode_flat_action(flat_ctrl, batch_size, num_agents, controlled_agent=controlled_agent)
    if carry.state.gear is None:
        ctrl_action = ctrl_action._replace(gear_toggles=None)
    merged = _merge_controlled_action(ctrl_action, npc_action, num_agents, controlled_agent)
    return step_key, merged, next_pol_h, next_low_h, next_last_pol, next_dir


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "mode",
        "episodes_per_map",
        "max_ticks",
        "obs_max_ticks",
        "controlled_agent",
        "control_full_team",
        "fixed_objective_directive",
        "policy_meta",
        "lower_meta",
    ),
)
def _eval_exam_rollout_jit(
    key: PRNGKey,
    tables: SimStaticTables,
    policy_params: ActorCriticParams | None,
    policy_obs_norm: RunningStats | None,
    *,
    lower_params: ActorCriticParams | None,
    lower_obs_norm: RunningStats | None,
    config: SimConfig,
    rules: ObjectiveRules,
    mode: ExamMode,
    episodes_per_map: int,
    max_ticks: int,
    obs_max_ticks: int | None = None,
    controlled_agent: int,
    control_full_team: bool = True,
    fixed_objective_directive: bool = False,
    policy_meta: _PolicyStaticMeta | None,
    lower_meta: _PolicyStaticMeta | None,
) -> _ExamBatchOut:
    """Module-level compiled batched exam rollout (zero nested ``jax.jit``)."""
    resolved_obs_max_ticks = max(1, int(rules.round_time_ticks)) if obs_max_ticks is None else int(obs_max_ticks)
    k_reset, k_scan = jax.random.split(key)
    init_state, _ = sim_reset(k_reset, tables, config, batch_size=episodes_per_map, rules=rules)
    ctrl_team = init_state.agents.team[:, controlled_agent]
    ctrl_mask = _team_control_mask(init_state, controlled_agent=controlled_agent, control_full_team=control_full_team)
    ctrl_mask_f = ctrl_mask.astype(jnp.float32)
    ctrl_count = jnp.maximum(jnp.sum(ctrl_mask_f, axis=-1), jnp.float32(1.0))
    num_agents = config.caps.agents
    pol_h_dim = 1 if policy_meta is None else policy_meta.hidden_dim
    low_h_dim = 1 if lower_meta is None else lower_meta.hidden_dim
    h_prefix = (episodes_per_map, num_agents) if control_full_team else (episodes_per_map,)
    pol_act_dim = FLAT_ACTION_DIM if policy_meta is None else min(policy_meta.action_dim, FLAT_ACTION_DIM)
    min_visible_ticks = max(1, round(_AIM_VISIBLE_MIN_SECONDS / float(config.dt)))
    init_obj_dist = _mean_objective_dist_xy(init_state, tables, ctrl_mask)

    init_carry = _ExamCarry(
        state=init_state,
        policy_hidden=jnp.zeros((*h_prefix, pol_h_dim), dtype=jnp.float32),
        lower_hidden=jnp.zeros((*h_prefix, low_h_dim), dtype=jnp.float32),
        last_policy_action=jnp.zeros((*h_prefix, pol_act_dim), dtype=jnp.float32),
        active_directive=empty_l1_directive(episodes_per_map, num_agents),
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
        visible_enemy_streak=jnp.zeros((episodes_per_map, num_agents), dtype=jnp.int32),
        aim_yaw_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_pitch_error_sum=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        aim_visible_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_reload_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        empty_mag_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        stuck_walk_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
        walk_cmd_ticks=jnp.zeros((episodes_per_map,), dtype=jnp.float32),
    )

    tick_keys = jax.random.split(k_scan, max_ticks)

    def _body(carry: _ExamCarry, tick_key: PRNGKey) -> tuple[_ExamCarry, None]:
        step_key, action, next_pol_h, next_low_h, next_last_pol, next_dir = _select_exam_policy_action(
            carry,
            tick_key,
            tables,
            config,
            rules,
            mode=mode,
            obs_max_ticks=resolved_obs_max_ticks,
            controlled_agent=controlled_agent,
            control_full_team=control_full_team,
            policy_params=policy_params,
            policy_obs_norm=policy_obs_norm,
            policy_meta=policy_meta,
            lower_params=lower_params,
            lower_obs_norm=lower_obs_norm,
            lower_meta=lower_meta,
            fixed_objective_directive=fixed_objective_directive,
        )
        next_state, out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
        )
        was_ongoing = carry.state.objectives.outcome == jnp.int8(OUTCOME_ONGOING)
        died_any = (
            was_ongoing[:, None]
            & carry.state.agents.active_mask
            & carry.state.agents.alive
            & (~next_state.agents.alive)
        )
        tick_deaths_all = jnp.maximum(
            out.info["deaths"].astype(jnp.int32),
            died_any.astype(jnp.int32),
        ).astype(jnp.float32)
        alive_ctrl = was_ongoing[:, None] & ctrl_mask & next_state.agents.alive
        extreme_ctrl = alive_ctrl & (jnp.abs(next_state.agents.pitch) > jnp.float32(_EXTREME_PITCH_DEG))
        tick_alive = jnp.sum(alive_ctrl.astype(jnp.float32), axis=-1)
        tick_extreme = jnp.sum(extreme_ctrl.astype(jnp.float32), axis=-1)
        (
            next_streak,
            tick_aim_yaw,
            tick_aim_pitch,
            tick_aim_vis,
            tick_empty_rel,
            tick_empty,
            tick_no_vis_extreme,
            tick_no_vis_alive,
        ) = _tick_aim_and_reload_diagnostics(
            carry.state,
            next_state,
            action,
            carry.visible_enemy_streak,
            active_ctrl=was_ongoing[:, None] & ctrl_mask,
            alive_ctrl=alive_ctrl,
            min_visible_ticks=min_visible_ticks,
        )
        tick_stuck, tick_walk_cmd = _tick_stuck_walk_counts(next_state, action, alive_ctrl=alive_ctrl)
        if control_full_team:
            tick_reward = jnp.sum(out.reward.astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count
            tick_kills = jnp.sum(out.info["kills"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count
            tick_team_kills = jnp.sum(out.info["team_kills"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count
            tick_deaths = jnp.sum(tick_deaths_all * ctrl_mask_f, axis=-1) / ctrl_count
            tick_damage = jnp.sum(out.info["damage_dealt"].astype(jnp.float32) * ctrl_mask_f, axis=-1) / ctrl_count
        else:
            tick_reward = out.reward[:, controlled_agent].astype(jnp.float32)
            tick_kills = out.info["kills"][:, controlled_agent].astype(jnp.float32)
            tick_team_kills = out.info["team_kills"][:, controlled_agent].astype(jnp.float32)
            tick_deaths = tick_deaths_all[:, controlled_agent]
            tick_damage = out.info["damage_dealt"][:, controlled_agent].astype(jnp.float32)
        next_carry = _ExamCarry(
            state=next_state,
            policy_hidden=next_pol_h,
            lower_hidden=next_low_h,
            last_policy_action=next_last_pol,
            active_directive=next_dir,
            total_reward=carry.total_reward + tick_reward,
            kills=carry.kills + tick_kills,
            team_kills=carry.team_kills + tick_team_kills,
            deaths=carry.deaths + tick_deaths,
            objectives=carry.objectives + out.info["stage_captured"].astype(jnp.float32),
            damage_dealt=carry.damage_dealt + tick_damage,
            extreme_pitch_ticks=carry.extreme_pitch_ticks + tick_extreme,
            alive_ticks=carry.alive_ticks + tick_alive,
            no_vis_extreme_pitch_ticks=carry.no_vis_extreme_pitch_ticks + tick_no_vis_extreme,
            no_vis_alive_ticks=carry.no_vis_alive_ticks + tick_no_vis_alive,
            visible_enemy_streak=next_streak,
            aim_yaw_error_sum=carry.aim_yaw_error_sum + tick_aim_yaw,
            aim_pitch_error_sum=carry.aim_pitch_error_sum + tick_aim_pitch,
            aim_visible_ticks=carry.aim_visible_ticks + tick_aim_vis,
            empty_mag_reload_ticks=carry.empty_mag_reload_ticks + tick_empty_rel,
            empty_mag_ticks=carry.empty_mag_ticks + tick_empty,
            stuck_walk_ticks=carry.stuck_walk_ticks + tick_stuck,
            walk_cmd_ticks=carry.walk_cmd_ticks + tick_walk_cmd,
        )
        return next_carry, None

    final_carry, _ = jax.lax.scan(_body, init_carry, tick_keys)
    outcome = final_carry.state.objectives.outcome
    is_att = ctrl_team == jnp.int8(rules.attacking_team)
    is_def = (ctrl_team != jnp.int8(rules.attacking_team)) & (ctrl_team != jnp.int8(TEAM_NONE))
    won = (is_att & (outcome == jnp.int8(OUTCOME_ATTACK_WIN))) | (is_def & (outcome != jnp.int8(OUTCOME_ATTACK_WIN)))
    final_obj_dist = _mean_objective_dist_xy(final_carry.state, tables, ctrl_mask)
    return _ExamBatchOut(
        won=won.astype(jnp.float32),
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
        stuck_walk_ticks=final_carry.stuck_walk_ticks,
        walk_cmd_ticks=final_carry.walk_cmd_ticks,
        directive_progress_u=(init_obj_dist - final_obj_dist).astype(jnp.float32),
    )


def evaluate_policy_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy | None,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    lower_policy: LoadedCorePolicy | None = None,
    mode: ExamMode = "policy",
    controlled_agent: int = 0,
    control_full_team: bool = True,
    fixed_objective_directive: bool = False,
) -> CoreExamMetrics:
    """Evaluate a policy, scripted benchmark, or random baseline on one ``MapSpec``."""
    if mode not in _VALID_EXAM_MODES:
        raise ValueError(f"Unsupported exam mode {mode!r}; expected one of {sorted(_VALID_EXAM_MODES)}")
    _validate_controlled_agent(controlled_agent, map_spec.config.caps.agents)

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

    obs_max_ticks = _resolve_obs_max_ticks(policy if mode == "policy" else None, map_spec.rules)
    key = jax.random.PRNGKey(int(cfg.seed))
    batch_out = _eval_exam_rollout_jit(
        key,
        map_spec.tables,
        policy_params,
        policy_obs_norm,
        lower_params=lower_params,
        lower_obs_norm=lower_obs_norm,
        config=map_spec.config,
        rules=map_spec.rules,
        mode=mode,
        episodes_per_map=cfg.episodes_per_map,
        max_ticks=cfg.max_ticks,
        obs_max_ticks=obs_max_ticks,
        controlled_agent=controlled_agent,
        control_full_team=control_full_team,
        fixed_objective_directive=fixed_objective_directive,
        policy_meta=policy_meta,
        lower_meta=lower_meta,
    )

    return _metrics_from_batch_out(batch_out, cfg.episodes_per_map)


def evaluate_l0_directive_on_map(
    map_spec: MapSpec,
    policy: LoadedCorePolicy,
    *,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    controlled_agent: int = 0,
    control_full_team: bool = True,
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
    )


def _aggregate_exam_metrics(items: Sequence[CoreExamMetrics]) -> CoreExamMetrics:
    """Episode-weighted average of :class:`CoreExamMetrics` across hold-out maps."""
    total_ep = sum(m.episodes for m in items)
    if total_ep <= 0:
        raise ValueError("Cannot aggregate empty exam metrics")
    win_rate = sum(m.win_rate * m.episodes for m in items) / total_ep
    mean_reward = sum(m.mean_reward * m.episodes for m in items) / total_ep
    kills_ep = sum(m.kills_per_episode * m.episodes for m in items) / total_ep
    team_kills_ep = sum(m.team_kills_per_episode * m.episodes for m in items) / total_ep
    deaths_ep = sum(m.deaths_per_episode * m.episodes for m in items) / total_ep
    obj_ep = sum(m.objectives_per_round * m.episodes for m in items) / total_ep
    dmg_ep = sum(m.damage_dealt_per_episode * m.episodes for m in items) / total_ep
    extreme_pitch_frac = sum(m.extreme_pitch_frac * m.episodes for m in items) / total_ep
    no_vis_extreme_pitch_frac = sum(m.no_vis_extreme_pitch_frac * m.episodes for m in items) / total_ep
    aim_yaw_error_deg = sum(m.aim_yaw_error_deg * m.episodes for m in items) / total_ep
    aim_pitch_error_deg = sum(m.aim_pitch_error_deg * m.episodes for m in items) / total_ep
    empty_mag_reload_frac = sum(m.empty_mag_reload_frac * m.episodes for m in items) / total_ep
    stuck_walk_frac = sum(m.stuck_walk_frac * m.episodes for m in items) / total_ep
    directive_progress_u = sum(m.directive_progress_u * m.episodes for m in items) / total_ep
    lives_ratio = kills_ep / max(deaths_ep, _LIVES_RATIO_EPS)
    return CoreExamMetrics(
        win_rate=float(win_rate),
        mean_reward=float(mean_reward),
        kills_per_episode=float(kills_ep),
        deaths_per_episode=float(deaths_ep),
        lives_ratio=float(lives_ratio),
        objectives_per_round=float(obj_ep),
        damage_dealt_per_episode=float(dmg_ep),
        episodes=int(total_ep),
        extreme_pitch_frac=float(extreme_pitch_frac),
        no_vis_extreme_pitch_frac=float(no_vis_extreme_pitch_frac),
        aim_yaw_error_deg=float(aim_yaw_error_deg),
        aim_pitch_error_deg=float(aim_pitch_error_deg),
        empty_mag_reload_frac=float(empty_mag_reload_frac),
        team_kills_per_episode=float(team_kills_ep),
        stuck_walk_frac=float(stuck_walk_frac),
        directive_progress_u=float(directive_progress_u),
    )


def _anchored_elo(policy_win_rate: float, scripted_win_rate: float) -> float:
    """Compute an Elo rating anchored at 1000.0 when matching the scripted benchmark."""
    p = min(max(0.5 + 0.5 * (policy_win_rate - scripted_win_rate), _ELO_PROB_CLIP), 1.0 - _ELO_PROB_CLIP)
    return round(_ELO_BASE + _ELO_SCALE * math.log10(p / (1.0 - p)), 1)


def _write_exam_json(out_path: Path, entry: dict[str, Any]) -> None:
    """Atomically write or append ``entry`` into ``out_path``."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file():
        existing = json.loads(target.read_text(encoding="utf-8"))
        if isinstance(existing, dict) and isinstance(existing.get("exams"), list):
            payload: Any = dict(existing)
            payload["exams"] = [*existing["exams"], entry]
        elif isinstance(existing, list):
            payload = [*existing, entry]
        else:
            payload = {"exams": [existing, entry]}
    else:
        payload = entry

    tmp_path = target.parent / f".{target.name}.tmp.{os.getpid()}.{time.time_ns()}"
    try:
        tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        tmp_path.replace(target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _evaluate_exam_pass(
    policy_m: CoreExamMetrics,
    scripted_m: CoreExamMetrics,
    random_m: CoreExamMetrics,
    idle_m: CoreExamMetrics,
    cfg: CoreExamConfig,
) -> tuple[bool, bool, bool, bool, bool]:
    """Return ``(passed, beats_random, beats_idle, beats_scripted, has_combat_skill)``."""
    all_metrics = (policy_m, scripted_m, random_m, idle_m)
    has_win_or_reward_signal = any(
        (m.win_rate > 0.0) or (not math.isclose(m.mean_reward, -1.0, abs_tol=1e-6)) for m in all_metrics
    )
    if has_win_or_reward_signal:
        beats_random = (policy_m.mean_reward > random_m.mean_reward + cfg.pass_reward_margin) and (
            policy_m.win_rate >= random_m.win_rate or policy_m.lives_ratio > random_m.lives_ratio
        )
        beats_idle = (policy_m.mean_reward > idle_m.mean_reward + cfg.pass_reward_margin) and (
            policy_m.win_rate >= idle_m.win_rate or policy_m.lives_ratio > idle_m.lives_ratio
        )
        beats_scripted = (policy_m.win_rate >= scripted_m.win_rate + cfg.pass_win_margin) and (
            policy_m.mean_reward > scripted_m.mean_reward + cfg.pass_reward_margin
        )
        has_combat_skill = (
            policy_m.kills_per_episode > max(idle_m.kills_per_episode, random_m.kills_per_episode) + cfg.min_kill_margin
        ) and (
            policy_m.objectives_per_round > idle_m.objectives_per_round + cfg.min_objective_margin
            or policy_m.win_rate > scripted_m.win_rate + cfg.pass_win_margin
        )
    else:
        beats_idle = (policy_m.kills_per_episode > idle_m.kills_per_episode + cfg.min_kill_margin) and (
            policy_m.objectives_per_round > idle_m.objectives_per_round + cfg.min_objective_margin
        )
        beats_random = (
            (policy_m.kills_per_episode > random_m.kills_per_episode + cfg.min_kill_margin)
            and (policy_m.objectives_per_round >= random_m.objectives_per_round)
            and (policy_m.lives_ratio > random_m.lives_ratio)
        )
        beats_scripted = (
            policy_m.objectives_per_round > scripted_m.objectives_per_round + cfg.min_objective_margin
        ) and (policy_m.lives_ratio > scripted_m.lives_ratio)
        has_combat_skill = (
            policy_m.kills_per_episode > max(idle_m.kills_per_episode, random_m.kills_per_episode) + cfg.min_kill_margin
        ) and (policy_m.objectives_per_round > idle_m.objectives_per_round + cfg.min_objective_margin)
    passed = bool(beats_random and beats_idle and beats_scripted and has_combat_skill)
    return passed, beats_random, beats_idle, beats_scripted, has_combat_skill


def run_core_exam(
    checkpoint_dir: Path,
    map_specs: Sequence[MapSpec],
    *,
    stage: str,
    cfg: CoreExamConfig = DEFAULT_EXAM_CONFIG,
    lower_checkpoint: Path | None = None,
    out_path: Path | None = None,
    controlled_agent: int = 0,
    control_full_team: bool = True,
) -> dict[str, Any]:
    """Run hold-out exam across ``map_specs`` and optionally write/append ``exams.json``."""
    if len(map_specs) == 0:
        raise ValueError("map_specs must be non-empty")

    ckpt_path = Path(checkpoint_dir)
    policy = load_core_policy(ckpt_path)
    lower_policy = load_core_policy(Path(lower_checkpoint)) if lower_checkpoint is not None else None

    policy_results: list[CoreExamMetrics] = []
    scripted_results: list[CoreExamMetrics] = []
    random_results: list[CoreExamMetrics] = []
    idle_results: list[CoreExamMetrics] = []

    for idx, map_spec in enumerate(map_specs):
        map_cfg = CoreExamConfig(
            episodes_per_map=cfg.episodes_per_map,
            max_ticks=cfg.max_ticks,
            seed=cfg.seed + idx,
            pass_win_margin=cfg.pass_win_margin,
            pass_reward_margin=cfg.pass_reward_margin,
            min_kill_margin=cfg.min_kill_margin,
            min_objective_margin=cfg.min_objective_margin,
        )
        policy_results.append(
            evaluate_policy_on_map(
                map_spec,
                policy,
                cfg=map_cfg,
                lower_policy=lower_policy,
                mode="policy",
                controlled_agent=controlled_agent,
                control_full_team=control_full_team,
            )
        )
        scripted_results.append(
            evaluate_policy_on_map(
                map_spec,
                None,
                cfg=map_cfg,
                lower_policy=None,
                mode="scripted",
                controlled_agent=controlled_agent,
                control_full_team=control_full_team,
            )
        )
        random_results.append(
            evaluate_policy_on_map(
                map_spec,
                None,
                cfg=map_cfg,
                lower_policy=None,
                mode="random",
                controlled_agent=controlled_agent,
                control_full_team=control_full_team,
            )
        )
        idle_results.append(
            evaluate_policy_on_map(
                map_spec,
                None,
                cfg=map_cfg,
                lower_policy=None,
                mode="idle",
                controlled_agent=controlled_agent,
                control_full_team=control_full_team,
            )
        )

    policy_m = _aggregate_exam_metrics(policy_results)
    scripted_m = _aggregate_exam_metrics(scripted_results)
    random_m = _aggregate_exam_metrics(random_results)
    idle_m = _aggregate_exam_metrics(idle_results)

    passed, beats_random, beats_idle, beats_scripted, has_combat_skill = _evaluate_exam_pass(
        policy_m,
        scripted_m,
        random_m,
        idle_m,
        cfg,
    )

    entry: dict[str, Any] = {
        "checkpoint": ckpt_path.name,
        "stage": str(stage),
        "summary": (
            f"win_rate={policy_m.win_rate:.2f} "
            f"(scripted={scripted_m.win_rate:.2f}, random={random_m.win_rate:.2f}, idle={idle_m.win_rate:.2f}), "
            f"lives_ratio={policy_m.lives_ratio:.2f}"
        ),
        "scores": {
            "win_rate": policy_m.win_rate,
            "mean_reward": policy_m.mean_reward,
            "lives_ratio": policy_m.lives_ratio,
            "kills_per_episode": policy_m.kills_per_episode,
            "team_kills_per_episode": policy_m.team_kills_per_episode,
            "deaths_per_episode": policy_m.deaths_per_episode,
            "objectives_per_round": policy_m.objectives_per_round,
            "damage_dealt_per_episode": policy_m.damage_dealt_per_episode,
            "baseline.scripted.win_rate": scripted_m.win_rate,
            "baseline.scripted.mean_reward": scripted_m.mean_reward,
            "baseline.random.win_rate": random_m.win_rate,
            "baseline.random.mean_reward": random_m.mean_reward,
            "baseline.idle.win_rate": idle_m.win_rate,
            "baseline.idle.mean_reward": idle_m.mean_reward,
            "pass.beats_random": 1.0 if beats_random else 0.0,
            "pass.beats_scripted": 1.0 if beats_scripted else 0.0,
            "pass.beats_idle": 1.0 if beats_idle else 0.0,
            "pass.has_combat_skill": 1.0 if has_combat_skill else 0.0,
        },
        "elo": _anchored_elo(policy_m.win_rate, scripted_m.win_rate),
        "passed": passed,
    }
    if out_path is not None:
        _write_exam_json(out_path, entry)
    return entry


def _sample_from_tier(key: PRNGKey, candidate_mask: jax.Array) -> jax.Array:
    """Sample one True index per lane uniformly from ``candidate_mask[B, N]``."""
    u = jax.random.uniform(key, candidate_mask.shape, dtype=jnp.float32, minval=0.0, maxval=1.0)
    scores = jnp.where(candidate_mask, u, jnp.float32(-jnp.inf))
    return jnp.argmax(scores, axis=-1).astype(jnp.int32)


def _clamp_xy_to_rect(xy: jax.Array, rect: jax.Array) -> jax.Array:
    """Clamp ``xy[..., 2]`` inside ``rect[..., 4]`` (``[x0, y0, x1, y1]``) with margin when wide enough."""
    x0, y0, x1, y1 = rect[..., 0], rect[..., 1], rect[..., 2], rect[..., 3]
    margin = jnp.float32(_COMBAT_RECT_MARGIN)
    cx = jnp.float32(0.5) * (x0 + x1)
    cy = jnp.float32(0.5) * (y0 + y1)
    lo_x = jnp.where((x1 - x0) > jnp.float32(2.0) * margin, x0 + margin, cx)
    hi_x = jnp.where((x1 - x0) > jnp.float32(2.0) * margin, x1 - margin, cx)
    lo_y = jnp.where((y1 - y0) > jnp.float32(2.0) * margin, y0 + margin, cy)
    hi_y = jnp.where((y1 - y0) > jnp.float32(2.0) * margin, y1 - margin, cy)
    return jnp.stack(
        [jnp.clip(xy[..., 0], lo_x, hi_x), jnp.clip(xy[..., 1], lo_y, hi_y)],
        axis=-1,
    ).astype(jnp.float32)


def _broadcast_area_tables(
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array | None]:
    """Return ``(centers[B,N,3], rects[B,N,4], walk_dist[1|B,N,N], valid[1|B,N], sight[1|B,N,N]_or_None)``.

    Single-map tables keep a leading axis of size 1 for the ``N x N`` matrices so
    engagement-area selection never materialises ``[B, N, N]`` copies on device.
    """
    centers_raw = tables.area_centers.astype(jnp.float32)
    rects_raw = tables.area_rects.astype(jnp.float32)
    walk_raw = tables.walk_dist.astype(jnp.float32)
    area_cap = int(centers_raw.shape[-2])
    valid_raw = valid_mask(tables.num_areas.astype(jnp.int32), area_cap)

    centers = (
        jnp.broadcast_to(centers_raw[None, ...], (batch_size, area_cap, 3)) if centers_raw.ndim == 2 else centers_raw
    )
    rects = jnp.broadcast_to(rects_raw[None, ...], (batch_size, area_cap, 4)) if rects_raw.ndim == 2 else rects_raw
    walk_dist = walk_raw[None, ...] if walk_raw.ndim == 2 else walk_raw
    area_valid = valid_raw[None, ...] if valid_raw.ndim == 1 else valid_raw
    if (
        tables.hull_grid is not None
        and tables.hull_free is not None
        and tables.hull_grid.ndim in (3, 4)
        and bool(jnp.issubdtype(tables.hull_grid.dtype, jnp.floating))
    ):
        c_check = centers_raw[None, ...] if centers_raw.ndim == 2 else centers_raw
        check_b = int(c_check.shape[0])
        standable, _ = _sample_hullfield_floor(
            tables.hull_grid,
            tables.hull_free,
            c_check[..., :2],
            c_check[..., 2],
            origin_xy=jnp.zeros((check_b, 2), dtype=jnp.float32),
            cell_size=float(CELL),
            body_radius=float(HULL_HALF_WIDTH),
            max_step_up=float(STEP_HEIGHT),
            body_height=jnp.full((check_b, area_cap), float(STANCE_HEIGHTS[0]), dtype=jnp.float32),
        )
        filtered = area_valid & standable
        area_valid = jnp.where(jnp.any(filtered, axis=-1, keepdims=True), filtered, area_valid)

    sight = tables.sight_table
    if sight is not None and sight.ndim == 2:
        sight_b: jax.Array | None = sight.astype(jnp.bool_)[None, ...]
    elif sight is not None and sight.ndim == 3:
        sight_b = sight.astype(jnp.bool_)
    else:
        sight_b = None
    return centers, rects, walk_dist, area_valid, sight_b


def _build_engagement_pair_masks(
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    lo: float,
    hi: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Build ``(pair_diff, pair_in_range, pair_vis_in_range, pair_occ_in_range, pair_vis_long)`` masks."""
    area_cap = int(area_valid.shape[-1])
    pair_valid = area_valid[:, :, None] & area_valid[:, None, :]
    eye = jnp.eye(area_cap, dtype=jnp.bool_)[None, :, :]
    pair_diff = pair_valid & (~eye) & jnp.isfinite(walk_dist)
    pair_in_range = pair_diff & (walk_dist >= jnp.float32(lo)) & (walk_dist <= jnp.float32(hi))
    pair_vis_in_range = pair_in_range & sight_b if sight_b is not None else jnp.zeros_like(pair_in_range)
    pair_occ_in_range = pair_in_range & (~sight_b) if sight_b is not None else jnp.zeros_like(pair_in_range)
    long_lo = max(lo, _LONG_RANGE_MIN_DIST)
    long_hi = min(hi, _LONG_RANGE_MAX_DIST)
    pair_vis_long = (
        pair_vis_in_range & (walk_dist >= jnp.float32(long_lo)) & (walk_dist <= jnp.float32(long_hi))
        if (sight_b is not None and long_lo <= long_hi)
        else jnp.zeros_like(pair_in_range)
    )
    return pair_diff, pair_in_range, pair_vis_in_range, pair_occ_in_range, pair_vis_long


def _select_engagement_areas(
    key: PRNGKey,
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    batch_size: int,
    lo: float,
    hi: float,
    occluded_prob: float = 0.25,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    force_occluded_mask: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Select ``(ctrl_area[B], enemy_area[B])`` within ``[lo, hi]``, mixing LOS, long-range LOS, and occluded spawns."""
    k_ctrl, k_enemy, k_occ, k_long = jax.random.split(key, 4)
    area_cap = int(area_valid.shape[-1])
    pair_diff, pair_in_range, pair_vis_in_range, pair_occ_in_range, pair_vis_long = _build_engagement_pair_masks(
        walk_dist,
        area_valid,
        sight_b,
        lo=lo,
        hi=hi,
    )

    want_occ = jax.random.uniform(k_occ, (batch_size,), dtype=jnp.float32) < jnp.float32(occluded_prob)
    if force_occluded_mask is not None:
        want_occ = want_occ | force_occluded_mask
    want_long = (~want_occ) & (
        jax.random.uniform(k_long, (batch_size,), dtype=jnp.float32) < jnp.float32(long_range_prob)
    )

    # Tier 1: anchor area with a visible (long-range LOS for want_long, or occluded for want_occ) partner in [lo, hi].
    # Tier 2: anchor area with any walkable partner in [lo, hi].
    # Tier 3: anchor area with any reachable other area.
    # Tier 4: any valid area.
    ctrl_t1_vis = jnp.any(pair_vis_in_range, axis=2)
    ctrl_t1_long = jnp.any(pair_vis_long, axis=2)
    ctrl_t1_occ = jnp.any(pair_occ_in_range, axis=2)
    ctrl_t2 = jnp.any(pair_in_range, axis=2)
    ctrl_t3 = jnp.any(pair_diff, axis=2)
    ctrl_fallback = jnp.where(
        jnp.any(ctrl_t2, axis=1, keepdims=True),
        ctrl_t2,
        jnp.where(jnp.any(ctrl_t3, axis=1, keepdims=True), ctrl_t3, area_valid),
    )
    ctrl_cand_vis = jnp.where(jnp.any(ctrl_t1_vis, axis=1, keepdims=True), ctrl_t1_vis, ctrl_fallback)
    ctrl_cand_long = jnp.where(jnp.any(ctrl_t1_long, axis=1, keepdims=True), ctrl_t1_long, ctrl_cand_vis)
    ctrl_cand_occ = jnp.where(jnp.any(ctrl_t1_occ, axis=1, keepdims=True), ctrl_t1_occ, ctrl_fallback)
    ctrl_cand_b = jnp.where(
        want_occ[:, None],
        jnp.broadcast_to(ctrl_cand_occ, (batch_size, area_cap)),
        jnp.where(
            want_long[:, None],
            jnp.broadcast_to(ctrl_cand_long, (batch_size, area_cap)),
            jnp.broadcast_to(ctrl_cand_vis, (batch_size, area_cap)),
        ),
    )
    ctrl_area = _sample_from_tier(k_ctrl, ctrl_cand_b)

    pair_batch = int(pair_diff.shape[0])
    b_pair = jnp.zeros((batch_size,), dtype=jnp.int32) if pair_batch == 1 else jnp.arange(batch_size, dtype=jnp.int32)
    e_t1_vis = pair_vis_in_range[b_pair, ctrl_area, :]
    e_t1_long = pair_vis_long[b_pair, ctrl_area, :]
    e_t1_occ = pair_occ_in_range[b_pair, ctrl_area, :]
    e_t1_vis_or_long = jnp.where(
        want_long[:, None] & jnp.any(e_t1_long, axis=1, keepdims=True),
        e_t1_long,
        e_t1_vis,
    )
    e_t1 = jnp.where(want_occ[:, None], e_t1_occ, e_t1_vis_or_long)
    e_t2 = pair_in_range[b_pair, ctrl_area, :]
    e_t3 = pair_diff[b_pair, ctrl_area, :]
    area_valid_b = jnp.broadcast_to(area_valid, (batch_size, area_cap))
    enemy_cand = jnp.where(
        jnp.any(e_t1, axis=1, keepdims=True),
        e_t1,
        jnp.where(
            jnp.any(e_t2, axis=1, keepdims=True),
            e_t2,
            jnp.where(jnp.any(e_t3, axis=1, keepdims=True), e_t3, area_valid_b),
        ),
    )
    enemy_area = _sample_from_tier(k_enemy, enemy_cand)
    return ctrl_area, enemy_area


def _select_scattered_enemy_areas(
    key: PRNGKey,
    ctrl_area: jax.Array,
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    *,
    batch_size: int,
    num_agents: int,
    lo: float,
    hi: float,
    occluded_prob: float,
    long_range_prob: float,
    force_occluded_mask: jax.Array | None = None,
) -> jax.Array:
    """Sample an independent valid engagement area ``int32[B, A]`` for each agent slot relative to ``ctrl_area``."""
    k_occ, k_long, k_pick = jax.random.split(key, 3)
    area_cap = int(area_valid.shape[-1])
    pair_diff, pair_in_range, pair_vis_in_range, pair_occ_in_range, pair_vis_long = _build_engagement_pair_masks(
        walk_dist,
        area_valid,
        sight_b,
        lo=lo,
        hi=hi,
    )
    pair_batch = int(pair_diff.shape[0])
    b_pair = jnp.zeros((batch_size,), dtype=jnp.int32) if pair_batch == 1 else jnp.arange(batch_size, dtype=jnp.int32)

    e_t1_vis = pair_vis_in_range[b_pair, ctrl_area, :]
    e_t1_long = pair_vis_long[b_pair, ctrl_area, :]
    e_t1_occ = pair_occ_in_range[b_pair, ctrl_area, :]
    e_t2 = pair_in_range[b_pair, ctrl_area, :]
    e_t3 = pair_diff[b_pair, ctrl_area, :]
    area_valid_b = jnp.broadcast_to(area_valid, (batch_size, area_cap))

    want_occ = jax.random.uniform(k_occ, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(occluded_prob)
    if force_occluded_mask is not None:
        want_occ = want_occ | force_occluded_mask[:, None]
    want_long = (~want_occ) & (
        jax.random.uniform(k_long, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(long_range_prob)
    )
    has_long = jnp.any(e_t1_long, axis=1, keepdims=True)[:, None, :]
    e_t1_vis_or_long = jnp.where(
        want_long[:, :, None] & has_long,
        e_t1_long[:, None, :],
        e_t1_vis[:, None, :],
    )
    e_t1_ba = jnp.where(want_occ[:, :, None], e_t1_occ[:, None, :], e_t1_vis_or_long)
    e_fallback = jnp.where(
        jnp.any(e_t2, axis=1, keepdims=True),
        e_t2,
        jnp.where(jnp.any(e_t3, axis=1, keepdims=True), e_t3, area_valid_b),
    )
    enemy_cand_ba = jnp.where(jnp.any(e_t1_ba, axis=-1, keepdims=True), e_t1_ba, e_fallback[:, None, :])
    return _sample_from_tier(k_pick, enemy_cand_ba)


def _look_angles_toward(src_pos: jax.Array, dst_pos: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Compute ``(yaw_deg, pitch_deg)`` pointing from ``src_pos[..., 3]`` toward ``dst_pos[..., 3]``."""
    diff = dst_pos.astype(jnp.float32) - src_pos.astype(jnp.float32)
    dist_xy = jnp.maximum(jnp.hypot(diff[..., 0], diff[..., 1]), jnp.float32(_COMBAT_MIN_DIST_XY))
    yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(diff[..., 1], diff[..., 0])))
    pitch = jnp.clip(jnp.rad2deg(jnp.arctan2(diff[..., 2], dist_xy)), jnp.float32(-89.0), jnp.float32(89.0))
    return yaw.astype(jnp.float32), pitch.astype(jnp.float32)


def _sample_combat_view_angles(
    key: PRNGKey,
    state: SimState,
    new_pos: jax.Array,
    look_target: jax.Array,
    *,
    is_ctrl: jax.Array,
    active_duelists: jax.Array,
    aim_jitter_deg: float,
    off_axis_prob: float,
    pitch_stop_prob: float = 0.0,
) -> tuple[jax.Array, jax.Array]:
    """Compute initial ``(yaw, pitch)`` for duelists, applying off-axis and pitch-stop start diversity."""
    batch_size, num_agents = state.agents.alive.shape
    k_aim, k_off_m, k_off_y, k_off_p = jax.random.split(key, 4)
    base_yaw, base_pitch = _look_angles_toward(new_pos, look_target)
    yaw_jit = jax.random.uniform(
        k_aim,
        (batch_size, num_agents),
        dtype=jnp.float32,
        minval=-aim_jitter_deg,
        maxval=aim_jitter_deg,
    )
    aligned_yaw = wrap_yaw(base_yaw + yaw_jit)
    is_off_axis = jax.random.uniform(k_off_m, (batch_size,), dtype=jnp.float32) < jnp.float32(off_axis_prob)
    rand_yaw = jax.random.uniform(k_off_y, (batch_size,), dtype=jnp.float32, minval=-180.0, maxval=180.0)
    rand_pitch = jax.random.uniform(
        k_off_p,
        (batch_size,),
        dtype=jnp.float32,
        minval=-_OFF_AXIS_MAX_PITCH_DEG,
        maxval=_OFF_AXIS_MAX_PITCH_DEG,
    )
    apply_off_axis = is_ctrl & is_off_axis[:, None]
    target_yaw = jnp.where(apply_off_axis, rand_yaw[:, None], aligned_yaw)
    target_pitch = jnp.where(apply_off_axis, rand_pitch[:, None], base_pitch)
    if pitch_stop_prob > 0.0:
        k_ps_m, k_ps_s = jax.random.split(jax.random.fold_in(key, 1), 2)
        is_pitch_stop = jax.random.uniform(k_ps_m, (batch_size,), dtype=jnp.float32) < jnp.float32(pitch_stop_prob)
        ps_sign = jnp.where(
            jax.random.uniform(k_ps_s, (batch_size,), dtype=jnp.float32) < jnp.float32(0.5),
            jnp.float32(-1.0),
            jnp.float32(1.0),
        )
        pitch_stop_val = ps_sign * jnp.float32(_PITCH_STOP_DEG)
        apply_pitch_stop = is_ctrl & is_pitch_stop[:, None]
        target_yaw = jnp.where(apply_pitch_stop, aligned_yaw, target_yaw)
        target_pitch = jnp.where(apply_pitch_stop, pitch_stop_val[:, None], target_pitch)
    new_yaw = jnp.where(active_duelists, target_yaw, state.agents.yaw).astype(jnp.float32)
    new_pitch = jnp.where(active_duelists, target_pitch, state.agents.pitch).astype(jnp.float32)
    return new_yaw, new_pitch


def _apply_low_ammo_reset(
    key: PRNGKey,
    state: SimState,
    is_ctrl: jax.Array,
    *,
    low_ammo_prob: float,
) -> Any:
    """Randomly set controlled agent primary clip to ``[0, 4]`` for ``low_ammo_prob`` of duels."""
    batch_size = int(state.agents.alive.shape[0])
    k_mask, k_val = jax.random.split(key)
    is_low_ammo = jax.random.uniform(k_mask, (batch_size,), dtype=jnp.float32) < jnp.float32(low_ammo_prob)
    low_ammo_rounds = jax.random.randint(
        k_val,
        (batch_size,),
        0,
        _LOW_AMMO_MAX_ROUNDS + 1,
        dtype=jnp.int32,
    ).astype(jnp.int16)
    apply_low_ammo = is_ctrl & is_low_ammo[:, None]
    new_ammo_in_clip = jnp.where(
        apply_low_ammo,
        jnp.minimum(low_ammo_rounds[:, None], state.agents.weapon.ammo_in_clip),
        state.agents.weapon.ammo_in_clip,
    ).astype(jnp.int16)
    new_ammo_estimate = jnp.where(
        apply_low_ammo,
        new_ammo_in_clip.astype(jnp.float32),
        state.agents.weapon.ammo_estimate,
    ).astype(jnp.float32)
    return state.agents.weapon._replace(
        ammo_in_clip=new_ammo_in_clip,
        ammo_estimate=new_ammo_estimate,
    )


_MIN_RANDOM_HEALTH: Final[float] = 15.0
_CRAWL_WEAPON_LOWER_SPEED: Final[float] = 1.0


def _randomize_ctrl_weapon_state(
    key: PRNGKey,
    agents: AgentState,
    tables: SimStaticTables,
    *,
    is_ctrl: jax.Array,
    controlled_agent: int,
) -> Any:
    """Uniformly randomize controlled agent active slot (when secondary carried), clip, and reserve ammo."""
    b = int(agents.alive.shape[0])
    k_slot, k_clip, k_res = jax.random.split(key, 3)
    wt = tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    num_weapons = int(wt.clip_size.shape[0])
    cur_slot = agents.weapon.slot[:, controlled_agent]
    cur_wid = agents.weapon.weapon_id[:, controlled_agent]
    if wt.slot_weapon_id is not None and int(wt.slot_weapon_id.shape[0]) >= 2:
        sec_wid = wt.slot_weapon_id[1].astype(jnp.int32)
        has_secondary = sec_wid >= jnp.int32(0)
        pick_sec = (jax.random.uniform(k_slot, (b,), dtype=jnp.float32) < jnp.float32(0.5)) & has_secondary
        ctrl_slot = jnp.where(pick_sec, jnp.int8(1), jnp.int8(0))
        ctrl_wid = jnp.where(pick_sec, jnp.broadcast_to(sec_wid, (b,)), cur_wid).astype(jnp.int32)
    else:
        ctrl_slot = cur_slot
        ctrl_wid = cur_wid

    wid_safe = jnp.clip(ctrl_wid, 0, num_weapons - 1)
    clip_size = wt.clip_size[wid_safe].astype(jnp.int32)
    u_clip = jax.random.uniform(k_clip, (b,), dtype=jnp.float32)
    rand_clip = jnp.clip(
        jnp.floor(u_clip * (clip_size + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        clip_size,
    ).astype(jnp.int16)

    cur_res = agents.weapon.ammo_reserve[:, controlled_agent].astype(jnp.int32)
    max_res = jnp.minimum(
        jnp.maximum(cur_res, jnp.int32(0)),
        jnp.int32(MAX_SPARE_MAGS) * jnp.maximum(clip_size, jnp.int32(1)),
    )
    u_res = jax.random.uniform(k_res, (b,), dtype=jnp.float32)
    rand_res_raw = jnp.clip(
        jnp.floor(u_res * (max_res + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        max_res,
    ).astype(jnp.int16)
    is_single = (
        jnp.zeros((b,), dtype=jnp.bool_) if wt.single_round is None else wt.single_round[wid_safe].astype(jnp.bool_)
    )
    rand_spares = jnp.where(
        is_single[:, None],
        jnp.zeros((b, MAX_SPARE_MAGS), dtype=jnp.int16),
        init_spare_mags(rand_res_raw, clip_size, max_mags=MAX_SPARE_MAGS),
    )
    rand_res = jnp.where(
        is_single,
        rand_res_raw,
        jnp.sum(rand_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
    ).astype(jnp.int16)
    ctrl_spread = wt.spread_hip[wid_safe].astype(jnp.float32)
    return agents.weapon._replace(
        slot=jnp.where(is_ctrl, ctrl_slot[:, None], agents.weapon.slot).astype(jnp.int8),
        weapon_id=jnp.where(is_ctrl, ctrl_wid[:, None], agents.weapon.weapon_id).astype(jnp.int32),
        ammo_in_clip=jnp.where(is_ctrl, rand_clip[:, None], agents.weapon.ammo_in_clip).astype(jnp.int16),
        ammo_reserve=jnp.where(is_ctrl, rand_res[:, None], agents.weapon.ammo_reserve).astype(jnp.int16),
        spare_mags=jnp.where(is_ctrl[..., None], rand_spares[:, None, :], agents.weapon.spare_mags).astype(jnp.int16),
        ammo_estimate=jnp.where(
            is_ctrl,
            rand_clip[:, None].astype(jnp.float32),
            agents.weapon.ammo_estimate,
        ).astype(jnp.float32),
        spread=jnp.where(is_ctrl, ctrl_spread[:, None], agents.weapon.spread).astype(jnp.float32),
    )


def _apply_uniform_initial_state_randomization(
    key: PRNGKey,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    is_ctrl: jax.Array,
    controlled_agent: int,
) -> tuple[AgentState, jax.Array, jax.Array]:
    """Uniformly randomize the controlled agent's initial state within rule-valid bounds.

    Returns ``(updated_agents, ctrl_suppression[B], ctrl_suppression_hold[B])``.
    Pure JAX and branchless across lanes; preserves every game-rule invariant
    (prone pitch cap, stance speed caps, eye height, crouch fraction, crawling
    weapon-lowering timer, vitals bounds, and weapon/ammo consistency).
    """
    b = int(agents.alive.shape[0])
    k_stance, k_yaw, k_pitch, k_vdir, k_vspd, k_hp, k_stam, k_supp, k_weap = jax.random.split(key, 9)

    rand_stance = jax.random.randint(k_stance, (b,), 0, 3, dtype=jnp.int32).astype(jnp.int8)
    is_prone = rand_stance == jnp.int8(STANCE_PRONE)
    is_crouch = rand_stance == jnp.int8(STANCE_CROUCH)
    rand_eye_h = jnp.where(
        is_prone,
        jnp.float32(PRONE_EYE_HEIGHT),
        jnp.where(is_crouch, jnp.float32(CROUCH_EYE_HEIGHT), jnp.float32(STAND_EYE_HEIGHT)),
    ).astype(jnp.float32)
    rand_crouch_frac = jnp.where(is_crouch, jnp.float32(1.0), jnp.float32(0.0)).astype(jnp.float32)

    rand_yaw = wrap_yaw(jax.random.uniform(k_yaw, (b,), dtype=jnp.float32, minval=-180.0, maxval=180.0))
    raw_pitch = jax.random.uniform(k_pitch, (b,), dtype=jnp.float32, minval=-MAX_VIEW_PITCH, maxval=MAX_VIEW_PITCH)
    rand_pitch = jnp.where(is_prone, jnp.minimum(raw_pitch, jnp.float32(MAX_PRONE_ENTER_PITCH)), raw_pitch).astype(
        jnp.float32
    )

    speed_cap = jnp.where(
        is_prone,
        jnp.float32(PRONE_SPEED),
        jnp.where(is_crouch, jnp.float32(MAX_CROUCH_SPEED), jnp.float32(MAX_SPEED)),
    ).astype(jnp.float32)
    rand_speed = (jax.random.uniform(k_vspd, (b,), dtype=jnp.float32, minval=0.0, maxval=1.0) * speed_cap).astype(
        jnp.float32
    )
    vel_angle = jax.random.uniform(k_vdir, (b,), dtype=jnp.float32, minval=-jnp.pi, maxval=jnp.pi)
    dir_x, dir_y = jnp.cos(vel_angle).astype(jnp.float32), jnp.sin(vel_angle).astype(jnp.float32)
    ctrl_vel = jnp.stack([rand_speed * dir_x, rand_speed * dir_y, jnp.zeros((b,), dtype=jnp.float32)], axis=-1)
    ctrl_heading = jnp.where(
        (rand_speed > jnp.float32(1e-3))[:, None],
        jnp.stack([dir_x, dir_y], axis=-1),
        jnp.zeros((b, 2), dtype=jnp.float32),
    ).astype(jnp.float32)
    is_crawling = is_prone & (rand_speed > jnp.float32(_CRAWL_WEAPON_LOWER_SPEED))
    ctrl_weapon_ready = (
        jnp.where(is_crawling, jnp.float32(WEAPON_RAISE_SECONDS), jnp.float32(0.0)).astype(jnp.float32)
        if config.enable_weapon_lowering
        else jnp.zeros((b,), dtype=jnp.float32)
    )
    ctrl_crawl_time = jnp.where(is_crawling, jnp.float32(CRAWL_LOWER_SECONDS), jnp.float32(0.0)).astype(jnp.float32)

    rand_health = jax.random.uniform(
        k_hp, (b,), dtype=jnp.float32, minval=_MIN_RANDOM_HEALTH, maxval=float(FULL_HEALTH)
    )
    ctrl_stam_max = agents.motor.stamina_max[:, controlled_agent].astype(jnp.float32)
    rand_stamina = (jax.random.uniform(k_stam, (b,), dtype=jnp.float32, minval=0.0, maxval=1.0) * ctrl_stam_max).astype(
        jnp.float32
    )
    rand_supp = jax.random.uniform(k_supp, (b,), dtype=jnp.float32, minval=0.0, maxval=float(MAX_LEVEL))
    rand_supp_hold = jnp.where(rand_supp > jnp.float32(0.0), jnp.float32(HOLD_SECONDS), jnp.float32(0.0)).astype(
        jnp.float32
    )

    new_motor = agents.motor._replace(
        eye_height=jnp.where(is_ctrl, rand_eye_h[:, None], agents.motor.eye_height).astype(jnp.float32),
        crouch_frac=jnp.where(is_ctrl, rand_crouch_frac[:, None], agents.motor.crouch_frac).astype(jnp.float32),
        stance_from=jnp.where(is_ctrl, rand_stance[:, None], agents.motor.stance_from).astype(jnp.int8),
        prone_yaw=jnp.where(is_ctrl & is_prone[:, None], rand_yaw[:, None], agents.motor.prone_yaw).astype(jnp.float32),
        crawl_time=jnp.where(is_ctrl, ctrl_crawl_time[:, None], agents.motor.crawl_time).astype(jnp.float32),
        heading=jnp.where(is_ctrl[..., None], ctrl_heading[:, None, :], agents.motor.heading).astype(jnp.float32),
        weapon_ready_timer=jnp.where(is_ctrl, ctrl_weapon_ready[:, None], agents.motor.weapon_ready_timer).astype(
            jnp.float32
        ),
    )
    new_weapon = _randomize_ctrl_weapon_state(
        k_weap, agents, tables, is_ctrl=is_ctrl, controlled_agent=controlled_agent
    )
    updated_agents = agents._replace(
        vel=jnp.where(is_ctrl[..., None], ctrl_vel[:, None, :], agents.vel).astype(jnp.float32),
        yaw=jnp.where(is_ctrl, rand_yaw[:, None], agents.yaw).astype(jnp.float32),
        pitch=jnp.where(is_ctrl, rand_pitch[:, None], agents.pitch).astype(jnp.float32),
        stance=jnp.where(is_ctrl, rand_stance[:, None], agents.stance).astype(jnp.int8),
        health=jnp.where(is_ctrl, rand_health[:, None], agents.health).astype(jnp.float32),
        stamina=jnp.where(is_ctrl, rand_stamina[:, None], agents.stamina).astype(jnp.float32),
        motor=new_motor,
        weapon=new_weapon,
    )
    return updated_agents, rand_supp, rand_supp_hold


def _refresh_combat_perception(
    k_perc: PRNGKey,
    state: SimState,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    is_ctrl: jax.Array,
    rand_supp: jax.Array | None,
    rand_supp_hold: jax.Array | None,
) -> Any:
    """Recompute tick-0 perception for repositioned duelists and apply optional suppression."""
    clean_perc = state.perception._replace(
        sight_matrix=jnp.zeros_like(state.perception.sight_matrix),
        held_look_ttl=jnp.zeros_like(state.perception.held_look_ttl),
        last_seen_pos=jnp.zeros_like(state.perception.last_seen_pos),
        last_seen_tick=jnp.full_like(state.perception.last_seen_tick, jnp.int32(-1)),
    )
    perc = step_perception(k_perc, agents, clean_perc, state.world, tables, config, tick=state.tick, gear=state.gear)
    if rand_supp is not None and rand_supp_hold is not None:
        perc = perc._replace(
            suppression=jnp.where(is_ctrl, rand_supp[:, None], perc.suppression).astype(jnp.float32),
            suppression_hold_timer=jnp.where(is_ctrl, rand_supp_hold[:, None], perc.suppression_hold_timer).astype(
                jnp.float32
            ),
        )
    return perc


def _select_combat_team_masks(
    key: PRNGKey,
    raw_ally: jax.Array,
    raw_enemy: jax.Array,
    *,
    num_allies: int | None,
    num_enemies: int | None,
    randomize_team_sizes: bool,
) -> tuple[jax.Array, jax.Array]:
    """Select active ``(keep_ally[B, A], keep_enemy[B, A])`` masks, optionally sampling team sizes per lane."""
    ally_rank = jnp.cumsum(raw_ally.astype(jnp.int32), axis=1)
    enemy_rank = jnp.cumsum(raw_enemy.astype(jnp.int32), axis=1)
    if not randomize_team_sizes:
        keep_ally = raw_ally & (ally_rank <= jnp.int32(num_allies)) if num_allies is not None else raw_ally
        keep_enemy = raw_enemy & (enemy_rank <= jnp.int32(num_enemies)) if num_enemies is not None else raw_enemy
        return keep_ally, keep_enemy

    batch_size = int(raw_ally.shape[0])
    k_ally, k_enemy = jax.random.split(jax.random.fold_in(key, 3), 2)
    avail_allies = jnp.sum(raw_ally.astype(jnp.int32), axis=1)
    avail_enemies = jnp.sum(raw_enemy.astype(jnp.int32), axis=1)
    max_allies = jnp.minimum(avail_allies, jnp.int32(num_allies)) if num_allies is not None else avail_allies
    max_enemies = jnp.minimum(avail_enemies, jnp.int32(num_enemies)) if num_enemies is not None else avail_enemies

    u_ally = jax.random.uniform(k_ally, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
    lane_allies = jnp.clip(
        jnp.floor(u_ally * (max_allies + jnp.int32(1)).astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        max_allies,
    )
    min_enemies = jnp.minimum(jnp.int32(1), max_enemies)
    span_enemies = jnp.maximum(max_enemies - min_enemies + jnp.int32(1), jnp.int32(1))
    u_enemy = jax.random.uniform(k_enemy, (batch_size,), dtype=jnp.float32, minval=0.0, maxval=1.0)
    lane_enemies = jnp.clip(
        min_enemies + jnp.floor(u_enemy * span_enemies.astype(jnp.float32)).astype(jnp.int32),
        min_enemies,
        max_enemies,
    )
    return raw_ally & (ally_rank <= lane_allies[:, None]), raw_enemy & (enemy_rank <= lane_enemies[:, None])


def _compute_lane_delay_ticks_np(batch_size: int, max_contact_delay_ticks: int) -> np.ndarray:
    """Return stratified uniform per-lane contact delay ticks in ``[0, max_contact_delay_ticks]``."""
    if max_contact_delay_ticks <= 0:
        return np.zeros((batch_size,), dtype=np.int32)
    if batch_size <= 1:
        return np.full((batch_size,), max_contact_delay_ticks, dtype=np.int32)
    return (
        (np.arange(batch_size, dtype=np.int32) * np.int32(max_contact_delay_ticks)) // np.int32(batch_size - 1)
    ).astype(np.int32)


def _mask_sim_action_idle(action: SimAction, idle_mask: jax.Array) -> SimAction:
    """Replace per-agent leaves of ``action`` with idle actions where ``idle_mask[B, A]`` is True."""
    batch_size, num_agents = idle_mask.shape
    idle = idle_sim_action(batch_size, num_agents)

    def _pick(idle_leaf: jax.Array, act_leaf: jax.Array) -> jax.Array:
        expanded = idle_mask.reshape((batch_size, num_agents) + (1,) * (act_leaf.ndim - 2))
        return jnp.where(expanded, idle_leaf, act_leaf)

    core = jax.tree.map(
        _pick,
        idle._replace(pickup=None, gear_toggles=None),
        action._replace(pickup=None, gear_toggles=None),
    )
    pickup = None if action.pickup is None else jnp.where(idle_mask, jnp.bool_(False), action.pickup)
    gear_toggles = (
        None
        if action.gear_toggles is None
        else jnp.where(idle_mask[..., None], jnp.zeros_like(action.gear_toggles), action.gear_toggles)
    )
    return core._replace(pickup=pickup, gear_toggles=gear_toggles)


def _apply_contact_delay_hold(
    state: SimState,
    sim_action: SimAction,
    *,
    controlled_agent: int,
    lane_delay_ticks: jax.Array,
) -> SimAction:
    """Mask enemy NPC actions to idle while ``tick < lane_delay_ticks`` and no enemy sees the controlled team."""
    agents = state.agents
    ctrl_team = agents.team[:, controlled_agent : controlled_agent + 1]
    is_enemy = (agents.team != ctrl_team) & (agents.team != jnp.int8(TEAM_NONE))
    live_ctrl_team = (
        agents.active_mask & agents.alive & (agents.team == ctrl_team) & (agents.team != jnp.int8(TEAM_NONE))
    )
    live_enemy = agents.active_mask & agents.alive & is_enemy
    enemy_sees_ctrl = jnp.any(
        state.perception.sight_matrix & live_enemy[:, :, None] & live_ctrl_team[:, None, :],
        axis=(1, 2),
    )
    hold_lane = (state.tick < lane_delay_ticks) & (~enemy_sees_ctrl)
    return _mask_sim_action_idle(sim_action, hold_lane[:, None] & is_enemy)


def _place_combat_enemies(
    key: PRNGKey,
    *,
    ctrl_area: jax.Array,
    enemy_area: jax.Array,
    is_enemy: jax.Array,
    centers: jax.Array,
    rects: jax.Array,
    walk_dist: jax.Array,
    area_valid: jax.Array,
    sight_b: jax.Array | None,
    jitter_xy: jax.Array,
    lo: float,
    hi: float,
    occluded_prob: float,
    long_range_prob: float,
    scatter_enemies: bool,
    force_occluded_mask: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(enemy_pos[B, A, 3], enemy_area_ba[B, A], ctrl_look_target[B, 3])``."""
    batch_size, num_agents = is_enemy.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    if scatter_enemies:
        enemy_areas = _select_scattered_enemy_areas(
            jax.random.fold_in(key, 4),
            ctrl_area,
            walk_dist,
            area_valid,
            sight_b,
            batch_size=batch_size,
            num_agents=num_agents,
            lo=lo,
            hi=hi,
            occluded_prob=occluded_prob,
            long_range_prob=long_range_prob,
            force_occluded_mask=force_occluded_mask,
        )
        enemy_centers_ba = centers[b_idx[:, None], enemy_areas, :]
        enemy_rects_ba = rects[b_idx[:, None], enemy_areas, :]
        enemy_xy = _clamp_xy_to_rect(enemy_centers_ba[..., :2] + jitter_xy, enemy_rects_ba)
        enemy_pos = jnp.concatenate([enemy_xy, enemy_centers_ba[..., 2:3]], axis=-1)
        first_enemy_idx = jnp.argmax(is_enemy, axis=1)
        return enemy_pos, enemy_areas, enemy_centers_ba[b_idx, first_enemy_idx, :]

    enemy_center = centers[b_idx, enemy_area, :]
    enemy_rect = rects[b_idx, enemy_area, :]
    enemy_xy = _clamp_xy_to_rect(enemy_center[:, None, :2] + jitter_xy, enemy_rect[:, None, :])
    enemy_pos = jnp.concatenate(
        [enemy_xy, jnp.broadcast_to(enemy_center[:, None, 2:3], (batch_size, num_agents, 1))], axis=-1
    )
    enemy_area_ba = jnp.broadcast_to(enemy_area[:, None], (batch_size, num_agents))
    return enemy_pos, enemy_area_ba, enemy_center


def _reposition_for_combat(
    key: PRNGKey,
    state: SimState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    controlled_agent: int,
    lo: float,
    hi: float,
    aim_jitter_deg: float,
    enemy_spawn_jitter: float,
    max_ticks: int,
    num_allies: int | None = 0,
    num_enemies: int | None = 1,
    off_axis_prob: float = 0.5,
    occluded_prob: float = 0.25,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    pitch_stop_prob: float = 0.0,
    randomize_initial_state: bool = False,
    randomize_team_sizes: bool = False,
    scatter_enemies: bool = False,
    force_occluded_mask: jax.Array | None = None,
) -> tuple[SimState, jax.Array]:
    """Reposition active duelists to walkable engagement-range areas and refresh tick-0 perception."""
    batch_size, num_agents = state.agents.alive.shape
    k_areas, k_jit, k_view, k_ammo, k_perc = jax.random.split(key, 5)

    centers, rects, walk_dist, area_valid, sight_b = _broadcast_area_tables(tables, batch_size)
    ctrl_area, enemy_area = _select_engagement_areas(
        k_areas,
        walk_dist,
        area_valid,
        sight_b,
        batch_size=batch_size,
        lo=lo,
        hi=hi,
        occluded_prob=occluded_prob,
        long_range_prob=long_range_prob,
        force_occluded_mask=force_occluded_mask,
    )
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)
    ctrl_center = centers[b_idx, ctrl_area, :]
    ctrl_rect = rects[b_idx, ctrl_area, :]

    ctrl_team = state.agents.team[:, controlled_agent : controlled_agent + 1]
    raw_ctrl_team = state.agents.active_mask & (state.agents.team == ctrl_team) & (state.agents.team != TEAM_NONE)
    raw_enemy = state.agents.active_mask & (state.agents.team != ctrl_team) & (state.agents.team != TEAM_NONE)

    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    is_ctrl = raw_ctrl_team & (agent_idx == jnp.int32(controlled_agent))
    raw_ally = raw_ctrl_team & (~is_ctrl)
    keep_ally, keep_enemy = _select_combat_team_masks(
        key,
        raw_ally,
        raw_enemy,
        num_allies=num_allies,
        num_enemies=num_enemies,
        randomize_team_sizes=randomize_team_sizes,
    )

    is_ctrl_team = is_ctrl | keep_ally
    is_enemy = keep_enemy
    keep_mask = is_ctrl_team | is_enemy

    new_active_mask = state.agents.active_mask & keep_mask
    new_alive = state.agents.alive & keep_mask
    new_health = jnp.where(keep_mask, state.agents.health, jnp.float32(0.0)).astype(jnp.float32)

    jitter_xy = jax.random.uniform(
        k_jit,
        (batch_size, num_agents, 2),
        dtype=jnp.float32,
        minval=-enemy_spawn_jitter,
        maxval=enemy_spawn_jitter,
    )
    ctrl_xy = _clamp_xy_to_rect(ctrl_center[:, None, :2] + jitter_xy, ctrl_rect[:, None, :])
    ctrl_pos = jnp.concatenate(
        [ctrl_xy, jnp.broadcast_to(ctrl_center[:, None, 2:3], (batch_size, num_agents, 1))], axis=-1
    )
    enemy_pos, enemy_area_ba, ctrl_look_target = _place_combat_enemies(
        key,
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
        occluded_prob=occluded_prob,
        long_range_prob=long_range_prob,
        scatter_enemies=scatter_enemies,
        force_occluded_mask=force_occluded_mask,
    )

    new_pos = jnp.where(
        is_ctrl_team[..., None],
        ctrl_pos,
        jnp.where(is_enemy[..., None], enemy_pos, state.agents.pos),
    ).astype(jnp.float32)
    new_area = jnp.where(
        is_ctrl_team,
        ctrl_area[:, None],
        jnp.where(is_enemy, enemy_area_ba, state.agents.area_idx),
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
        fits_both = fits_pos & fits_settled
        snapped_pos = jnp.concatenate([new_pos[..., :2], sup_z[..., None]], axis=-1)
        new_pos = jnp.where(
            (keep_mask & (~fits_both))[..., None],
            fallback_pos,
            jnp.where(keep_mask[..., None], snapped_pos, new_pos),
        ).astype(jnp.float32)

    look_target = jnp.where(is_ctrl_team[..., None], ctrl_look_target[:, None, :], ctrl_center[:, None, :])
    new_yaw, new_pitch = _sample_combat_view_angles(
        k_view,
        state,
        new_pos,
        look_target,
        is_ctrl=is_ctrl,
        active_duelists=keep_mask,
        aim_jitter_deg=aim_jitter_deg,
        off_axis_prob=off_axis_prob,
        pitch_stop_prob=pitch_stop_prob,
    )
    new_vel = jnp.zeros_like(state.agents.vel)
    new_weapon = _apply_low_ammo_reset(k_ammo, state, is_ctrl, low_ammo_prob=low_ammo_prob)

    agents = state.agents._replace(
        pos=new_pos,
        vel=new_vel,
        yaw=new_yaw,
        pitch=new_pitch,
        health=new_health,
        alive=new_alive,
        area_idx=new_area,
        active_mask=new_active_mask,
        weapon=new_weapon,
    )
    rand_supp: jax.Array | None = None
    rand_supp_hold: jax.Array | None = None
    if randomize_initial_state:
        k_init_rand = jax.random.fold_in(key, 2)
        agents, rand_supp, rand_supp_hold = _apply_uniform_initial_state_randomization(
            k_init_rand,
            agents,
            tables,
            config,
            is_ctrl=is_ctrl,
            controlled_agent=controlled_agent,
        )
    perc = _refresh_combat_perception(
        k_perc,
        state,
        agents,
        tables,
        config,
        is_ctrl=is_ctrl,
        rand_supp=rand_supp,
        rand_supp_hold=rand_supp_hold,
    )
    new_state = state._replace(agents=agents, perception=perc)
    obs = _build_obs(new_state, config, max_ticks=max_ticks, tables=tables)
    return new_state, obs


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
    damage_reward_scale: float,
    kill_reward: float,
    death_penalty: float,
) -> _DuelStepOutcome:
    """Compute duel termination, sparse win/loss outcome reward, and dense combat shaping."""
    ctrl_team = next_state.agents.team[:, controlled_agent : controlled_agent + 1]
    is_enemy_mask = (next_state.agents.team != ctrl_team) & (next_state.agents.team != TEAM_NONE)
    prev_ctrl_team = prev_state.agents.team[:, controlled_agent : controlled_agent + 1]
    prev_enemy_mask = (prev_state.agents.team != prev_ctrl_team) & (prev_state.agents.team != TEAM_NONE)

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
    shaped_reward = (
        outcome_reward
        + jnp.float32(damage_reward_scale) * dmg
        + jnp.float32(kill_reward) * kills
        + jnp.float32(death_penalty) * deaths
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
    pitch_stop_prob: float = 0.0,
    max_contact_delay_ticks: int = 0,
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
    for name, prob in (
        ("off_axis_prob", off_axis_prob),
        ("occluded_prob", occluded_prob),
        ("low_ammo_prob", low_ammo_prob),
        ("long_range_prob", long_range_prob),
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
    aim_jitter_deg: float = 20.0,
    enemy_spawn_jitter: float = 16.0,
    num_allies: int | None = 0,
    num_enemies: int | None = 1,
    off_axis_prob: float = 0.5,
    occluded_prob: float = 0.25,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    pitch_stop_prob: float = 0.0,
    randomize_initial_state: bool = False,
    randomize_team_sizes: bool = False,
    scatter_enemies: bool = False,
    max_contact_delay_ticks: int = 0,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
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
        pitch_stop_prob=pitch_stop_prob,
        max_contact_delay_ticks=max_contact_delay_ticks,
    )

    config = replace(map_spec.config, enable_gear_toggles=True)
    rules = map_spec.rules
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)
    resolved_batch = _resolve_batch_size(map_spec.tables, batch_size)
    active_npc: NpcPolicyFn = scripted_sim_action if npc_policy is None else npc_policy
    step_obs_dim = obs_dim(config.caps)
    lane_delay_np = (
        _compute_lane_delay_ticks_np(resolved_batch, int(max_contact_delay_ticks))
        if max_contact_delay_ticks > 0
        else None
    )

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=resolved_batch,
        num_agents=1,
        max_episode_steps=int(max_ticks),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        k_base, k_combat = jax.random.split(key)
        base_state, _ = sim_reset(k_base, params, config, batch_size=resolved_batch, rules=rules)
        force_occ = (jnp.asarray(lane_delay_np, dtype=jnp.int32) > jnp.int32(0)) if lane_delay_np is not None else None
        combat_state, full_obs = _reposition_for_combat(
            k_combat,
            base_state,
            params,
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
            pitch_stop_prob=pitch_stop_prob,
            randomize_initial_state=randomize_initial_state,
            randomize_team_sizes=randomize_team_sizes,
            scatter_enemies=scatter_enemies,
            force_occluded_mask=force_occ,
        )
        ctrl_obs = extract_commander_obs(
            full_obs, combat_state, controlled_agent=controlled_agent, controlled_mask=None
        )
        return combat_state, ctrl_obs

    def _raw_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        ctrl_action = decode_flat_action(action, resolved_batch, num_agents, controlled_agent=controlled_agent)
        if state.gear is None:
            ctrl_action = ctrl_action._replace(gear_toggles=None)
        step_key, sim_action = _resolve_tick_action(
            key,
            state,
            ctrl_action,
            params,
            config=config,
            active_rules=rules,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            controlled_mask=None,
            npc_policy=active_npc,
            throw_policy=None,
        )
        if lane_delay_np is not None:
            sim_action = _apply_contact_delay_hold(
                state,
                sim_action,
                controlled_agent=controlled_agent,
                lane_delay_ticks=jnp.asarray(lane_delay_np, dtype=jnp.int32),
            )
        next_state, out = sim_step(
            step_key,
            state,
            sim_action,
            params,
            config,
            rules=rules,
            max_ticks=max_ticks,
        )
        ctrl_obs = extract_commander_obs(out.obs, next_state, controlled_agent=controlled_agent, controlled_mask=None)
        duel_out = _compute_duel_step_outcome(
            state,
            next_state,
            out,
            controlled_agent=controlled_agent,
            damage_reward_scale=damage_reward_scale,
            kill_reward=kill_reward,
            death_penalty=death_penalty,
        )
        reload_shaping = _empty_reload_and_dry_fire_shaping(
            state,
            next_state,
            action,
            controlled_agent=controlled_agent,
        )
        shaped_reward = duel_out.shaped_reward + jnp.where(
            duel_out.duel_terminated | duel_out.duel_truncated,
            jnp.float32(0.0),
            reload_shaping,
        )
        info = _finalize_step_info(out.info, ctrl_obs, None)
        info["outcome_reward"] = duel_out.outcome_reward
        info["combat_reward"] = shaped_reward
        info["terminal_timeout"] = duel_out.duel_truncated
        return next_state, make_step_out(
            ctrl_obs,
            shaped_reward,
            duel_out.duel_terminated,
            duel_out.duel_truncated,
            info=info,
        )

    step_fn: StepFn[SimState, jax.Array, SimStaticTables] = (
        auto_reset_step(_raw_step, reset_fn) if auto_reset else _raw_step
    )
    return spec, reset_fn, step_fn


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


@functools.partial(
    jax.jit,
    static_argnames=(
        "config",
        "rules",
        "mode",
        "episodes_per_map",
        "max_ticks",
        "controlled_agent",
        "lo",
        "hi",
        "aim_jitter_deg",
        "enemy_spawn_jitter",
        "num_allies",
        "num_enemies",
        "off_axis_prob",
        "occluded_prob",
        "low_ammo_prob",
        "long_range_prob",
        "pitch_stop_prob",
        "damage_reward_scale",
        "kill_reward",
        "death_penalty",
        "policy_meta",
        "lower_meta",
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
    mode: ExamMode,
    episodes_per_map: int,
    max_ticks: int,
    controlled_agent: int,
    lo: float,
    hi: float,
    aim_jitter_deg: float,
    enemy_spawn_jitter: float,
    num_allies: int | None,
    num_enemies: int | None,
    off_axis_prob: float,
    occluded_prob: float,
    low_ammo_prob: float,
    long_range_prob: float,
    pitch_stop_prob: float,
    damage_reward_scale: float,
    kill_reward: float,
    death_penalty: float,
    policy_meta: _PolicyStaticMeta | None,
    lower_meta: _PolicyStaticMeta | None,
) -> _ExamBatchOut:
    """Module-level compiled batched L0 1v1 combat duel rollout (zero nested ``jax.jit``)."""
    k_reset, k_combat, k_scan = jax.random.split(key, 3)
    base_state, _ = sim_reset(k_reset, tables, config, batch_size=episodes_per_map, rules=rules)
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
        pitch_stop_prob=pitch_stop_prob,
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
                FLAT_ACTION_DIM if policy_meta is None else min(policy_meta.action_dim, FLAT_ACTION_DIM),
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
    )

    tick_keys = jax.random.split(k_scan, max_ticks)

    def _body(carry: _CombatExamCarry, tick_key: PRNGKey) -> tuple[_CombatExamCarry, None]:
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
        )
        next_state, out = sim_step(
            step_key,
            carry.state,
            action,
            tables,
            config,
            rules=rules,
            max_ticks=max_ticks,
        )
        duel_out = _compute_duel_step_outcome(
            carry.state,
            next_state,
            out,
            controlled_agent=controlled_agent,
            damage_reward_scale=damage_reward_scale,
            kill_reward=kill_reward,
            death_penalty=death_penalty,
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
        )
        return next_carry, None

    final_carry, _ = jax.lax.scan(_body, init_carry, tick_keys)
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
    )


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
    aim_jitter_deg: float = 20.0,
    enemy_spawn_jitter: float = 16.0,
    off_axis_prob: float = 0.5,
    occluded_prob: float = 0.25,
    low_ammo_prob: float = _DEFAULT_LOW_AMMO_PROB,
    long_range_prob: float = _DEFAULT_LONG_RANGE_PROB,
    pitch_stop_prob: float = 0.0,
) -> CoreExamMetrics:
    """Evaluate a policy or baseline in the pure-JAX L0 1v1 combat duel env on ``map_spec``."""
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
        pitch_stop_prob=pitch_stop_prob,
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
    batch_out = _eval_l0_combat_rollout_jit(
        key,
        map_spec.tables,
        policy_params,
        policy_obs_norm,
        lower_params=lower_params,
        lower_obs_norm=lower_obs_norm,
        config=map_spec.config,
        rules=map_spec.rules,
        mode=mode,
        episodes_per_map=cfg.episodes_per_map,
        max_ticks=int(max_ticks),
        controlled_agent=controlled_agent,
        lo=lo,
        hi=hi,
        aim_jitter_deg=float(aim_jitter_deg),
        enemy_spawn_jitter=float(enemy_spawn_jitter),
        num_allies=num_allies,
        num_enemies=num_enemies,
        off_axis_prob=float(off_axis_prob),
        occluded_prob=float(occluded_prob),
        low_ammo_prob=float(low_ammo_prob),
        long_range_prob=float(long_range_prob),
        pitch_stop_prob=float(pitch_stop_prob),
        damage_reward_scale=float(damage_reward_scale),
        kill_reward=float(kill_reward),
        death_penalty=float(death_penalty),
        policy_meta=policy_meta,
        lower_meta=lower_meta,
    )

    return _metrics_from_batch_out(batch_out, cfg.episodes_per_map)


__all__ = [
    "DEFAULT_EARLY_STOP_CONFIG",
    "DEFAULT_EXAM_CONFIG",
    "DEFAULT_EXAM_MAX_TICKS",
    "CoreExamConfig",
    "CoreExamMetrics",
    "EarlyStopConfig",
    "EarlyStopDecision",
    "EarlyStopTracker",
    "ExamMode",
    "evaluate_l0_combat_on_map",
    "evaluate_l0_directive_on_map",
    "evaluate_policy_on_map",
    "make_l0_combat_env_from_map_spec",
    "run_core_exam",
]
