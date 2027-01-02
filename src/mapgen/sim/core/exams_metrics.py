"""Configuration, metrics, early stopping, diagnostics, and JSON reporting for core exams.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.sim.core._movement_constants import wrap_yaw
from mapgen.sim.core.ballistics import RELOAD_NONE, agent_eye_heights, stance_chest_heights
from mapgen.sim.core.state import STANCE_CROUCH, TEAM_NONE, WEAPON_SLOT_KNIFE, WEAPON_SLOT_SECONDARY, SimState
from mapgen.sim.core.step_actions import SimAction

type ExamMode = Literal["policy", "scripted", "random", "idle"]

_VALID_EXAM_MODES: Final[frozenset[str]] = frozenset({"policy", "scripted", "random", "idle"})
_LIVES_RATIO_EPS: Final[float] = 1e-6
_ELO_BASE: Final[float] = 1000.0
_ELO_SCALE: Final[float] = 400.0
_ELO_PROB_CLIP: Final[float] = 0.01
_DEFAULT_LEVEL1_STRIDE: Final[int] = 6
_COMBAT_MIN_DIST_XY: Final[float] = 1e-3
_EXTREME_PITCH_DEG: Final[float] = 60.0
_AIM_VISIBLE_MIN_SECONDS: Final[float] = 1.0
_STUCK_WALK_CMD_THRESHOLD: Final[float] = 0.25
_STUCK_WALK_SPEED_FRAC: Final[float] = 0.25
_STUCK_WALK_BASE_SPEED: Final[float] = 145.0
_STUCK_WALK_MIN_SPEED: Final[float] = 20.0
_PITCH_HIST_MIN_DEG: Final[int] = -90
_PITCH_HIST_MAX_DEG: Final[int] = 90
_PITCH_HIST_BINS: Final[int] = _PITCH_HIST_MAX_DEG - _PITCH_HIST_MIN_DEG + 1
_ANGLE_HIST_BINS: Final[int] = 181
_SPEED_HIST_MAX_U_S: Final[int] = 300
_SPEED_HIST_BINS: Final[int] = _SPEED_HIST_MAX_U_S + 1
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
    deterministic: bool = True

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
    """Aggregated episode metrics returned by hold-out exam evaluation.

    Evaluation defaults to deterministic inference (``CoreExamConfig.deterministic=True``:
    ``tanh(mean)`` for continuous channels and ``logit > 0`` / ``p > 0.5`` in ``{0.0, 1.0}``
    for Bernoulli binary heads, matching frozen-L0 and live inference). Setting
    ``deterministic=False`` samples from the policy distribution so sampled vs deterministic
    binary trigger rates (``fire_order_frac``, ``empty_mag_reload_frac``, ``loaded_reload_frac``)
    can be compared directly on the same checkpoint.

    Diagnostic field notes:

    - ``fire_order_frac``: share of alive ticks where the evaluated bot ordered fire.
    - ``no_vis_fire_frac``: share of alive fire-order ticks where no enemy was visible
      to the firing bot at action time (``0.0`` if the bot never ordered fire).
    - ``loaded_reload_frac``: share of alive ticks where the evaluated bot ordered reload
      while holding a weapon with ``ammo_in_clip > 0`` and ``reload_kind == RELOAD_NONE``.
    - ``no_vis_median_pitch_deg``: 1-degree-binned median view pitch (deg) across alive
      ticks with no enemy visible (``0.0`` if none). Uses the simulator view-pitch sign
      convention in ``[-89, +89]`` degrees where positive pitch looks up (``+Z``) and
      negative pitch looks down (``-Z``).
    """

    win_rate: float
    mean_reward: float
    kills_per_episode: float
    deaths_per_episode: float
    lives_ratio: float
    objectives_per_round: float
    damage_dealt_per_episode: float
    episodes: int
    cache_damage_per_episode: float = 0.0
    frags_thrown_per_episode: float = 0.0
    ordnance_thrown_per_episode: tuple[float, ...] = ()
    extreme_pitch_frac: float = 0.0
    no_vis_extreme_pitch_frac: float = 0.0
    aim_yaw_error_deg: float = 0.0
    aim_pitch_error_deg: float = 0.0
    empty_mag_reload_frac: float = 0.0
    team_kills_per_episode: float = 0.0
    stuck_walk_frac: float = 0.0
    directive_progress_u: float = 0.0
    fire_order_frac: float = 0.0
    no_vis_fire_frac: float = 0.0
    loaded_reload_frac: float = 0.0
    no_vis_median_pitch_deg: float = 0.0
    crouch_frac: float = 0.0
    no_vis_crouch_frac: float = 0.0
    no_vis_median_speed_u_s: float = 0.0
    target_route_angle_deg: float = 0.0
    pistol_tick_frac: float = 0.0
    knife_tick_frac: float = 0.0
    fire_aim_yaw_error_deg: float = 0.0
    fire_aim_pitch_error_deg: float = 0.0
    no_order_win_rate: float = 0.0
    no_order_objectives_per_round: float = 0.0
    order_win_rate_delta: float = 0.0
    order_obj_delta: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.ordnance_thrown_per_episode, tuple):
            object.__setattr__(
                self,
                "ordnance_thrown_per_episode",
                tuple(float(v) for v in self.ordnance_thrown_per_episode),
            )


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
    fire_order_ticks: jax.Array | None = None  # float32[B]
    no_vis_fire_ticks: jax.Array | None = None  # float32[B]
    loaded_reload_ticks: jax.Array | None = None  # float32[B]
    no_vis_pitch_hist: jax.Array | None = None  # int32[B, 181]
    crouch_ticks: jax.Array | None = None  # float32[B]
    no_vis_crouch_ticks: jax.Array | None = None  # float32[B]
    no_vis_speed_hist: jax.Array | None = None  # int32[B, 301]
    target_route_angle_hist: jax.Array | None = None  # int32[B, 181]
    cache_damage: jax.Array | None = None  # float32[B]
    frags_thrown: jax.Array | None = None  # float32[B]
    ordnance_thrown: jax.Array | None = None  # float32[B, 8] per-kind throws for ORD_FRAG..ORD_GL_40MM_SMOKE
    pistol_ticks: jax.Array | None = None  # float32[B]
    knife_ticks: jax.Array | None = None  # float32[B]
    fire_aim_yaw_error_sum: jax.Array | None = None  # float32[B]
    fire_aim_pitch_error_sum: jax.Array | None = None  # float32[B]
    fire_aim_ticks: jax.Array | None = None  # float32[B]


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


def _sees_any_enemy(state: SimState) -> jax.Array:
    """Return ``bool[B, A]`` indicating whether each agent currently sees at least one live enemy."""
    agents = state.agents
    enemy_pair = (
        state.perception.sight_matrix
        & (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
        & agents.alive[:, None, :]
    )
    return jnp.any(enemy_pair, axis=-1)


def _loaded_reload_flags(
    prev_state: SimState,
    action: SimAction,
) -> jax.Array:
    """Return ``bool[B, A]`` where an alive agent orders reload with ``ammo_in_clip > 0`` and not reloading."""
    w = prev_state.agents.weapon
    return (
        prev_state.agents.active_mask
        & prev_state.agents.alive
        & (w.weapon_id >= jnp.int32(0))
        & (w.ammo_in_clip > jnp.int16(0))
        & (w.reload_kind == jnp.int8(RELOAD_NONE))
        & action.combat.reload.astype(jnp.bool_)
    )


def _no_vis_pitch_hist_increment(
    pitch: jax.Array,
    no_vis_alive: jax.Array,
) -> jax.Array:
    """Return ``int32[B, 181]`` 1-degree ``[-90..+90]`` pitch histogram counts for alive no-vis ticks."""
    bin_idx = jnp.clip(
        jnp.rint(pitch.astype(jnp.float32)).astype(jnp.int32) - jnp.int32(_PITCH_HIST_MIN_DEG),
        jnp.int32(0),
        jnp.int32(_PITCH_HIST_BINS - 1),
    )
    one_hot = jax.nn.one_hot(bin_idx, _PITCH_HIST_BINS, dtype=jnp.int32)
    if pitch.ndim == 2:
        masked = jnp.where(no_vis_alive[..., None], one_hot, jnp.int32(0))
        return jnp.sum(masked, axis=1, dtype=jnp.int32)
    return jnp.where(no_vis_alive[..., None], one_hot, jnp.int32(0))


def _median_pitch_from_hist(hist_np: np.ndarray) -> float:
    """Return the median pitch in degrees from a 1-degree ``[-90..+90]`` count histogram, or ``0.0`` if empty."""
    counts = np.sum(np.asarray(hist_np, dtype=np.int64), axis=0)
    total = int(np.sum(counts))
    if total <= 0:
        return 0.0
    cdf = np.cumsum(counts)
    lo_bin = int(np.searchsorted(cdf, (total - 1) // 2, side="right"))
    hi_bin = int(np.searchsorted(cdf, total // 2, side="right"))
    return 0.5 * float(lo_bin + hi_bin) + float(_PITCH_HIST_MIN_DEG)


def _median_speed_from_hist(hist_np: np.ndarray) -> float:
    """Return the median horizontal speed (u/s) from a 1 u/s ``[0..300]`` count histogram, or ``0.0`` if empty."""
    counts = np.sum(np.asarray(hist_np, dtype=np.int64), axis=0)
    total = int(np.sum(counts))
    if total <= 0:
        return 0.0
    cdf = np.cumsum(counts)
    lo_bin = int(np.searchsorted(cdf, (total - 1) // 2, side="right"))
    hi_bin = int(np.searchsorted(cdf, total // 2, side="right"))
    return 0.5 * float(lo_bin + hi_bin)


def _angle_hist_increment(
    angles_deg: jax.Array,
    valid_mask: jax.Array,
) -> jax.Array:
    """Return ``int32[B, 181]`` 1-degree ``[0..180]`` angle histogram counts for valid samples."""
    bin_idx = jnp.clip(
        jnp.rint(angles_deg.astype(jnp.float32)).astype(jnp.int32),
        jnp.int32(0),
        jnp.int32(_ANGLE_HIST_BINS - 1),
    )
    one_hot = jax.nn.one_hot(bin_idx, _ANGLE_HIST_BINS, dtype=jnp.int32)
    if angles_deg.ndim == 2:
        masked = jnp.where(valid_mask[..., None], one_hot, jnp.int32(0))
        return jnp.sum(masked, axis=1, dtype=jnp.int32)
    return jnp.where(valid_mask[..., None], one_hot, jnp.int32(0))


def _median_angle_from_hist(hist_np: np.ndarray) -> float:
    """Return the median angle in degrees from a 1-degree ``[0..180]`` count histogram, or ``0.0`` if empty."""
    arr = np.asarray(hist_np, dtype=np.int64)
    counts = arr if arr.ndim == 1 else np.sum(arr, axis=0)
    total = int(np.sum(counts))
    if total <= 0:
        return 0.0
    cdf = np.cumsum(counts)
    lo_bin = int(np.searchsorted(cdf, (total - 1) // 2, side="right"))
    hi_bin = int(np.searchsorted(cdf, total // 2, side="right"))
    return 0.5 * float(lo_bin + hi_bin)


def _tick_no_vis_crouch_and_speed(
    next_state: SimState,
    *,
    no_vis_alive_ctrl: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(no_vis_crouch_ticks[B], no_vis_speed_hist[B, 301])`` for alive no-vis ticks."""
    crouched = no_vis_alive_ctrl & (next_state.agents.stance == jnp.int8(STANCE_CROUCH))
    tick_crouch = jnp.sum(crouched.astype(jnp.float32), axis=-1)
    speed_xy = jnp.hypot(next_state.agents.vel[..., 0], next_state.agents.vel[..., 1]).astype(jnp.float32)
    speed_bin = jnp.clip(
        jnp.rint(speed_xy).astype(jnp.int32),
        jnp.int32(0),
        jnp.int32(_SPEED_HIST_BINS - 1),
    )
    one_hot = jax.nn.one_hot(speed_bin, _SPEED_HIST_BINS, dtype=jnp.int32)
    masked = jnp.where(no_vis_alive_ctrl[..., None], one_hot, jnp.int32(0))
    tick_speed_hist = jnp.sum(masked, axis=1, dtype=jnp.int32)
    return tick_crouch, tick_speed_hist


def _tick_fire_reload_pitch_diagnostics(
    prev_state: SimState,
    next_state: SimState,
    action: SimAction,
    *,
    alive_ctrl: jax.Array,
    no_vis_alive_ctrl: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return ``(fire_ticks[B], no_vis_fire_ticks[B], loaded_reload_ticks[B], no_vis_pitch_hist[B, 181])``."""
    prev_sees_enemy = _sees_any_enemy(prev_state)
    fire_ordered = alive_ctrl & action.combat.fire.astype(jnp.bool_)
    no_vis_fire = fire_ordered & (~prev_sees_enemy)
    loaded_reload = alive_ctrl & _loaded_reload_flags(prev_state, action)
    tick_fire = jnp.sum(fire_ordered.astype(jnp.float32), axis=-1)
    tick_no_vis_fire = jnp.sum(no_vis_fire.astype(jnp.float32), axis=-1)
    tick_loaded_reload = jnp.sum(loaded_reload.astype(jnp.float32), axis=-1)
    tick_pitch_hist = _no_vis_pitch_hist_increment(next_state.agents.pitch, no_vis_alive_ctrl)
    return tick_fire, tick_no_vis_fire, tick_loaded_reload, tick_pitch_hist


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


def _tick_weapon_slot_counts(
    next_state: SimState,
    *,
    alive_ctrl: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(pistol_ticks[B], knife_ticks[B])`` for alive controlled agents."""
    slot = next_state.agents.weapon.slot
    pistol = alive_ctrl & (slot == jnp.int8(WEAPON_SLOT_SECONDARY))
    knife = alive_ctrl & (slot == jnp.int8(WEAPON_SLOT_KNIFE))
    return (
        jnp.sum(pistol.astype(jnp.float32), axis=-1),
        jnp.sum(knife.astype(jnp.float32), axis=-1),
    )


def _tick_aim_and_reload_diagnostics(
    prev_state: SimState,
    next_state: SimState,
    action: SimAction,
    prev_streak: jax.Array,
    *,
    active_ctrl: jax.Array,
    alive_ctrl: jax.Array,
    min_visible_ticks: int,
) -> tuple[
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
    """Compute per-agent streak update and per-lane aim, firing-aim, no-vis pitch, and empty-mag increments."""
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
    fire_aim_eligible = alive_ctrl & sees_enemy & action.combat.fire.astype(jnp.bool_)
    tick_fire_aim_yaw = jnp.sum(jnp.where(fire_aim_eligible, abs_yaw_err, jnp.float32(0.0)), axis=-1)
    tick_fire_aim_pitch = jnp.sum(jnp.where(fire_aim_eligible, abs_pitch_err, jnp.float32(0.0)), axis=-1)
    tick_fire_aim_ticks = jnp.sum(fire_aim_eligible.astype(jnp.float32), axis=-1)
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
        tick_fire_aim_yaw,
        tick_fire_aim_pitch,
        tick_fire_aim_ticks,
    )


def _sum_optional_f32(arr: Any | None) -> float:
    """Return the float32 scalar sum of an optional host array, or ``0.0``."""
    if arr is None:
        return 0.0
    return float(np.sum(np.asarray(arr, dtype=np.float32)))


def _optional_batch_diagnostics(
    host_out: _ExamBatchOut,
    total_alive: float,
) -> tuple[float, float, float, float, float, float]:
    """Summarize optional movement, directive, fire, reload, and no-vis pitch diagnostics from host arrays."""
    total_walk = _sum_optional_f32(host_out.walk_cmd_ticks)
    stuck_walk_frac = _sum_optional_f32(host_out.stuck_walk_ticks) / total_walk if total_walk > 0.0 else 0.0
    directive_progress_u = (
        float(np.mean(np.asarray(host_out.directive_progress_u, dtype=np.float32)))
        if host_out.directive_progress_u is not None
        else 0.0
    )
    total_fire_orders = _sum_optional_f32(host_out.fire_order_ticks)
    fire_order_frac = total_fire_orders / total_alive if total_alive > 0.0 else 0.0
    no_vis_fire_frac = (
        _sum_optional_f32(host_out.no_vis_fire_ticks) / total_fire_orders if total_fire_orders > 0.0 else 0.0
    )
    loaded_reload_frac = _sum_optional_f32(host_out.loaded_reload_ticks) / total_alive if total_alive > 0.0 else 0.0
    no_vis_median_pitch_deg = (
        _median_pitch_from_hist(np.asarray(host_out.no_vis_pitch_hist, dtype=np.int32))
        if host_out.no_vis_pitch_hist is not None
        else 0.0
    )
    return (
        stuck_walk_frac,
        directive_progress_u,
        fire_order_frac,
        no_vis_fire_frac,
        loaded_reload_frac,
        no_vis_median_pitch_deg,
    )


def _no_vis_crouch_and_speed_summary(
    host_out: _ExamBatchOut,
    total_no_vis_alive: float,
) -> tuple[float, float]:
    """Summarize optional no-vis crouch fraction and median horizontal speed (u/s) from host arrays."""
    no_vis_crouch_frac = (
        _sum_optional_f32(host_out.no_vis_crouch_ticks) / total_no_vis_alive if total_no_vis_alive > 0.0 else 0.0
    )
    no_vis_median_speed_u_s = (
        _median_speed_from_hist(np.asarray(host_out.no_vis_speed_hist, dtype=np.int32))
        if host_out.no_vis_speed_hist is not None
        else 0.0
    )
    return no_vis_crouch_frac, no_vis_median_speed_u_s


def _metrics_from_batch_out(batch_out: _ExamBatchOut, episodes: int) -> CoreExamMetrics:
    """Transfer raw per-lane rollout vectors to host in a single batched D2H copy and summarize."""
    host_out: _ExamBatchOut = jax.device_get(batch_out)
    won_np = np.asarray(host_out.won, dtype=np.float32)
    rew_np = np.asarray(host_out.total_reward, dtype=np.float32)
    kills_np = np.asarray(host_out.kills, dtype=np.float32)
    team_kills_np = np.asarray(host_out.team_kills, dtype=np.float32)
    deaths_np = np.asarray(host_out.deaths, dtype=np.float32)
    obj_np = np.asarray(host_out.objectives, dtype=np.float32)
    dmg_np = np.asarray(host_out.damage_dealt, dtype=np.float32)
    extreme_np = np.asarray(host_out.extreme_pitch_ticks, dtype=np.float32)
    alive_np = np.asarray(host_out.alive_ticks, dtype=np.float32)
    no_vis_extreme_np = np.asarray(host_out.no_vis_extreme_pitch_ticks, dtype=np.float32)
    no_vis_alive_np = np.asarray(host_out.no_vis_alive_ticks, dtype=np.float32)
    aim_yaw_np = np.asarray(host_out.aim_yaw_error_sum, dtype=np.float32)
    aim_pitch_np = np.asarray(host_out.aim_pitch_error_sum, dtype=np.float32)
    aim_vis_np = np.asarray(host_out.aim_visible_ticks, dtype=np.float32)
    empty_rel_np = np.asarray(host_out.empty_mag_reload_ticks, dtype=np.float32)
    empty_np = np.asarray(host_out.empty_mag_ticks, dtype=np.float32)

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
    (
        stuck_walk_frac,
        directive_progress_u,
        fire_order_frac,
        no_vis_fire_frac,
        loaded_reload_frac,
        no_vis_median_pitch_deg,
    ) = _optional_batch_diagnostics(host_out, total_alive)
    crouch_frac = _sum_optional_f32(host_out.crouch_ticks) / total_alive if total_alive > 0.0 else 0.0
    no_vis_crouch_frac, no_vis_median_speed_u_s = _no_vis_crouch_and_speed_summary(host_out, total_no_vis_alive)
    pistol_tick_frac = _sum_optional_f32(host_out.pistol_ticks) / total_alive if total_alive > 0.0 else 0.0
    knife_tick_frac = _sum_optional_f32(host_out.knife_ticks) / total_alive if total_alive > 0.0 else 0.0
    total_fire_aim = _sum_optional_f32(host_out.fire_aim_ticks)
    fire_aim_yaw_error_deg = (
        _sum_optional_f32(host_out.fire_aim_yaw_error_sum) / total_fire_aim if total_fire_aim > 0.0 else 0.0
    )
    fire_aim_pitch_error_deg = (
        _sum_optional_f32(host_out.fire_aim_pitch_error_sum) / total_fire_aim if total_fire_aim > 0.0 else 0.0
    )
    target_route_angle_deg = (
        _median_angle_from_hist(np.asarray(host_out.target_route_angle_hist, dtype=np.int32))
        if host_out.target_route_angle_hist is not None
        else 0.0
    )
    cache_damage_ep = (
        float(np.mean(np.asarray(host_out.cache_damage, dtype=np.float32)))
        if host_out.cache_damage is not None
        else 0.0
    )
    frags_thrown_ep = (
        float(np.mean(np.asarray(host_out.frags_thrown, dtype=np.float32)))
        if host_out.frags_thrown is not None
        else 0.0
    )
    ord_thrown_ep: tuple[float, ...] = (
        tuple(float(v) for v in np.mean(np.asarray(host_out.ordnance_thrown, dtype=np.float32), axis=0))
        if host_out.ordnance_thrown is not None
        else ()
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
        cache_damage_per_episode=float(cache_damage_ep),
        frags_thrown_per_episode=float(frags_thrown_ep),
        ordnance_thrown_per_episode=ord_thrown_ep,
        extreme_pitch_frac=float(extreme_pitch_frac),
        no_vis_extreme_pitch_frac=float(no_vis_extreme_pitch_frac),
        aim_yaw_error_deg=float(aim_yaw_error_deg),
        aim_pitch_error_deg=float(aim_pitch_error_deg),
        empty_mag_reload_frac=float(empty_mag_reload_frac),
        team_kills_per_episode=float(np.mean(team_kills_np)),
        stuck_walk_frac=float(stuck_walk_frac),
        directive_progress_u=float(directive_progress_u),
        fire_order_frac=float(fire_order_frac),
        no_vis_fire_frac=float(no_vis_fire_frac),
        loaded_reload_frac=float(loaded_reload_frac),
        no_vis_median_pitch_deg=float(no_vis_median_pitch_deg),
        crouch_frac=float(crouch_frac),
        no_vis_crouch_frac=float(no_vis_crouch_frac),
        no_vis_median_speed_u_s=float(no_vis_median_speed_u_s),
        target_route_angle_deg=float(target_route_angle_deg),
        pistol_tick_frac=float(pistol_tick_frac),
        knife_tick_frac=float(knife_tick_frac),
        fire_aim_yaw_error_deg=float(fire_aim_yaw_error_deg),
        fire_aim_pitch_error_deg=float(fire_aim_pitch_error_deg),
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
    cache_dmg_ep = sum(m.cache_damage_per_episode * m.episodes for m in items) / total_ep
    frags_thrown_ep = sum(m.frags_thrown_per_episode * m.episodes for m in items) / total_ep
    ord_len = max((len(m.ordnance_thrown_per_episode) for m in items), default=0)
    ord_thrown_ep: tuple[float, ...] = (
        tuple(
            sum(
                (m.ordnance_thrown_per_episode[k] if k < len(m.ordnance_thrown_per_episode) else 0.0) * m.episodes
                for m in items
            )
            / total_ep
            for k in range(ord_len)
        )
        if ord_len > 0
        else ()
    )
    extreme_pitch_frac = sum(m.extreme_pitch_frac * m.episodes for m in items) / total_ep
    no_vis_extreme_pitch_frac = sum(m.no_vis_extreme_pitch_frac * m.episodes for m in items) / total_ep
    aim_yaw_error_deg = sum(m.aim_yaw_error_deg * m.episodes for m in items) / total_ep
    aim_pitch_error_deg = sum(m.aim_pitch_error_deg * m.episodes for m in items) / total_ep
    empty_mag_reload_frac = sum(m.empty_mag_reload_frac * m.episodes for m in items) / total_ep
    stuck_walk_frac = sum(m.stuck_walk_frac * m.episodes for m in items) / total_ep
    directive_progress_u = sum(m.directive_progress_u * m.episodes for m in items) / total_ep
    fire_order_frac = sum(m.fire_order_frac * m.episodes for m in items) / total_ep
    no_vis_fire_frac = sum(m.no_vis_fire_frac * m.episodes for m in items) / total_ep
    loaded_reload_frac = sum(m.loaded_reload_frac * m.episodes for m in items) / total_ep
    no_vis_median_pitch_deg = sum(m.no_vis_median_pitch_deg * m.episodes for m in items) / total_ep
    crouch_frac = sum(m.crouch_frac * m.episodes for m in items) / total_ep
    no_vis_crouch_frac = sum(m.no_vis_crouch_frac * m.episodes for m in items) / total_ep
    no_vis_median_speed_u_s = sum(m.no_vis_median_speed_u_s * m.episodes for m in items) / total_ep
    target_route_angle_deg = sum(m.target_route_angle_deg * m.episodes for m in items) / total_ep
    pistol_tick_frac = sum(m.pistol_tick_frac * m.episodes for m in items) / total_ep
    knife_tick_frac = sum(m.knife_tick_frac * m.episodes for m in items) / total_ep
    fire_aim_yaw_error_deg = sum(m.fire_aim_yaw_error_deg * m.episodes for m in items) / total_ep
    fire_aim_pitch_error_deg = sum(m.fire_aim_pitch_error_deg * m.episodes for m in items) / total_ep
    no_order_win_rate = sum(m.no_order_win_rate * m.episodes for m in items) / total_ep
    no_order_objectives_per_round = sum(m.no_order_objectives_per_round * m.episodes for m in items) / total_ep
    order_win_rate_delta = sum(m.order_win_rate_delta * m.episodes for m in items) / total_ep
    order_obj_delta = sum(m.order_obj_delta * m.episodes for m in items) / total_ep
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
        cache_damage_per_episode=float(cache_dmg_ep),
        frags_thrown_per_episode=float(frags_thrown_ep),
        ordnance_thrown_per_episode=ord_thrown_ep,
        extreme_pitch_frac=float(extreme_pitch_frac),
        no_vis_extreme_pitch_frac=float(no_vis_extreme_pitch_frac),
        aim_yaw_error_deg=float(aim_yaw_error_deg),
        aim_pitch_error_deg=float(aim_pitch_error_deg),
        empty_mag_reload_frac=float(empty_mag_reload_frac),
        team_kills_per_episode=float(team_kills_ep),
        stuck_walk_frac=float(stuck_walk_frac),
        directive_progress_u=float(directive_progress_u),
        fire_order_frac=float(fire_order_frac),
        no_vis_fire_frac=float(no_vis_fire_frac),
        loaded_reload_frac=float(loaded_reload_frac),
        no_vis_median_pitch_deg=float(no_vis_median_pitch_deg),
        crouch_frac=float(crouch_frac),
        no_vis_crouch_frac=float(no_vis_crouch_frac),
        no_vis_median_speed_u_s=float(no_vis_median_speed_u_s),
        target_route_angle_deg=float(target_route_angle_deg),
        pistol_tick_frac=float(pistol_tick_frac),
        knife_tick_frac=float(knife_tick_frac),
        fire_aim_yaw_error_deg=float(fire_aim_yaw_error_deg),
        fire_aim_pitch_error_deg=float(fire_aim_pitch_error_deg),
        no_order_win_rate=float(no_order_win_rate),
        no_order_objectives_per_round=float(no_order_objectives_per_round),
        order_win_rate_delta=float(order_win_rate_delta),
        order_obj_delta=float(order_obj_delta),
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
