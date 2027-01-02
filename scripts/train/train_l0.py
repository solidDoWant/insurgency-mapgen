#!/usr/bin/env python3
"""Parameterized v2 Level-0 (motor/combat/directive) training script over the unified JAX core."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

if TYPE_CHECKING:
    from mapgen.sim.core.checkpoint import LoadedCorePolicy
    from mapgen.sim.core.map_bridge import MapSpec
    from mapgen.sim.core.train_runner import CoreTrainConfig, CoreTrainResult, StagedEnvParamsCache

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from _common import (  # noqa: E402
    BASELINE_CACHE_FILENAME,
    BEST_SYMLINK_NAME,
    EXAM_8V8_MAP_NAMES,
    FIT_MAP_NAMES,
    LATEST_CHECKPOINT_NAME,
    SUMMARY_FILENAME,
    ExamBaselineCache,
    ReplayExportHandle,
    _snapshot_best,
    _sync_dashboard_exams,
    add_common_cli_args,
    build_core_train_config,
    configure_jax_cache,
    discover_maps,
    evaluate_cached_l0_combat_exam,
    evaluate_cached_team_exam,
    evaluate_l0_multi_threat_exam_entry,
    evaluate_l0_obedience_exam_entry,
    evaluate_l0_pass_exams,
    exam_gate_score,
    flush_background_replay_writes,
    load_map_specs_with_rules,
    parse_csv_names,
    resolve_checkpoint_path,
    resolve_pass_checkpoint_name,
    spawn_pass_replay_export,
    summarize_replay_exit_code,
    trim_process_heap,
    try_load_core_policy,
    wait_for_replay_exports,
    write_summary_json,
)

from mapgen.sim.rl_bptt_schedule import resolve_staged_bptt_schedule_for_passes  # noqa: E402

_DEFAULT_EVAL_TEAM_EXAM = evaluate_cached_team_exam
_DEFAULT_EVAL_COMBAT_EXAM = evaluate_cached_l0_combat_exam
_DEFAULT_EVAL_OBEDIENCE_EXAM = evaluate_l0_obedience_exam_entry


@dataclass(frozen=True, slots=True)
class L0CurriculumPass:
    """One pass of the progressive sight-in -> ramp -> full-combat Level-0 curriculum."""

    name: str
    num_allies: int
    num_enemies: int
    randomize_team_sizes: bool
    scatter_enemies: bool
    randomize_initial_state: bool
    aim_jitter_deg: float
    engagement_range: tuple[float, float]
    max_contact_delay_ticks: int
    horizon: int
    learning_rate: float
    clip_eps: float
    ent_coef: float
    max_ticks: int
    occluded_prob: float = 0.25
    off_axis_prob: float = 0.5
    low_ammo_prob: float = 0.3
    long_range_prob: float = 0.3
    elevated_prob: float = 0.0
    pitch_stop_prob: float = 0.0
    directive_dropout_prob: float = 0.0
    train_num_agents: int | None = None
    enable_doors: bool = True
    enable_pickups: bool = True
    enable_objectives: bool = True
    enable_explosives: bool = True

    def to_dict(self, *, pass_num: int, control_full_team: bool = False) -> dict[str, Any]:
        """Serialize this curriculum pass for ``--dry-run`` plans and summary JSON."""
        return {
            "pass": int(pass_num),
            "name": self.name,
            "num_allies": int(self.num_allies),
            "num_enemies": int(self.num_enemies),
            "control_full_team": bool(control_full_team and self.num_allies > 0),
            "randomize_team_sizes": bool(self.randomize_team_sizes),
            "scatter_enemies": bool(self.scatter_enemies),
            "randomize_initial_state": bool(self.randomize_initial_state),
            "aim_jitter_deg": float(self.aim_jitter_deg),
            "engagement_range": [float(self.engagement_range[0]), float(self.engagement_range[1])],
            "max_contact_delay_ticks": int(self.max_contact_delay_ticks),
            "horizon": int(self.horizon),
            "learning_rate": float(self.learning_rate),
            "clip_eps": float(self.clip_eps),
            "ent_coef": float(self.ent_coef),
            "max_ticks": int(self.max_ticks),
            "occluded_prob": float(self.occluded_prob),
            "off_axis_prob": float(self.off_axis_prob),
            "low_ammo_prob": float(self.low_ammo_prob),
            "long_range_prob": float(self.long_range_prob),
            "elevated_prob": float(self.elevated_prob),
            "pitch_stop_prob": float(self.pitch_stop_prob),
            "directive_dropout_prob": float(self.directive_dropout_prob),
            "train_num_agents": int(self.train_num_agents) if self.train_num_agents is not None else None,
            "enable_doors": bool(self.enable_doors),
            "enable_pickups": bool(self.enable_pickups),
            "enable_objectives": bool(self.enable_objectives),
            "enable_explosives": bool(self.enable_explosives),
        }


DEFAULT_CURRICULUM_HORIZON: Final[int] = 128
DEFAULT_FLAT_HORIZON: Final[int] = 64

DEFAULT_L0_CURRICULUM: Final[tuple[L0CurriculumPass, ...]] = (
    L0CurriculumPass(
        name="sight_in",
        num_allies=0,
        num_enemies=1,
        randomize_team_sizes=False,
        scatter_enemies=False,
        randomize_initial_state=False,
        aim_jitter_deg=3.0,
        engagement_range=(150.0, 600.0),
        max_contact_delay_ticks=0,
        horizon=DEFAULT_CURRICULUM_HORIZON,
        learning_rate=3e-4,
        clip_eps=0.20,
        ent_coef=0.001,
        max_ticks=300,
        occluded_prob=0.15,
        off_axis_prob=0.0,
        low_ammo_prob=0.25,
        long_range_prob=0.0,
        elevated_prob=0.0,
        pitch_stop_prob=0.0,
        directive_dropout_prob=1.0,
    ),
    L0CurriculumPass(
        name="ramp",
        num_allies=1,
        num_enemies=3,
        randomize_team_sizes=True,
        scatter_enemies=True,
        randomize_initial_state=True,
        aim_jitter_deg=12.0,
        engagement_range=(150.0, 1400.0),
        max_contact_delay_ticks=20,
        horizon=DEFAULT_CURRICULUM_HORIZON,
        learning_rate=1.5e-4,
        clip_eps=0.15,
        ent_coef=0.0012,
        max_ticks=400,
        occluded_prob=0.25,
        off_axis_prob=0.20,
        low_ammo_prob=0.25,
        long_range_prob=0.20,
        elevated_prob=0.20,
        pitch_stop_prob=0.20,
        directive_dropout_prob=0.20,
    ),
    L0CurriculumPass(
        name="combat_mid",
        num_allies=2,
        num_enemies=5,
        randomize_team_sizes=True,
        scatter_enemies=True,
        randomize_initial_state=True,
        aim_jitter_deg=20.0,
        engagement_range=(150.0, 1800.0),
        max_contact_delay_ticks=40,
        horizon=DEFAULT_CURRICULUM_HORIZON,
        learning_rate=8e-5,
        clip_eps=0.12,
        ent_coef=0.0008,
        max_ticks=500,
        occluded_prob=0.25,
        off_axis_prob=0.40,
        low_ammo_prob=0.45,
        long_range_prob=0.35,
        elevated_prob=0.25,
        pitch_stop_prob=0.35,
        directive_dropout_prob=0.20,
    ),
    L0CurriculumPass(
        name="combat_full",
        num_allies=3,
        num_enemies=6,
        randomize_team_sizes=True,
        scatter_enemies=True,
        randomize_initial_state=True,
        aim_jitter_deg=25.0,
        engagement_range=(150.0, 2000.0),
        max_contact_delay_ticks=60,
        horizon=DEFAULT_CURRICULUM_HORIZON,
        learning_rate=5e-5,
        clip_eps=0.10,
        ent_coef=0.0005,
        max_ticks=600,
        occluded_prob=0.25,
        off_axis_prob=0.45,
        low_ammo_prob=0.50,
        long_range_prob=0.45,
        elevated_prob=0.25,
        pitch_stop_prob=0.40,
        directive_dropout_prob=0.20,
    ),
    L0CurriculumPass(
        name="polish",
        num_allies=3,
        num_enemies=6,
        randomize_team_sizes=True,
        scatter_enemies=True,
        randomize_initial_state=True,
        aim_jitter_deg=30.0,
        engagement_range=(150.0, 2200.0),
        max_contact_delay_ticks=80,
        horizon=DEFAULT_CURRICULUM_HORIZON,
        learning_rate=2.5e-5,
        clip_eps=0.08,
        ent_coef=0.0003,
        max_ticks=600,
        occluded_prob=0.25,
        off_axis_prob=0.45,
        low_ammo_prob=0.45,
        long_range_prob=0.45,
        elevated_prob=0.25,
        pitch_stop_prob=0.40,
        directive_dropout_prob=0.20,
    ),
)

DEFAULT_CURRICULUM_TRAIN_NUM_AGENTS: Final[int] = max(
    1 + stage.num_allies + stage.num_enemies for stage in DEFAULT_L0_CURRICULUM
)


def curriculum_pass_for_index(
    pass_index: int,
    schedule: Sequence[L0CurriculumPass] = DEFAULT_L0_CURRICULUM,
) -> L0CurriculumPass:
    """Return the curriculum stage for ``pass_index``, clamping to the final entry."""
    if not schedule:
        raise ValueError("curriculum schedule must be non-empty")
    idx = max(0, min(pass_index, len(schedule) - 1))
    return schedule[idx]


def _resolve_curriculum_stage(
    pass_index: int,
    *,
    horizon_override: int | None = None,
    schedule: Sequence[L0CurriculumPass] = DEFAULT_L0_CURRICULUM,
) -> L0CurriculumPass:
    """Return the curriculum stage for ``pass_index`` with optional uniform ``horizon_override``."""
    stage = curriculum_pass_for_index(pass_index, schedule)
    if horizon_override is not None:
        return dataclasses.replace(stage, horizon=int(horizon_override))
    return stage


def _resolve_horizon(args: argparse.Namespace) -> int:
    """Resolve effective rollout horizon (128 default for curriculum, 64 default for flat mode)."""
    if args.horizon is not None:
        return int(args.horizon)
    return DEFAULT_CURRICULUM_HORIZON if bool(args.use_curriculum) else DEFAULT_FLAT_HORIZON


def _resolve_train_num_agents(args: argparse.Namespace) -> int:
    """Resolve agent slot count for L0 training (10 default for curriculum; exams stay at ``--num-agents``)."""
    if args.train_num_agents is not None:
        return int(args.train_num_agents)
    if bool(args.use_curriculum):
        return min(int(args.num_agents), DEFAULT_CURRICULUM_TRAIN_NUM_AGENTS)
    return int(args.num_agents)


def _resize_map_specs_agents(map_specs: Sequence[MapSpec], num_agents: int) -> list[MapSpec]:
    """Return lightweight MapSpec views with ``config.caps.agents == num_agents`` sharing static tables."""
    resized: list[MapSpec] = []
    for spec in map_specs:
        if spec.config.caps.agents == num_agents:
            resized.append(spec)
        else:
            new_caps = dataclasses.replace(spec.config.caps, agents=int(num_agents))
            new_cfg = dataclasses.replace(spec.config, caps=new_caps)
            resized.append(spec._replace(config=new_cfg))
    return resized


def _configure_map_specs_for_stage(
    map_specs: Sequence[MapSpec],
    stage: L0CurriculumPass,
    default_num_agents: int,
) -> tuple[list[MapSpec], int]:
    """Return ``(stage_specs, stage_num_agents)`` applying any per-stage agent/subsystem overrides."""
    stage_num_agents = (
        min(int(default_num_agents), int(stage.train_num_agents))
        if stage.train_num_agents is not None
        else int(default_num_agents)
    )
    configured: list[MapSpec] = []
    for spec in map_specs:
        cfg = spec.config
        if (
            cfg.caps.agents == stage_num_agents
            and cfg.enable_doors == stage.enable_doors
            and cfg.enable_pickups == stage.enable_pickups
            and cfg.enable_objectives == stage.enable_objectives
            and cfg.enable_explosives == stage.enable_explosives
        ):
            configured.append(spec)
        else:
            new_caps = dataclasses.replace(cfg.caps, agents=stage_num_agents)
            new_cfg = dataclasses.replace(
                cfg,
                caps=new_caps,
                enable_doors=stage.enable_doors,
                enable_pickups=stage.enable_pickups,
                enable_objectives=stage.enable_objectives,
                enable_explosives=stage.enable_explosives,
            )
            configured.append(spec._replace(config=new_cfg))
    return configured, stage_num_agents


def _curriculum_session_key(
    stage: L0CurriculumPass,
    *,
    stage_num_agents: int,
    chunk_len: int | None,
    control_full_team: bool = False,
) -> tuple[int, int, bool, bool, bool, bool, int | None, bool]:
    """Return the static XLA compile-cache key for an L0 curriculum stage."""
    return (
        int(stage_num_agents),
        int(stage.horizon),
        bool(stage.enable_doors),
        bool(stage.enable_pickups),
        bool(stage.enable_objectives),
        bool(stage.enable_explosives),
        chunk_len,
        bool(control_full_team),
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for v2 Level-0 training."""
    parser = argparse.ArgumentParser(
        prog="train_l0.py",
        description="Run reproducible, parameterized Level-0 training with cached hold-out exams and best gating.",
    )
    add_common_cli_args(parser, default_staged_bptt_chunks="64:1.0")
    parser.add_argument("--batch-size", type=int, default=512, help="Parallel rollout lanes (default: 512).")
    parser.add_argument("--num-minibatches", type=int, default=4, help="PPO minibatches per epoch (default: 4).")
    parser.add_argument("--hidden-dim", type=int, default=128, help="GRU/MLP hidden width (default: 128).")
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        help="Rollout horizon per PPO update (default: 128 uniform for curriculum, 64 for --no-use-curriculum).",
    )
    parser.add_argument(
        "--train-num-agents",
        type=int,
        default=None,
        help="Agent slot count for L0 training (default: 10 for curriculum, --num-agents otherwise; exams keep --num-agents).",
    )
    parser.add_argument("--num-epochs", type=int, default=4, help="PPO epochs per update (default: 4).")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Adam learning rate (default: 3e-4).")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient (default: 0.01).")
    parser.add_argument("--passes", type=int, default=5, help="Number of train+exam passes (default: 5).")
    parser.add_argument(
        "--iterations-per-pass",
        type=int,
        default=100,
        help="PPO iterations per pass before running hold-out exam (default: 100).",
    )
    parser.add_argument("--max-ticks", type=int, default=1800, help="Episode tick cap during training (default: 1800).")
    parser.add_argument(
        "--exam-max-ticks",
        type=int,
        default=1800,
        help="Full-length episode tick cap for 8v8 directive exam (default: 1800).",
    )
    parser.add_argument("--exam-episodes", type=int, default=32, help="Exam episodes per held-out map (default: 32).")
    parser.add_argument(
        "--combat-exam-ticks",
        type=int,
        default=300,
        help="Episode tick cap for 1v1 combat duel exam (default: 300).",
    )
    parser.add_argument(
        "--skip-combat-exam",
        action="store_true",
        default=False,
        help="Skip the auxiliary 1v1 combat duel exam and run only the full-length 8v8 directive exam.",
    )
    parser.add_argument(
        "--multi-threat-exam-episodes",
        type=int,
        default=16,
        help="Episodes per held-out map for the outcome-based multi-threat L0 exam (default: 16).",
    )
    parser.add_argument(
        "--multi-threat-exam-ticks",
        type=int,
        default=300,
        help="Episode tick cap for the outcome-based multi-threat L0 exam (default: 300).",
    )
    parser.add_argument(
        "--skip-multi-threat-exam",
        action="store_true",
        default=False,
        help="Skip the outcome-based asymmetric multi-threat L0 exam.",
    )
    parser.add_argument(
        "--include-l1-directive",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Condition Level-0 policy on L1 directives (default: True).",
    )
    parser.add_argument(
        "--randomize-round-clock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Randomize initial round clock on reset (default: True).",
    )
    parser.add_argument(
        "--directive-renew-ticks",
        type=int,
        default=60,
        help="Ticks between synthetic L1 directive renewals during L0 training (default: 60).",
    )
    parser.add_argument(
        "--directive-reward-scale",
        type=float,
        default=1.0,
        help="Multiplier on synthetic L1 directive obedience shaping during L0 training (default: 1.0).",
    )
    parser.add_argument(
        "--penalize-all-loaded-reloads",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Penalize all loaded-gun reload starts (including low-ammo, round-insert, second-clip) and refused loaded reload presses (default: False).",
    )
    parser.add_argument(
        "--pickup-order-prob",
        type=float,
        default=0.15,
        help="Probability of pickup orders during L0 training (default: 0.15).",
    )
    parser.add_argument("--map-rotate-every", type=int, default=10, help="Rotate map every N iterations (default: 10).")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Checkpoint cadence in steps (default: 50).")
    parser.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint directory to resume from.")
    parser.add_argument(
        "--use-curriculum",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the built-in 5-pass sight-in -> ramp -> combat curriculum schedule (default: True).",
    )
    parser.add_argument(
        "--smooth-curriculum-schedule",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Smoothly cosine-anneal learning_rate and clip_eps across the curriculum instead of "
            "per-pass step drops (default: False)."
        ),
    )
    parser.add_argument(
        "--use-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use bfloat16 mixed precision for PPO updates (default: True).",
    )
    parser.add_argument(
        "--reload-log-std",
        type=float,
        default=None,
        help="Optional override for pi_log_std[10] (reload action log_std) on init or resume (default: None).",
    )
    parser.add_argument(
        "--weapon-keep-init-bias",
        type=float,
        default=None,
        help=(
            "Optional override for initial actor bias on weapon_slot keep logit (channel 14; "
            "default: None = built-in +2.0)."
        ),
    )
    parser.add_argument(
        "--scale-enemy-slot-features",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Apply variance-matched feature scaling to raw unnormalized visible enemy slots "
            "inside EnemySetEncoder (default: False)."
        ),
    )
    parser.add_argument(
        "--use-enemy-ste-top1",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Use Straight-Through Estimator hard top-1 attention on Head 0 of EnemySetEncoder "
            "while keeping Head 1 soft for secondary-threat context (default: False)."
        ),
    )
    parser.add_argument(
        "--action-mean-hinge-coef",
        type=float,
        default=0.01,
        help="Quadratic hinge penalty coefficient on pre-tanh continuous action means (default: 0.01).",
    )
    parser.add_argument(
        "--l0-no-vis-spin-penalty",
        type=float,
        default=0.002,
        help="Out-of-combat quadratic yaw-delta spin penalty weight for L0 (default: 0.002).",
    )
    parser.add_argument(
        "--l0-no-vis-spin-penalty-free-err-deg",
        type=float,
        default=20.0,
        help="Gate off no-vis spin penalty when |watch_yaw_err| exceeds this angle in deg (default: 20.0).",
    )
    parser.add_argument(
        "--l0-no-vis-transit-crouch-penalty",
        type=float,
        default=0.003,
        help="Out-of-combat transit (>150u directive) crouch/prone penalty weight for L0 (default: 0.003).",
    )
    parser.add_argument(
        "--l0-no-vis-crouch-penalty",
        type=float,
        default=0.0,
        help="Out-of-combat crouch/prone penalty weight even without active directive (default: 0.0).",
    )
    parser.add_argument(
        "--l0-directive-utility-throw-reward",
        type=float,
        default=0.25,
        help="Reward for exact ordered utility deployment aimed at target_xy (default: 0.25).",
    )
    parser.add_argument(
        "--l0-directive-look-align-reward",
        type=float,
        default=0.002,
        help="Per-tick out-of-combat watch_yaw/level-pitch alignment reward weight (default: 0.002).",
    )
    parser.add_argument(
        "--l0-uncommanded-utility-press-penalty",
        type=float,
        default=0.0,
        help="Per-tick penalty for pressing action[12]>0 when no unfulfilled utility order is active (default: 0.0).",
    )
    parser.add_argument(
        "--l0-directive-utility-order-prob-scale",
        type=float,
        default=1.0,
        help="Multiplier on synthetic L1 directive utility order probabilities (default: 1.0).",
    )
    parser.add_argument(
        "--directive-local-radius-u",
        type=float,
        default=0.0,
        help="If > 0, sample synthetic L1 targets from local nav areas within this radius in units (default: 0.0 = map-wide).",
    )
    parser.add_argument(
        "--l0-immediate-ordered-utility",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Throw ordered utility immediately on deploy_ordered_utility without 30-tick hold-to-cook (default: False).",
    )
    parser.add_argument(
        "--control-full-team",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Control all active attacker allies with copies of the learning L0 policy on multi-ally "
            "curriculum passes (num_allies > 0, Passes 2-5) and flat mode, keeping Pass 1 (1v1 sight_in) "
            "single-agent. Note: total controlled policy lanes = batch_size * (train_num_agents // 2) "
            "on full-team passes; pass --batch-size explicitly to bound total agent-lanes (default: False)."
        ),
    )
    return parser


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Construct the serializable execution plan for L0 training."""
    if int(args.neuron_revival_every) < 0:
        raise ValueError(f"--neuron-revival-every must be >= 0, got {args.neuron_revival_every}")
    if not math.isfinite(float(args.neuron_revival_threshold)) or float(args.neuron_revival_threshold) < 0.0:
        raise ValueError(f"--neuron-revival-threshold must be finite and >= 0.0, got {args.neuron_revival_threshold}")
    if not math.isfinite(float(args.hard_state_mix_prob)) or not (0.0 <= float(args.hard_state_mix_prob) <= 1.0):
        raise ValueError(f"--hard-state-mix-prob must be finite and in [0.0, 1.0], got {args.hard_state_mix_prob}")
    if int(args.hard_state_buffer_size) < 1:
        raise ValueError(f"--hard-state-buffer-size must be >= 1, got {args.hard_state_buffer_size}")
    if int(args.hard_state_lead_ticks) < 0:
        raise ValueError(f"--hard-state-lead-ticks must be >= 0, got {args.hard_state_lead_ticks}")
    if not math.isfinite(float(args.directive_reward_scale)) or float(args.directive_reward_scale) < 0.0:
        raise ValueError(f"--directive-reward-scale must be finite and >= 0.0, got {args.directive_reward_scale}")
    fit_names = parse_csv_names(args.fit_maps, FIT_MAP_NAMES)
    exam_names = parse_csv_names(args.exam_maps, EXAM_8V8_MAP_NAMES)
    use_curriculum = bool(args.use_curriculum)
    resolved_horizon = _resolve_horizon(args)
    resolved_train_num_agents = _resolve_train_num_agents(args)
    curriculum_stages = (
        [_resolve_curriculum_stage(idx, horizon_override=args.horizon) for idx in range(int(args.passes))]
        if use_curriculum
        else []
    )
    curriculum_plan = [
        stage.to_dict(pass_num=idx + 1, control_full_team=bool(args.control_full_team))
        for idx, stage in enumerate(curriculum_stages)
    ]
    pass_horizons = (
        [stage.horizon for stage in curriculum_stages] if use_curriculum else [resolved_horizon] * int(args.passes)
    )
    bptt_chunk_schedule = resolve_staged_bptt_schedule_for_passes(
        args.staged_bptt_chunks,
        passes=int(args.passes),
        horizons=pass_horizons,
    )
    return {
        "level": "level0",
        "maps_dir": str(args.maps_dir),
        "out_dir": str(args.out_dir),
        "cache_dir": str(args.cache_dir) if args.cache_dir is not None else None,
        "fit_maps": list(fit_names),
        "exam_maps": list(exam_names),
        "passes": int(args.passes),
        "iterations_per_pass": int(args.iterations_per_pass),
        "total_iterations": int(args.passes) * int(args.iterations_per_pass),
        "use_curriculum": use_curriculum,
        "smooth_curriculum_schedule": bool(args.smooth_curriculum_schedule),
        "curriculum": curriculum_plan,
        "staged_bptt_chunk_schedule": bptt_chunk_schedule,
        "hyperparams": {
            "batch_size": int(args.batch_size),
            "num_minibatches": int(args.num_minibatches),
            "hidden_dim": int(args.hidden_dim),
            "horizon": resolved_horizon,
            "num_epochs": int(args.num_epochs),
            "learning_rate": float(args.learning_rate),
            "ent_coef": float(args.ent_coef),
            "num_agents": int(args.num_agents),
            "train_num_agents": resolved_train_num_agents,
            "num_rays": int(args.num_rays),
            "max_ticks": int(args.max_ticks),
            "include_l1_directive": bool(args.include_l1_directive),
            "directive_renew_ticks": int(args.directive_renew_ticks),
            "directive_reward_scale": float(args.directive_reward_scale),
            "penalize_all_loaded_reloads": bool(args.penalize_all_loaded_reloads),
            "randomize_round_clock": bool(args.randomize_round_clock),
            "pickup_order_prob": float(args.pickup_order_prob),
            "obs_min_std": float(args.obs_min_std) if args.obs_min_std is not None else None,
            "reload_log_std": float(args.reload_log_std) if args.reload_log_std is not None else None,
            "weapon_keep_init_bias": (
                float(args.weapon_keep_init_bias) if args.weapon_keep_init_bias is not None else None
            ),
            "scale_enemy_slot_features": bool(args.scale_enemy_slot_features),
            "action_mean_hinge_coef": float(args.action_mean_hinge_coef),
            "l0_no_vis_spin_penalty": float(args.l0_no_vis_spin_penalty),
            "l0_no_vis_spin_penalty_free_err_deg": float(args.l0_no_vis_spin_penalty_free_err_deg),
            "l0_no_vis_transit_crouch_penalty": float(args.l0_no_vis_transit_crouch_penalty),
            "l0_no_vis_crouch_penalty": float(args.l0_no_vis_crouch_penalty),
            "l0_directive_utility_throw_reward": float(args.l0_directive_utility_throw_reward),
            "l0_directive_look_align_reward": float(args.l0_directive_look_align_reward),
            "l0_uncommanded_utility_press_penalty": float(args.l0_uncommanded_utility_press_penalty),
            "l0_directive_utility_order_prob_scale": float(args.l0_directive_utility_order_prob_scale),
            "l0_directive_local_radius_u": float(args.directive_local_radius_u),
            "l0_immediate_ordered_utility": bool(args.l0_immediate_ordered_utility),
            "control_full_team": bool(args.control_full_team),
            "neuron_revival_every": int(args.neuron_revival_every),
            "neuron_revival_threshold": float(args.neuron_revival_threshold),
            "staged_bptt_chunks": args.staged_bptt_chunks,
            "hard_state_mix_prob": float(args.hard_state_mix_prob),
            "hard_state_buffer_size": int(args.hard_state_buffer_size),
            "hard_state_lead_ticks": int(args.hard_state_lead_ticks),
            "map_rotate_every": int(args.map_rotate_every),
            "checkpoint_every": int(args.checkpoint_every),
            "use_bf16": bool(args.use_bf16),
            "optimizer_mode": str(args.optimizer_mode),
            "use_enemy_qk_norm_gate": bool(args.use_enemy_qk_norm_gate),
            "use_enemy_ste_top1": bool(args.use_enemy_ste_top1),
            "use_encoder_rmsnorm_silu": bool(args.use_encoder_rmsnorm_silu),
            "mup_base_width": int(args.mup_base_width) if args.mup_base_width is not None else None,
            "seed": int(args.seed),
        },
        "exam": {
            "episodes_per_map": int(args.exam_episodes),
            "max_ticks": int(args.exam_max_ticks),
            "combat_exam_ticks": int(args.combat_exam_ticks),
            "skip_combat_exam": bool(args.skip_combat_exam),
            "multi_threat_exam_episodes": int(args.multi_threat_exam_episodes),
            "multi_threat_exam_ticks": int(args.multi_threat_exam_ticks),
            "skip_multi_threat_exam": bool(args.skip_multi_threat_exam),
        },
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "export_replays": bool(args.export_replays),
        "best_checkpoint": str(args.out_dir / "checkpoints" / BEST_SYMLINK_NAME),
    }


@dataclass(frozen=True, slots=True)
class _L0CurriculumSession:
    """Compiled multi-map L0 curriculum trainer reused across all stages without XLA recompiles."""

    env_specs: list[Any]
    reset_fns: list[Any]
    train_steps: list[Any]
    rl_cfg: Any
    track_pickups: bool
    extract_state_fns: list[Any]
    pad_target: Any = None


@dataclass(frozen=True, slots=True)
class _L0InMemoryState:
    """Live on-device trainer weights, optimizer, norm, and PRNG state threaded across L0 passes."""

    params: Any
    opt_state: Any
    obs_stats: Any
    popart_state: Any
    loop_key: Any
    step: int


def _stage_to_combat_params(stage: L0CurriculumPass, *, pickup_order_prob: float = 0.0) -> Any:
    """Convert an :class:`L0CurriculumPass` into a dynamic :class:`L0CombatStageParams` PyTree."""
    from mapgen.sim.core.exams_l0 import make_l0_combat_stage_params

    eff_pickup_prob = 0.0 if stage.directive_dropout_prob >= 1.0 else pickup_order_prob
    return make_l0_combat_stage_params(
        num_allies=stage.num_allies,
        num_enemies=stage.num_enemies,
        randomize_team_sizes=stage.randomize_team_sizes,
        scatter_enemies=stage.scatter_enemies,
        randomize_initial_state=stage.randomize_initial_state,
        aim_jitter_deg=stage.aim_jitter_deg,
        engagement_range=stage.engagement_range,
        max_contact_delay_ticks=stage.max_contact_delay_ticks,
        max_ticks=stage.max_ticks,
        occluded_prob=stage.occluded_prob,
        off_axis_prob=stage.off_axis_prob,
        low_ammo_prob=stage.low_ammo_prob,
        long_range_prob=stage.long_range_prob,
        elevated_prob=stage.elevated_prob,
        pitch_stop_prob=stage.pitch_stop_prob,
        directive_dropout_prob=stage.directive_dropout_prob,
        pickup_order_prob=eff_pickup_prob,
    )


def _build_l0_curriculum_session(
    fit_specs: Sequence[MapSpec],
    cfg: CoreTrainConfig,
    stage: L0CurriculumPass,
) -> _L0CurriculumSession:
    """Build and compile bucket-deduplicated dynamic L0 curriculum train steps once for all passes."""
    from mapgen.sim.core.exams_l0 import make_l0_combat_env_from_map_spec
    from mapgen.sim.core.hierarchy import wrap_level0_env_with_synthetic_directives
    from mapgen.sim.core.map_bridge import compute_common_map_pad_target
    from mapgen.sim.core.scripted_policy import scripted_sim_action
    from mapgen.sim.core.train_runner import (
        _check_l0_directive_route_coverage,
        _resolve_train_rl_config,
        _tables_cache_signature,
        _wrap_pickup_metrics,
    )
    from mapgen.sim.core.train_runner_loop import _apply_pad_target_meta, _compile_map_reset_fns
    from mapgen.sim.rl_trainer_core import make_train_step_with_dynamic_hparams

    map_specs = list(fit_specs)
    _check_l0_directive_route_coverage("level0", map_specs, cfg)
    pad_target = compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None
    primary_caps = map_specs[0].config.caps if pad_target is None else pad_target.caps
    track_pickups = cfg.pickup_order_prob > 0.0
    rl_cfg = _resolve_train_rl_config("level0", cfg, primary_caps, track_pickups=track_pickups)

    env_specs: list[Any] = []
    reset_fns: list[Any] = []
    step_fns: list[Any] = []
    for map_spec in map_specs:
        es_i, rfn_i, sfn_i = make_l0_combat_env_from_map_spec(
            _apply_pad_target_meta(map_spec, pad_target),
            engagement_range=stage.engagement_range,
            max_ticks=stage.max_ticks,
            batch_size=cfg.batch_size,
            controlled_agent=cfg.controlled_agent,
            auto_reset=not cfg.include_l1_directive,
            npc_policy=scripted_sim_action,
            aim_jitter_deg=stage.aim_jitter_deg,
            num_allies=stage.num_allies,
            num_enemies=stage.num_enemies,
            off_axis_prob=stage.off_axis_prob,
            occluded_prob=stage.occluded_prob,
            low_ammo_prob=stage.low_ammo_prob,
            long_range_prob=stage.long_range_prob,
            pitch_stop_prob=stage.pitch_stop_prob,
            randomize_initial_state=stage.randomize_initial_state,
            randomize_team_sizes=stage.randomize_team_sizes,
            scatter_enemies=stage.scatter_enemies,
            max_contact_delay_ticks=stage.max_contact_delay_ticks,
            pickup_order_prob=cfg.pickup_order_prob,
            pickup_grenade_prob=cfg.pickup_grenade_prob,
            pickup_spawn_radius=cfg.pickup_spawn_radius,
            pickup_reward=cfg.pickup_reward,
            dynamic_stage_params=True,
            immediate_ordered_utility=cfg.l0_immediate_ordered_utility,
            penalize_all_loaded_reloads=cfg.penalize_all_loaded_reloads,
            control_full_team=cfg.control_full_team,
        )
        if cfg.include_l1_directive:
            es_i, rfn_i, sfn_i = wrap_level0_env_with_synthetic_directives(
                es_i,
                rfn_i,
                sfn_i,
                controlled_agent=cfg.controlled_agent,
                control_full_team=cfg.control_full_team,
                auto_reset=True,
                directive_renew_ticks=cfg.directive_renew_ticks,
                directive_reward_scale=cfg.directive_reward_scale,
                directive_dropout_prob=stage.directive_dropout_prob,
                no_vis_spin_penalty=cfg.l0_no_vis_spin_penalty,
                no_vis_spin_penalty_free_err_deg=cfg.l0_no_vis_spin_penalty_free_err_deg,
                no_vis_transit_crouch_penalty=cfg.l0_no_vis_transit_crouch_penalty,
                no_vis_crouch_penalty=cfg.l0_no_vis_crouch_penalty,
                directive_utility_throw_reward=cfg.l0_directive_utility_throw_reward,
                directive_look_align_reward=cfg.l0_directive_look_align_reward,
                uncommanded_utility_press_penalty=cfg.l0_uncommanded_utility_press_penalty,
                directive_utility_order_prob_scale=cfg.l0_directive_utility_order_prob_scale,
                directive_local_radius_u=cfg.l0_directive_local_radius_u,
            )
        if track_pickups:
            rfn_i, sfn_i = _wrap_pickup_metrics(rfn_i, sfn_i, cfg.batch_size)
        env_specs.append(es_i)
        reset_fns.append(rfn_i)
        step_fns.append(sfn_i)

    compiled_by_sig: dict[tuple[Any, ...], Any] = {}
    train_steps: list[Any] = []
    for i, map_spec in enumerate(map_specs):
        sig = _tables_cache_signature(map_spec, pad_target=pad_target)
        compiled = compiled_by_sig.get(sig)
        if compiled is None:
            compiled = make_train_step_with_dynamic_hparams(
                env_specs[i],
                step_fns[i],
                reset_fns[i],
                rl_cfg,
                auto_reset=False,
                use_her=cfg.use_her,
                her_strategy=cfg.her_strategy,
            )
            compiled_by_sig[sig] = compiled
        train_steps.append(compiled)

    from mapgen.sim.env_contract import AutoResetStep

    compiled_reset_fns = _compile_map_reset_fns(reset_fns, map_specs, pad_target=pad_target)
    extract_state_fns = [sfn.extract_state_fn if isinstance(sfn, AutoResetStep) else None for sfn in step_fns]
    return _L0CurriculumSession(
        env_specs=env_specs,
        reset_fns=compiled_reset_fns,
        train_steps=train_steps,
        rl_cfg=rl_cfg,
        track_pickups=track_pickups,
        extract_state_fns=extract_state_fns,
        pad_target=pad_target,
    )


def _smooth_curriculum_hparams_values(
    step_idx: int,
    *,
    total_steps: int,
    start_lr: float,
    end_lr: float,
    start_clip_eps: float,
    end_clip_eps: float,
    ent_coef: float,
) -> tuple[float, float, float]:
    """Compute cosine-annealed ``(learning_rate, clip_eps, ent_coef)`` for 1-based ``step_idx``."""
    if total_steps <= 1:
        frac = 0.0
    else:
        frac = max(0.0, min(1.0, float(step_idx - 1) / float(total_steps - 1)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * frac))
    lr = float(end_lr) + (float(start_lr) - float(end_lr)) * cosine
    clip_eps = float(end_clip_eps) + (float(start_clip_eps) - float(end_clip_eps)) * cosine
    return lr, clip_eps, float(ent_coef)


def _make_smooth_curriculum_hparams_fn(
    *,
    base_step: int,
    total_steps: int,
    start_lr: float,
    end_lr: float,
    start_clip_eps: float,
    end_clip_eps: float,
    ent_coef: float,
) -> Callable[[int], Any]:
    """Build a ``step_idx -> DynamicPPOHyperParams`` callable with cosine-annealed LR and clip_eps."""
    from mapgen.sim.rl_trainer_core import make_dynamic_ppo_hparams

    def _hparams_for_step(step_idx: int) -> Any:
        lr, clip_eps, ent = _smooth_curriculum_hparams_values(
            step_idx - base_step,
            total_steps=total_steps,
            start_lr=start_lr,
            end_lr=end_lr,
            start_clip_eps=start_clip_eps,
            end_clip_eps=end_clip_eps,
            ent_coef=ent_coef,
        )
        return make_dynamic_ppo_hparams(learning_rate=lr, clip_eps=clip_eps, ent_coef=ent)

    return _hparams_for_step


def _train_l0_curriculum_pass_with_state(
    fit_specs: Sequence[MapSpec],
    out_dir: Path,
    cfg: CoreTrainConfig,
    stage: L0CurriculumPass,
    *,
    compiled_session: _L0CurriculumSession | None = None,
    initial_state: _L0InMemoryState | None = None,
    staged_cache: StagedEnvParamsCache | None = None,
    smooth_curriculum_schedule: bool = False,
    curriculum_total_steps: int | None = None,
    curriculum_base_step: int | None = None,
    curriculum_start_stage: L0CurriculumPass | None = None,
    curriculum_end_stage: L0CurriculumPass | None = None,
) -> tuple[CoreTrainResult, _L0InMemoryState]:
    """Run one multi-map Level-0 combat curriculum pass and return ``(result, in_memory_state)``."""
    import jax
    import jax.numpy as jnp
    import numpy as np

    from mapgen.atomic import write_text_atomic
    from mapgen.sim.core.checkpoint import (
        META_NAME,
        _read_checkpoint_meta,
        clone_core_checkpoint_dir,
        load_core_checkpoint,
        save_core_checkpoint,
    )
    from mapgen.sim.core.exams_l0 import L0CombatEnvParams
    from mapgen.sim.core.scripted_policy import scripted_sim_action
    from mapgen.sim.core.train_runner import (
        CHECKPOINTS_DIR_NAME,
        METRICS_NAME,
        RUN_INFO_NAME,
        CoreTrainResult,
        _build_checkpoint_extra_meta,
        _build_run_info,
        _clone_tree,
        _init_map_carry,
        _run_training_loop,
        _set_stage_phase,
        _write_stages_status,
        apply_reload_log_std_override,
    )
    from mapgen.sim.core.train_runner_loop import _make_lazy_map_carry_initializer, _stage_active_env_params
    from mapgen.sim.env_contract import ArraySpec, RolloutCarry
    from mapgen.sim.heartbeat import FINISHED, Heartbeat
    from mapgen.sim.rl_norm import obs_min_std_from_meta
    from mapgen.sim.rl_trainer_core import TrainState, init_train_state, make_dynamic_ppo_hparams

    active_cfg = cfg
    if active_cfg.resume_from is not None:
        active_cfg = dataclasses.replace(
            active_cfg,
            obs_min_std=obs_min_std_from_meta(_read_checkpoint_meta(active_cfg.resume_from)),
        )

    map_specs = list(fit_specs)
    num_maps = len(map_specs)
    session = (
        _build_l0_curriculum_session(map_specs, active_cfg, stage) if compiled_session is None else compiled_session
    )
    env_specs = session.env_specs
    reset_fns = session.reset_fns
    train_steps = session.train_steps
    rl_cfg = session.rl_cfg
    track_pickups = session.track_pickups
    extract_state_fns = session.extract_state_fns
    pad_target = session.pad_target

    stage_params = _stage_to_combat_params(stage, pickup_order_prob=active_cfg.pickup_order_prob)
    env_params_list = [L0CombatEnvParams(tables=ms.tables, stage=stage_params) for ms in map_specs]
    k_init, loop_key = jax.random.split(jax.random.key(active_cfg.seed), 2)

    out_dir.mkdir(parents=True, exist_ok=True)
    run_info_path = out_dir / RUN_INFO_NAME
    metrics_path = out_dir / METRICS_NAME
    checkpoints_dir = out_dir / CHECKPOINTS_DIR_NAME
    obs_width = int(np.prod(cast(ArraySpec, env_specs[0].obs_spec).shape))
    act_width = int(np.prod(cast(ArraySpec, env_specs[0].action_spec).shape))
    ckpt_extra_meta = _build_checkpoint_extra_meta(
        map_specs,
        level="level0",
        cfg=active_cfg,
        obs_width=obs_width,
        stride=1,
        max_ticks=stage.max_ticks,
        pad_target=pad_target,
    )
    run_info = _build_run_info(
        "level0",
        map_specs,
        active_cfg,
        stride=1,
        map_digest=str(ckpt_extra_meta["map_digest"]),
        map_digests=cast(Mapping[str, str], ckpt_extra_meta["map_digests"]),
        lower_checkpoint_digest=None,
        l0_checkpoint_digest=None,
        resolved_npc=scripted_sim_action,
        opponent_mix_count=0,
    )
    write_text_atomic(run_info_path, json.dumps(run_info, indent=2, sort_keys=True) + "\n")

    t0 = time.perf_counter()
    last_step = 0
    with Heartbeat(out_dir) as beat:
        try:
            default_dev = jax.devices()[0]
            _set_stage_phase(beat, out_dir, "level0", f"curriculum:{stage.name}:setup", 0)
            init_env_params_0 = _stage_active_env_params(
                map_specs,
                env_params_list,
                map_idx=0,
                prev_map_idx=None,
                map_rotate_every=0,
                default_dev=default_dev,
                pad_target=pad_target,
                staged_cache=staged_cache.entries if staged_cache is not None else None,
            )
            if initial_state is not None:
                _, k_env_0 = jax.random.split(k_init)
                carry_0 = _init_map_carry(
                    k_env_0,
                    reset_fns[0],
                    init_env_params_0,
                    active_cfg,
                    extract_state_fn=extract_state_fns[0],
                )
                del init_env_params_0
                train_state = TrainState(
                    params=_clone_tree(initial_state.params),
                    opt_state=_clone_tree(initial_state.opt_state),
                    obs_stats=_clone_tree(initial_state.obs_stats),
                    popart_state=_clone_tree(initial_state.popart_state),
                    carry=carry_0,
                    step=jnp.int32(initial_state.step),
                )
                loop_key = initial_state.loop_key
                start_step = initial_state.step
                last_step = start_step
            else:
                train_state = init_train_state(
                    k_init,
                    env_specs[0],
                    reset_fns[0],
                    init_env_params_0,
                    rl_cfg,
                    extract_state_fn=extract_state_fns[0],
                )
                del init_env_params_0
                start_step = 0
                if active_cfg.resume_from is not None:
                    loaded = load_core_checkpoint(active_cfg.resume_from, train_state, expected_config=rl_cfg)
                    train_state, loop_key, start_step = loaded.train_state, loaded.prng_key, loaded.step
                    last_step = start_step
            train_state = apply_reload_log_std_override(train_state, active_cfg.reload_log_std)

            map_carries: list[RolloutCarry | None] | None = None
            init_map_carry_fn: Any = None
            if num_maps > 1:
                map_carries = [train_state.carry, *([None] * (num_maps - 1))]
                init_map_carry_fn = _make_lazy_map_carry_initializer(
                    k_init,
                    reset_fns,
                    active_cfg,
                    extract_state_fns=extract_state_fns,
                )

            end_step = start_step + active_cfg.iterations
            if smooth_curriculum_schedule:
                eff_base_step = start_step if curriculum_base_step is None else curriculum_base_step
                eff_total_steps = active_cfg.iterations if curriculum_total_steps is None else curriculum_total_steps
                s0 = stage if curriculum_start_stage is None else curriculum_start_stage
                s1 = stage if curriculum_end_stage is None else curriculum_end_stage
                dyn_ppo_hparams: Any = _make_smooth_curriculum_hparams_fn(
                    base_step=eff_base_step,
                    total_steps=eff_total_steps,
                    start_lr=s0.learning_rate,
                    end_lr=s1.learning_rate,
                    start_clip_eps=s0.clip_eps,
                    end_clip_eps=s1.clip_eps,
                    ent_coef=stage.ent_coef,
                )
            else:
                dyn_ppo_hparams = make_dynamic_ppo_hparams(
                    learning_rate=stage.learning_rate,
                    clip_eps=stage.clip_eps,
                    ent_coef=stage.ent_coef,
                )
            _set_stage_phase(beat, out_dir, "level0", f"curriculum:{stage.name}", start_step)

            train_state, loop_key, final_metrics = _run_training_loop(
                train_state,
                train_steps,
                map_specs,
                map_carries,
                level="level0",
                cfg=active_cfg,
                start_step=start_step,
                end_step=end_step,
                loop_key=loop_key,
                metrics_path=metrics_path,
                checkpoints_dir=checkpoints_dir,
                obs_width=obs_width,
                act_width=act_width,
                ckpt_extra_meta=ckpt_extra_meta,
                track_pickups=track_pickups,
                heartbeat=beat,
                env_params_list=env_params_list,
                dyn_ppo_hparams=dyn_ppo_hparams,
                pad_target=pad_target,
                init_map_carry_fn=init_map_carry_fn,
                staged_cache=staged_cache,
            )
            last_step = end_step

            step_ckpt_dir = checkpoints_dir / f"step_{end_step:06d}"
            can_clone_step_ckpt = (
                end_step > start_step
                and active_cfg.checkpoint_every > 0
                and end_step % active_cfg.checkpoint_every == 0
                and (step_ckpt_dir / META_NAME).is_file()
            )
            if can_clone_step_ckpt:
                latest_ckpt_path = clone_core_checkpoint_dir(step_ckpt_dir, checkpoints_dir / LATEST_CHECKPOINT_NAME)
            else:
                latest_ckpt_path = save_core_checkpoint(
                    checkpoints_dir / LATEST_CHECKPOINT_NAME,
                    train_state,
                    level="level0",
                    obs_dim=obs_width,
                    action_dim=act_width,
                    config=active_cfg,
                    step=end_step,
                    prng_key=loop_key,
                    extra_meta=ckpt_extra_meta,
                )
            beat.update(phase=f"curriculum:{stage.name}", step=end_step)
            _write_stages_status(out_dir, "level0", "passed", end_step)
            beat.stop_reason(FINISHED)
        except BaseException:
            _write_stages_status(out_dir, "level0", "failed", last_step)
            raise

    next_state = _L0InMemoryState(
        params=getattr(train_state, "params", None),
        opt_state=getattr(train_state, "opt_state", None),
        obs_stats=getattr(train_state, "obs_stats", None),
        popart_state=getattr(train_state, "popart_state", None),
        loop_key=loop_key,
        step=end_step,
    )
    result = CoreTrainResult(
        level="level0",
        run_dir=out_dir,
        steps_completed=end_step,
        final_metrics=final_metrics,
        run_info_path=run_info_path,
        metrics_path=metrics_path,
        elapsed_seconds=time.perf_counter() - t0,
        checkpoint_path=latest_ckpt_path,
    )
    return result, next_state


def _train_l0_curriculum_pass(
    fit_specs: Sequence[MapSpec],
    out_dir: Path,
    cfg: CoreTrainConfig,
    stage: L0CurriculumPass,
    *,
    compiled_session: _L0CurriculumSession | None = None,
    initial_state: _L0InMemoryState | None = None,
    staged_cache: StagedEnvParamsCache | None = None,
) -> CoreTrainResult:
    """Run one multi-map Level-0 combat curriculum pass over ``make_l0_combat_env_from_map_spec``."""
    result, _ = _train_l0_curriculum_pass_with_state(
        fit_specs,
        out_dir,
        cfg,
        stage,
        compiled_session=compiled_session,
        initial_state=initial_state,
        staged_cache=staged_cache,
    )
    return result


def _build_in_memory_core_policy(
    carried_state: _L0InMemoryState | None,
    checkpoint_dir: Path,
) -> LoadedCorePolicy | None:
    """Build an in-memory ``LoadedCorePolicy`` from ``carried_state`` + ``meta.json`` without reloading weights."""
    from mapgen.sim.core.checkpoint import (
        META_NAME,
        WEIGHTS_NAME,
        LoadedCorePolicy,
        _make_policy_act_fn,
        _read_checkpoint_meta,
    )

    if (
        carried_state is not None
        and carried_state.params is not None
        and carried_state.obs_stats is not None
        and carried_state.popart_state is not None
        and (checkpoint_dir / META_NAME).is_file()
        and (checkpoint_dir / WEIGHTS_NAME).is_file()
    ):
        meta = _read_checkpoint_meta(checkpoint_dir)
        return LoadedCorePolicy(
            params=carried_state.params,
            obs_norm=carried_state.obs_stats,
            popart_state=carried_state.popart_state,
            meta=meta,
            act_fn=_make_policy_act_fn(carried_state.params, carried_state.obs_stats, meta),
        )
    return try_load_core_policy(checkpoint_dir)


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the multi-pass Level-0 training and cached exam loop."""
    if args.passes < 1:
        raise ValueError(f"--passes must be >= 1, got {args.passes}")
    if args.iterations_per_pass < 1:
        raise ValueError(f"--iterations-per-pass must be >= 1, got {args.iterations_per_pass}")
    if args.reload_log_std is not None and not math.isfinite(args.reload_log_std):
        raise ValueError(f"--reload-log-std must be finite, got {args.reload_log_std}")
    if args.weapon_keep_init_bias is not None and not math.isfinite(args.weapon_keep_init_bias):
        raise ValueError(f"--weapon-keep-init-bias must be finite, got {args.weapon_keep_init_bias}")
    if args.train_num_agents is not None and int(args.train_num_agents) < 2:
        raise ValueError(f"--train-num-agents must be >= 2, got {args.train_num_agents}")

    plan = build_plan(args)
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return plan

    t0 = time.perf_counter()
    resolved_cache = configure_jax_cache(args.cache_dir)
    map_cache_dir = None if resolved_cache is None else resolved_cache / "mapspecs"
    baseline_cache_path = None if resolved_cache is None else resolved_cache / BASELINE_CACHE_FILENAME

    fit_paths = discover_maps(args.maps_dir, plan["fit_maps"])
    exam_paths = discover_maps(args.maps_dir, plan["exam_maps"])

    import jax

    from mapgen.sim.core.checkpoint import _read_checkpoint_meta
    from mapgen.sim.core.exams_metrics import CoreExamConfig
    from mapgen.sim.core.map_bridge import MapSpec, compute_common_map_pad_target, stage_map_spec_for_device
    from mapgen.sim.core.train_runner import StagedEnvParamsCache, train_level0_core
    from mapgen.sim.rl_norm import obs_min_std_from_meta

    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = out_dir / "checkpoints"

    resolved_train_num_agents = _resolve_train_num_agents(args)
    resolved_horizon = _resolve_horizon(args)
    fit_specs = _resize_map_specs_agents(
        load_map_specs_with_rules(
            fit_paths,
            num_agents=args.num_agents,
            num_rays=args.num_rays,
            enable_rays=True,
            map_cache_dir=map_cache_dir,
        ),
        resolved_train_num_agents,
    )
    exam_specs = load_map_specs_with_rules(
        exam_paths,
        num_agents=args.num_agents,
        num_rays=args.num_rays,
        enable_rays=True,
        map_cache_dir=map_cache_dir,
    )
    has_real_exam_specs = bool(exam_specs) and all(isinstance(spec, MapSpec) for spec in exam_specs)
    exam_pad_target = (
        compute_common_map_pad_target(exam_specs, unify_rules=True)
        if has_real_exam_specs and len(exam_specs) > 1
        else None
    )
    staged_exam_specs = (
        [stage_map_spec_for_device(spec, exam_pad_target) for spec in exam_specs]
        if has_real_exam_specs
        else list(exam_specs)
    )
    del exam_specs
    trim_process_heap()
    staged_combat_exam_specs = _resize_map_specs_agents(staged_exam_specs, 2)
    combat_exam_pad_target = (
        compute_common_map_pad_target(staged_combat_exam_specs, unify_rules=True)
        if has_real_exam_specs and len(staged_combat_exam_specs) > 1
        else None
    )
    from mapgen.sim.core.exams_l0_multi_threat import MULTI_THREAT_MAX_AGENTS

    multi_threat_num_agents = min(int(args.num_agents), MULTI_THREAT_MAX_AGENTS)
    staged_multi_threat_exam_specs = _resize_map_specs_agents(staged_exam_specs, multi_threat_num_agents)
    multi_threat_exam_pad_target = (
        compute_common_map_pad_target(staged_multi_threat_exam_specs, unify_rules=True)
        if has_real_exam_specs and len(staged_multi_threat_exam_specs) > 1
        else None
    )

    exam_cfg = CoreExamConfig(episodes_per_map=args.exam_episodes, max_ticks=args.exam_max_ticks, seed=42)
    baseline_cache = ExamBaselineCache(baseline_cache_path)

    resume_from: Path | None = (
        resolve_checkpoint_path(args.resume_from, label="--resume-from") if args.resume_from is not None else None
    )
    best_score = -math.inf
    best_step = 0
    pass_records: list[dict[str, Any]] = []
    replay_exports: list[tuple[str, ReplayExportHandle]] = []
    curriculum_sessions: dict[tuple[int, int, bool, bool, bool, bool, int | None, bool], _L0CurriculumSession] = {}
    curriculum_staged_caches: dict[tuple[int, int, bool, bool, bool, bool, int | None, bool], StagedEnvParamsCache] = {}
    carried_state: _L0InMemoryState | None = None
    curriculum_base_step: int | None = None
    curriculum_total_steps = int(args.passes) * int(args.iterations_per_pass)
    curriculum_start_stage = (
        _resolve_curriculum_stage(0, horizon_override=args.horizon) if args.use_curriculum else None
    )
    curriculum_end_stage = (
        _resolve_curriculum_stage(int(args.passes) - 1, horizon_override=args.horizon) if args.use_curriculum else None
    )

    try:
        for pass_idx in range(args.passes):
            pass_chunk_len: int | None = plan["staged_bptt_chunk_schedule"][pass_idx]
            stage: L0CurriculumPass | None = (
                _resolve_curriculum_stage(pass_idx, horizon_override=args.horizon) if args.use_curriculum else None
            )
            if stage is not None:
                pass_fit_specs, stage_num_agents = _configure_map_specs_for_stage(
                    fit_specs, stage, resolved_train_num_agents
                )
                pass_control_full_team = bool(args.control_full_team) and stage.num_allies > 0
                cfg = build_core_train_config(
                    iterations=args.iterations_per_pass,
                    batch_size=args.batch_size,
                    horizon=stage.horizon,
                    hidden_dim=args.hidden_dim,
                    num_minibatches=args.num_minibatches,
                    num_epochs=args.num_epochs,
                    learning_rate=stage.learning_rate,
                    clip_eps=stage.clip_eps,
                    ent_coef=stage.ent_coef,
                    use_bf16=args.use_bf16,
                    chunk_len=pass_chunk_len,
                    optimizer_mode=args.optimizer_mode,
                    scale_enemy_slot_features=args.scale_enemy_slot_features,
                    use_enemy_qk_norm_gate=args.use_enemy_qk_norm_gate,
                    use_enemy_ste_top1=args.use_enemy_ste_top1,
                    use_encoder_rmsnorm_silu=args.use_encoder_rmsnorm_silu,
                    mup_base_width=args.mup_base_width,
                    num_agents=stage_num_agents,
                    num_rays=args.num_rays,
                    max_ticks=stage.max_ticks,
                    seed=args.seed + pass_idx,
                    pickup_order_prob=args.pickup_order_prob,
                    checkpoint_every=args.checkpoint_every,
                    resume_from=resume_from,
                    control_full_team=pass_control_full_team,
                    randomize_round_clock=False,
                    map_rotate_every=args.map_rotate_every,
                    map_cache_dir=map_cache_dir,
                    include_l1_directive=args.include_l1_directive,
                    directive_renew_ticks=args.directive_renew_ticks,
                    directive_reward_scale=args.directive_reward_scale,
                    penalize_all_loaded_reloads=args.penalize_all_loaded_reloads,
                    obs_min_std=args.obs_min_std,
                    weapon_keep_init_bias=args.weapon_keep_init_bias,
                    reload_log_std=args.reload_log_std if pass_idx == 0 else None,
                    action_mean_hinge_coef=args.action_mean_hinge_coef,
                    l0_no_vis_spin_penalty=args.l0_no_vis_spin_penalty,
                    l0_no_vis_spin_penalty_free_err_deg=args.l0_no_vis_spin_penalty_free_err_deg,
                    l0_no_vis_transit_crouch_penalty=args.l0_no_vis_transit_crouch_penalty,
                    l0_no_vis_crouch_penalty=args.l0_no_vis_crouch_penalty,
                    l0_directive_utility_throw_reward=args.l0_directive_utility_throw_reward,
                    l0_directive_look_align_reward=args.l0_directive_look_align_reward,
                    l0_uncommanded_utility_press_penalty=args.l0_uncommanded_utility_press_penalty,
                    l0_directive_utility_order_prob_scale=args.l0_directive_utility_order_prob_scale,
                    l0_directive_local_radius_u=args.directive_local_radius_u,
                    l0_immediate_ordered_utility=args.l0_immediate_ordered_utility,
                    neuron_revival_every=args.neuron_revival_every,
                    neuron_revival_threshold=args.neuron_revival_threshold,
                    hard_state_mix_prob=args.hard_state_mix_prob,
                    hard_state_buffer_size=args.hard_state_buffer_size,
                    hard_state_lead_ticks=args.hard_state_lead_ticks,
                )
                session_key = _curriculum_session_key(
                    stage,
                    stage_num_agents=stage_num_agents,
                    chunk_len=pass_chunk_len,
                    control_full_team=pass_control_full_team,
                )
                curriculum_session = curriculum_sessions.get(session_key)
                if curriculum_session is None:
                    if curriculum_sessions:
                        import jax

                        curriculum_sessions.clear()
                        jax.clear_caches()
                        trim_process_heap()
                    session_cfg = (
                        dataclasses.replace(cfg, obs_min_std=obs_min_std_from_meta(_read_checkpoint_meta(resume_from)))
                        if resume_from is not None
                        else cfg
                    )
                    curriculum_session = _build_l0_curriculum_session(pass_fit_specs, session_cfg, stage)
                    curriculum_sessions[session_key] = curriculum_session
                staged_cache = curriculum_staged_caches.get(session_key)
                if staged_cache is None:
                    staged_cache = StagedEnvParamsCache(
                        jax.devices()[0],
                        num_maps=len(pass_fit_specs),
                        pad_target=getattr(curriculum_session, "pad_target", None),
                    )
                    curriculum_staged_caches[session_key] = staged_cache
                result, carried_state = _train_l0_curriculum_pass_with_state(
                    pass_fit_specs,
                    out_dir,
                    cfg,
                    stage,
                    compiled_session=curriculum_session,
                    initial_state=carried_state,
                    staged_cache=staged_cache,
                    smooth_curriculum_schedule=bool(args.smooth_curriculum_schedule),
                    curriculum_total_steps=curriculum_total_steps,
                    curriculum_base_step=curriculum_base_step,
                    curriculum_start_stage=curriculum_start_stage,
                    curriculum_end_stage=curriculum_end_stage,
                )
                if curriculum_base_step is None:
                    curriculum_base_step = result.steps_completed - int(args.iterations_per_pass)
                fixed_directive = bool(args.include_l1_directive)
            else:
                cfg = build_core_train_config(
                    iterations=args.iterations_per_pass,
                    batch_size=args.batch_size,
                    horizon=resolved_horizon,
                    hidden_dim=args.hidden_dim,
                    num_minibatches=args.num_minibatches,
                    num_epochs=args.num_epochs,
                    learning_rate=args.learning_rate,
                    ent_coef=args.ent_coef,
                    use_bf16=args.use_bf16,
                    chunk_len=pass_chunk_len,
                    optimizer_mode=args.optimizer_mode,
                    scale_enemy_slot_features=args.scale_enemy_slot_features,
                    use_enemy_qk_norm_gate=args.use_enemy_qk_norm_gate,
                    use_enemy_ste_top1=args.use_enemy_ste_top1,
                    use_encoder_rmsnorm_silu=args.use_encoder_rmsnorm_silu,
                    mup_base_width=args.mup_base_width,
                    num_agents=resolved_train_num_agents,
                    num_rays=args.num_rays,
                    max_ticks=args.max_ticks,
                    seed=args.seed + pass_idx,
                    pickup_order_prob=args.pickup_order_prob,
                    checkpoint_every=args.checkpoint_every,
                    resume_from=resume_from,
                    control_full_team=bool(args.control_full_team),
                    randomize_round_clock=args.randomize_round_clock,
                    map_rotate_every=args.map_rotate_every,
                    map_cache_dir=map_cache_dir,
                    include_l1_directive=args.include_l1_directive,
                    directive_renew_ticks=args.directive_renew_ticks,
                    directive_reward_scale=args.directive_reward_scale,
                    penalize_all_loaded_reloads=args.penalize_all_loaded_reloads,
                    obs_min_std=args.obs_min_std,
                    weapon_keep_init_bias=args.weapon_keep_init_bias,
                    reload_log_std=args.reload_log_std if pass_idx == 0 else None,
                    action_mean_hinge_coef=args.action_mean_hinge_coef,
                    l0_no_vis_spin_penalty=args.l0_no_vis_spin_penalty,
                    l0_no_vis_spin_penalty_free_err_deg=args.l0_no_vis_spin_penalty_free_err_deg,
                    l0_no_vis_transit_crouch_penalty=args.l0_no_vis_transit_crouch_penalty,
                    l0_no_vis_crouch_penalty=args.l0_no_vis_crouch_penalty,
                    l0_directive_utility_throw_reward=args.l0_directive_utility_throw_reward,
                    l0_directive_look_align_reward=args.l0_directive_look_align_reward,
                    l0_uncommanded_utility_press_penalty=args.l0_uncommanded_utility_press_penalty,
                    l0_directive_utility_order_prob_scale=args.l0_directive_utility_order_prob_scale,
                    l0_directive_local_radius_u=args.directive_local_radius_u,
                    l0_immediate_ordered_utility=args.l0_immediate_ordered_utility,
                    neuron_revival_every=args.neuron_revival_every,
                    neuron_revival_threshold=args.neuron_revival_threshold,
                    hard_state_mix_prob=args.hard_state_mix_prob,
                    hard_state_buffer_size=args.hard_state_buffer_size,
                    hard_state_lead_ticks=args.hard_state_lead_ticks,
                )
                result = train_level0_core(fit_specs, out_dir, cfg)
                carried_state = None
                fixed_directive = bool(args.include_l1_directive)
            latest_dir = checkpoints_dir / LATEST_CHECKPOINT_NAME
            resume_from = latest_dir
            pass_policy = _build_in_memory_core_policy(carried_state, latest_dir)

            use_batched_pass_exams = (
                evaluate_cached_team_exam is _DEFAULT_EVAL_TEAM_EXAM
                and evaluate_cached_l0_combat_exam is _DEFAULT_EVAL_COMBAT_EXAM
                and evaluate_l0_obedience_exam_entry is _DEFAULT_EVAL_OBEDIENCE_EXAM
            )
            if use_batched_pass_exams:
                team_exam, combat_exam, obedience_exam = evaluate_l0_pass_exams(
                    latest_dir,
                    staged_exam_specs,
                    step=result.steps_completed,
                    cfg=exam_cfg,
                    baseline_cache=baseline_cache,
                    fixed_objective_directive=fixed_directive,
                    combat_map_specs=staged_combat_exam_specs,
                    combat_max_ticks=args.combat_exam_ticks,
                    run_combat_exam=not args.skip_combat_exam,
                    run_obedience_exam=bool(args.include_l1_directive),
                    policy=pass_policy,
                    team_pad_target=exam_pad_target,
                    combat_pad_target=combat_exam_pad_target,
                )
                _sync_dashboard_exams(out_dir, team_exam, extra_dashboard_dirs=args.dashboard_dir)
                if combat_exam is not None:
                    _sync_dashboard_exams(out_dir, combat_exam, extra_dashboard_dirs=args.dashboard_dir)
                if obedience_exam is not None:
                    _sync_dashboard_exams(out_dir, obedience_exam, extra_dashboard_dirs=args.dashboard_dir)
            else:
                team_exam_extra: dict[str, Any] = {}
                if pass_policy is not None:
                    team_exam_extra["policy"] = pass_policy
                if exam_pad_target is not None:
                    team_exam_extra["pad_target"] = exam_pad_target
                team_exam = evaluate_cached_team_exam(
                    latest_dir,
                    staged_exam_specs,
                    stage="level0-8v8",
                    step=result.steps_completed,
                    cfg=exam_cfg,
                    baseline_cache=baseline_cache,
                    fixed_objective_directive=fixed_directive,
                    **team_exam_extra,
                )
                _sync_dashboard_exams(out_dir, team_exam, extra_dashboard_dirs=args.dashboard_dir)

                combat_exam = None
                if not args.skip_combat_exam:
                    combat_exam_extra: dict[str, Any] = {}
                    if pass_policy is not None:
                        combat_exam_extra["policy"] = pass_policy
                    if combat_exam_pad_target is not None:
                        combat_exam_extra["pad_target"] = combat_exam_pad_target
                    combat_exam = evaluate_cached_l0_combat_exam(
                        latest_dir,
                        staged_combat_exam_specs,
                        stage="level0-combat",
                        step=result.steps_completed,
                        cfg=exam_cfg,
                        baseline_cache=baseline_cache,
                        max_ticks=args.combat_exam_ticks,
                        **combat_exam_extra,
                    )
                    _sync_dashboard_exams(out_dir, combat_exam, extra_dashboard_dirs=args.dashboard_dir)

                obedience_exam = None
                if args.include_l1_directive:
                    obed_exam_extra: dict[str, Any] = {}
                    if pass_policy is not None:
                        obed_exam_extra["policy"] = pass_policy
                    if exam_pad_target is not None:
                        obed_exam_extra["pad_target"] = exam_pad_target
                    obedience_exam = evaluate_l0_obedience_exam_entry(
                        latest_dir,
                        staged_exam_specs,
                        stage="level0-obedience",
                        step=result.steps_completed,
                        **obed_exam_extra,
                    )
                    _sync_dashboard_exams(out_dir, obedience_exam, extra_dashboard_dirs=args.dashboard_dir)

            multi_threat_exam: dict[str, Any] | None = None
            if not args.skip_multi_threat_exam:
                mt_exam_extra: dict[str, Any] = {}
                if pass_policy is not None:
                    mt_exam_extra["policy"] = pass_policy
                if multi_threat_exam_pad_target is not None:
                    mt_exam_extra["pad_target"] = multi_threat_exam_pad_target
                multi_threat_exam = evaluate_l0_multi_threat_exam_entry(
                    latest_dir,
                    staged_multi_threat_exam_specs,
                    stage="level0-multi-threat",
                    step=result.steps_completed,
                    episodes_per_map=int(args.multi_threat_exam_episodes),
                    max_ticks=int(args.multi_threat_exam_ticks),
                    **mt_exam_extra,
                )
                _sync_dashboard_exams(out_dir, multi_threat_exam, extra_dashboard_dirs=args.dashboard_dir)

            score = exam_gate_score(team_exam)
            improved, best_score, snap_dir = _snapshot_best(
                checkpoints_dir,
                latest_dir,
                step=result.steps_completed,
                score=score,
                best_score=best_score,
                always_snapshot=True,
            )
            if improved:
                best_step = result.steps_completed

            if args.export_replays:
                ckpt_name = resolve_pass_checkpoint_name(
                    checkpoints_dir,
                    step=result.steps_completed,
                    snap_dir=snap_dir,
                )
                replay_extra: dict[str, Any] = {}
                if pass_policy is not None:
                    replay_extra["policy"] = pass_policy
                if exam_pad_target is not None:
                    replay_extra["pad_target"] = exam_pad_target
                proc = spawn_pass_replay_export(
                    out_dir,
                    args.maps_dir,
                    checkpoint=ckpt_name,
                    held_out=plan["exam_maps"],
                    episodes=args.replay_episodes,
                    keep=args.replay_keep,
                    max_ticks=args.exam_max_ticks,
                    map_specs=staged_exam_specs,
                    map_cache_dir=map_cache_dir,
                    async_write=True,
                    **replay_extra,
                )
                if proc is not None:
                    replay_exports.append((ckpt_name, proc))

            pass_records.append(
                {
                    "pass": pass_idx + 1,
                    "curriculum_pass": (
                        stage.to_dict(pass_num=pass_idx + 1, control_full_team=bool(args.control_full_team))
                        if stage is not None
                        else None
                    ),
                    "step": result.steps_completed,
                    "gate_score": score,
                    "improved_best": improved,
                    "snapshot": str(snap_dir) if snap_dir is not None else None,
                    "team_exam": team_exam,
                    "combat_exam": combat_exam,
                    "obedience_exam": obedience_exam,
                    "multi_threat_exam": multi_threat_exam,
                    "final_metrics": result.final_metrics,
                }
            )
            trim_process_heap()

        replay_exit_codes = wait_for_replay_exports(replay_exports)
    finally:
        for cache in curriculum_staged_caches.values():
            cache.clear()
        curriculum_staged_caches.clear()
        flush_background_replay_writes()
    replay_rc = summarize_replay_exit_code(replay_exit_codes)

    summary: dict[str, Any] = {
        "level": "level0",
        "plan": plan,
        "best_step": best_step,
        "best_score": best_score,
        "best_checkpoint": str(checkpoints_dir / BEST_SYMLINK_NAME),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "replay_exit_code": replay_rc,
        "replay_exit_codes": replay_exit_codes,
        "passes": pass_records,
    }
    write_summary_json(out_dir / SUMMARY_FILENAME, summary)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for v2 Level-0 training."""
    parser = build_parser()
    args = parser.parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
