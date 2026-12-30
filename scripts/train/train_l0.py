#!/usr/bin/env python3
"""Parameterized v2 Level-0 (motor/combat/directive) training script over the unified JAX core."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final, cast

if TYPE_CHECKING:
    from mapgen.sim.core.map_bridge import MapSpec
    from mapgen.sim.core.train_runner import CoreTrainConfig, CoreTrainResult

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
    evaluate_l0_obedience_exam_entry,
    exam_gate_score,
    load_map_specs_with_rules,
    parse_csv_names,
    resolve_checkpoint_path,
    resolve_pass_checkpoint_name,
    spawn_pass_replay_export,
    summarize_replay_exit_code,
    wait_for_replay_exports,
    write_summary_json,
)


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
    pitch_stop_prob: float = 0.0
    directive_dropout_prob: float = 0.0

    def to_dict(self, *, pass_num: int) -> dict[str, Any]:
        """Serialize this curriculum pass for ``--dry-run`` plans and summary JSON."""
        return {
            "pass": int(pass_num),
            "name": self.name,
            "num_allies": int(self.num_allies),
            "num_enemies": int(self.num_enemies),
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
            "pitch_stop_prob": float(self.pitch_stop_prob),
            "directive_dropout_prob": float(self.directive_dropout_prob),
        }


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
        horizon=64,
        learning_rate=3e-4,
        clip_eps=0.20,
        ent_coef=0.001,
        max_ticks=300,
        occluded_prob=0.15,
        off_axis_prob=0.0,
        low_ammo_prob=0.25,
        long_range_prob=0.0,
        pitch_stop_prob=0.0,
        directive_dropout_prob=0.0,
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
        horizon=96,
        learning_rate=1.5e-4,
        clip_eps=0.15,
        ent_coef=0.0012,
        max_ticks=400,
        occluded_prob=0.25,
        off_axis_prob=0.20,
        low_ammo_prob=0.25,
        long_range_prob=0.20,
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
        horizon=128,
        learning_rate=8e-5,
        clip_eps=0.12,
        ent_coef=0.0008,
        max_ticks=500,
        occluded_prob=0.25,
        off_axis_prob=0.40,
        low_ammo_prob=0.45,
        long_range_prob=0.35,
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
        horizon=128,
        learning_rate=5e-5,
        clip_eps=0.10,
        ent_coef=0.0005,
        max_ticks=600,
        occluded_prob=0.25,
        off_axis_prob=0.45,
        low_ammo_prob=0.50,
        long_range_prob=0.45,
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
        horizon=160,
        learning_rate=2.5e-5,
        clip_eps=0.08,
        ent_coef=0.0003,
        max_ticks=600,
        occluded_prob=0.25,
        off_axis_prob=0.45,
        low_ammo_prob=0.45,
        long_range_prob=0.45,
        pitch_stop_prob=0.40,
        directive_dropout_prob=0.20,
    ),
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


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for v2 Level-0 training."""
    parser = argparse.ArgumentParser(
        prog="train_l0.py",
        description="Run reproducible, parameterized Level-0 training with cached hold-out exams and best gating.",
    )
    add_common_cli_args(parser)
    parser.add_argument("--batch-size", type=int, default=256, help="Parallel rollout lanes (default: 256).")
    parser.add_argument("--num-minibatches", type=int, default=8, help="PPO minibatches per epoch (default: 8).")
    parser.add_argument("--hidden-dim", type=int, default=128, help="GRU/MLP hidden width (default: 128).")
    parser.add_argument("--horizon", type=int, default=64, help="Rollout horizon per PPO update (default: 64).")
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
        "--use-bf16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use bfloat16 mixed precision for PPO updates (default: False).",
    )
    parser.add_argument(
        "--reload-log-std",
        type=float,
        default=None,
        help="Optional override for pi_log_std[10] (reload action log_std) on init or resume (default: None).",
    )
    parser.add_argument(
        "--action-mean-hinge-coef",
        type=float,
        default=0.01,
        help="Quadratic hinge penalty coefficient on pre-tanh continuous action means (default: 0.01).",
    )
    return parser


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Construct the serializable execution plan for L0 training."""
    fit_names = parse_csv_names(args.fit_maps, FIT_MAP_NAMES)
    exam_names = parse_csv_names(args.exam_maps, EXAM_8V8_MAP_NAMES)
    use_curriculum = bool(args.use_curriculum)
    curriculum_plan = (
        [curriculum_pass_for_index(idx).to_dict(pass_num=idx + 1) for idx in range(int(args.passes))]
        if use_curriculum
        else []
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
        "curriculum": curriculum_plan,
        "hyperparams": {
            "batch_size": int(args.batch_size),
            "num_minibatches": int(args.num_minibatches),
            "hidden_dim": int(args.hidden_dim),
            "horizon": int(args.horizon),
            "num_epochs": int(args.num_epochs),
            "learning_rate": float(args.learning_rate),
            "ent_coef": float(args.ent_coef),
            "num_agents": int(args.num_agents),
            "num_rays": int(args.num_rays),
            "max_ticks": int(args.max_ticks),
            "include_l1_directive": bool(args.include_l1_directive),
            "directive_renew_ticks": int(args.directive_renew_ticks),
            "randomize_round_clock": bool(args.randomize_round_clock),
            "pickup_order_prob": float(args.pickup_order_prob),
            "obs_min_std": float(args.obs_min_std) if args.obs_min_std is not None else None,
            "reload_log_std": float(args.reload_log_std) if args.reload_log_std is not None else None,
            "action_mean_hinge_coef": float(args.action_mean_hinge_coef),
            "map_rotate_every": int(args.map_rotate_every),
            "checkpoint_every": int(args.checkpoint_every),
            "use_bf16": bool(args.use_bf16),
            "seed": int(args.seed),
        },
        "exam": {
            "episodes_per_map": int(args.exam_episodes),
            "max_ticks": int(args.exam_max_ticks),
            "combat_exam_ticks": int(args.combat_exam_ticks),
            "skip_combat_exam": bool(args.skip_combat_exam),
        },
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "export_replays": bool(args.export_replays),
        "best_checkpoint": str(args.out_dir / "checkpoints" / BEST_SYMLINK_NAME),
    }


def _train_l0_curriculum_pass(
    fit_specs: Sequence[MapSpec],
    out_dir: Path,
    cfg: CoreTrainConfig,
    stage: L0CurriculumPass,
) -> CoreTrainResult:
    """Run one multi-map Level-0 combat curriculum pass over ``make_l0_combat_env_from_map_spec``."""
    import jax
    import numpy as np

    from mapgen.atomic import write_text_atomic
    from mapgen.sim.core.checkpoint import (
        _read_checkpoint_meta,
        load_core_checkpoint,
        save_core_checkpoint,
    )
    from mapgen.sim.core.exams_l0 import make_l0_combat_env_from_map_spec
    from mapgen.sim.core.hierarchy import wrap_level0_env_with_synthetic_directives
    from mapgen.sim.core.scripted_policy import scripted_sim_action
    from mapgen.sim.core.train_runner import (
        CHECKPOINTS_DIR_NAME,
        METRICS_NAME,
        RUN_INFO_NAME,
        CoreTrainResult,
        _build_checkpoint_extra_meta,
        _build_run_info,
        _compile_map_train_steps,
        _init_map_carry,
        _resolve_train_rl_config,
        _run_training_loop,
        _set_stage_phase,
        _wrap_pickup_metrics,
        _write_stages_status,
        apply_reload_log_std_override,
    )
    from mapgen.sim.env_contract import ArraySpec, RolloutCarry
    from mapgen.sim.heartbeat import FINISHED, Heartbeat
    from mapgen.sim.rl_norm import obs_min_std_from_meta
    from mapgen.sim.rl_trainer_core import init_train_state

    active_cfg = cfg
    if active_cfg.resume_from is not None:
        active_cfg = dataclasses.replace(
            active_cfg,
            obs_min_std=obs_min_std_from_meta(_read_checkpoint_meta(active_cfg.resume_from)),
        )

    map_specs = list(fit_specs)
    num_maps = len(map_specs)
    track_pickups = active_cfg.pickup_order_prob > 0.0
    rl_cfg = _resolve_train_rl_config("level0", active_cfg, map_specs[0].config.caps, track_pickups=track_pickups)
    k_init, loop_key = jax.random.split(jax.random.key(active_cfg.seed), 2)

    env_specs: list[Any] = []
    reset_fns: list[Any] = []
    step_fns: list[Any] = []
    for map_spec in map_specs:
        es_i, rfn_i, sfn_i = make_l0_combat_env_from_map_spec(
            map_spec,
            engagement_range=stage.engagement_range,
            max_ticks=stage.max_ticks,
            batch_size=active_cfg.batch_size,
            controlled_agent=active_cfg.controlled_agent,
            auto_reset=not active_cfg.include_l1_directive,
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
            pickup_order_prob=active_cfg.pickup_order_prob,
            pickup_grenade_prob=active_cfg.pickup_grenade_prob,
            pickup_spawn_radius=active_cfg.pickup_spawn_radius,
            pickup_reward=active_cfg.pickup_reward,
        )
        if active_cfg.include_l1_directive:
            es_i, rfn_i, sfn_i = wrap_level0_env_with_synthetic_directives(
                es_i,
                rfn_i,
                sfn_i,
                controlled_agent=active_cfg.controlled_agent,
                auto_reset=True,
                directive_renew_ticks=active_cfg.directive_renew_ticks,
                directive_dropout_prob=stage.directive_dropout_prob,
            )
        if track_pickups:
            rfn_i, sfn_i = _wrap_pickup_metrics(rfn_i, sfn_i, active_cfg.batch_size)
        env_specs.append(es_i)
        reset_fns.append(rfn_i)
        step_fns.append(sfn_i)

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
            _set_stage_phase(beat, out_dir, "level0", f"curriculum:{stage.name}:setup", 0)
            train_state = init_train_state(k_init, env_specs[0], reset_fns[0], map_specs[0].tables, rl_cfg)
            start_step = 0
            if active_cfg.resume_from is not None:
                loaded = load_core_checkpoint(active_cfg.resume_from, train_state)
                train_state, loop_key, start_step = loaded.train_state, loaded.prng_key, loaded.step
                last_step = start_step
            train_state = apply_reload_log_std_override(train_state, active_cfg.reload_log_std)

            train_steps = _compile_map_train_steps(
                env_specs,
                step_fns,
                reset_fns,
                map_specs,
                rl_cfg=rl_cfg,
                cfg=active_cfg,
            )
            map_carries: list[RolloutCarry] | None = None
            if num_maps > 1:
                map_carries = [train_state.carry] + [
                    _init_map_carry(jax.random.fold_in(k_init, i + 1), reset_fns[i], map_specs[i].tables, active_cfg)
                    for i in range(1, num_maps)
                ]

            end_step = start_step + active_cfg.iterations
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
            )
            last_step = end_step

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

    return CoreTrainResult(
        level="level0",
        run_dir=out_dir,
        steps_completed=end_step,
        final_metrics=final_metrics,
        run_info_path=run_info_path,
        metrics_path=metrics_path,
        elapsed_seconds=time.perf_counter() - t0,
        checkpoint_path=latest_ckpt_path,
    )


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the multi-pass Level-0 training and cached exam loop."""
    if args.passes < 1:
        raise ValueError(f"--passes must be >= 1, got {args.passes}")
    if args.iterations_per_pass < 1:
        raise ValueError(f"--iterations-per-pass must be >= 1, got {args.iterations_per_pass}")
    if args.reload_log_std is not None and not math.isfinite(args.reload_log_std):
        raise ValueError(f"--reload-log-std must be finite, got {args.reload_log_std}")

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

    from mapgen.sim.core.exams_metrics import CoreExamConfig
    from mapgen.sim.core.train_runner import train_level0_core

    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = out_dir / "checkpoints"

    fit_specs = load_map_specs_with_rules(
        fit_paths,
        num_agents=args.num_agents,
        num_rays=args.num_rays,
        enable_rays=True,
        map_cache_dir=map_cache_dir,
    )
    exam_specs = load_map_specs_with_rules(
        exam_paths,
        num_agents=args.num_agents,
        num_rays=args.num_rays,
        enable_rays=True,
        map_cache_dir=map_cache_dir,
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

    for pass_idx in range(args.passes):
        stage: L0CurriculumPass | None = curriculum_pass_for_index(pass_idx) if args.use_curriculum else None
        if stage is not None:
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
                num_agents=args.num_agents,
                num_rays=args.num_rays,
                max_ticks=stage.max_ticks,
                seed=args.seed + pass_idx,
                pickup_order_prob=args.pickup_order_prob,
                checkpoint_every=args.checkpoint_every,
                resume_from=resume_from,
                randomize_round_clock=False,
                map_rotate_every=args.map_rotate_every,
                map_cache_dir=map_cache_dir,
                include_l1_directive=args.include_l1_directive,
                directive_renew_ticks=args.directive_renew_ticks,
                obs_min_std=args.obs_min_std,
                reload_log_std=args.reload_log_std if pass_idx == 0 else None,
                action_mean_hinge_coef=args.action_mean_hinge_coef,
            )
            result = _train_l0_curriculum_pass(fit_specs, out_dir, cfg, stage)
            fixed_directive = bool(args.include_l1_directive)
        else:
            cfg = build_core_train_config(
                iterations=args.iterations_per_pass,
                batch_size=args.batch_size,
                horizon=args.horizon,
                hidden_dim=args.hidden_dim,
                num_minibatches=args.num_minibatches,
                num_epochs=args.num_epochs,
                learning_rate=args.learning_rate,
                ent_coef=args.ent_coef,
                use_bf16=args.use_bf16,
                num_agents=args.num_agents,
                num_rays=args.num_rays,
                max_ticks=args.max_ticks,
                seed=args.seed + pass_idx,
                pickup_order_prob=args.pickup_order_prob,
                checkpoint_every=args.checkpoint_every,
                resume_from=resume_from,
                randomize_round_clock=args.randomize_round_clock,
                map_rotate_every=args.map_rotate_every,
                map_cache_dir=map_cache_dir,
                include_l1_directive=args.include_l1_directive,
                directive_renew_ticks=args.directive_renew_ticks,
                obs_min_std=args.obs_min_std,
                reload_log_std=args.reload_log_std if pass_idx == 0 else None,
                action_mean_hinge_coef=args.action_mean_hinge_coef,
            )
            result = train_level0_core(fit_specs, out_dir, cfg)
            fixed_directive = bool(args.include_l1_directive)
        latest_dir = checkpoints_dir / LATEST_CHECKPOINT_NAME
        resume_from = latest_dir

        team_exam = evaluate_cached_team_exam(
            latest_dir,
            exam_specs,
            stage="level0-8v8",
            step=result.steps_completed,
            cfg=exam_cfg,
            baseline_cache=baseline_cache,
            fixed_objective_directive=fixed_directive,
        )
        _sync_dashboard_exams(out_dir, team_exam, extra_dashboard_dirs=args.dashboard_dir)

        combat_exam: dict[str, Any] | None = None
        if not args.skip_combat_exam:
            combat_exam = evaluate_cached_l0_combat_exam(
                latest_dir,
                exam_specs,
                stage="level0-combat",
                step=result.steps_completed,
                cfg=exam_cfg,
                baseline_cache=baseline_cache,
                max_ticks=args.combat_exam_ticks,
            )
            _sync_dashboard_exams(out_dir, combat_exam, extra_dashboard_dirs=args.dashboard_dir)

        obedience_exam: dict[str, Any] | None = None
        if args.include_l1_directive:
            obedience_exam = evaluate_l0_obedience_exam_entry(
                latest_dir,
                exam_specs,
                stage="level0-obedience",
                step=result.steps_completed,
            )
            _sync_dashboard_exams(out_dir, obedience_exam, extra_dashboard_dirs=args.dashboard_dir)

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
            proc = spawn_pass_replay_export(
                out_dir,
                args.maps_dir,
                checkpoint=ckpt_name,
                held_out=plan["exam_maps"],
                episodes=args.replay_episodes,
                keep=args.replay_keep,
                max_ticks=args.exam_max_ticks,
            )
            if proc is not None:
                replay_exports.append((ckpt_name, proc))

        pass_records.append(
            {
                "pass": pass_idx + 1,
                "curriculum_pass": stage.to_dict(pass_num=pass_idx + 1) if stage is not None else None,
                "step": result.steps_completed,
                "gate_score": score,
                "improved_best": improved,
                "snapshot": str(snap_dir) if snap_dir is not None else None,
                "team_exam": team_exam,
                "combat_exam": combat_exam,
                "obedience_exam": obedience_exam,
                "final_metrics": result.final_metrics,
            }
        )

    replay_exit_codes = wait_for_replay_exports(replay_exports)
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
