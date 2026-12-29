#!/usr/bin/env python3
"""Parameterized v2 Level-0 (motor/combat/directive) training script over the unified JAX core."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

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
    _snapshot_best,
    _sync_dashboard_exams,
    add_common_cli_args,
    build_core_train_config,
    configure_jax_cache,
    discover_maps,
    evaluate_cached_l0_combat_exam,
    evaluate_cached_team_exam,
    exam_gate_score,
    export_replays_cpu,
    load_map_specs_with_rules,
    parse_csv_names,
    resolve_checkpoint_path,
    write_summary_json,
)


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
        default=0.0,
        help="Probability of pickup orders during L0 training (default: 0.0).",
    )
    parser.add_argument("--map-rotate-every", type=int, default=10, help="Rotate map every N iterations (default: 10).")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Checkpoint cadence in steps (default: 50).")
    parser.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint directory to resume from.")
    parser.add_argument(
        "--use-bf16",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use bfloat16 mixed precision for PPO updates (default: False).",
    )
    return parser


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Construct the serializable execution plan for L0 training."""
    fit_names = parse_csv_names(args.fit_maps, FIT_MAP_NAMES)
    exam_names = parse_csv_names(args.exam_maps, EXAM_8V8_MAP_NAMES)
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
            "obs_min_std": float(args.obs_min_std),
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


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the multi-pass Level-0 training and cached exam loop."""
    if args.passes < 1:
        raise ValueError(f"--passes must be >= 1, got {args.passes}")
    if args.iterations_per_pass < 1:
        raise ValueError(f"--iterations-per-pass must be >= 1, got {args.iterations_per_pass}")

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

    for pass_idx in range(args.passes):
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
        )
        result = train_level0_core(fit_specs, out_dir, cfg)
        latest_dir = checkpoints_dir / LATEST_CHECKPOINT_NAME
        resume_from = latest_dir

        team_exam = evaluate_cached_team_exam(
            latest_dir,
            exam_specs,
            stage="level0-8v8",
            step=result.steps_completed,
            cfg=exam_cfg,
            baseline_cache=baseline_cache,
            fixed_objective_directive=bool(args.include_l1_directive),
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

        pass_records.append(
            {
                "pass": pass_idx + 1,
                "step": result.steps_completed,
                "gate_score": score,
                "improved_best": improved,
                "snapshot": str(snap_dir) if snap_dir is not None else None,
                "team_exam": team_exam,
                "combat_exam": combat_exam,
                "final_metrics": result.final_metrics,
            }
        )

    replay_rc: int | None = None
    if args.export_replays:
        replay_rc = export_replays_cpu(
            out_dir,
            args.maps_dir,
            checkpoint=BEST_SYMLINK_NAME,
            held_out=plan["exam_maps"],
            episodes=args.replay_episodes,
            keep=args.replay_keep,
            max_ticks=args.exam_max_ticks,
        )

    summary: dict[str, Any] = {
        "level": "level0",
        "plan": plan,
        "best_step": best_step,
        "best_score": best_score,
        "best_checkpoint": str(checkpoints_dir / BEST_SYMLINK_NAME),
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
        "replay_exit_code": replay_rc,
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
