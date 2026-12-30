#!/usr/bin/env python3
"""Parameterized v2 Level-2 (Team Commander) training script over the unified JAX core."""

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
    LOWER_CHECKPOINT_SUBDIR,
    SNAPSHOT_PREFIX,
    SUMMARY_FILENAME,
    ExamBaselineCache,
    ReplayExportHandle,
    _format_exam_entry,
    _snapshot_best,
    _sync_dashboard_exams,
    add_common_cli_args,
    build_core_train_config,
    configure_jax_cache,
    discover_maps,
    exam_gate_score,
    load_map_specs_with_rules,
    parse_csv_names,
    resolve_checkpoint_path,
    resolve_defender_bounds,
    resolve_nested_lower_checkpoint,
    resolve_pass_checkpoint_name,
    spawn_pass_replay_export,
    summarize_replay_exit_code,
    wait_for_replay_exports,
    write_summary_json,
)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for v2 Level-2 Team Commander training."""
    parser = argparse.ArgumentParser(
        prog="train_l2.py",
        description="Run reproducible, parameterized Level-2 Team Commander training over frozen L0/L1 checkpoints.",
    )
    add_common_cli_args(parser)
    parser.add_argument(
        "--l0-checkpoint",
        type=Path,
        default=None,
        help=(
            "Path to the frozen Level-0 checkpoint directory (e.g. l0/checkpoints/best or "
            "l1_joint/checkpoints/best/lower). When omitted, automatically resolves "
            "<l1-checkpoint>/lower if present."
        ),
    )
    parser.add_argument(
        "--l1-checkpoint",
        type=Path,
        default=None,
        help=(
            "Optional path to the frozen Level-1 checkpoint directory (trained with --include-l2-order). "
            "Omit for direct L2 -> L0 execution (when --l0-checkpoint is provided) or scripted lower."
        ),
    )
    parser.add_argument("--batch-size", type=int, default=256, help="Parallel rollout lanes (default: 256).")
    parser.add_argument("--num-minibatches", type=int, default=8, help="PPO minibatches per epoch (default: 8).")
    parser.add_argument("--hidden-dim", type=int, default=128, help="GRU/MLP hidden width (default: 128).")
    parser.add_argument("--horizon", type=int, default=64, help="Rollout horizon per PPO update (default: 64).")
    parser.add_argument("--num-epochs", type=int, default=4, help="PPO epochs per update (default: 4).")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Adam learning rate (default: 3e-4).")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient (default: 0.01).")
    parser.add_argument("--decision-stride", type=int, default=10, help="Sim ticks per L2 decision (default: 10).")
    parser.add_argument("--passes", type=int, default=3, help="Number of train+eval passes (default: 3).")
    parser.add_argument(
        "--iterations-per-pass",
        type=int,
        default=100,
        help="PPO iterations per pass before gating checkpoints (default: 100).",
    )
    parser.add_argument("--max-ticks", type=int, default=6000, help="Episode tick cap during training (default: 6000).")
    parser.add_argument(
        "--exam-max-ticks",
        type=int,
        default=9000,
        help="Full-round episode tick cap for L2 evaluation (default: 9000).",
    )
    parser.add_argument("--exam-episodes", type=int, default=16, help="Evaluation episodes per map (default: 16).")
    parser.add_argument(
        "--randomize-stage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Randomize starting objective stage on reset (default: True).",
    )
    parser.add_argument(
        "--attacker-frag-stock-max",
        type=int,
        default=0,
        help="Max M67 frag stock per attacker on reset/respawn (0 = kit_shares.json default; 2 = uniform [0, 2] with Support slot 6 capped at 1).",
    )
    parser.add_argument(
        "--randomize-round-clock",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Randomize initial round clock on reset (default: True).",
    )
    parser.add_argument(
        "--counterattack-disable",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable counterattacks during L2 training (default: False = counterattacks active).",
    )
    parser.add_argument(
        "--defender-ratio",
        type=float,
        default=2.0,
        help="Target defender-to-attacker ratio used to derive variable defender bounds (default: 2.0).",
    )
    parser.add_argument("--min-defenders", type=int, default=None, help="Explicit lower bound on active defenders.")
    parser.add_argument("--max-defenders", type=int, default=None, help="Explicit upper bound on active defenders.")
    parser.add_argument(
        "--reinforcement-waves",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable reinforcement/capture respawns during L2 rounds (default: True).",
    )
    parser.add_argument(
        "--partial-control-prob",
        type=float,
        default=0.25,
        help="Probability of partial-team commander control per episode (default: 0.25).",
    )
    parser.add_argument(
        "--min-controlled-bots",
        type=int,
        default=1,
        help="Minimum bots controlled under partial control (default: 1).",
    )
    parser.add_argument(
        "--capture-progress-scale",
        type=float,
        default=1.5,
        help="Dense reward weight for capture zone progress (default: 1.5).",
    )
    parser.add_argument(
        "--cache-damage-scale",
        type=float,
        default=0.015,
        help="Dense reward weight per unit of weapon-cache damage (default: 0.015).",
    )
    parser.add_argument(
        "--stage-complete-reward",
        type=float,
        default=2.0,
        help="Dense reward bonus on objective stage completion (default: 2.0).",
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


def resolve_l2_l0_checkpoint(
    l0_checkpoint: Path | None,
    l1_checkpoint: Path | None,
    *,
    verify: bool = True,
) -> Path | None:
    """Resolve the L0 checkpoint for L2 training, falling back to ``<l1_checkpoint>/lower``."""
    if l0_checkpoint is not None:
        return resolve_checkpoint_path(l0_checkpoint, label="--l0-checkpoint") if verify else l0_checkpoint
    if l1_checkpoint is None:
        return None
    nested = resolve_nested_lower_checkpoint(l1_checkpoint, l1_checkpoint / LOWER_CHECKPOINT_SUBDIR)
    if verify:
        return resolve_checkpoint_path(nested, label="--l0-checkpoint (or <l1-checkpoint>/lower)")
    return nested


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Construct the serializable execution plan for L2 Team Commander training."""
    fit_names = parse_csv_names(args.fit_maps, FIT_MAP_NAMES)
    exam_names = parse_csv_names(args.exam_maps, EXAM_8V8_MAP_NAMES)
    min_def, max_def = resolve_defender_bounds(
        num_agents=int(args.num_agents),
        defender_ratio=float(args.defender_ratio),
        min_defenders=args.min_defenders,
        max_defenders=args.max_defenders,
    )
    resolved_l0 = resolve_l2_l0_checkpoint(args.l0_checkpoint, args.l1_checkpoint, verify=False)
    return {
        "level": "level2",
        "l0_checkpoint": str(resolved_l0) if resolved_l0 is not None else None,
        "l1_checkpoint": str(args.l1_checkpoint) if args.l1_checkpoint is not None else None,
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
            "decision_stride": int(args.decision_stride),
            "num_agents": int(args.num_agents),
            "num_rays": int(args.num_rays),
            "max_ticks": int(args.max_ticks),
            "randomize_stage": bool(args.randomize_stage),
            "attacker_frag_stock_max": int(args.attacker_frag_stock_max),
            "randomize_round_clock": bool(args.randomize_round_clock),
            "counterattack_disable": bool(args.counterattack_disable),
            "defender_ratio": float(args.defender_ratio),
            "min_defenders": min_def,
            "max_defenders": max_def,
            "reinforcement_waves": bool(args.reinforcement_waves),
            "partial_control_prob": float(args.partial_control_prob),
            "min_controlled_bots": int(args.min_controlled_bots),
            "capture_progress_scale": float(args.capture_progress_scale),
            "cache_damage_scale": float(args.cache_damage_scale),
            "stage_complete_reward": float(args.stage_complete_reward),
            "obs_min_std": float(args.obs_min_std) if args.obs_min_std is not None else None,
            "map_rotate_every": int(args.map_rotate_every),
            "checkpoint_every": int(args.checkpoint_every),
            "use_bf16": bool(args.use_bf16),
            "seed": int(args.seed),
        },
        "exam": {
            "episodes_per_map": int(args.exam_episodes),
            "max_ticks": int(args.exam_max_ticks),
        },
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "export_replays": bool(args.export_replays),
        "best_checkpoint": str(args.out_dir / "checkpoints" / BEST_SYMLINK_NAME),
    }


def _build_l2_exam_entry(
    step: int,
    policy_m: Any,
    baselines: Any,
    exam_cfg: Any,
) -> dict[str, Any]:
    """Build a dashboard-compatible ``level2-commander`` exam entry from real held-out rollout metrics."""
    entry = _format_exam_entry(
        checkpoint_name=f"{SNAPSHOT_PREFIX}{step:06d}",
        stage="level2-commander",
        step=int(step),
        policy_m=policy_m,
        baselines=baselines,
        cfg=exam_cfg,
    )
    entry["scores"]["no_order_win_rate"] = float(policy_m.no_order_win_rate)
    entry["scores"]["no_order_objectives_per_round"] = float(policy_m.no_order_objectives_per_round)
    entry["scores"]["order_win_rate_delta"] = float(policy_m.order_win_rate_delta)
    entry["scores"]["order_obj_delta"] = float(policy_m.order_obj_delta)
    return entry


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the multi-pass Level-2 Team Commander training and held-out exam loop."""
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

    l1_ckpt = (
        resolve_checkpoint_path(args.l1_checkpoint, label="--l1-checkpoint") if args.l1_checkpoint is not None else None
    )
    l0_ckpt = resolve_l2_l0_checkpoint(args.l0_checkpoint, l1_ckpt, verify=True)
    fit_paths = discover_maps(args.maps_dir, plan["fit_maps"])
    exam_paths = discover_maps(args.maps_dir, plan["exam_maps"])

    from mapgen.sim.core.adapters import DenseRewardShaping
    from mapgen.sim.core.exams_eval import evaluate_level2_commander_exam
    from mapgen.sim.core.exams_metrics import CoreExamConfig
    from mapgen.sim.core.train_runner import train_level2_core

    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = out_dir / "checkpoints"

    fit_specs = load_map_specs_with_rules(
        fit_paths,
        num_agents=args.num_agents,
        num_rays=args.num_rays,
        enable_rays=args.num_rays > 0,
        map_cache_dir=map_cache_dir,
        counterattack_disable=bool(args.counterattack_disable),
        capture_respawns=bool(args.reinforcement_waves),
        attacker_frag_stock_max=int(args.attacker_frag_stock_max),
    )
    exam_specs = load_map_specs_with_rules(
        exam_paths,
        num_agents=args.num_agents,
        num_rays=args.num_rays,
        enable_rays=args.num_rays > 0,
        map_cache_dir=map_cache_dir,
        counterattack_disable=bool(args.counterattack_disable),
        capture_respawns=bool(args.reinforcement_waves),
        attacker_frag_stock_max=int(args.attacker_frag_stock_max),
    )

    exam_cfg = CoreExamConfig(episodes_per_map=args.exam_episodes, max_ticks=args.exam_max_ticks, seed=42)
    baseline_cache = ExamBaselineCache(baseline_cache_path)

    hp = plan["hyperparams"]
    shaping = DenseRewardShaping(
        capture_progress_scale=float(args.capture_progress_scale),
        cache_damage_scale=float(args.cache_damage_scale),
        stage_complete_reward=float(args.stage_complete_reward),
    )

    resume_from: Path | None = (
        resolve_checkpoint_path(args.resume_from, label="--resume-from") if args.resume_from is not None else None
    )
    best_score = -math.inf
    best_step = 0
    pass_records: list[dict[str, Any]] = []
    replay_exports: list[tuple[str, ReplayExportHandle]] = []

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
            decision_stride=args.decision_stride,
            seed=args.seed + pass_idx,
            checkpoint_every=args.checkpoint_every,
            resume_from=resume_from,
            lower_checkpoint=l1_ckpt,
            l0_checkpoint=l0_ckpt,
            partial_control_prob=args.partial_control_prob,
            min_controlled_bots=args.min_controlled_bots,
            min_defenders=hp["min_defenders"],
            max_defenders=hp["max_defenders"],
            use_dense_shaping=True,
            dense_shaping=shaping,
            randomize_stage=args.randomize_stage,
            attacker_frag_stock_max=args.attacker_frag_stock_max,
            randomize_round_clock=args.randomize_round_clock,
            map_rotate_every=args.map_rotate_every,
            map_cache_dir=map_cache_dir,
            obs_min_std=args.obs_min_std,
            defender_ratio=args.defender_ratio,
            reinforcement_waves=args.reinforcement_waves,
        )
        result = train_level2_core(fit_specs, out_dir, cfg)
        latest_dir = checkpoints_dir / LATEST_CHECKPOINT_NAME
        resume_from = latest_dir

        l2_metrics = evaluate_level2_commander_exam(
            latest_dir,
            exam_specs,
            cfg=exam_cfg,
            l1_policy=l1_ckpt,
            l0_policy=l0_ckpt,
            min_defenders=hp["min_defenders"],
            max_defenders=hp["max_defenders"],
        )
        baselines = baseline_cache.get_or_compute_team_baselines(
            exam_specs,
            cfg=exam_cfg,
            control_full_team=True,
        )
        eval_entry = _build_l2_exam_entry(result.steps_completed, l2_metrics, baselines, exam_cfg)
        _sync_dashboard_exams(out_dir, eval_entry, extra_dashboard_dirs=args.dashboard_dir)

        score = exam_gate_score(eval_entry)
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
                l1_checkpoint=l1_ckpt,
                l0_checkpoint=l0_ckpt,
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
                "step": result.steps_completed,
                "gate_score": score,
                "improved_best": improved,
                "snapshot": str(snap_dir) if snap_dir is not None else None,
                "exam": eval_entry,
                "final_metrics": result.final_metrics,
            }
        )

    replay_exit_codes = wait_for_replay_exports(replay_exports)
    replay_rc = summarize_replay_exit_code(replay_exit_codes)

    summary: dict[str, Any] = {
        "level": "level2",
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
    """CLI entry point for v2 Level-2 Team Commander training."""
    parser = build_parser()
    args = parser.parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
