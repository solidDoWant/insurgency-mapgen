#!/usr/bin/env python3
"""Parameterized v2 Level-1 (tactical directive) training script over the unified JAX core."""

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

import _common as _train_common  # noqa: E402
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
    add_pfsp_self_play_cli_args,
    build_core_train_config,
    check_lower_checkpoint_motor_gates,
    configure_jax_cache,
    counterattack_disable_for_pass,
    discover_maps,
    evaluate_cached_l1_team_and_obedience_exams,
    evaluate_cached_team_exam,
    evaluate_l1_obedience_exam_entry,
    exam_gate_score,
    flush_background_replay_writes,
    load_map_specs_with_rules,
    parse_csv_names,
    parse_csv_paths,
    parse_float_schedule,
    resolve_checkpoint_path,
    resolve_nested_lower_checkpoint,
    resolve_pass_checkpoint_name,
    schedule_value_for_pass,
    spawn_pass_replay_export,
    summarize_replay_exit_code,
    try_load_core_policy,
    wait_for_replay_exports,
    with_counterattack_disable,
    write_summary_json,
)

from mapgen.sim.rl_bptt_schedule import resolve_staged_bptt_schedule_for_passes  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for v2 Level-1 training."""
    parser = argparse.ArgumentParser(
        prog="train_l1.py",
        description="Run reproducible, parameterized Level-1 hierarchical training over a frozen Level-0 checkpoint.",
    )
    add_common_cli_args(parser, default_staged_bptt_chunks="32:1.0")
    parser.add_argument(
        "--l0-checkpoint",
        type=Path,
        required=True,
        help="Path to the frozen Level-0 checkpoint directory (for example, l0/checkpoints/best).",
    )
    parser.add_argument("--batch-size", type=int, default=512, help="Parallel rollout lanes (default: 512).")
    parser.add_argument("--num-minibatches", type=int, default=4, help="PPO minibatches per epoch (default: 4).")
    parser.add_argument("--hidden-dim", type=int, default=128, help="GRU/MLP hidden width (default: 128).")
    parser.add_argument("--horizon", type=int, default=64, help="Rollout horizon per PPO update (default: 64).")
    parser.add_argument("--num-epochs", type=int, default=4, help="PPO epochs per update (default: 4).")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Adam learning rate (default: 3e-4).")
    parser.add_argument("--ent-coef", type=float, default=0.01, help="Entropy bonus coefficient (default: 0.01).")
    parser.add_argument("--decision-stride", type=int, default=6, help="Sim ticks per L1 decision (default: 6).")
    parser.add_argument("--passes", type=int, default=3, help="Number of train+exam passes (default: 3).")
    parser.add_argument(
        "--iterations-per-pass",
        type=int,
        default=100,
        help="PPO iterations per pass before running hold-out exam (default: 100).",
    )
    parser.add_argument("--max-ticks", type=int, default=3600, help="Episode tick cap during training (default: 3600).")
    parser.add_argument(
        "--exam-max-ticks",
        type=int,
        default=3600,
        help="Episode tick cap for hold-out team exam (default: 3600).",
    )
    parser.add_argument("--exam-episodes", type=int, default=32, help="Exam episodes per held-out map (default: 32).")
    parser.add_argument(
        "--randomize-stage",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Randomize starting objective stage on reset (default: True).",
    )
    parser.add_argument(
        "--cache-stage-prob",
        type=float,
        default=0.0,
        help="Probability of sampling a weapon-cache stage on reset when --randomize-stage is enabled (default: 0.0).",
    )
    parser.add_argument(
        "--cache-near-spawn-prob",
        type=float,
        default=0.0,
        help="Probability of spawning attackers near the active weapon cache on cache lanes (default: 0.0).",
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
        "--control-full-team",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Control all attackers on the team during L1 training (default: True).",
    )
    parser.add_argument(
        "--nav-progress-schedule",
        type=str,
        default="0.0010,0.0005,0.0",
        help="Comma-separated per-pass nav_progress_scale decay schedule (default: 0.0010,0.0005,0.0).",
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
        default=0.005,
        help="Dense reward weight per unit of weapon-cache damage (default: 0.005).",
    )
    parser.add_argument(
        "--stage-complete-reward",
        type=float,
        default=2.0,
        help="Dense reward bonus on objective stage completion (default: 2.0).",
    )
    parser.add_argument(
        "--counterattack-disable",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Disable counterattacks during L1 objective-progression training (default: True).",
    )
    parser.add_argument(
        "--unfreeze-lower-lr-scale",
        type=float,
        default=0.0,
        help="Optional differential LR scale for fine-tuning L0 (default: 0.0 = frozen).",
    )
    parser.add_argument(
        "--lower-ent-coef",
        type=float,
        default=0.0012,
        help="Entropy bonus coefficient for unfrozen L0 during joint training (default: 0.0012).",
    )
    parser.add_argument(
        "--lower-kl-coef",
        type=float,
        default=0.05,
        help="KL anchor penalty coefficient toward initial L0 weights during joint training (default: 0.05).",
    )
    parser.add_argument(
        "--lower-watch-yaw-reward",
        type=float,
        default=0.025,
        help="No-enemy-visible watch_yaw alignment reward weight for L0 during joint training (default: 0.025).",
    )
    parser.add_argument(
        "--lower-move-speed-reward",
        type=float,
        default=0.015,
        help="No-enemy-visible velocity-toward-target reward weight for L0 during joint training (default: 0.015).",
    )
    parser.add_argument(
        "--lower-directive-move-reward",
        type=float,
        default=0.0,
        help="Per-unit world-XY progress reward weight toward L1 target_xy (weighted by 0.5 + 0.5*urgency) for unfrozen L0 during joint training (default: 0.0).",
    )
    parser.add_argument(
        "--lower-directive-utility-reward",
        type=float,
        default=0.0,
        help="Scale multiplier on L0 utility_intent frag-throw obedience shaping (+0.25*max(cos(yaw_err),0) when utility_intent=True, -0.05 when False) for unfrozen L0 during joint training (default: 0.0).",
    )
    parser.add_argument(
        "--l1-target-jump-penalty",
        type=float,
        default=0.005,
        help="L1 target jump and directive-flicker penalty weight during joint training (default: 0.005).",
    )
    parser.add_argument(
        "--include-l2-order",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Append synthetic 10-dim L2 BotOrder conditioning and order-progress reward to L1 (default: True).",
    )
    parser.add_argument(
        "--l2-order-dropout-prob",
        type=float,
        default=0.25,
        help="Fraction of L1 training lanes with has_order=False when --include-l2-order is set (default: 0.25).",
    )
    parser.add_argument("--map-rotate-every", type=int, default=10, help="Rotate map every N iterations (default: 10).")
    parser.add_argument("--checkpoint-every", type=int, default=50, help="Checkpoint cadence in steps (default: 50).")
    parser.add_argument("--resume-from", type=Path, default=None, help="Optional checkpoint directory to resume from.")
    parser.add_argument(
        "--use-bf16",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use bfloat16 mixed precision for PPO updates (default: True).",
    )
    parser.add_argument(
        "--check-lower-gates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail fast if --l0-checkpoint's sibling exams.json missed motor gates (default: True).",
    )
    add_pfsp_self_play_cli_args(parser)
    return parser


def build_plan(args: argparse.Namespace) -> dict[str, Any]:
    """Construct the serializable execution plan for L1 training."""
    if not math.isfinite(args.pfsp_scripted_weight) or not (0.0 <= float(args.pfsp_scripted_weight) <= 1.0):
        raise ValueError(f"--pfsp-scripted-weight must be in [0.0, 1.0], got {args.pfsp_scripted_weight}")
    if int(args.pfsp_pool_size) < 1:
        raise ValueError(f"--pfsp-pool-size must be >= 1, got {args.pfsp_pool_size}")
    if int(args.counterattack_after_pass) < 0:
        raise ValueError(f"--counterattack-after-pass must be >= 0, got {args.counterattack_after_pass}")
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

    fit_names = parse_csv_names(args.fit_maps, FIT_MAP_NAMES)
    exam_names = parse_csv_names(args.exam_maps, EXAM_8V8_MAP_NAMES)
    nav_schedule = parse_float_schedule(args.nav_progress_schedule, name="--nav-progress-schedule")
    per_pass_nav = [schedule_value_for_pass(nav_schedule, idx) for idx in range(args.passes)]
    per_pass_ca_disable = [
        counterattack_disable_for_pass(
            pass_index=idx,
            counterattack_disable=bool(args.counterattack_disable),
            counterattack_after_pass=int(args.counterattack_after_pass),
        )
        for idx in range(args.passes)
    ]
    bptt_chunk_schedule = resolve_staged_bptt_schedule_for_passes(
        args.staged_bptt_chunks,
        passes=int(args.passes),
        horizons=[int(args.horizon)] * int(args.passes),
    )
    seed_opponents = [str(p) for p in parse_csv_paths(args.opponent_checkpoints)]
    return {
        "level": "level1",
        "l0_checkpoint": str(args.l0_checkpoint),
        "maps_dir": str(args.maps_dir),
        "out_dir": str(args.out_dir),
        "cache_dir": str(args.cache_dir) if args.cache_dir is not None else None,
        "fit_maps": list(fit_names),
        "exam_maps": list(exam_names),
        "passes": int(args.passes),
        "iterations_per_pass": int(args.iterations_per_pass),
        "total_iterations": int(args.passes) * int(args.iterations_per_pass),
        "nav_progress_schedule": per_pass_nav,
        "counterattack_disable_schedule": per_pass_ca_disable,
        "staged_bptt_chunk_schedule": bptt_chunk_schedule,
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
            "cache_stage_prob": float(args.cache_stage_prob),
            "cache_near_spawn_prob": float(args.cache_near_spawn_prob),
            "attacker_frag_stock_max": int(args.attacker_frag_stock_max),
            "randomize_round_clock": bool(args.randomize_round_clock),
            "control_full_team": bool(args.control_full_team),
            "capture_progress_scale": float(args.capture_progress_scale),
            "cache_damage_scale": float(args.cache_damage_scale),
            "stage_complete_reward": float(args.stage_complete_reward),
            "counterattack_disable": bool(args.counterattack_disable),
            "counterattack_after_pass": int(args.counterattack_after_pass),
            "pfsp_self_play": bool(args.pfsp_self_play),
            "pfsp_scripted_weight": float(args.pfsp_scripted_weight),
            "pfsp_mode": str(args.pfsp_mode),
            "pfsp_pool_size": int(args.pfsp_pool_size),
            "opponent_checkpoints": seed_opponents,
            "unfreeze_lower_lr_scale": float(args.unfreeze_lower_lr_scale),
            "lower_ent_coef": float(args.lower_ent_coef),
            "lower_kl_coef": float(args.lower_kl_coef),
            "lower_watch_yaw_reward": float(args.lower_watch_yaw_reward),
            "lower_move_speed_reward": float(args.lower_move_speed_reward),
            "lower_directive_move_reward": float(args.lower_directive_move_reward),
            "lower_directive_utility_reward": float(args.lower_directive_utility_reward),
            "l1_target_jump_penalty": float(args.l1_target_jump_penalty),
            "include_l2_order": bool(args.include_l2_order),
            "l2_order_dropout_prob": float(args.l2_order_dropout_prob),
            "obs_min_std": float(args.obs_min_std) if args.obs_min_std is not None else None,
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
            "use_encoder_rmsnorm_silu": bool(args.use_encoder_rmsnorm_silu),
            "mup_base_width": int(args.mup_base_width) if args.mup_base_width is not None else None,
            "seed": int(args.seed),
        },
        "exam": {
            "episodes_per_map": int(args.exam_episodes),
            "max_ticks": int(args.exam_max_ticks),
        },
        "resume_from": str(args.resume_from) if args.resume_from is not None else None,
        "check_lower_gates": bool(args.check_lower_gates),
        "export_replays": bool(args.export_replays),
        "best_checkpoint": str(args.out_dir / "checkpoints" / BEST_SYMLINK_NAME),
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    """Execute the multi-pass Level-1 hierarchical training and cached exam loop."""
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

    l0_ckpt = resolve_checkpoint_path(args.l0_checkpoint, label="--l0-checkpoint")
    if args.check_lower_gates:
        check_lower_checkpoint_motor_gates(l0_ckpt, label="--l0-checkpoint")
    fit_paths = discover_maps(args.maps_dir, plan["fit_maps"])
    exam_paths = discover_maps(args.maps_dir, plan["exam_maps"])

    import jax

    from mapgen.sim.core.adapters import DenseRewardShaping
    from mapgen.sim.core.exams_metrics import CoreExamConfig
    from mapgen.sim.core.map_bridge import (
        CommonMapPadTarget,
        MapSpec,
        compute_common_map_pad_target,
        stage_map_spec_for_device,
    )
    from mapgen.sim.core.train_runner import (
        CoreTrainSession,
        PfspDefenderPool,
        StagedEnvParamsCache,
        build_pfsp_defender_npc_policy_from_checkpoint,
        train_level1_core,
    )

    out_dir: Path = args.out_dir.expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir = out_dir / "checkpoints"

    pfsp_pool: PfspDefenderPool | None = None
    if args.pfsp_self_play:
        seed_ckpts = [
            resolve_checkpoint_path(p, label="--opponent-checkpoints")
            for p in parse_csv_paths(args.opponent_checkpoints)
        ]
        pfsp_pool = PfspDefenderPool.create(
            seed_ckpts,
            pool_size=int(args.pfsp_pool_size),
            mode=args.pfsp_mode,
            scripted_weight=float(args.pfsp_scripted_weight),
        )

    fit_specs = load_map_specs_with_rules(
        fit_paths,
        num_agents=args.num_agents,
        num_rays=args.num_rays,
        enable_rays=args.num_rays > 0,
        map_cache_dir=map_cache_dir,
        counterattack_disable=bool(args.counterattack_disable),
        attacker_frag_stock_max=int(args.attacker_frag_stock_max),
    )
    exam_specs = load_map_specs_with_rules(
        exam_paths,
        num_agents=args.num_agents,
        num_rays=args.num_rays,
        enable_rays=args.num_rays > 0,
        map_cache_dir=map_cache_dir,
        counterattack_disable=bool(args.counterattack_disable),
        attacker_frag_stock_max=int(args.attacker_frag_stock_max),
    )
    has_real_exam_specs = bool(exam_specs) and all(isinstance(spec, MapSpec) for spec in exam_specs)
    base_exam_pad_target = (
        compute_common_map_pad_target(exam_specs, unify_rules=True)
        if has_real_exam_specs and len(exam_specs) > 1
        else None
    )
    base_staged_exam_specs = (
        [stage_map_spec_for_device(spec, base_exam_pad_target) for spec in exam_specs]
        if has_real_exam_specs
        else list(exam_specs)
    )
    staged_exam_by_ca: dict[bool, tuple[list[MapSpec], CommonMapPadTarget | None]] = {}
    for ca_flag in {bool(flag) for flag in plan["counterattack_disable_schedule"]}:
        ca_specs = with_counterattack_disable(base_staged_exam_specs, ca_flag)
        ca_pad_target = (
            compute_common_map_pad_target(ca_specs, unify_rules=True)
            if has_real_exam_specs and len(ca_specs) > 1
            else None
        )
        staged_exam_by_ca[ca_flag] = (ca_specs, ca_pad_target)

    exam_cfg = CoreExamConfig(episodes_per_map=args.exam_episodes, max_ticks=args.exam_max_ticks, seed=42)
    baseline_cache = ExamBaselineCache(baseline_cache_path)
    initial_l0_policy = try_load_core_policy(l0_ckpt)
    frozen_l0_policy = initial_l0_policy if float(args.unfreeze_lower_lr_scale) == 0.0 else None

    # Keep DenseRewardShaping static across passes and supply nav_progress_scale via a
    # traced float32 scalar on SimStaticTables so passes 2+ hit the persistent XLA cache.
    shaping = DenseRewardShaping(
        capture_progress_scale=float(args.capture_progress_scale),
        cache_damage_scale=float(args.cache_damage_scale),
        stage_complete_reward=float(args.stage_complete_reward),
        nav_progress_scale=0.0,
    )

    resume_from: Path | None = (
        resolve_checkpoint_path(args.resume_from, label="--resume-from") if args.resume_from is not None else None
    )
    best_score = -math.inf
    best_step = 0
    pass_records: list[dict[str, Any]] = []
    replay_exports: list[tuple[str, ReplayExportHandle]] = []

    import jax.numpy as jnp

    fit_pad_target = compute_common_map_pad_target(fit_specs, unify_rules=True) if len(fit_specs) > 1 else None
    staged_cache = StagedEnvParamsCache(jax.devices()[0], num_maps=len(fit_specs), pad_target=fit_pad_target)
    train_session = CoreTrainSession()
    train_session_extra: dict[str, Any] = {"session": train_session}
    if initial_l0_policy is not None:
        train_session_extra["lower_policy"] = initial_l0_policy
    if staged_cache.enabled:
        train_session_extra["staged_cache"] = staged_cache
    pfsp_npc_cache: dict[Path, Any] = {}

    try:
        for pass_idx, nav_scale in enumerate(plan["nav_progress_schedule"]):
            if float(nav_scale) < 0.0:
                raise ValueError(f"nav_progress_scale must be >= 0.0, got {nav_scale}")
            pass_chunk_len: int | None = plan["staged_bptt_chunk_schedule"][pass_idx]
            pass_ca_disable = bool(plan["counterattack_disable_schedule"][pass_idx])
            nav_scale_arr = jnp.asarray(float(nav_scale), dtype=jnp.float32)
            pass_fit_specs = [
                spec._replace(tables=spec.tables._replace(nav_progress_scale=nav_scale_arr))
                for spec in with_counterattack_disable(fit_specs, pass_ca_disable)
            ]
            pass_exam_specs, pass_exam_pad_target = staged_exam_by_ca[pass_ca_disable]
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
                chunk_len=pass_chunk_len,
                optimizer_mode=args.optimizer_mode,
                use_enemy_qk_norm_gate=args.use_enemy_qk_norm_gate,
                use_encoder_rmsnorm_silu=args.use_encoder_rmsnorm_silu,
                mup_base_width=args.mup_base_width,
                num_agents=args.num_agents,
                num_rays=args.num_rays,
                max_ticks=args.max_ticks,
                decision_stride=args.decision_stride,
                seed=args.seed + pass_idx,
                checkpoint_every=args.checkpoint_every,
                resume_from=resume_from,
                lower_checkpoint=l0_ckpt,
                use_dense_shaping=True,
                dense_shaping=shaping,
                control_full_team=args.control_full_team,
                randomize_stage=args.randomize_stage,
                cache_stage_prob=args.cache_stage_prob,
                cache_near_spawn_prob=args.cache_near_spawn_prob,
                attacker_frag_stock_max=args.attacker_frag_stock_max,
                randomize_round_clock=args.randomize_round_clock,
                map_rotate_every=args.map_rotate_every,
                map_cache_dir=map_cache_dir,
                unfreeze_lower_lr_scale=args.unfreeze_lower_lr_scale,
                lower_ent_coef=args.lower_ent_coef,
                lower_kl_coef=args.lower_kl_coef,
                lower_watch_yaw_reward=args.lower_watch_yaw_reward,
                lower_move_speed_reward=args.lower_move_speed_reward,
                lower_directive_move_reward=args.lower_directive_move_reward,
                lower_directive_utility_reward=args.lower_directive_utility_reward,
                l1_target_jump_penalty=args.l1_target_jump_penalty,
                include_l2_order=args.include_l2_order,
                l2_order_dropout_prob=args.l2_order_dropout_prob,
                obs_min_std=args.obs_min_std,
                neuron_revival_every=args.neuron_revival_every,
                neuron_revival_threshold=args.neuron_revival_threshold,
                hard_state_mix_prob=args.hard_state_mix_prob,
                hard_state_buffer_size=args.hard_state_buffer_size,
                hard_state_lead_ticks=args.hard_state_lead_ticks,
            )
            opp_idx: int | None = None
            opp_ckpt: Path | None = None
            if pfsp_pool is not None and len(pfsp_pool) > 0:
                opp_idx, opp_ckpt = pfsp_pool.select_opponent(jax.random.key(args.seed + pass_idx))
                resolved_opp_ckpt = opp_ckpt.expanduser().resolve()
                pass_npc_policy = pfsp_npc_cache.get(resolved_opp_ckpt)
                if pass_npc_policy is None:
                    pass_npc_policy = build_pfsp_defender_npc_policy_from_checkpoint(
                        opp_ckpt,
                        default_l0_checkpoint=l0_ckpt,
                        scripted_weight=pfsp_pool.scripted_weight,
                        max_ticks=args.max_ticks,
                    )
                    pfsp_npc_cache[resolved_opp_ckpt] = pass_npc_policy
                result = train_level1_core(
                    pass_fit_specs,
                    out_dir,
                    cfg,
                    npc_policy=pass_npc_policy,
                    pad_to_common_shape=True,
                    unify_rules=True,
                    **train_session_extra,
                )
            else:
                result = train_level1_core(
                    pass_fit_specs,
                    out_dir,
                    cfg,
                    pad_to_common_shape=True,
                    unify_rules=True,
                    **train_session_extra,
                )
            latest_dir = checkpoints_dir / LATEST_CHECKPOINT_NAME
            resume_from = latest_dir
            exam_l0_ckpt = resolve_nested_lower_checkpoint(latest_dir, l0_ckpt)
            pass_l1_policy = train_session.build_in_memory_policy(latest_dir) or try_load_core_policy(latest_dir)
            pass_l0_policy = (
                frozen_l0_policy
                if (frozen_l0_policy is not None and exam_l0_ckpt == l0_ckpt)
                else (train_session.build_in_memory_lower_policy(exam_l0_ckpt) or try_load_core_policy(exam_l0_ckpt))
            )

            team_exam_extra: dict[str, Any] = {}
            if pass_l1_policy is not None:
                team_exam_extra["policy"] = pass_l1_policy
            if pass_l0_policy is not None:
                team_exam_extra["lower_policy"] = pass_l0_policy
            if pass_exam_pad_target is not None:
                team_exam_extra["pad_target"] = pass_exam_pad_target

            use_pipelined_l1_exams = (
                bool(args.include_l2_order)
                and evaluate_cached_team_exam is _train_common.evaluate_cached_team_exam
                and evaluate_l1_obedience_exam_entry is _train_common.evaluate_l1_obedience_exam_entry
            )
            obedience_exam: dict[str, Any] | None = None
            if use_pipelined_l1_exams:
                team_exam, obedience_exam = evaluate_cached_l1_team_and_obedience_exams(
                    latest_dir,
                    pass_exam_specs,
                    team_stage="level1-8v8",
                    obedience_stage="level1-obedience",
                    step=result.steps_completed,
                    cfg=exam_cfg,
                    baseline_cache=baseline_cache,
                    lower_checkpoint=exam_l0_ckpt,
                    control_full_team=bool(args.control_full_team),
                    **team_exam_extra,
                )
                _sync_dashboard_exams(out_dir, team_exam, extra_dashboard_dirs=args.dashboard_dir)
                _sync_dashboard_exams(out_dir, obedience_exam, extra_dashboard_dirs=args.dashboard_dir)
            else:
                team_exam = evaluate_cached_team_exam(
                    latest_dir,
                    pass_exam_specs,
                    stage="level1-8v8",
                    step=result.steps_completed,
                    cfg=exam_cfg,
                    baseline_cache=baseline_cache,
                    lower_checkpoint=exam_l0_ckpt,
                    control_full_team=bool(args.control_full_team),
                    **team_exam_extra,
                )
                _sync_dashboard_exams(out_dir, team_exam, extra_dashboard_dirs=args.dashboard_dir)

                if args.include_l2_order:
                    obed_extra: dict[str, Any] = {}
                    if pass_l1_policy is not None:
                        obed_extra["policy"] = pass_l1_policy
                    if pass_l0_policy is not None:
                        obed_extra["lower_policy"] = pass_l0_policy
                    if pass_exam_pad_target is not None:
                        obed_extra["pad_target"] = pass_exam_pad_target
                    obedience_exam = evaluate_l1_obedience_exam_entry(
                        latest_dir,
                        pass_exam_specs,
                        lower_checkpoint=exam_l0_ckpt,
                        stage="level1-obedience",
                        step=result.steps_completed,
                        control_full_team=bool(args.control_full_team),
                        **obed_extra,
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

            if pfsp_pool is not None:
                if opp_idx is not None:
                    pfsp_pool.update_win_rate(opp_idx, float(team_exam["scores"].get("win_rate", 0.0)))
                pfsp_pool.add_checkpoint(snap_dir if snap_dir is not None else latest_dir)

            if args.export_replays:
                ckpt_name = resolve_pass_checkpoint_name(
                    checkpoints_dir,
                    step=result.steps_completed,
                    snap_dir=snap_dir,
                )
                replay_l0_ckpt = resolve_nested_lower_checkpoint(checkpoints_dir / ckpt_name, l0_ckpt)
                proc = spawn_pass_replay_export(
                    out_dir,
                    args.maps_dir,
                    checkpoint=ckpt_name,
                    l0_checkpoint=replay_l0_ckpt,
                    held_out=plan["exam_maps"],
                    episodes=args.replay_episodes,
                    keep=args.replay_keep,
                    max_ticks=args.exam_max_ticks,
                    map_specs=pass_exam_specs,
                    map_cache_dir=map_cache_dir,
                    async_write=True,
                    policy=pass_l1_policy,
                    lower_policy=pass_l0_policy,
                    pad_target=pass_exam_pad_target,
                )
                if proc is not None:
                    replay_exports.append((ckpt_name, proc))

            pass_records.append(
                {
                    "pass": pass_idx + 1,
                    "step": result.steps_completed,
                    "nav_progress_scale": float(nav_scale),
                    "counterattack_disable": pass_ca_disable,
                    "pfsp_opponent": str(opp_ckpt) if opp_ckpt is not None else None,
                    "pfsp_pool_size": len(pfsp_pool) if pfsp_pool is not None else 0,
                    "gate_score": score,
                    "improved_best": improved,
                    "snapshot": str(snap_dir) if snap_dir is not None else None,
                    "team_exam": team_exam,
                    "obedience_exam": obedience_exam,
                    "final_metrics": result.final_metrics,
                }
            )

        replay_exit_codes = wait_for_replay_exports(replay_exports)
    finally:
        train_session.clear()
        staged_cache.clear()
        flush_background_replay_writes()
    replay_rc = summarize_replay_exit_code(replay_exit_codes)

    summary: dict[str, Any] = {
        "level": "level1",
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
    """CLI entry point for v2 Level-1 training."""
    parser = build_parser()
    args = parser.parse_args(argv)
    run_training(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
