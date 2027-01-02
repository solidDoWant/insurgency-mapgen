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
    L2_NO_ORDER_BASELINE_CACHE_FILENAME,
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
    add_pfsp_self_play_cli_args,
    build_core_train_config,
    check_lower_checkpoint_motor_gates,
    configure_jax_cache,
    counterattack_disable_for_pass,
    discover_maps,
    exam_gate_score,
    flush_background_replay_writes,
    load_map_specs_with_rules,
    parse_csv_names,
    parse_csv_paths,
    resolve_checkpoint_path,
    resolve_defender_bounds,
    resolve_nested_lower_checkpoint,
    resolve_pass_checkpoint_name,
    spawn_pass_replay_export,
    summarize_replay_exit_code,
    try_load_core_policy,
    wait_for_replay_exports,
    with_counterattack_disable,
    write_summary_json,
)

from mapgen.sim.rl_bptt_schedule import resolve_staged_bptt_schedule_for_passes  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for v2 Level-2 Team Commander training."""
    parser = argparse.ArgumentParser(
        prog="train_l2.py",
        description="Run reproducible, parameterized Level-2 Team Commander training over frozen L0/L1 checkpoints.",
    )
    add_common_cli_args(parser, default_staged_bptt_chunks="32:1.0")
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
    parser.add_argument("--batch-size", type=int, default=512, help="Parallel rollout lanes (default: 512).")
    parser.add_argument("--num-minibatches", type=int, default=4, help="PPO minibatches per epoch (default: 4).")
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
        default=True,
        help="Use bfloat16 mixed precision for PPO updates (default: True).",
    )
    parser.add_argument(
        "--check-lower-gates",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Fail fast if lower checkpoint sibling exams.json missed motor gates (default: True).",
    )
    add_pfsp_self_play_cli_args(parser)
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
    min_def, max_def = resolve_defender_bounds(
        num_agents=int(args.num_agents),
        defender_ratio=float(args.defender_ratio),
        min_defenders=args.min_defenders,
        max_defenders=args.max_defenders,
    )
    resolved_l0 = resolve_l2_l0_checkpoint(args.l0_checkpoint, args.l1_checkpoint, verify=False)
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
            "attacker_frag_stock_max": int(args.attacker_frag_stock_max),
            "randomize_round_clock": bool(args.randomize_round_clock),
            "counterattack_disable": bool(args.counterattack_disable),
            "counterattack_after_pass": int(args.counterattack_after_pass),
            "pfsp_self_play": bool(args.pfsp_self_play),
            "pfsp_scripted_weight": float(args.pfsp_scripted_weight),
            "pfsp_mode": str(args.pfsp_mode),
            "pfsp_pool_size": int(args.pfsp_pool_size),
            "opponent_checkpoints": seed_opponents,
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
    l2_no_order_cache_path = None if resolved_cache is None else resolved_cache / L2_NO_ORDER_BASELINE_CACHE_FILENAME

    l1_ckpt = (
        resolve_checkpoint_path(args.l1_checkpoint, label="--l1-checkpoint") if args.l1_checkpoint is not None else None
    )
    l0_ckpt = resolve_l2_l0_checkpoint(args.l0_checkpoint, l1_ckpt, verify=True)
    if args.check_lower_gates:
        if l0_ckpt is not None:
            check_lower_checkpoint_motor_gates(l0_ckpt, label="--l0-checkpoint")
        if l1_ckpt is not None:
            check_lower_checkpoint_motor_gates(l1_ckpt, label="--l1-checkpoint")
    fit_paths = discover_maps(args.maps_dir, plan["fit_maps"])
    exam_paths = discover_maps(args.maps_dir, plan["exam_maps"])

    import jax

    from mapgen.sim.core.adapters import DenseRewardShaping
    from mapgen.sim.core.exams_eval import L2NoOrderBaselineCache, evaluate_level2_commander_exam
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
        train_level2_core,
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
    l2_no_order_cache = L2NoOrderBaselineCache(l2_no_order_cache_path)
    frozen_l1_policy = try_load_core_policy(l1_ckpt)
    frozen_l0_policy = try_load_core_policy(l0_ckpt)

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

    fit_pad_target = compute_common_map_pad_target(fit_specs, unify_rules=True) if len(fit_specs) > 1 else None
    staged_cache = StagedEnvParamsCache(jax.devices()[0], num_maps=len(fit_specs), pad_target=fit_pad_target)
    train_session = CoreTrainSession()
    train_session_extra: dict[str, Any] = {"session": train_session}
    if frozen_l1_policy is not None:
        train_session_extra["lower_policy"] = frozen_l1_policy
    if frozen_l0_policy is not None:
        train_session_extra["l0_policy"] = frozen_l0_policy
    if staged_cache.enabled:
        train_session_extra["staged_cache"] = staged_cache
    pfsp_npc_cache: dict[Path, Any] = {}

    try:
        for pass_idx in range(args.passes):
            pass_chunk_len: int | None = plan["staged_bptt_chunk_schedule"][pass_idx]
            pass_ca_disable = bool(plan["counterattack_disable_schedule"][pass_idx])
            pass_fit_specs = with_counterattack_disable(fit_specs, pass_ca_disable)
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
                        default_l1_checkpoint=l1_ckpt,
                        default_l0_checkpoint=l0_ckpt,
                        scripted_weight=pfsp_pool.scripted_weight,
                        max_ticks=args.max_ticks,
                    )
                    pfsp_npc_cache[resolved_opp_ckpt] = pass_npc_policy
                result = train_level2_core(
                    pass_fit_specs,
                    out_dir,
                    cfg,
                    npc_policy=pass_npc_policy,
                    pad_to_common_shape=True,
                    unify_rules=True,
                    **train_session_extra,
                )
            else:
                result = train_level2_core(
                    pass_fit_specs,
                    out_dir,
                    cfg,
                    pad_to_common_shape=True,
                    unify_rules=True,
                    **train_session_extra,
                )
            latest_dir = checkpoints_dir / LATEST_CHECKPOINT_NAME
            resume_from = latest_dir
            pass_l2_policy = train_session.build_in_memory_policy(latest_dir) or try_load_core_policy(latest_dir)

            l2_metrics = evaluate_level2_commander_exam(
                pass_l2_policy if pass_l2_policy is not None else latest_dir,
                pass_exam_specs,
                cfg=exam_cfg,
                l1_policy=frozen_l1_policy if frozen_l1_policy is not None else l1_ckpt,
                l0_policy=frozen_l0_policy if frozen_l0_policy is not None else l0_ckpt,
                min_defenders=hp["min_defenders"],
                max_defenders=hp["max_defenders"],
                no_order_baseline_cache=l2_no_order_cache,
                pad_target=pass_exam_pad_target,
            )
            baselines = baseline_cache.get_or_compute_team_baselines(
                pass_exam_specs,
                cfg=exam_cfg,
                control_full_team=True,
                pad_target=pass_exam_pad_target,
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

            if pfsp_pool is not None:
                if opp_idx is not None:
                    pfsp_pool.update_win_rate(opp_idx, float(eval_entry["scores"].get("win_rate", 0.0)))
                pfsp_pool.add_checkpoint(snap_dir if snap_dir is not None else latest_dir)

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
                    map_specs=pass_exam_specs,
                    map_cache_dir=map_cache_dir,
                    async_write=True,
                    policy=pass_l2_policy,
                    l1_policy=frozen_l1_policy,
                    l0_policy=frozen_l0_policy,
                    pad_target=pass_exam_pad_target,
                )
                if proc is not None:
                    replay_exports.append((ckpt_name, proc))

            pass_records.append(
                {
                    "pass": pass_idx + 1,
                    "step": result.steps_completed,
                    "counterattack_disable": pass_ca_disable,
                    "pfsp_opponent": str(opp_ckpt) if opp_ckpt is not None else None,
                    "pfsp_pool_size": len(pfsp_pool) if pfsp_pool is not None else 0,
                    "gate_score": score,
                    "improved_best": improved,
                    "snapshot": str(snap_dir) if snap_dir is not None else None,
                    "exam": eval_entry,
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
