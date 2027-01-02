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

This module performs no JAX array allocation at import time and serves as the stable
public facade over :mod:`mapgen.sim.core.exams_metrics`,
:mod:`mapgen.sim.core.exams_eval`, :mod:`mapgen.sim.core.exams_l0_spawn`, and
:mod:`mapgen.sim.core.exams_l0`.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,  # noqa: F401
    _apply_variable_defenders,  # noqa: F401
    _merge_controlled_action,  # noqa: F401
    commander_obs_dim,  # noqa: F401
)
from mapgen.sim.core.checkpoint import load_core_policy
from mapgen.sim.core.exams_eval import (
    L1ObedienceMetrics,
    L2NoOrderBaselineCache,
    _decode_per_agent_flat_actions,  # noqa: F401
    _eval_exam_rollout_jit,  # noqa: F401
    _eval_policy_step,  # noqa: F401
    _ExamCarry,  # noqa: F401
    _extract_policy_meta,  # noqa: F401
    _fixed_objective_l1_directive,  # noqa: F401
    _L2ExamCarry,  # noqa: F401
    _mean_objective_dist_xy,  # noqa: F401
    _PolicyStaticMeta,  # noqa: F401
    _resolve_obs_max_ticks,  # noqa: F401
    _select_exam_policy_action,  # noqa: F401
    _select_full_team_flat_actions,  # noqa: F401
    _select_l2_exam_ctrl_action,  # noqa: F401
    _select_single_agent_flat_actions,  # noqa: F401
    _team_control_mask,  # noqa: F401
    _tick_target_route_angle_hist,  # noqa: F401
    evaluate_l1_obedience_exam,
    evaluate_l1_obedience_on_map,
    evaluate_level2_commander_exam,
    evaluate_level2_commander_on_map,
    evaluate_policy_on_map,
)
from mapgen.sim.core.exams_l0 import (
    _DRY_FIRE_PENALTY,  # noqa: F401
    _EMPTY_GRENADE_ORDER_COST,  # noqa: F401
    _EMPTY_GUN_IDLE_COST,  # noqa: F401
    _NO_VIS_EXTREME_PITCH_COST,  # noqa: F401
    _NO_VIS_PITCH_LIMIT_DEG,  # noqa: F401
    _SHOT_FIRED_COST,  # noqa: F401
    _TACTICAL_RELOAD_START_COST,  # noqa: F401
    MULTI_THREAT_MATCHUPS,
    MULTI_THREAT_MAX_AGENTS,
    L0MultiThreatMetrics,
    L0ObedienceMetrics,
    _CombatExamCarry,  # noqa: F401
    _compute_duel_step_outcome,  # noqa: F401
    _DuelStepOutcome,  # noqa: F401
    _empty_reload_and_dry_fire_shaping,  # noqa: F401
    _eval_l0_combat_rollout_jit,  # noqa: F401
    _validate_combat_env_args,  # noqa: F401
    evaluate_l0_combat_on_map,
    evaluate_l0_directive_on_map,
    evaluate_l0_multi_threat_exam,
    evaluate_l0_multi_threat_on_map,
    evaluate_l0_obedience_exam,
    evaluate_l0_obedience_on_map,
    make_l0_combat_env_from_map_spec,
)
from mapgen.sim.core.exams_l0_spawn import (
    _COMBAT_RECT_MARGIN,  # noqa: F401
    _CRAWL_WEAPON_LOWER_SPEED,  # noqa: F401
    _DEFAULT_ENGAGEMENT_RANGE,  # noqa: F401
    _DEFAULT_LONG_RANGE_PROB,  # noqa: F401
    _DEFAULT_LOW_AMMO_PROB,  # noqa: F401
    _LONG_RANGE_MAX_DIST,  # noqa: F401
    _LONG_RANGE_MIN_DIST,  # noqa: F401
    _LOW_AMMO_MAX_ROUNDS,  # noqa: F401
    _MIN_RANDOM_HEALTH,  # noqa: F401
    _OFF_AXIS_MAX_PITCH_DEG,  # noqa: F401
    _PITCH_STOP_DEG,  # noqa: F401
    _apply_contact_delay_hold,  # noqa: F401
    _apply_low_ammo_reset,  # noqa: F401
    _apply_uniform_initial_state_randomization,  # noqa: F401
    _broadcast_area_tables,  # noqa: F401
    _build_engagement_pair_masks,  # noqa: F401
    _clamp_xy_to_rect,  # noqa: F401
    _compute_lane_delay_ticks_np,  # noqa: F401
    _look_angles_toward,  # noqa: F401
    _mask_sim_action_idle,  # noqa: F401
    _place_combat_enemies,  # noqa: F401
    _randomize_ctrl_weapon_state,  # noqa: F401
    _refresh_combat_perception,  # noqa: F401
    _reposition_for_combat,  # noqa: F401
    _sample_combat_view_angles,  # noqa: F401
    _sample_from_tier,  # noqa: F401
    _select_combat_team_masks,  # noqa: F401
    _select_engagement_areas,  # noqa: F401
    _select_scattered_enemy_areas,  # noqa: F401
)
from mapgen.sim.core.exams_metrics import (
    _AIM_VISIBLE_MIN_SECONDS,  # noqa: F401
    _COMBAT_MIN_DIST_XY,  # noqa: F401
    _DEFAULT_LEVEL1_STRIDE,  # noqa: F401
    _ELO_BASE,  # noqa: F401
    _ELO_PROB_CLIP,  # noqa: F401
    _ELO_SCALE,  # noqa: F401
    _EXTREME_PITCH_DEG,  # noqa: F401
    _LIVES_RATIO_EPS,  # noqa: F401
    _PITCH_HIST_BINS,  # noqa: F401
    _PITCH_HIST_MAX_DEG,  # noqa: F401
    _PITCH_HIST_MIN_DEG,  # noqa: F401
    _STUCK_WALK_BASE_SPEED,  # noqa: F401
    _STUCK_WALK_CMD_THRESHOLD,  # noqa: F401
    _STUCK_WALK_MIN_SPEED,  # noqa: F401
    _STUCK_WALK_SPEED_FRAC,  # noqa: F401
    _VALID_EXAM_MODES,  # noqa: F401
    DEFAULT_EARLY_STOP_CONFIG,
    DEFAULT_EXAM_CONFIG,
    DEFAULT_EXAM_MAX_TICKS,
    CoreExamConfig,
    CoreExamMetrics,
    EarlyStopConfig,
    EarlyStopDecision,
    EarlyStopTracker,
    ExamMode,
    _aggregate_exam_metrics,
    _anchored_elo,
    _empty_mag_reload_flags,  # noqa: F401
    _evaluate_exam_pass,
    _ExamBatchOut,  # noqa: F401
    _loaded_reload_flags,  # noqa: F401
    _median_angle_from_hist,  # noqa: F401
    _median_pitch_from_hist,  # noqa: F401
    _metrics_from_batch_out,  # noqa: F401
    _nearest_visible_enemy_errors,  # noqa: F401
    _no_vis_pitch_hist_increment,  # noqa: F401
    _sees_any_enemy,  # noqa: F401
    _tick_aim_and_reload_diagnostics,  # noqa: F401
    _tick_fire_reload_pitch_diagnostics,  # noqa: F401
    _tick_stuck_walk_counts,  # noqa: F401
    _write_exam_json,
)
from mapgen.sim.core.hierarchy import (
    COMMANDER_ACTION_DIM,  # noqa: F401
    _validate_commander_lower_policies,  # noqa: F401
    empty_bot_order,  # noqa: F401
    empty_l1_directive,  # noqa: F401
)
from mapgen.sim.core.map_bridge import MapSpec, compute_common_map_pad_target
from mapgen.sim.core.scripted_policy import scripted_sim_action  # noqa: F401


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

    pad_target = compute_common_map_pad_target(map_specs, unify_rules=True) if len(map_specs) > 1 else None
    pad_kw: dict[str, Any] = {"pad_target": pad_target} if pad_target is not None else {}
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
                **pad_kw,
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
                **pad_kw,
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
                **pad_kw,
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
                **pad_kw,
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
            "cache_damage_per_episode": policy_m.cache_damage_per_episode,
            "frags_thrown_per_episode": policy_m.frags_thrown_per_episode,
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


__all__ = [
    "DEFAULT_EARLY_STOP_CONFIG",
    "DEFAULT_EXAM_CONFIG",
    "DEFAULT_EXAM_MAX_TICKS",
    "MULTI_THREAT_MATCHUPS",
    "MULTI_THREAT_MAX_AGENTS",
    "CoreExamConfig",
    "CoreExamMetrics",
    "EarlyStopConfig",
    "EarlyStopDecision",
    "EarlyStopTracker",
    "ExamMode",
    "L0MultiThreatMetrics",
    "L0ObedienceMetrics",
    "L1ObedienceMetrics",
    "L2NoOrderBaselineCache",
    "evaluate_l0_combat_on_map",
    "evaluate_l0_directive_on_map",
    "evaluate_l0_multi_threat_exam",
    "evaluate_l0_multi_threat_on_map",
    "evaluate_l0_obedience_exam",
    "evaluate_l0_obedience_on_map",
    "evaluate_l1_obedience_exam",
    "evaluate_l1_obedience_on_map",
    "evaluate_level2_commander_exam",
    "evaluate_level2_commander_on_map",
    "evaluate_policy_on_map",
    "make_l0_combat_env_from_map_spec",
    "run_core_exam",
]
