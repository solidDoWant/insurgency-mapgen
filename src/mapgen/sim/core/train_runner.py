"""Production L0/L1/L2 RL training entry points over the unified JAX simulator core.

Bridges :class:`~mapgen.sim.map.SimMap` (or pre-converted :class:`~mapgen.sim.core.map_bridge.MapSpec`)
inputs through :func:`~mapgen.sim.core.map_bridge.map_spec_from_simmap` and the flat L0/L1/L2
adapters (with :func:`~mapgen.sim.core.scripted_policy.scripted_sim_action` driving non-controlled
NPC slots by default) into :func:`~mapgen.sim.rl_trainer_core.make_train_step`, writing standard
``run.json`` and ``metrics.jsonl`` artifacts to the run directory.

This module performs no JAX array allocation at import time, contains zero imports of legacy
simulator modules, and serves as the stable public facade over
:mod:`mapgen.sim.core.train_runner_config`, :mod:`mapgen.sim.core.train_runner_pfsp`, and
:mod:`mapgen.sim.core.train_runner_loop`.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import jax
import numpy as np

from mapgen.atomic import write_text_atomic
from mapgen.sim.core.adapters import NpcPolicyFn
from mapgen.sim.core.checkpoint import (
    _read_checkpoint_meta,
    load_core_checkpoint,
    save_core_checkpoint,
)
from mapgen.sim.core.hierarchy import build_differential_lr_optimizer
from mapgen.sim.core.map_bridge import USE_DEFAULT_WEAPON_STATS, MapSpec, map_spec_from_simmap
from mapgen.sim.core.map_cache import release_map_spec
from mapgen.sim.core.scripted_policy import ScriptedPolicyParams
from mapgen.sim.core.step import _resolve_rules_and_max_ticks
from mapgen.sim.core.train_runner_config import (
    _RARE_TRIGGER_CHANNELS,  # noqa: F401
    _RARE_TRIGGER_INIT_BIAS,  # noqa: F401
    _USE_DEFAULT_NPC,
    ACTION_RELOAD_INDEX,
    CHECKPOINTS_DIR_NAME,
    DEFAULT_PFSP_EMA_ALPHA,
    DEFAULT_STRIDES,
    LATEST_CHECKPOINT_NAME,
    METRICS_NAME,
    RUN_INFO_NAME,
    RUN_SCHEMA,
    RUN_SCHEMA_VERSION,
    STAGES_NAME,
    STAGES_SCHEMA_VERSION,
    CoreLevel,
    CoreTrainConfig,
    CoreTrainResult,
    MapSource,
    _build_checkpoint_extra_meta,
    _build_run_info,
    _clone_tree,  # noqa: F401
    _combine_map_digests,  # noqa: F401
    _compute_maps_digest,  # noqa: F401
    _compute_single_map_digest,  # noqa: F401
    _load_lower_policies,
    _resolve_train_npc_policy,
    _resolve_train_rl_config,
    _select_tree,  # noqa: F401
    _tables_cache_signature,  # noqa: F401
    _validate_mix_weights,  # noqa: F401
    _write_stages_status,
    apply_reload_log_std_override,
    core_config_from_train_config,
    default_flat_action_init_bias,
    default_training_map_spec,
)
from mapgen.sim.core.train_runner_config import (
    _resolve_map_specs as _resolve_map_specs_impl,
)
from mapgen.sim.core.train_runner_loop import (
    _build_level_env,  # noqa: F401
    _compile_map_train_steps,
    _init_map_carry,
    _prepare_core_env,  # noqa: F401
    _prepare_map_envs,
    _run_training_loop,
    _select_map_idx,  # noqa: F401
    _set_stage_phase,
)
from mapgen.sim.core.train_runner_pfsp import (
    _build_pfsp_env,  # noqa: F401
    _eval_pfsp_opponent_actions,  # noqa: F401
    _make_pfsp_single_step,  # noqa: F401
    _make_pfsp_strided_step,  # noqa: F401
    _pad_or_slice_obs,  # noqa: F401
    _pfsp_compute_opp_action,  # noqa: F401
    _pfsp_finalize_reset,  # noqa: F401
    _pfsp_reset_sim,  # noqa: F401
    _PfspCarry,  # noqa: F401
    _PfspEnvCtx,  # noqa: F401
    _PfspLeagueState,  # noqa: F401
    _PfspStrideCarry,  # noqa: F401
    _PickupMetricsCarry,  # noqa: F401
    _record_pickup_metrics,  # noqa: F401
    _replace_pfsp_carry,  # noqa: F401
    _score_pfsp_outcome,  # noqa: F401
    _unwrap_pfsp_carry,  # noqa: F401
    _wrap_pickup_metrics,  # noqa: F401
    update_pfsp_win_rate,
)
from mapgen.sim.env_contract import ArraySpec, RolloutCarry
from mapgen.sim.heartbeat import FINISHED, Heartbeat
from mapgen.sim.map import read_sim_map
from mapgen.sim.rl_norm import DEFAULT_OBS_MIN_STD, obs_min_std_from_meta
from mapgen.sim.rl_trainer_core import init_train_state


def _resolve_map_specs(
    maps: MapSource | None,
    *,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    map_cache_dir: Path | None = None,
    aim_obs_noise_scale: float = 0.0,
) -> list[MapSpec]:
    """Resolve a ``SimMap``, ``MapSpec``, ``Path``, or sequence into a non-empty list of :class:`MapSpec`."""
    specs = _resolve_map_specs_impl(
        maps,
        num_agents=num_agents,
        num_rays=num_rays,
        enable_rays=enable_rays,
        weapon_stats_doc=weapon_stats_doc,
        map_cache_dir=map_cache_dir,
        read_sim_map_fn=read_sim_map,
        map_spec_from_simmap_fn=map_spec_from_simmap,
    )
    if aim_obs_noise_scale > 0.0:
        return [spec._replace(config=replace(spec.config, aim_obs_noise_scale=aim_obs_noise_scale)) for spec in specs]
    return specs


def _train_core(
    level: CoreLevel,
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Execute recurrent PPO training for ``level`` on the unified core and write run artifacts."""
    cfg = CoreTrainConfig() if config is None else config
    if cfg.resume_from is not None:
        cfg = replace(cfg, obs_min_std=obs_min_std_from_meta(_read_checkpoint_meta(cfg.resume_from)))
    resolved_npc, opponent_mix_count = _resolve_train_npc_policy(
        level, cfg, npc_policy, opponent_mix, opponent_mix_weights
    )
    stride = DEFAULT_STRIDES[level] if cfg.decision_stride is None else cfg.decision_stride
    track_pickups = level == "level0" and cfg.pickup_order_prob > 0.0
    map_specs = _resolve_map_specs(
        maps,
        num_agents=cfg.num_agents,
        num_rays=cfg.num_rays,
        enable_rays=level == "level0" or cfg.num_rays > 0,
        weapon_stats_doc=weapon_stats_doc,
        map_cache_dir=cfg.map_cache_dir,
        aim_obs_noise_scale=cfg.aim_obs_noise_scale,
    )
    num_maps = len(map_specs)

    rl_cfg = _resolve_train_rl_config(level, cfg, map_specs[0].config.caps, track_pickups=track_pickups)
    lower_policy, lower_checkpoint_digest, l0_policy, l0_checkpoint_digest = _load_lower_policies(cfg)
    k_init, k_opp, loop_key = jax.random.split(jax.random.key(cfg.seed), 3)
    env_specs, reset_fns, step_fns = _prepare_map_envs(
        level,
        map_specs,
        cfg,
        rl_cfg,
        stride=stride,
        k_opp=k_opp,
        resolved_npc=resolved_npc,
        track_pickups=track_pickups,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    run_info_path = run_dir / RUN_INFO_NAME
    metrics_path = run_dir / METRICS_NAME
    checkpoints_dir = run_dir / CHECKPOINTS_DIR_NAME
    obs_width = int(np.prod(cast(ArraySpec, env_specs[0].obs_spec).shape))
    act_width = int(np.prod(cast(ArraySpec, env_specs[0].action_spec).shape))
    _, resolved_max_ticks = _resolve_rules_and_max_ticks(map_specs[0].rules, cfg.max_ticks)
    ckpt_extra_meta = _build_checkpoint_extra_meta(
        map_specs,
        level=level,
        cfg=cfg,
        obs_width=obs_width,
        stride=stride,
        max_ticks=resolved_max_ticks,
        lower_checkpoint_digest=lower_checkpoint_digest,
        l0_checkpoint_digest=l0_checkpoint_digest,
    )
    run_info = _build_run_info(
        level,
        map_specs,
        cfg,
        stride=stride,
        map_digest=str(ckpt_extra_meta["map_digest"]),
        map_digests=cast(Mapping[str, str], ckpt_extra_meta["map_digests"]),
        lower_checkpoint_digest=lower_checkpoint_digest,
        l0_checkpoint_digest=l0_checkpoint_digest,
        resolved_npc=resolved_npc,
        opponent_mix_count=opponent_mix_count,
    )
    write_text_atomic(run_info_path, json.dumps(run_info, indent=2, sort_keys=True) + "\n")

    t0 = time.perf_counter()
    last_step = 0
    with Heartbeat(run_dir) as beat:
        try:
            _set_stage_phase(beat, run_dir, level, "setup", 0)

            train_state = init_train_state(k_init, env_specs[0], reset_fns[0], map_specs[0].tables, rl_cfg)
            start_step = 0
            if cfg.resume_from is not None:
                loaded = load_core_checkpoint(cfg.resume_from, train_state)
                train_state, loop_key, start_step = loaded.train_state, loaded.prng_key, loaded.step
                last_step = start_step
            train_state = apply_reload_log_std_override(train_state, cfg.reload_log_std)

            train_steps = _compile_map_train_steps(env_specs, step_fns, reset_fns, map_specs, rl_cfg=rl_cfg, cfg=cfg)
            map_carries: list[RolloutCarry] | None = None
            if num_maps > 1:
                map_carries = [train_state.carry] + [
                    _init_map_carry(jax.random.fold_in(k_init, i + 1), reset_fns[i], map_specs[i].tables, cfg)
                    for i in range(1, num_maps)
                ]

            end_step = start_step + cfg.iterations
            _set_stage_phase(beat, run_dir, level, "training", start_step)

            train_state, loop_key, final_metrics = _run_training_loop(
                train_state,
                train_steps,
                map_specs,
                map_carries,
                level=level,
                cfg=cfg,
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
                level=level,
                obs_dim=obs_width,
                action_dim=act_width,
                config=cfg,
                step=end_step,
                prng_key=loop_key,
                extra_meta=ckpt_extra_meta,
            )
            beat.update(phase="training", step=end_step)
            _write_stages_status(run_dir, level, "passed", end_step)
            beat.stop_reason(FINISHED)
        except BaseException:
            _write_stages_status(run_dir, level, "failed", last_step)
            raise
    return CoreTrainResult(
        level=level,
        run_dir=run_dir,
        steps_completed=end_step,
        final_metrics=final_metrics,
        run_info_path=run_info_path,
        metrics_path=metrics_path,
        elapsed_seconds=time.perf_counter() - t0,
        checkpoint_path=latest_ckpt_path,
    )


def train_level0_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Train a level-0 (1-tick stride, 0.1 s at default dt=0.1 s) policy on the unified JAX core."""
    return _train_core("level0", maps, run_dir, config, npc_policy=npc_policy, weapon_stats_doc=weapon_stats_doc)


def train_level1_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Train a level-1 (default 6-tick stride, 0.6 s at default dt=0.1 s) policy on the unified JAX core."""
    return _train_core(
        "level1",
        maps,
        run_dir,
        config,
        npc_policy=npc_policy,
        opponent_mix=opponent_mix,
        opponent_mix_weights=opponent_mix_weights,
        weapon_stats_doc=weapon_stats_doc,
    )


def train_level2_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
) -> CoreTrainResult:
    """Train a level-2 Team Commander (default 10-tick stride, 1.0 s at default dt=0.1 s) on the unified JAX core."""
    return _train_core("level2", maps, run_dir, config, npc_policy=npc_policy, weapon_stats_doc=weapon_stats_doc)


__all__ = [
    "ACTION_RELOAD_INDEX",
    "CHECKPOINTS_DIR_NAME",
    "DEFAULT_OBS_MIN_STD",
    "DEFAULT_PFSP_EMA_ALPHA",
    "DEFAULT_STRIDES",
    "LATEST_CHECKPOINT_NAME",
    "METRICS_NAME",
    "RUN_INFO_NAME",
    "RUN_SCHEMA",
    "RUN_SCHEMA_VERSION",
    "STAGES_NAME",
    "STAGES_SCHEMA_VERSION",
    "CoreLevel",
    "CoreTrainConfig",
    "CoreTrainResult",
    "MapSource",
    "apply_reload_log_std_override",
    "build_differential_lr_optimizer",
    "core_config_from_train_config",
    "default_flat_action_init_bias",
    "default_training_map_spec",
    "release_map_spec",
    "train_level0_core",
    "train_level1_core",
    "train_level2_core",
    "update_pfsp_win_rate",
]
