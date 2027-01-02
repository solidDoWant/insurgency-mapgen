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
import logging
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np

from mapgen.atomic import write_text_atomic
from mapgen.sim.core.adapters import NpcPolicyFn
from mapgen.sim.core.checkpoint import (
    META_NAME,
    LoadedCorePolicy,
    _read_checkpoint_meta,
    clone_core_checkpoint_dir,
    load_core_checkpoint,
)
from mapgen.sim.core.hierarchy import (
    L2_ORDER_DIM,
    build_differential_lr_optimizer,
    build_lower_trainer_config,
    init_joint_train_state,
    l1_order_obs_dim,
)
from mapgen.sim.core.hierarchy_directives import check_map_spec_order_route_coverage
from mapgen.sim.core.map_bridge import (
    USE_DEFAULT_WEAPON_STATS,
    CommonMapPadTarget,
    MapSpec,
    compute_common_map_pad_target,
    map_spec_from_simmap,
    pad_sim_static_tables,
)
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
    _clone_tree,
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
    CoreTrainSession,
    StagedEnvParamsCache,
    _build_level_env,  # noqa: F401
    _compile_joint_level1_train_steps,
    _compile_map_reset_fns,
    _compile_map_train_steps,
    _CompiledTrainBundle,
    _core_session_compile_key,
    _init_map_carry,
    _make_lazy_map_carry_initializer,
    _model_opt_signature,
    _prepare_core_env,  # noqa: F401
    _prepare_map_envs,
    _run_training_loop,
    _save_core_and_joint_lower_checkpoint,
    _select_map_idx,  # noqa: F401
    _set_stage_phase,
    _stage_active_env_params,
)
from mapgen.sim.core.train_runner_pfsp import (
    PfspDefenderPool,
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
    build_pfsp_defender_npc_policy_from_checkpoint,
    make_pfsp_defender_npc_policy,
    update_pfsp_win_rate,
)
from mapgen.sim.env_contract import ArraySpec, AutoResetStep, RolloutCarry
from mapgen.sim.heartbeat import FINISHED, Heartbeat
from mapgen.sim.map import read_sim_map
from mapgen.sim.rl_norm import DEFAULT_OBS_MIN_STD, obs_min_std_from_meta
from mapgen.sim.rl_trainer_core import TrainerConfig, TrainState, init_train_state
from mapgen.workerpool import trim_heap


def _resolve_map_specs(
    maps: MapSource | None,
    *,
    num_agents: int,
    num_rays: int,
    enable_rays: bool,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    map_cache_dir: Path | None = None,
    aim_obs_noise_scale: float = 0.0,
    enemy_weapon_unknown_prob: float = 0.0,
) -> list[MapSpec]:
    """Resolve a ``SimMap``, ``MapSpec``, ``Path``, or sequence into a non-empty list of :class:`MapSpec`."""
    is_prebuilt = isinstance(maps, MapSpec) or (
        isinstance(maps, Sequence)
        and not isinstance(maps, (str, bytes))
        and bool(maps)
        and all(isinstance(m, MapSpec) for m in maps)
    )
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
    if not is_prebuilt:
        trim_heap()
    if aim_obs_noise_scale > 0.0 or enemy_weapon_unknown_prob > 0.0:
        return [
            spec._replace(
                config=replace(
                    spec.config,
                    aim_obs_noise_scale=aim_obs_noise_scale,
                    enemy_weapon_unknown_prob=enemy_weapon_unknown_prob,
                )
            )
            for spec in specs
        ]
    return specs


def _validate_joint_unfreeze(
    level: CoreLevel,
    cfg: CoreTrainConfig,
    lower_policy: Any,
) -> bool:
    """Validate ``unfreeze_lower_lr_scale`` and return True when joint L0+L1 training is active."""
    if cfg.unfreeze_lower_lr_scale <= 0.0:
        return False
    if level == "level0":
        raise ValueError("unfreeze_lower_lr_scale > 0.0 is invalid for level0 (no lower policy exists)")
    if level == "level2":
        raise NotImplementedError(
            "unfreeze_lower_lr_scale > 0.0 is not yet implemented for level2 Team Commander; "
            "set unfreeze_lower_lr_scale=0.0"
        )
    if lower_policy is None:
        raise ValueError("unfreeze_lower_lr_scale > 0.0 for level1 requires lower_checkpoint to be set")
    if cfg.use_pfsp:
        raise NotImplementedError("unfreeze_lower_lr_scale > 0.0 is not supported with use_pfsp=True")
    if cfg.use_her:
        raise NotImplementedError("unfreeze_lower_lr_scale > 0.0 is not supported with use_her=True")
    return True


def _build_joint_state_with_resume(
    base_train_state: TrainState,
    lower_policy: Any,
    lower_rl_cfg: TrainerConfig,
    resume_from: Path | None,
) -> Any:
    """Initialize :class:`JointTrainState` and restore ``resume_from / 'lower'`` when present."""
    joint_state = init_joint_train_state(base_train_state, lower_policy, lower_rl_cfg)
    if resume_from is not None and (resume_from / "lower" / "meta.json").is_file():
        lower_tmpl = TrainState(
            params=joint_state.lower_params,
            opt_state=joint_state.lower_opt_state,
            obs_stats=lower_policy.obs_norm,
            popart_state=joint_state.lower_popart_state,
            carry=joint_state.carry,
            step=joint_state.step,
        )
        loaded_lower = load_core_checkpoint(resume_from / "lower", lower_tmpl, expected_config=lower_rl_cfg)
        joint_state = joint_state._replace(
            lower_params=loaded_lower.train_state.params,
            lower_opt_state=loaded_lower.train_state.opt_state,
            lower_popart_state=loaded_lower.train_state.popart_state,
        )
    return joint_state


def _prepare_train_env_and_steps(
    level: CoreLevel,
    map_specs: Sequence[MapSpec],
    cfg: CoreTrainConfig,
    rl_cfg: TrainerConfig,
    *,
    stride: int,
    k_opp: Any,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: Any,
    l0_policy: Any,
    is_joint_l1: bool,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[list[Any], list[Any], list[Any], TrainerConfig | None, list[Any] | None]:
    """Prepare map envs and optionally pre-compiled joint L0+L1 steps."""
    if is_joint_l1:
        assert lower_policy is not None
        lower_rl_cfg = build_lower_trainer_config(lower_policy, cfg, stride=stride)
        env_specs, reset_fns, joint_steps = _compile_joint_level1_train_steps(
            map_specs,
            lower_policy=lower_policy,
            rl_cfg=rl_cfg,
            lower_rl_cfg=lower_rl_cfg,
            cfg=cfg,
            stride=stride,
            resolved_npc=resolved_npc,
            pad_target=pad_target,
        )
        return env_specs, reset_fns, [], lower_rl_cfg, joint_steps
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
        pad_target=pad_target,
    )
    return env_specs, reset_fns, step_fns, None, None


def _stage_init_tables_0(
    map_specs: Sequence[MapSpec],
    *,
    cfg: CoreTrainConfig,
    default_dev: Any,
    pad_target: CommonMapPadTarget | None,
    staged_cache: StagedEnvParamsCache | None,
) -> Any:
    """Place map 0's initial ``SimStaticTables`` on ``default_dev``, using ``staged_cache`` when enabled."""
    if staged_cache is not None and staged_cache.enabled and pad_target is not None:
        return _stage_active_env_params(
            map_specs,
            None,
            map_idx=0,
            prev_map_idx=None,
            map_rotate_every=cfg.map_rotate_every,
            default_dev=default_dev,
            pad_target=pad_target,
            staged_cache=staged_cache.entries,
        )
    return (
        pad_sim_static_tables(map_specs[0].tables, pad_target, device=default_dev)
        if pad_target is not None
        else jax.device_put(map_specs[0].tables, default_dev)
    )


def _init_train_state_and_steps(
    k_init: Any,
    env_specs: Sequence[Any],
    reset_fns: Sequence[Any],
    step_fns: Sequence[Any],
    map_specs: Sequence[MapSpec],
    *,
    rl_cfg: TrainerConfig,
    cfg: CoreTrainConfig,
    loop_key: Any,
    is_joint_l1: bool,
    lower_policy: Any,
    lower_rl_cfg: TrainerConfig | None,
    joint_train_steps: list[Any] | None,
    allow_obs_pad: int = 0,
    pad_target: CommonMapPadTarget | None = None,
    staged_cache: StagedEnvParamsCache | None = None,
    compiled_bundle: _CompiledTrainBundle | None = None,
    bundle_reused: bool = False,
    session: CoreTrainSession | None = None,
    use_session_state: bool = False,
    model_opt_sig: tuple[Any, ...] | None = None,
) -> tuple[Any, list[Any], list[RolloutCarry | None] | None, Callable[[int, Any], RolloutCarry] | None, Any, int]:
    """Initialize or resume train state, compile train steps, and prepare lazy per-map carries."""
    default_dev = jax.devices()[0]
    if compiled_bundle is not None:
        jit_reset_fns = compiled_bundle.jit_reset_fns
        extract_state_fns = compiled_bundle.extract_state_fns
        train_steps = compiled_bundle.train_steps
    else:
        jit_reset_fns = _compile_map_reset_fns(reset_fns, map_specs, pad_target=pad_target)
        extract_state_fns = [
            step_fns[i].extract_state_fn if (i < len(step_fns) and isinstance(step_fns[i], AutoResetStep)) else None
            for i in range(len(map_specs))
        ]
        train_steps = (
            joint_train_steps
            if (is_joint_l1 and joint_train_steps is not None)
            else _compile_map_train_steps(
                env_specs, step_fns, reset_fns, map_specs, rl_cfg=rl_cfg, cfg=cfg, pad_target=pad_target
            )
        )

    if session is not None and use_session_state and session.has_live_state:
        if bundle_reused and session.preserve_map_carries:
            train_state, map_carries, init_map_carry_fn, loop_key, start_step = session._take_live_state()
            train_state = apply_reload_log_std_override(train_state, cfg.reload_log_std)
            session.carry_reuse_count += 1
            return train_state, train_steps, map_carries, init_map_carry_fn, loop_key, start_step
        if model_opt_sig is not None and session._model_opt_sig == model_opt_sig:
            prev_state, _, _, loop_key, start_step = session._take_live_state()
            init_tables_0 = _stage_init_tables_0(
                map_specs, cfg=cfg, default_dev=default_dev, pad_target=pad_target, staged_cache=staged_cache
            )
            _, k_env_0 = jax.random.split(k_init)
            carry_0 = _init_map_carry(
                k_env_0,
                jit_reset_fns[0],
                init_tables_0,
                cfg,
                extract_state_fn=extract_state_fns[0],
            )
            del init_tables_0
            train_state = _clone_tree(prev_state._replace(carry=carry_0, step=jnp.int32(start_step)))
            train_state = apply_reload_log_std_override(train_state, cfg.reload_log_std)
            map_carries_fresh: list[RolloutCarry | None] | None = None
            init_map_carry_fn_fresh: Callable[[int, Any], RolloutCarry] | None = None
            if len(map_specs) > 1:
                map_carries_fresh = [train_state.carry, *([None] * (len(map_specs) - 1))]
                init_map_carry_fn_fresh = _make_lazy_map_carry_initializer(
                    k_init,
                    jit_reset_fns,
                    cfg,
                    extract_state_fns=extract_state_fns,
                )
            return train_state, train_steps, map_carries_fresh, init_map_carry_fn_fresh, loop_key, start_step
        session._take_live_state()

    init_tables_0 = _stage_init_tables_0(
        map_specs, cfg=cfg, default_dev=default_dev, pad_target=pad_target, staged_cache=staged_cache
    )
    base_train_state = init_train_state(
        k_init, env_specs[0], jit_reset_fns[0], init_tables_0, rl_cfg, extract_state_fn=extract_state_fns[0]
    )
    del init_tables_0
    start_step = 0
    if cfg.resume_from is not None:
        loaded = load_core_checkpoint(
            cfg.resume_from, base_train_state, allow_obs_pad=allow_obs_pad, expected_config=rl_cfg
        )
        base_train_state, loop_key, start_step = loaded.train_state, loaded.prng_key, loaded.step
    base_train_state = apply_reload_log_std_override(base_train_state, cfg.reload_log_std)
    if is_joint_l1:
        assert lower_policy is not None
        assert lower_rl_cfg is not None
        train_state = _build_joint_state_with_resume(base_train_state, lower_policy, lower_rl_cfg, cfg.resume_from)
    else:
        train_state = base_train_state
    map_carries: list[RolloutCarry | None] | None = None
    init_map_carry_fn: Callable[[int, Any], RolloutCarry] | None = None
    if len(map_specs) > 1:
        map_carries = [train_state.carry, *([None] * (len(map_specs) - 1))]
        init_map_carry_fn = _make_lazy_map_carry_initializer(
            k_init,
            jit_reset_fns,
            cfg,
            extract_state_fns=extract_state_fns,
        )
    return train_state, train_steps, map_carries, init_map_carry_fn, loop_key, start_step


def _save_or_clone_latest_checkpoint(
    checkpoints_dir: Path,
    train_state: Any,
    lower_policy: Any,
    *,
    level: CoreLevel,
    obs_dim: int,
    action_dim: int,
    config: CoreTrainConfig,
    start_step: int,
    end_step: int,
    prng_key: Any,
    extra_meta: dict[str, Any],
    is_joint_l1: bool = False,
) -> Path:
    """Clone ``step_{end_step:06d}`` to ``latest`` when already saved, else serialize ``train_state``."""
    step_ckpt_dir = checkpoints_dir / f"step_{end_step:06d}"
    can_clone = (
        end_step > start_step
        and config.checkpoint_every > 0
        and end_step % config.checkpoint_every == 0
        and (step_ckpt_dir / META_NAME).is_file()
        and (not is_joint_l1 or (step_ckpt_dir / "lower" / META_NAME).is_file())
    )
    if can_clone:
        return clone_core_checkpoint_dir(step_ckpt_dir, checkpoints_dir / LATEST_CHECKPOINT_NAME)
    return _save_core_and_joint_lower_checkpoint(
        checkpoints_dir / LATEST_CHECKPOINT_NAME,
        train_state,
        lower_policy,
        level=level,
        obs_dim=obs_dim,
        action_dim=action_dim,
        config=config,
        step=end_step,
        prng_key=prng_key,
        extra_meta=extra_meta,
    )


def _check_l0_directive_route_coverage(level: CoreLevel, map_specs: Sequence[MapSpec], cfg: CoreTrainConfig) -> None:
    """Verify L0 synthetic movement orders meet the minimum route-coverage threshold on all maps."""
    if level != "level0" or not cfg.include_l1_directive or cfg.directive_reward_scale <= 0.0:
        return
    train_logger = logging.getLogger(__name__)
    for spec in map_specs:
        cov = check_map_spec_order_route_coverage(
            spec,
            seed=cfg.seed,
            local_radius_u=cfg.l0_directive_local_radius_u,
            utility_order_prob_scale=cfg.l0_directive_utility_order_prob_scale,
        )
        train_logger.info(
            "L0 directive route coverage on %s: %.1f%% (nav=%.1f%%, straight_free=%.1f%%, "
            "unrouted=%.1f%%, median_dist=%.0fu, <200u=%.1f%%)",
            spec.map_name,
            100.0 * cov["route_coverage"],
            100.0 * cov["nav_route_share"],
            100.0 * cov["straight_free_share"],
            100.0 * cov["unrouted_share"],
            cov["dist_median_u"],
            100.0 * cov["dist_lt_200_share"],
        )


def _resolve_session_bundle(
    level: CoreLevel,
    map_specs: Sequence[MapSpec],
    cfg: CoreTrainConfig,
    rl_cfg: TrainerConfig,
    *,
    stride: int,
    k_opp: Any,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: LoadedCorePolicy | None,
    lower_checkpoint_digest: str | None,
    l0_policy: LoadedCorePolicy | None,
    l0_checkpoint_digest: str | None,
    is_joint_l1: bool,
    pad_target: CommonMapPadTarget | None,
    session: CoreTrainSession | None,
) -> tuple[
    list[Any],
    list[Any],
    list[Any],
    TrainerConfig | None,
    list[Any] | None,
    _CompiledTrainBundle | None,
    bool,
    int,
    int,
]:
    """Resolve per-map env/step artifacts, reusing ``session._bundle`` on static compile-key hit."""
    if session is None:
        env_specs, reset_fns, step_fns, lower_rl_cfg, joint_train_steps = _prepare_train_env_and_steps(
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
            is_joint_l1=is_joint_l1,
            pad_target=pad_target,
        )
        obs_width = int(np.prod(cast(ArraySpec, env_specs[0].obs_spec).shape))
        act_width = int(np.prod(cast(ArraySpec, env_specs[0].action_spec).shape))
        return env_specs, reset_fns, step_fns, lower_rl_cfg, joint_train_steps, None, False, obs_width, act_width

    compile_key = _core_session_compile_key(
        level,
        map_specs,
        cfg,
        rl_cfg,
        stride=stride,
        track_pickups=track_pickups,
        resolved_npc=resolved_npc,
        lower_policy=lower_policy,
        lower_checkpoint_digest=lower_checkpoint_digest,
        l0_policy=l0_policy,
        l0_checkpoint_digest=l0_checkpoint_digest,
        is_joint_l1=is_joint_l1,
        pad_target=pad_target,
    )
    if session._bundle is not None and session._bundle.compile_key == compile_key:
        bundle = session._bundle
        session.reuse_count += 1
        return (
            bundle.env_specs,
            [],
            [],
            bundle.lower_rl_cfg,
            None,
            bundle,
            True,
            bundle.obs_width,
            bundle.act_width,
        )

    env_specs, reset_fns, step_fns, lower_rl_cfg, joint_train_steps = _prepare_train_env_and_steps(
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
        is_joint_l1=is_joint_l1,
        pad_target=pad_target,
    )
    jit_reset_fns = _compile_map_reset_fns(reset_fns, map_specs, pad_target=pad_target)
    compiled_steps = (
        joint_train_steps
        if (is_joint_l1 and joint_train_steps is not None)
        else _compile_map_train_steps(
            env_specs, step_fns, reset_fns, map_specs, rl_cfg=rl_cfg, cfg=cfg, pad_target=pad_target
        )
    )
    extract_state_fns = [
        step_fns[i].extract_state_fn if (i < len(step_fns) and isinstance(step_fns[i], AutoResetStep)) else None
        for i in range(len(map_specs))
    ]
    obs_width = int(np.prod(cast(ArraySpec, env_specs[0].obs_spec).shape))
    act_width = int(np.prod(cast(ArraySpec, env_specs[0].action_spec).shape))
    bundle = _CompiledTrainBundle(
        compile_key=compile_key,
        env_specs=env_specs,
        jit_reset_fns=jit_reset_fns,
        train_steps=compiled_steps,
        extract_state_fns=extract_state_fns,
        rl_cfg=rl_cfg,
        lower_rl_cfg=lower_rl_cfg,
        is_joint_l1=is_joint_l1,
        pad_target=pad_target,
        obs_width=obs_width,
        act_width=act_width,
    )
    session._bundle = bundle
    session.compile_count += 1
    return env_specs, reset_fns, step_fns, lower_rl_cfg, joint_train_steps, bundle, False, obs_width, act_width


def _resolve_resume_obs_min_std(
    cfg: CoreTrainConfig,
    *,
    allow_obs_pad: int,
    primary_caps: Any,
    session: CoreTrainSession | None,
    use_session_state: bool,
) -> CoreTrainConfig:
    """Resolve ``cfg.obs_min_std`` from ``session`` or ``cfg.resume_from`` metadata."""
    if cfg.resume_from is None:
        return cfg
    if use_session_state and session is not None and session._obs_min_std is not None:
        return replace(cfg, obs_min_std=session._obs_min_std)
    resume_meta = _read_checkpoint_meta(cfg.resume_from)
    resume_min_std = obs_min_std_from_meta(resume_meta)
    if (
        allow_obs_pad > 0
        and isinstance(resume_min_std, tuple)
        and len(resume_min_std) + allow_obs_pad == l1_order_obs_dim(primary_caps)
    ):
        resume_min_std = (*resume_min_std, *([0.0] * allow_obs_pad))
    return replace(cfg, obs_min_std=resume_min_std)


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
    pad_to_common_shape: bool = False,
    unify_rules: bool = False,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    staged_cache: StagedEnvParamsCache | None = None,
    session: CoreTrainSession | None = None,
) -> CoreTrainResult:
    """Execute recurrent PPO training for ``level`` on the unified core and write run artifacts."""
    cfg = CoreTrainConfig() if config is None else config
    allow_obs_pad = L2_ORDER_DIM if (level == "level1" and cfg.include_l2_order) else 0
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
        enemy_weapon_unknown_prob=cfg.enemy_weapon_unknown_prob,
    )
    _check_l0_directive_route_coverage(level, map_specs, cfg)
    pad_target: CommonMapPadTarget | None = (
        compute_common_map_pad_target(map_specs, unify_rules=unify_rules)
        if pad_to_common_shape and len(map_specs) > 1
        else None
    )
    primary_caps = map_specs[0].config.caps if pad_target is None else pad_target.caps
    use_session_state = session is not None and session.has_live_state and session.matches_resume_path(cfg.resume_from)
    cfg = _resolve_resume_obs_min_std(
        cfg,
        allow_obs_pad=allow_obs_pad,
        primary_caps=primary_caps,
        session=session,
        use_session_state=use_session_state,
    )

    rl_cfg = _resolve_train_rl_config(level, cfg, primary_caps, track_pickups=track_pickups)
    lower_policy, lower_checkpoint_digest, l0_policy, l0_checkpoint_digest = _load_lower_policies(
        cfg,
        preloaded_lower_policy=lower_policy,
        preloaded_l0_policy=l0_policy,
    )
    is_joint_l1 = _validate_joint_unfreeze(level, cfg, lower_policy)

    k_init, k_opp, loop_key = jax.random.split(jax.random.key(cfg.seed), 3)
    (
        env_specs,
        reset_fns,
        step_fns,
        lower_rl_cfg,
        joint_train_steps,
        compiled_bundle,
        bundle_reused,
        obs_width,
        act_width,
    ) = _resolve_session_bundle(
        level,
        map_specs,
        cfg,
        rl_cfg,
        stride=stride,
        k_opp=k_opp,
        resolved_npc=resolved_npc,
        track_pickups=track_pickups,
        lower_policy=lower_policy,
        lower_checkpoint_digest=lower_checkpoint_digest,
        l0_policy=l0_policy,
        l0_checkpoint_digest=l0_checkpoint_digest,
        is_joint_l1=is_joint_l1,
        pad_target=pad_target,
        session=session,
    )
    model_opt_sig = _model_opt_signature(
        rl_cfg,
        obs_width,
        act_width,
        is_joint_l1=is_joint_l1,
        lower_rl_cfg=lower_rl_cfg,
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    run_info_path, metrics_path, checkpoints_dir = (
        run_dir / RUN_INFO_NAME,
        run_dir / METRICS_NAME,
        run_dir / CHECKPOINTS_DIR_NAME,
    )
    primary_rules = (
        map_specs[0].rules if (pad_target is None or pad_target.unified_rules is None) else pad_target.unified_rules
    )
    _, resolved_max_ticks = _resolve_rules_and_max_ticks(primary_rules, cfg.max_ticks)
    ckpt_extra_meta = _build_checkpoint_extra_meta(
        map_specs,
        level=level,
        cfg=cfg,
        obs_width=obs_width,
        stride=stride,
        max_ticks=resolved_max_ticks,
        lower_checkpoint_digest=lower_checkpoint_digest,
        l0_checkpoint_digest=l0_checkpoint_digest,
        pad_target=pad_target,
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
            init_extra: dict[str, Any] = (
                {
                    "compiled_bundle": compiled_bundle,
                    "bundle_reused": bundle_reused,
                    "session": session,
                    "use_session_state": use_session_state,
                    "model_opt_sig": model_opt_sig,
                }
                if session is not None
                else {}
            )
            train_state, train_steps, map_carries, init_map_carry_fn, loop_key, start_step = (
                _init_train_state_and_steps(
                    k_init,
                    env_specs,
                    reset_fns,
                    step_fns,
                    map_specs,
                    rl_cfg=rl_cfg,
                    cfg=cfg,
                    loop_key=loop_key,
                    is_joint_l1=is_joint_l1,
                    lower_policy=lower_policy,
                    lower_rl_cfg=lower_rl_cfg,
                    joint_train_steps=joint_train_steps,
                    allow_obs_pad=allow_obs_pad,
                    pad_target=pad_target,
                    staged_cache=staged_cache,
                    **init_extra,
                )
            )
            last_step = start_step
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
                lower_policy=lower_policy,
                pad_target=pad_target,
                init_map_carry_fn=init_map_carry_fn,
                staged_cache=staged_cache,
            )
            last_step = end_step

            latest_ckpt_path = _save_or_clone_latest_checkpoint(
                checkpoints_dir,
                train_state,
                lower_policy,
                level=level,
                obs_dim=obs_width,
                action_dim=act_width,
                config=cfg,
                start_step=start_step,
                end_step=end_step,
                prng_key=loop_key,
                extra_meta=ckpt_extra_meta,
                is_joint_l1=is_joint_l1,
            )
            if session is not None:
                session._store_live_state(
                    train_state=train_state,
                    map_carries=map_carries,
                    init_map_carry_fn=init_map_carry_fn,
                    loop_key=loop_key,
                    step=end_step,
                    obs_min_std=rl_cfg.obs_min_std,
                    lower_policy=lower_policy,
                    last_checkpoint_path=latest_ckpt_path,
                    model_opt_sig=model_opt_sig,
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
    pad_to_common_shape: bool = False,
    unify_rules: bool = False,
    session: CoreTrainSession | None = None,
) -> CoreTrainResult:
    """Train a level-0 (1-tick stride, 0.1 s at default dt=0.1 s) policy on the unified JAX core."""
    return _train_core(
        "level0",
        maps,
        run_dir,
        config,
        npc_policy=npc_policy,
        weapon_stats_doc=weapon_stats_doc,
        pad_to_common_shape=pad_to_common_shape,
        unify_rules=unify_rules,
        session=session,
    )


def train_level1_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    opponent_mix: Sequence[ScriptedPolicyParams] | None = None,
    opponent_mix_weights: Sequence[float] | None = None,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    pad_to_common_shape: bool = False,
    unify_rules: bool = False,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    staged_cache: StagedEnvParamsCache | None = None,
    session: CoreTrainSession | None = None,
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
        pad_to_common_shape=pad_to_common_shape,
        unify_rules=unify_rules,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
        staged_cache=staged_cache,
        session=session,
    )


def train_level2_core(
    maps: MapSource | None,
    run_dir: Path,
    config: CoreTrainConfig | None = None,
    *,
    npc_policy: NpcPolicyFn | object | None = _USE_DEFAULT_NPC,
    weapon_stats_doc: Mapping[str, Any] | object | None = USE_DEFAULT_WEAPON_STATS,
    pad_to_common_shape: bool = False,
    unify_rules: bool = False,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    staged_cache: StagedEnvParamsCache | None = None,
    session: CoreTrainSession | None = None,
) -> CoreTrainResult:
    """Train a level-2 Team Commander (default 10-tick stride, 1.0 s at default dt=0.1 s) on the unified JAX core."""
    return _train_core(
        "level2",
        maps,
        run_dir,
        config,
        npc_policy=npc_policy,
        weapon_stats_doc=weapon_stats_doc,
        pad_to_common_shape=pad_to_common_shape,
        unify_rules=unify_rules,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
        staged_cache=staged_cache,
        session=session,
    )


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
    "CoreTrainSession",
    "MapSource",
    "PfspDefenderPool",
    "StagedEnvParamsCache",
    "apply_reload_log_std_override",
    "build_differential_lr_optimizer",
    "build_pfsp_defender_npc_policy_from_checkpoint",
    "core_config_from_train_config",
    "default_flat_action_init_bias",
    "default_training_map_spec",
    "make_pfsp_defender_npc_policy",
    "release_map_spec",
    "train_level0_core",
    "train_level1_core",
    "train_level2_core",
    "update_pfsp_win_rate",
]
