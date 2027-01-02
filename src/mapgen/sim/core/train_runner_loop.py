"""Environment wiring, step compilation, and PPO rollout/training loop for core RL training.

Constructs level-0/level-1/level-2 environments (standard, hierarchical, or PFSP-enabled),
compiles bucket-deduplicated donated PPO steps, and executes the single- or multi-map training
loop with metrics logging, periodic checkpoints, and heartbeat/stage status updates.

This module performs no JAX array allocation at import time and contains zero imports of legacy
simulator modules.
"""

from __future__ import annotations

import contextlib
import functools
import json
import os
import shutil
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp

from mapgen.sim.core.adapters import (
    NpcPolicyFn,
    make_level0_env_from_map_spec,
    make_level1_env_from_map_spec,
)
from mapgen.sim.core.checkpoint import (
    META_NAME,
    AsyncCheckpointWriter,
    LoadedCorePolicy,
    _make_policy_act_fn,
    _read_checkpoint_meta,
    _snapshot_core_checkpoint,
    _write_core_checkpoint_snapshot,
    compute_checkpoint_digest,
    save_core_checkpoint,
)
from mapgen.sim.core.explosives import (
    NUM_L1_UTILITY_CHOICES,
    NUM_ORD_KINDS,
    l1_utility_action_mask,
    ordnance_action_mask,
)
from mapgen.sim.core.hierarchy import (
    JointTrainState,
    make_joint_level1_train_step_with_params,
    make_l0_throw_policy,
    make_level1_hierarchical_env,
    make_level2_commander_env_from_map_spec,
)
from mapgen.sim.core.map_bridge import CommonMapPadTarget, MapSpec, pad_sim_static_tables
from mapgen.sim.core.map_cache import release_map_spec
from mapgen.sim.core.state import SimStaticTables
from mapgen.sim.core.step import ENEMY_SET_K, ENEMY_SLOT_DIM, enemy_set_obs_start
from mapgen.sim.core.train_runner_config import (
    CoreLevel,
    CoreTrainConfig,
    _clone_tree,
    _tables_cache_signature,
    _write_stages_status,
)
from mapgen.sim.core.train_runner_pfsp import (
    _build_pfsp_env,
    _PfspLeagueState,
    _PickupMetricsCarry,
    _record_pickup_metrics,
    _unwrap_pfsp_carry,
    _wrap_pickup_metrics,
)
from mapgen.sim.env_contract import ArraySpec, PRNGKey, ResetFn, RolloutCarry, StepFn, init_hard_state_buffer
from mapgen.sim.heartbeat import Heartbeat
from mapgen.sim.rl_norm import ObsMinStd, init_running_stats
from mapgen.sim.rl_revival import measure_encoder_activity, revive_dormant_encoder_neurons
from mapgen.sim.rl_rnn import init_gru_carry
from mapgen.sim.rl_trainer_core import (
    RecurrentActorCritic,
    RecurrentPolicyState,
    TrainerConfig,
    TrainState,
    make_train_step_with_params,
)


def _build_level_env(
    level: CoreLevel,
    map_spec: MapSpec,
    cfg: CoreTrainConfig,
    *,
    stride: int,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
) -> tuple[Any, Any, Any]:
    """Construct ``(env_spec, reset_fn, step_fn)`` for ``level`` with optional hierarchy and pickup tracking."""
    if cfg.control_full_team and level not in ("level0", "level1"):
        raise ValueError(f"control_full_team is only supported for level0 and level1, got {level!r}")
    if level == "level0":
        shaping = cfg.dense_shaping if cfg.use_dense_shaping else None
        env_spec, raw_reset_fn, raw_step_fn = make_level0_env_from_map_spec(
            map_spec,
            batch_size=cfg.batch_size,
            max_ticks=cfg.max_ticks,
            controlled_agent=cfg.controlled_agent,
            auto_reset=True,
            npc_policy=resolved_npc,
            pickup_order_prob=cfg.pickup_order_prob,
            pickup_grenade_prob=cfg.pickup_grenade_prob,
            pickup_spawn_radius=cfg.pickup_spawn_radius,
            pickup_reward=cfg.pickup_reward,
            include_l1_directive=cfg.include_l1_directive,
            directive_renew_ticks=cfg.directive_renew_ticks,
            directive_reward_scale=cfg.directive_reward_scale,
            no_vis_spin_penalty=cfg.l0_no_vis_spin_penalty,
            no_vis_spin_penalty_free_err_deg=cfg.l0_no_vis_spin_penalty_free_err_deg,
            no_vis_transit_crouch_penalty=cfg.l0_no_vis_transit_crouch_penalty,
            no_vis_crouch_penalty=cfg.l0_no_vis_crouch_penalty,
            directive_utility_throw_reward=cfg.l0_directive_utility_throw_reward,
            directive_look_align_reward=cfg.l0_directive_look_align_reward,
            uncommanded_utility_press_penalty=cfg.l0_uncommanded_utility_press_penalty,
            directive_utility_order_prob_scale=cfg.l0_directive_utility_order_prob_scale,
            directive_local_radius_u=cfg.l0_directive_local_radius_u,
            immediate_ordered_utility=cfg.l0_immediate_ordered_utility,
            reward_shaping=shaping,
            control_full_team=cfg.control_full_team,
            randomize_stage=cfg.randomize_stage,
            cache_stage_prob=cfg.cache_stage_prob,
            cache_near_spawn_prob=cfg.cache_near_spawn_prob,
            randomize_round_clock=cfg.randomize_round_clock,
        )
    elif level == "level1":
        shaping = cfg.dense_shaping if cfg.use_dense_shaping else None
        if lower_policy is not None:
            env_spec, raw_reset_fn, raw_step_fn = make_level1_hierarchical_env(
                map_spec.tables,
                map_spec.config,
                lower_policy=lower_policy,
                decision_stride=stride,
                batch_size=cfg.batch_size,
                rules=map_spec.rules,
                max_ticks=cfg.max_ticks,
                controlled_agent=cfg.controlled_agent,
                auto_reset=True,
                npc_policy=resolved_npc,
                reward_shaping=shaping,
                control_full_team=cfg.control_full_team,
                randomize_stage=cfg.randomize_stage,
                cache_stage_prob=cfg.cache_stage_prob,
                cache_near_spawn_prob=cfg.cache_near_spawn_prob,
                randomize_round_clock=cfg.randomize_round_clock,
                include_l2_order=cfg.include_l2_order,
                l2_order_dropout_prob=cfg.l2_order_dropout_prob,
            )
        else:
            if cfg.include_l2_order:
                raise ValueError("include_l2_order=True for level1 requires lower_checkpoint to be set")
            l0_throw_policy = (
                make_l0_throw_policy(
                    l0_policy,
                    map_spec.config,
                    tables=map_spec.tables,
                    max_ticks=cfg.max_ticks,
                    rules=map_spec.rules,
                )
                if l0_policy is not None and cfg.use_l0_throw_policy
                else None
            )
            env_spec, raw_reset_fn, raw_step_fn = make_level1_env_from_map_spec(
                map_spec,
                decision_stride=stride,
                batch_size=cfg.batch_size,
                max_ticks=cfg.max_ticks,
                controlled_agent=cfg.controlled_agent,
                auto_reset=True,
                npc_policy=resolved_npc,
                throw_policy=l0_throw_policy,
                reward_shaping=shaping,
                control_full_team=cfg.control_full_team,
                randomize_stage=cfg.randomize_stage,
                cache_stage_prob=cfg.cache_stage_prob,
                cache_near_spawn_prob=cfg.cache_near_spawn_prob,
                randomize_round_clock=cfg.randomize_round_clock,
            )
    else:
        shaping = cfg.dense_shaping if cfg.use_dense_shaping else None
        env_spec, raw_reset_fn, raw_step_fn = make_level2_commander_env_from_map_spec(
            map_spec,
            decision_stride=stride,
            batch_size=cfg.batch_size,
            max_ticks=cfg.max_ticks,
            controlled_agent=cfg.controlled_agent,
            auto_reset=True,
            npc_policy=resolved_npc,
            partial_control_prob=cfg.partial_control_prob,
            min_controlled_bots=cfg.min_controlled_bots,
            lower_policy=lower_policy,
            l0_policy=l0_policy,
            min_defenders=cfg.min_defenders,
            max_defenders=cfg.max_defenders,
            reward_shaping=shaping,
            randomize_stage=cfg.randomize_stage,
            cache_stage_prob=cfg.cache_stage_prob,
            cache_near_spawn_prob=cfg.cache_near_spawn_prob,
            randomize_round_clock=cfg.randomize_round_clock,
            min_order_hold_ticks=cfg.min_order_hold_ticks,
        )
    if track_pickups:
        reset_fn, step_fn = _wrap_pickup_metrics(
            cast(ResetFn[Any, jax.Array, SimStaticTables], raw_reset_fn),
            cast(StepFn[Any, jax.Array, SimStaticTables], raw_step_fn),
            cfg.batch_size,
        )
        return env_spec, reset_fn, step_fn
    return env_spec, raw_reset_fn, raw_step_fn


def _prepare_core_env(
    level: CoreLevel,
    map_spec: MapSpec,
    cfg: CoreTrainConfig,
    rl_cfg: TrainerConfig,
    *,
    stride: int,
    k_opp: PRNGKey,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
) -> tuple[Any, Any, Any]:
    """Construct the standard or PFSP-enabled env tuple for ``_train_core``."""
    if not cfg.use_pfsp:
        return _build_level_env(
            level,
            map_spec,
            cfg,
            stride=stride,
            resolved_npc=resolved_npc,
            track_pickups=track_pickups,
            lower_policy=lower_policy,
            l0_policy=l0_policy,
        )
    if level == "level2":
        raise ValueError("use_pfsp is only supported for flat level0/level1 policies, not level2 Team Commander")
    if cfg.control_full_team:
        raise ValueError("control_full_team is not supported with use_pfsp=True")
    probe_spec, _, _ = _build_level_env(
        level,
        map_spec,
        cfg,
        stride=stride,
        resolved_npc=None,
        track_pickups=False,
        lower_policy=lower_policy,
        l0_policy=l0_policy,
    )
    probe_model = RecurrentActorCritic.from_spec(probe_spec, rl_cfg)
    init_opp_params = probe_model.init_params(k_opp)
    init_opp_obs_stats = init_running_stats(cast(ArraySpec, probe_spec.obs_spec).shape)
    return _build_pfsp_env(
        level,
        map_spec,
        cfg,
        stride=stride,
        rl_cfg=rl_cfg,
        init_opp_params=init_opp_params,
        init_opp_obs_stats=init_opp_obs_stats,
        track_pickups=track_pickups,
        resolved_npc=resolved_npc,
        lower_policy=lower_policy,
    )


def _init_map_carry(
    key: PRNGKey,
    reset_fn: Any,
    env_params: Any,
    cfg: CoreTrainConfig,
    *,
    extract_state_fn: Any | None = None,
) -> RolloutCarry:
    """Allocate a fresh distinct-buffer :class:`RolloutCarry` for an additional training map."""
    env_state, obs = reset_fn(key, env_params)
    policy_batch = int(obs.shape[0])
    policy_state = RecurrentPolicyState(
        init_gru_carry(policy_batch, cfg.hidden_dim, jnp.float32),
        jnp.zeros((policy_batch,), dtype=jnp.bool_),
    )
    hard_buf = (
        init_hard_state_buffer(
            env_state if extract_state_fn is None else extract_state_fn(env_state),
            obs,
            cfg.hard_state_buffer_size,
        )
        if cfg.hard_state_mix_prob > 0.0
        else None
    )
    return _clone_tree(RolloutCarry(env_state, obs, policy_state, hard_state_buffer=hard_buf))


def _make_lazy_map_carry_initializer(
    k_init: PRNGKey,
    jit_reset_fns: Sequence[Any],
    cfg: CoreTrainConfig,
    *,
    extract_state_fns: Sequence[Any] | None = None,
) -> Callable[[int, Any], RolloutCarry]:
    """Build a deterministic lazy initializer for ``map_carries[map_idx]`` on first visit."""

    def _init_for_map(map_idx: int, env_params: Any) -> RolloutCarry:
        extract_fn = (
            extract_state_fns[map_idx] if (extract_state_fns is not None and map_idx < len(extract_state_fns)) else None
        )
        return _init_map_carry(
            jax.random.fold_in(k_init, map_idx + 1),
            jit_reset_fns[map_idx],
            env_params,
            cfg,
            extract_state_fn=extract_fn,
        )

    return _init_for_map


def _resolve_map_carry(
    map_carries: list[RolloutCarry | None],
    map_idx: int,
    active_env_params: Any,
    init_map_carry_fn: Callable[[int, Any], RolloutCarry] | None,
) -> RolloutCarry:
    """Return ``map_carries[map_idx]``, lazily initializing it on first visit when ``None``."""
    carry = map_carries[map_idx]
    if carry is None:
        if init_map_carry_fn is None:
            raise ValueError(f"map_carries[{map_idx}] is uninitialized and no init_map_carry_fn was provided")
        carry = init_map_carry_fn(map_idx, active_env_params)
        map_carries[map_idx] = carry
    return carry


def _apply_pad_target_meta(spec: MapSpec, pad_target: CommonMapPadTarget | None) -> MapSpec:
    """Return a zero-copy ``MapSpec`` view with padded ``config.caps`` and optional unified ``rules``."""
    if pad_target is None:
        return spec
    return spec._replace(
        config=replace(spec.config, caps=pad_target.caps),
        rules=spec.rules if pad_target.unified_rules is None else pad_target.unified_rules,
    )


def _prepare_map_envs(
    level: CoreLevel,
    map_specs: Sequence[MapSpec],
    cfg: CoreTrainConfig,
    rl_cfg: TrainerConfig,
    *,
    stride: int,
    k_opp: PRNGKey,
    resolved_npc: NpcPolicyFn | None,
    track_pickups: bool,
    lower_policy: LoadedCorePolicy | None = None,
    l0_policy: LoadedCorePolicy | None = None,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Build per-map ``(env_specs, reset_fns, step_fns)`` lists sharing the same policy contract."""
    num_maps = len(map_specs)
    env_specs: list[Any] = []
    reset_fns: list[Any] = []
    step_fns: list[Any] = []
    for map_idx, map_spec in enumerate(map_specs):
        k_opp_i = k_opp if num_maps == 1 else jax.random.fold_in(k_opp, map_idx)
        es_i, rfn_i, sfn_i = _prepare_core_env(
            level,
            _apply_pad_target_meta(map_spec, pad_target),
            cfg,
            rl_cfg,
            stride=stride,
            k_opp=k_opp_i,
            resolved_npc=resolved_npc,
            track_pickups=track_pickups,
            lower_policy=lower_policy,
            l0_policy=l0_policy,
        )
        env_specs.append(es_i)
        reset_fns.append(rfn_i)
        step_fns.append(sfn_i)
    return env_specs, reset_fns, step_fns


def _select_map_idx(step_idx: int, num_maps: int, map_rotate_every: int) -> int:
    """Select the active map index for 1-based ``step_idx``."""
    if num_maps == 1:
        return 0
    if map_rotate_every > 0:
        return ((step_idx - 1) // map_rotate_every) % num_maps
    return (step_idx - 1) % num_maps


def _make_ordnance_mask_fn(
    cfg: CoreTrainConfig,
    policy_batch_size: int,
    *,
    num_choices: int = NUM_L1_UTILITY_CHOICES,
) -> Any:
    """Build a pure-JAX callback returning the controlled agent(s) utility/ordnance action mask."""
    ctrl_agent = int(cfg.controlled_agent)
    full_team = bool(cfg.control_full_team)
    use_l1_10way = num_choices == NUM_L1_UTILITY_CHOICES

    def _mask_fn(env_state: Any) -> jax.Array:
        sim_state = env_state
        for _ in range(4):
            if hasattr(sim_state, "env_state"):
                sim_state = sim_state.env_state
            elif hasattr(sim_state, "sim_state"):
                sim_state = sim_state.sim_state
            else:
                break
        mask = (
            l1_utility_action_mask(sim_state.agents, sim_state.pickups, sim_state.world)
            if use_l1_10way
            else ordnance_action_mask(sim_state.agents, sim_state.pickups, sim_state.world)
        )
        n_att = int(sim_state.agents.alive.shape[1]) // 2
        if full_team and policy_batch_size == int(sim_state.agents.alive.shape[0]) * n_att:
            return mask[:, :n_att, :].reshape((policy_batch_size, -1))
        return mask[:, ctrl_agent, :]

    return _mask_fn


def _invoke_reset(reset_fn: Any, key: PRNGKey, env_params: Any) -> tuple[Any, jax.Array]:
    return cast(tuple[Any, jax.Array], reset_fn(key, env_params))


_JIT_RESET_FN = jax.jit(_invoke_reset, static_argnums=(0,))


def _compile_map_reset_fns(
    reset_fns: Sequence[Any],
    map_specs: Sequence[MapSpec],
    *,
    pad_target: CommonMapPadTarget | None = None,
) -> list[Any]:
    """Wrap one JIT-compiled reset function per unique map signature so matching buckets share kernels."""
    compiled_by_sig: dict[tuple[Any, ...], Any] = {}
    compiled_resets: list[Any] = []
    for i, map_spec in enumerate(map_specs):
        sig = _tables_cache_signature(map_spec, pad_target=pad_target)
        compiled = compiled_by_sig.get(sig)
        if compiled is None:
            compiled = functools.partial(_JIT_RESET_FN, reset_fns[i])
            compiled_by_sig[sig] = compiled
        compiled_resets.append(compiled)
    return compiled_resets


def _compile_map_train_steps(
    env_specs: Sequence[Any],
    step_fns: Sequence[Any],
    reset_fns: Sequence[Any],
    map_specs: Sequence[MapSpec],
    *,
    rl_cfg: TrainerConfig,
    cfg: CoreTrainConfig,
    pad_target: CommonMapPadTarget | None = None,
) -> list[Any]:
    """Compile one donated PPO step per unique map signature so matching buckets share kernels."""
    compiled_by_sig: dict[tuple[Any, ...], Any] = {}
    train_steps: list[Any] = []
    for i, map_spec in enumerate(map_specs):
        sig = _tables_cache_signature(map_spec, pad_target=pad_target)
        compiled = compiled_by_sig.get(sig)
        if compiled is None:
            cat_num_choices = (
                rl_cfg.categorical_action_slices[0][1] - rl_cfg.categorical_action_slices[0][0]
                if rl_cfg.categorical_action_slices
                else 0
            )
            cat_mask_fn = (
                _make_ordnance_mask_fn(
                    cfg,
                    int(env_specs[i].batch_size),
                    num_choices=cat_num_choices,
                )
                if cat_num_choices in (NUM_ORD_KINDS, NUM_L1_UTILITY_CHOICES)
                else None
            )
            compiled = make_train_step_with_params(
                env_specs[i],
                step_fns[i],
                reset_fns[i],
                rl_cfg,
                auto_reset=False,
                use_her=cfg.use_her,
                her_strategy=cfg.her_strategy,
                categorical_mask_fn=cat_mask_fn,
            )
            compiled_by_sig[sig] = compiled
        train_steps.append(compiled)
    return train_steps


def _compile_joint_level1_train_steps(
    map_specs: Sequence[MapSpec],
    *,
    lower_policy: LoadedCorePolicy,
    rl_cfg: TrainerConfig,
    lower_rl_cfg: TrainerConfig,
    cfg: CoreTrainConfig,
    stride: int,
    resolved_npc: NpcPolicyFn | None,
    pad_target: CommonMapPadTarget | None = None,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Compile bucket-deduplicated joint L0+L1 donated PPO steps across ``map_specs``."""
    shaping = cfg.dense_shaping if cfg.use_dense_shaping else None
    compiled_by_sig: dict[tuple[Any, ...], tuple[Any, Any, Any]] = {}
    env_specs: list[Any] = []
    reset_fns: list[Any] = []
    train_steps: list[Any] = []
    for map_spec in map_specs:
        sig = _tables_cache_signature(map_spec, pad_target=pad_target)
        cached = compiled_by_sig.get(sig)
        if cached is None:
            meta_spec = _apply_pad_target_meta(map_spec, pad_target)
            cached = make_joint_level1_train_step_with_params(
                meta_spec.tables,
                meta_spec.config,
                lower_policy=lower_policy,
                rl_cfg=rl_cfg,
                lower_rl_cfg=lower_rl_cfg,
                cfg=cfg,
                stride=stride,
                rules=meta_spec.rules,
                npc_policy=resolved_npc,
                reward_shaping=shaping,
            )
            compiled_by_sig[sig] = cached
        es_i, rfn_i, step_i = cached
        env_specs.append(es_i)
        reset_fns.append(rfn_i)
        train_steps.append(step_i)
    return env_specs, reset_fns, train_steps


STAGES_WRITE_MIN_INTERVAL_S: Final[float] = 5.0


def _save_core_and_joint_lower_checkpoint(
    ckpt_dir: Path,
    train_state: Any,
    lower_policy: LoadedCorePolicy | None,
    *,
    level: CoreLevel,
    obs_dim: int,
    action_dim: int,
    config: CoreTrainConfig,
    step: int,
    prng_key: jax.Array,
    extra_meta: dict[str, Any],
    ckpt_writer: AsyncCheckpointWriter | None = None,
) -> Path:
    """Atomically save a core checkpoint, plus ``ckpt_dir / 'lower'`` with matching digest for joint runs."""
    if not isinstance(train_state, JointTrainState) or lower_policy is None:
        if ckpt_writer is not None:
            ckpt_writer.save_core_checkpoint(
                ckpt_dir,
                train_state,
                level=level,
                obs_dim=obs_dim,
                action_dim=action_dim,
                config=config,
                step=step,
                prng_key=prng_key,
                extra_meta=extra_meta,
            )
            return ckpt_dir
        return save_core_checkpoint(
            ckpt_dir,
            train_state,
            level=level,
            obs_dim=obs_dim,
            action_dim=action_dim,
            config=config,
            step=step,
            prng_key=prng_key,
            extra_meta=extra_meta,
        )

    lower_view = TrainState(
        params=train_state.lower_params,
        opt_state=train_state.lower_opt_state,
        obs_stats=lower_policy.obs_norm,
        popart_state=train_state.lower_popart_state,
        carry=train_state.carry,
        step=jnp.int32(step),
    )
    meta = lower_policy.meta
    raw_extra = meta.get("extra_meta")
    copy_host = ckpt_writer is not None
    lower_snapshot = _snapshot_core_checkpoint(
        lower_view,
        level=str(meta.get("level", "level0")),
        obs_dim=int(meta["obs_dim"]),
        action_dim=int(meta["action_dim"]),
        config=meta.get("config", {}),
        step=step,
        prng_key=prng_key,
        extra_meta=raw_extra if isinstance(raw_extra, dict) else None,
        copy_host=copy_host,
    )
    upper_snapshot = _snapshot_core_checkpoint(
        train_state,
        level=level,
        obs_dim=obs_dim,
        action_dim=action_dim,
        config=config,
        step=step,
        prng_key=prng_key,
        extra_meta=extra_meta,
        copy_host=copy_host,
    )

    def _write_joint() -> Path:
        ckpt_dir.parent.mkdir(parents=True, exist_ok=True)
        tmp_lower = ckpt_dir.parent / f".{ckpt_dir.name}.lower.tmp.{os.getpid()}.{time.time_ns()}"
        try:
            _write_core_checkpoint_snapshot(tmp_lower, lower_snapshot)
            updated_lower_digest = compute_checkpoint_digest(tmp_lower)
            base_extra = upper_snapshot.extra_meta_json if isinstance(upper_snapshot.extra_meta_json, dict) else {}
            updated_upper = upper_snapshot._replace(
                extra_meta_json={**base_extra, "lower_checkpoint_digest": updated_lower_digest}
            )
            saved_dir = _write_core_checkpoint_snapshot(ckpt_dir, updated_upper)
            tmp_lower.replace(saved_dir / "lower")
            return saved_dir
        except Exception:
            if tmp_lower.exists():
                shutil.rmtree(tmp_lower, ignore_errors=True)
            raise

    if ckpt_writer is not None:
        ckpt_writer.submit(_write_joint)
        return ckpt_dir
    return _write_joint()


_MAX_CACHED_STAGED_MAPS: Final[int] = 12
_MAX_CACHED_STAGED_BYTES: Final[int] = 2 * 1024 * 1024 * 1024


def _tree_array_nbytes(tree: Any) -> int:
    """Return total byte size of all JAX arrays in ``tree``."""
    return sum(int(x.nbytes) for x in jax.tree_util.tree_leaves(tree) if isinstance(x, jax.Array))


def _should_cache_staged_env_params(
    default_dev: Any,
    *,
    num_maps: int,
    pad_target: CommonMapPadTarget | None,
) -> bool:
    """Return True when padded per-map params should be cached on-device across rotations."""
    if pad_target is None or num_maps <= 1 or num_maps > _MAX_CACHED_STAGED_MAPS:
        return False
    return str(getattr(default_dev, "platform", "cpu")).lower() != "cpu"


class _StagedEnvParamsCache:
    """Session-scoped device cache for padded per-map env params, cleared on exit."""

    def __init__(
        self,
        default_dev: Any,
        *,
        num_maps: int,
        pad_target: CommonMapPadTarget | None,
        force_enable: bool = False,
    ) -> None:
        enabled = (
            (pad_target is not None and num_maps > 1)
            if force_enable
            else _should_cache_staged_env_params(default_dev, num_maps=num_maps, pad_target=pad_target)
        )
        self._cache: dict[tuple[int, CommonMapPadTarget | None], Any] | None = {} if enabled else None

    @property
    def enabled(self) -> bool:
        return self._cache is not None

    @property
    def entries(self) -> dict[tuple[int, CommonMapPadTarget | None], Any] | None:
        return self._cache

    def clear(self) -> None:
        """Release all cached device-resident staged env params."""
        if self._cache is not None:
            self._cache.clear()

    def __enter__(self) -> _StagedEnvParamsCache:
        return self

    def __exit__(self, *_: object) -> None:
        self.clear()


StagedEnvParamsCache = _StagedEnvParamsCache


@dataclass(slots=True)
class _CompiledTrainBundle:
    """Cached compiled per-map env/reset/step artifacts for one static compile signature."""

    compile_key: tuple[Any, ...]
    env_specs: list[Any]
    jit_reset_fns: list[Any]
    train_steps: list[Any]
    extract_state_fns: list[Any | None]
    rl_cfg: TrainerConfig
    lower_rl_cfg: TrainerConfig | None
    is_joint_l1: bool
    pad_target: CommonMapPadTarget | None
    obs_width: int
    act_width: int


def _core_session_compile_key(
    level: CoreLevel,
    map_specs: Sequence[MapSpec],
    cfg: CoreTrainConfig,
    rl_cfg: TrainerConfig,
    *,
    stride: int,
    track_pickups: bool,
    resolved_npc: NpcPolicyFn | None,
    lower_policy: LoadedCorePolicy | None,
    lower_checkpoint_digest: str | None,
    l0_policy: LoadedCorePolicy | None,
    l0_checkpoint_digest: str | None,
    is_joint_l1: bool,
    pad_target: CommonMapPadTarget | None,
) -> tuple[Any, ...]:
    """Build a hashable static compile signature covering every static env/trainer input.

    Only known non-static runtime knobs (``iterations``, non-PFSP ``seed``,
    ``checkpoint_every``, ``resume_from``, ``map_rotate_every``, ``map_cache_dir``,
    ``reload_log_std``, ``neuron_revival_*``, and raw ``obs_min_std`` which is already
    captured in resolved ``rl_cfg.obs_min_std``) are excluded so any change to static
    config, rules, table shapes/dtypes, lower policy, or NPC policy cleanly invalidates
    the cached compiled graph.
    """
    static_cfg = replace(
        cfg,
        iterations=0,
        seed=cfg.seed if cfg.use_pfsp else 0,
        checkpoint_every=0,
        resume_from=None,
        map_rotate_every=0,
        map_cache_dir=None,
        reload_log_std=None,
        obs_min_std=None,
        neuron_revival_every=0,
        neuron_revival_threshold=0.0,
    )
    map_sigs = tuple(_tables_cache_signature(spec, pad_target=pad_target) for spec in map_specs)
    map_names = tuple(spec.map_name for spec in map_specs)
    lower_sig = (
        lower_checkpoint_digest
        if lower_checkpoint_digest is not None
        else (None if lower_policy is None else id(lower_policy))
    )
    l0_sig = (
        l0_checkpoint_digest if l0_checkpoint_digest is not None else (None if l0_policy is None else id(l0_policy))
    )
    return (
        level,
        static_cfg,
        rl_cfg,
        int(stride),
        bool(track_pickups),
        resolved_npc,
        lower_sig,
        l0_sig,
        bool(is_joint_l1),
        pad_target,
        map_names,
        map_sigs,
    )


def _model_opt_signature(
    rl_cfg: TrainerConfig,
    obs_width: int,
    act_width: int,
    *,
    is_joint_l1: bool,
    lower_rl_cfg: TrainerConfig | None,
) -> tuple[Any, ...]:
    """Return a signature determining whether in-memory weights/opt_state are compatible across rebuilds."""
    return (
        int(obs_width),
        int(act_width),
        rl_cfg.hidden_dim,
        rl_cfg.value_mode,
        rl_cfg.action_dist,
        rl_cfg.use_bf16,
        rl_cfg.use_obs_norm,
        rl_cfg.binary_action_indices,
        rl_cfg.categorical_action_slices,
        rl_cfg.enemy_set_k,
        rl_cfg.enemy_slot_dim,
        rl_cfg.enemy_set_start,
        rl_cfg.use_enemy_qk_norm_gate,
        rl_cfg.use_encoder_rmsnorm_silu,
        rl_cfg.optimizer_mode,
        rl_cfg.mup_base_width,
        bool(is_joint_l1),
        None
        if lower_rl_cfg is None
        else (
            lower_rl_cfg.hidden_dim,
            lower_rl_cfg.value_mode,
            lower_rl_cfg.action_dist,
            lower_rl_cfg.use_bf16,
            lower_rl_cfg.optimizer_mode,
            lower_rl_cfg.mup_base_width,
        ),
    )


@dataclass(slots=True)
class CoreTrainSession:
    """Cross-pass compiled training session for multi-pass L0/L1/L2 runs.

    Caches compiled per-map ``train_steps`` and ``jit_reset_fns`` keyed by
    :func:`_core_session_compile_key`, and carries live ``train_state``, ``map_carries``,
    ``loop_key``, and ``step`` in memory across passes to avoid re-tracing, XLA cache
    reloads, per-map carry resets, and redundant disk checkpoint reloads.
    """

    preserve_map_carries: bool = True
    _bundle: _CompiledTrainBundle | None = None
    _train_state: Any | None = None
    _map_carries: list[RolloutCarry | None] | None = None
    _init_map_carry_fn: Callable[[int, Any], RolloutCarry] | None = None
    _loop_key: Any | None = None
    _step: int = 0
    _obs_min_std: ObsMinStd | None = None
    _lower_policy: LoadedCorePolicy | None = None
    _last_checkpoint_path: Path | None = None
    _model_opt_sig: tuple[Any, ...] | None = None
    compile_count: int = 0
    reuse_count: int = 0
    carry_reuse_count: int = 0

    @property
    def has_live_state(self) -> bool:
        """Return True when an in-memory ``train_state`` from a completed pass is available."""
        return self._train_state is not None and self._loop_key is not None

    def matches_resume_path(self, resume_from: Path | None) -> bool:
        """Return True when ``resume_from`` is ``None`` or points to the previous pass's checkpoint."""
        if resume_from is None:
            return True
        if self._last_checkpoint_path is None:
            return False
        return Path(resume_from).expanduser().resolve() == self._last_checkpoint_path.expanduser().resolve()

    def _take_live_state(
        self,
    ) -> tuple[Any, list[RolloutCarry | None] | None, Callable[[int, Any], RolloutCarry] | None, Any, int]:
        """Detach and return the carried live state so donated updates never leave stale references."""
        state = self._train_state
        carries = self._map_carries
        init_fn = self._init_map_carry_fn
        key = self._loop_key
        step = self._step
        self._train_state = None
        self._map_carries = None
        self._init_map_carry_fn = None
        self._loop_key = None
        return state, carries, init_fn, key, step

    def _store_live_state(
        self,
        *,
        train_state: Any,
        map_carries: list[RolloutCarry | None] | None,
        init_map_carry_fn: Callable[[int, Any], RolloutCarry] | None,
        loop_key: Any,
        step: int,
        obs_min_std: ObsMinStd,
        lower_policy: LoadedCorePolicy | None,
        last_checkpoint_path: Path | None,
        model_opt_sig: tuple[Any, ...],
    ) -> None:
        """Record end-of-pass live state for zero-reload handoff into the next pass."""
        self._train_state = train_state
        self._map_carries = map_carries
        self._init_map_carry_fn = init_map_carry_fn
        self._loop_key = loop_key
        self._step = int(step)
        self._obs_min_std = obs_min_std
        self._lower_policy = lower_policy
        self._last_checkpoint_path = last_checkpoint_path
        self._model_opt_sig = model_opt_sig

    def build_in_memory_policy(self, checkpoint_dir: Path) -> LoadedCorePolicy | None:
        """Build a standalone :class:`LoadedCorePolicy` from live in-memory weights + ``meta.json``.

        Clones weight/stat leaves so subsequent donated PPO updates cannot invalidate the
        returned policy bundle (e.g. during exams or background replay exports).
        """
        if self._train_state is None or not (Path(checkpoint_dir) / META_NAME).is_file():
            return None
        params = getattr(self._train_state, "params", None)
        obs_stats = getattr(self._train_state, "obs_stats", None)
        popart_state = getattr(self._train_state, "popart_state", None)
        if params is None or obs_stats is None or popart_state is None:
            return None
        meta = _read_checkpoint_meta(Path(checkpoint_dir))
        cloned_params = _clone_tree(params)
        cloned_obs_norm = _clone_tree(obs_stats)
        cloned_popart = _clone_tree(popart_state)
        return LoadedCorePolicy(
            params=cloned_params,
            obs_norm=cloned_obs_norm,
            popart_state=cloned_popart,
            meta=meta,
            act_fn=_make_policy_act_fn(cloned_params, cloned_obs_norm, meta),
        )

    def build_in_memory_lower_policy(self, lower_checkpoint_dir: Path) -> LoadedCorePolicy | None:
        """Build a standalone lower :class:`LoadedCorePolicy` from a live :class:`JointTrainState`."""
        if (
            not isinstance(self._train_state, JointTrainState)
            or self._lower_policy is None
            or not (Path(lower_checkpoint_dir) / META_NAME).is_file()
        ):
            return None
        meta = _read_checkpoint_meta(Path(lower_checkpoint_dir))
        cloned_params = _clone_tree(self._train_state.lower_params)
        cloned_obs_norm = _clone_tree(self._lower_policy.obs_norm)
        cloned_popart = _clone_tree(self._train_state.lower_popart_state)
        return LoadedCorePolicy(
            params=cloned_params,
            obs_norm=cloned_obs_norm,
            popart_state=cloned_popart,
            meta=meta,
            act_fn=_make_policy_act_fn(cloned_params, cloned_obs_norm, meta),
        )

    def clear(self) -> None:
        """Release all cached compiled callables and live device buffers."""
        self._bundle = None
        self._train_state = None
        self._map_carries = None
        self._init_map_carry_fn = None
        self._loop_key = None
        self._step = 0
        self._obs_min_std = None
        self._lower_policy = None
        self._last_checkpoint_path = None
        self._model_opt_sig = None

    def __enter__(self) -> CoreTrainSession:
        return self

    def __exit__(self, *_: object) -> None:
        self.clear()


def _refresh_cached_env_params(
    cached: Any,
    raw_env_params: Any,
    default_dev: Any,
) -> Any:
    """Refresh mutable overrides (such as ``nav_progress_scale`` and ``stage``) on a cached staged params PyTree."""
    if isinstance(cached, SimStaticTables) and isinstance(raw_env_params, SimStaticTables):
        raw_nav = raw_env_params.nav_progress_scale
        if raw_nav is not cached.nav_progress_scale:
            new_nav = None if raw_nav is None else jax.device_put(raw_nav, default_dev)
            return cached._replace(nav_progress_scale=new_nav)
        return cached
    result = cached
    if (
        hasattr(result, "tables")
        and isinstance(result.tables, SimStaticTables)
        and hasattr(raw_env_params, "tables")
        and isinstance(raw_env_params.tables, SimStaticTables)
    ):
        raw_nav = raw_env_params.tables.nav_progress_scale
        if raw_nav is not result.tables.nav_progress_scale:
            new_nav = None if raw_nav is None else jax.device_put(raw_nav, default_dev)
            result = result._replace(tables=result.tables._replace(nav_progress_scale=new_nav))
    if hasattr(result, "stage") and hasattr(raw_env_params, "stage") and raw_env_params.stage is not result.stage:
        new_stage = None if raw_env_params.stage is None else jax.device_put(raw_env_params.stage, default_dev)
        result = result._replace(stage=new_stage)
    return result


def _stage_active_env_params(
    map_specs: Sequence[MapSpec],
    env_params_list: Sequence[Any] | None,
    *,
    map_idx: int,
    prev_map_idx: int | None,
    map_rotate_every: int,
    default_dev: Any,
    pad_target: CommonMapPadTarget | None = None,
    staged_cache: dict[tuple[int, CommonMapPadTarget | None], Any] | None = None,
    max_cache_bytes: int = _MAX_CACHED_STAGED_BYTES,
) -> Any:
    """Release the previous map's resident tables (if any) and place the active map's params on ``default_dev``.

    When ``staged_cache`` is provided alongside ``pad_target``, padded device-resident params are
    lazily cached per ``(map_idx, pad_target)`` (bounded by ``max_cache_bytes``) so subsequent
    rotations back to a visited map are an instant pointer swap with zero CPU re-padding or H2D
    transfer. Mutable scalar overrides such as ``nav_progress_scale`` are refreshed on cache hit.
    """
    raw_env_params = map_specs[map_idx].tables if env_params_list is None else env_params_list[map_idx]
    cache_key = (map_idx, pad_target)
    if staged_cache is not None and pad_target is not None:
        cached = staged_cache.get(cache_key)
        if cached is not None:
            return _refresh_cached_env_params(cached, raw_env_params, default_dev)
    if map_rotate_every > 0 and prev_map_idx is not None and pad_target is None:
        prev_spec = map_specs[prev_map_idx]
        next_caps = map_specs[map_idx].config.caps
        if prev_spec.config.caps != next_caps:
            release_map_spec(prev_spec, next_caps, run_gc=True)
    if pad_target is not None:
        if isinstance(raw_env_params, SimStaticTables):
            staged: Any = pad_sim_static_tables(raw_env_params, pad_target, device=default_dev)
        elif hasattr(raw_env_params, "tables") and isinstance(raw_env_params.tables, SimStaticTables):
            padded_tables = pad_sim_static_tables(raw_env_params.tables, pad_target, device=default_dev)
            staged = jax.device_put(raw_env_params._replace(tables=padded_tables), default_dev)
            del padded_tables
        else:
            staged = jax.device_put(raw_env_params, default_dev)
        if staged_cache is not None:
            entry_bytes = _tree_array_nbytes(staged)
            current_bytes = sum(_tree_array_nbytes(v) for v in staged_cache.values())
            if current_bytes + entry_bytes <= max_cache_bytes:
                staged_cache[cache_key] = staged
        return staged
    return jax.device_put(raw_env_params, default_dev)


def _maybe_revive_dormant_neurons(
    train_state: Any,
    row: dict[str, float],
    *,
    level: CoreLevel,
    cfg: CoreTrainConfig,
    step_idx: int,
) -> Any:
    """Run exact function-preserving encoder neuron revival on configured step intervals."""
    if cfg.neuron_revival_every <= 0 or step_idx % cfg.neuron_revival_every != 0:
        return train_state
    has_enemy_attn = getattr(train_state.params, "enemy_attn", None) is not None and level != "level2"
    l1_act, l2_act = measure_encoder_activity(
        train_state.params,
        train_state.obs_stats,
        train_state.carry.obs,
        use_obs_norm=cfg.use_obs_norm,
        obs_clip=cfg.obs_clip,
        obs_min_std=cfg.obs_min_std if cfg.obs_min_std is not None else 0.0,
        enemy_set_k=ENEMY_SET_K if has_enemy_attn else 0,
        enemy_slot_dim=ENEMY_SLOT_DIM if has_enemy_attn else 0,
        enemy_set_start=enemy_set_obs_start(cfg.num_rays) if has_enemy_attn else None,
    )
    new_params, new_opt_state, revival_stats = revive_dormant_encoder_neurons(
        train_state.params,
        train_state.opt_state,
        l1_act,
        l2_act,
        dormant_threshold=cfg.neuron_revival_threshold,
    )
    row["revival_dormant_l1"] = float(revival_stats["dormant_l1"])
    row["revival_revived_l1"] = float(revival_stats["revived_l1"])
    if revival_stats["revived_l1"] > 0:
        return train_state._replace(
            params=_clone_tree(new_params),
            opt_state=_clone_tree(new_opt_state),
        )
    return train_state


class _PendingStepMetrics(NamedTuple):
    """Deferred device metrics for 1-step host-readback pipelining without GPU bubbles."""

    step_idx: int
    map_idx: int
    raw_metrics: dict[str, jax.Array]
    pickup_totals: tuple[jax.Array, jax.Array] | None
    pfsp_totals: tuple[jax.Array, jax.Array] | None
    revival_stats: dict[str, float] | None


def _collect_step_scalar_totals(
    env_state: Any,
    *,
    track_pickups: bool,
    has_league: bool,
) -> tuple[tuple[jax.Array, jax.Array] | None, tuple[jax.Array, jax.Array] | None]:
    """Compute non-donated device scalar reductions for pickup/PFSP counters before the next step."""
    pickup_totals: tuple[jax.Array, jax.Array] | None = None
    if track_pickups:
        pickup_carry = cast(_PickupMetricsCarry, env_state)
        pickup_totals = (jnp.sum(pickup_carry.ordered), jnp.sum(pickup_carry.completed))
    pfsp_totals: tuple[jax.Array, jax.Array] | None = None
    if has_league:
        pfsp_after = _unwrap_pfsp_carry(env_state)
        pfsp_totals = (jnp.sum(pfsp_after.wins), jnp.sum(pfsp_after.episodes))
    return pickup_totals, pfsp_totals


def _flush_pending_step_metrics(
    item: _PendingStepMetrics,
    *,
    train_state: Any,
    num_maps: int,
    track_pickups: bool,
    prev_ordered: list[float],
    prev_completed: list[float],
    league: _PfspLeagueState | None,
    heartbeat: Heartbeat | None,
    run_dir: Path,
    level: CoreLevel,
    metrics_file: Any,
    last_stages_write_ts: list[float] | None = None,
    force_stages_write: bool = False,
    stages_write_interval_s: float = STAGES_WRITE_MIN_INTERVAL_S,
) -> dict[str, float]:
    """Transfer one step's batched metrics to host in a single ``jax.device_get`` and log them."""
    host_metrics, host_pickups, host_pfsp = jax.device_get((item.raw_metrics, item.pickup_totals, item.pfsp_totals))
    row: dict[str, float] = {k: float(v) for k, v in host_metrics.items()}
    row["step"] = float(item.step_idx)
    if num_maps > 1:
        row["map_idx"] = float(item.map_idx)
    if track_pickups and host_pickups is not None:
        _record_pickup_metrics(
            row,
            None,
            prev_ordered=prev_ordered,
            prev_completed=prev_completed,
            map_idx=item.map_idx,
            precomputed_totals=(float(host_pickups[0]), float(host_pickups[1])),
        )
    if league is not None and host_pfsp is not None:
        league.record_and_snapshot(
            row,
            train_state,
            item.step_idx,
            map_idx=item.map_idx,
            precomputed_totals=(float(host_pfsp[0]), float(host_pfsp[1])),
        )
    if item.revival_stats is not None:
        row.update(item.revival_stats)
    if heartbeat is not None:
        heartbeat.update(phase="training", step=item.step_idx)
    now = time.monotonic()
    should_write_stages = (
        force_stages_write or last_stages_write_ts is None or (now - last_stages_write_ts[0]) >= stages_write_interval_s
    )
    if should_write_stages:
        _write_stages_status(run_dir, level, "training", item.step_idx)
        if last_stages_write_ts is not None:
            last_stages_write_ts[0] = now
    metrics_file.write(json.dumps(row, sort_keys=True) + "\n")
    return row


def _dispatch_train_step(
    train_step: Any,
    step_key: PRNGKey,
    train_state: Any,
    active_env_params: Any,
    *,
    dyn_ppo_hparams: Any | None,
    step_idx: int,
) -> tuple[Any, dict[str, jax.Array]]:
    """Invoke a compiled PPO step with optional static or per-step dynamic hyperparameters."""
    if dyn_ppo_hparams is None:
        return cast(tuple[Any, dict[str, jax.Array]], train_step(step_key, train_state, active_env_params))
    step_hparams = dyn_ppo_hparams(step_idx) if callable(dyn_ppo_hparams) else dyn_ppo_hparams
    return cast(tuple[Any, dict[str, jax.Array]], train_step(step_key, train_state, active_env_params, step_hparams))


def _run_training_loop(
    train_state: Any,
    train_steps: Sequence[Any],
    map_specs: Sequence[MapSpec],
    map_carries: list[RolloutCarry | None] | None,
    *,
    level: CoreLevel,
    cfg: CoreTrainConfig,
    start_step: int,
    end_step: int,
    loop_key: PRNGKey,
    metrics_path: Path,
    checkpoints_dir: Path,
    obs_width: int,
    act_width: int,
    ckpt_extra_meta: dict[str, Any],
    track_pickups: bool,
    heartbeat: Heartbeat | None = None,
    lower_policy: LoadedCorePolicy | None = None,
    env_params_list: Sequence[Any] | None = None,
    dyn_ppo_hparams: Any | None = None,
    pad_target: CommonMapPadTarget | None = None,
    init_map_carry_fn: Callable[[int, Any], RolloutCarry] | None = None,
    staged_cache: _StagedEnvParamsCache | None = None,
) -> tuple[Any, PRNGKey, dict[str, float]]:
    """Run the rotating single- or multi-map PPO loop, logging metrics and saving periodic checkpoints.

    Overlaps host metric readback, JSONL logging, and status updates for step ``t - 1`` with
    asynchronous GPU execution of step ``t`` via a single batched ``jax.device_get`` per step.
    """
    run_dir = metrics_path.parent
    num_maps = len(train_steps)
    league = _PfspLeagueState.create(cfg, num_maps=num_maps) if cfg.use_pfsp else None
    final_metrics: dict[str, float] = {}
    prev_ordered = [0.0] * num_maps
    prev_completed = [0.0] * num_maps
    metrics_mode = "a" if (cfg.resume_from is not None and metrics_path.is_file()) else "w"
    prev_map_idx: int | None = None
    default_dev = jax.devices()[0]
    active_env_params: Any = None
    pending: _PendingStepMetrics | None = None
    last_stages_write_ts = [float("-inf")]
    first_step = start_step + 1

    cache_ctx: contextlib.AbstractContextManager[_StagedEnvParamsCache] = (
        contextlib.nullcontext(staged_cache)
        if staged_cache is not None
        else _StagedEnvParamsCache(default_dev, num_maps=num_maps, pad_target=pad_target)
    )

    with (
        metrics_path.open(metrics_mode, encoding="utf-8") as mf,
        AsyncCheckpointWriter() as ckpt_writer,
        cache_ctx as staged_env_cache,
    ):

        def _flush(item: _PendingStepMetrics, *, force_stages_write: bool = False) -> dict[str, float]:
            must_write_stages = force_stages_write or item.step_idx in (1, first_step, end_step)
            return _flush_pending_step_metrics(
                item,
                train_state=train_state,
                num_maps=num_maps,
                track_pickups=track_pickups,
                prev_ordered=prev_ordered,
                prev_completed=prev_completed,
                league=league,
                heartbeat=heartbeat,
                run_dir=run_dir,
                level=level,
                metrics_file=mf,
                last_stages_write_ts=last_stages_write_ts,
                force_stages_write=must_write_stages,
            )

        for step_idx in range(start_step + 1, end_step + 1):
            loop_key, step_key, aux_key = jax.random.split(loop_key, 3)
            map_idx = _select_map_idx(step_idx, num_maps, cfg.map_rotate_every)
            if map_idx != prev_map_idx:
                if pending is not None and pad_target is not None and not staged_env_cache.enabled:
                    final_metrics, pending = _flush(pending), None
                active_env_params = None
                active_env_params = _stage_active_env_params(
                    map_specs,
                    env_params_list,
                    map_idx=map_idx,
                    prev_map_idx=prev_map_idx,
                    map_rotate_every=cfg.map_rotate_every,
                    default_dev=default_dev,
                    pad_target=pad_target,
                    staged_cache=staged_env_cache.entries,
                )
                prev_map_idx = map_idx
            if map_carries is not None:
                train_state = train_state._replace(
                    carry=_resolve_map_carry(map_carries, map_idx, active_env_params, init_map_carry_fn)
                )
            if league is not None:
                if pending is not None:
                    final_metrics, pending = _flush(pending), None
                train_state = league.inject_opponent(aux_key, train_state)
            train_state, raw_metrics = _dispatch_train_step(
                train_steps[map_idx],
                step_key,
                train_state,
                active_env_params,
                dyn_ppo_hparams=dyn_ppo_hparams,
                step_idx=step_idx,
            )
            if map_carries is not None:
                map_carries[map_idx] = train_state.carry

            pickup_totals, pfsp_totals = _collect_step_scalar_totals(
                train_state.carry.env_state,
                track_pickups=track_pickups,
                has_league=league is not None,
            )
            if pending is not None:
                final_metrics, pending = _flush(pending), None

            revival_row: dict[str, float] = {}
            train_state = _maybe_revive_dormant_neurons(
                train_state,
                revival_row,
                level=level,
                cfg=cfg,
                step_idx=step_idx,
            )
            cur_pending = _PendingStepMetrics(
                step_idx=step_idx,
                map_idx=map_idx,
                raw_metrics=raw_metrics,
                pickup_totals=pickup_totals,
                pfsp_totals=pfsp_totals,
                revival_stats=revival_row or None,
            )
            is_ckpt_step = cfg.checkpoint_every > 0 and step_idx % cfg.checkpoint_every == 0
            if league is not None or is_ckpt_step:
                final_metrics = _flush(cur_pending, force_stages_write=is_ckpt_step)
                if is_ckpt_step:
                    _save_core_and_joint_lower_checkpoint(
                        checkpoints_dir / f"step_{step_idx:06d}",
                        train_state,
                        lower_policy,
                        level=level,
                        obs_dim=obs_width,
                        action_dim=act_width,
                        config=cfg,
                        step=step_idx,
                        prng_key=loop_key,
                        extra_meta=ckpt_extra_meta,
                        ckpt_writer=ckpt_writer,
                    )
            else:
                pending = cur_pending

        if pending is not None:
            final_metrics = _flush(pending, force_stages_write=True)
    return train_state, loop_key, final_metrics


def _set_stage_phase(
    beat: Heartbeat,
    run_dir: Path,
    level: CoreLevel,
    phase: str,
    step: int,
    *,
    state: str = "training",
) -> None:
    """Synchronize heartbeat phase/step and atomic ``stages.json`` status."""
    beat.update(phase=phase, step=step)
    beat.set_phase(level, phase, step)
    _write_stages_status(run_dir, level, state, step)
