"""Joint Level-0 + Level-1 hierarchical rollout and KL-anchored PPO co-adaptation.

When ``unfreeze_lower_lr_scale > 0.0`` during Level-1 training, both the Level-1 directive
policy and the Level-0 motor/combat policy are updated jointly inside a single donated
``jax.jit`` step:

- Level-0 samples stochastically from its live ``lower_params`` at every 0.1 s tick,
  recording per-tick transitions grouped by L1 stride (storing only one GRU initial hidden
  state per stride chunk to keep rollout VRAM bounded).
- Level-0 receives the per-bot sim tick reward plus a no-enemy-visible ``watch_yaw``
  alignment reward and extreme-pitch penalty so it learns to face L1's ``watch_yaw``
  without interfering with visible-enemy aiming.
- Level-0 is updated via chunked recurrent PPO with an analytical KL anchor
  ``lower_kl_coef * KL(pi_lower || pi_ref)`` to the frozen starting L0 weights so stance,
  movement, and look-direction adapt without catastrophic forgetting of combat aim.

This module performs no JAX array allocation at import time and contains zero nested
``jax.jit`` calls.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp
import optax

from mapgen.sim.core._movement_constants import wrap_yaw
from mapgen.sim.core.adapters import (
    ACTION_LAYOUT_VERSION,
    DEFAULT_DENSE_SHAPING,
    DenseRewardShaping,
    NpcPolicyFn,
    ThrowPolicyFn,
    _finalize_step_info,
    _resolve_tick_action,
    _select_lane_mask,
    _validate_controlled_agent,
    compute_dense_step_shaping_per_agent,
    decode_flat_action_for_layout,
    decode_per_agent_flat_actions_for_layout,
    slice_flat_action_for_layout,
)
from mapgen.sim.core.adapters_actions import MAX_YAW_DELTA_DEG
from mapgen.sim.core.checkpoint import (
    LoadedCorePolicy,
    action_dist_from_meta,
    binary_action_indices_from_meta,
    categorical_action_slices_from_meta,
    encoder_rmsnorm_silu_from_meta,
    enemy_qk_norm_gate_from_meta,
    enemy_set_spec_from_meta,
    enemy_ste_top1_from_meta,
    mup_base_width_from_meta,
    scale_enemy_slot_features_from_meta,
)
from mapgen.sim.core.explosives import (
    NUM_L1_UTILITY_CHOICES,
    NUM_ORD_KINDS,
    ORD_DETONATE_C4,
    ORD_NONE,
    l1_utility_action_mask,
    latch_ordered_utility_kind,
    ordnance_action_mask,
)
from mapgen.sim.core.hierarchy_directives import (
    _DIRECTIVE_MOVE_DELTA_CLIP,
    _NO_VIS_EXTREME_PITCH_PENALTY,
    _NO_VIS_PITCH_LIMIT_DEG,
    _NO_VIS_SPIN_PENALTY,
    _NO_VIS_TRANSIT_CROUCH_PENALTY,
    _NO_VIS_TRANSIT_DIST_U,
    L1_ACTION_DIM,
    L1_DIRECTIVE_DIM,
    HierarchicalEnvState,
    L1Directive,
    _directive_utility_obedience_term,
    _HierStrideCarry,
    _l2_order_progress_reward,
    _order_route_progress,
    _resolve_target_area_xy,
    _slice_and_resolve_team_directive,
    decode_l1_directive,
    detect_deployed_ordnance_kind,
    l1_order_obs_dim,
    project_l1_directive_obs,
    project_l1_directive_obs_agent,
    project_l1_directive_obs_xy_yaw,
)
from mapgen.sim.core.hierarchy_frozen import (
    _align_lower_obs,
    can_use_l0_only_obs,
    policy_action_layout_version,
    policy_hidden_dim,
    policy_obs_layout_version,
    validate_lower_policy_obs_dim,
)
from mapgen.sim.core.hierarchy_l1 import (
    _build_l1_reset_state_and_obs,
    _compute_hier_step_reward,
    _finalize_hier_team_step_out,
    _finalize_l1_stride_obs,
    _init_hier_stride_carry,
    _init_hier_team_stride_carry,
    _single_agent_scripted_mask,
    _update_hier_stride_carry,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.scripted_policy import npc_scripted_lane_mask
from mapgen.sim.core.state import STANCE_STAND, TEAM_NONE, SimConfig, SimState, SimStaticTables
from mapgen.sim.core.step import (
    OBS_LAYOUT_VERSION,
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    build_obs_agents,
    build_obs_single,
    l0_obs_dim,
    obs_dim,
)
from mapgen.sim.core.step import sim_step as sim_step_fn
from mapgen.sim.core.train_runner_config import CoreTrainConfig
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    ResetFn,
    RolloutCarry,
    StepFn,
    StepOut,
    make_step_out,
    rollout_scan,
)
from mapgen.sim.rl_norm import (
    PopArtState,
    RunningStats,
    obs_min_std_from_meta,
    popart_normalize,
    popart_update,
    twohot_encode,
    update_running_stats,
)
from mapgen.sim.rl_ppo import PPOHyperParams, cast_bf16, cast_fp32, compute_gae, make_donated_update
from mapgen.sim.rl_trainer_core import (
    ActionDistMode,
    ActorCriticParams,
    PolicyBundle,
    RecurrentActorCritic,
    TrainerConfig,
    TrainState,
    ValueMode,
    _clone_distinct_buffers,
    _explained_variance,
    _make_optimizer,
    _masked_mean,
    _masked_var,
    _prepare_rollout_chunks,
    _reset_recurrent_state,
    _resolve_chunk_len,
    _run_ppo_epochs,
    cast_params_for_bf16_forward,
)

# Target max L0 transitions per minibatch when auto-selecting lower_num_minibatches.
_LOWER_TARGET_TOKENS_PER_MB: Final[int] = 32_768

type LowerLossAux = tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]
type LowerEpochCarry = tuple[PRNGKey, ActorCriticParams, optax.OptState, jax.Array, jax.Array, LowerLossAux]


class JointTrainState(NamedTuple):
    """On-device trainer state carrying both L1 (upper) and unfrozen L0 (lower) PPO states."""

    params: ActorCriticParams
    opt_state: optax.OptState
    obs_stats: RunningStats
    popart_state: PopArtState
    carry: RolloutCarry
    step: jax.Array
    lower_params: ActorCriticParams
    lower_opt_state: optax.OptState
    lower_popart_state: PopArtState


class _JointEnvParams(NamedTuple):
    """Dynamic environment parameters threaded into joint L1+L0 rollout steps."""

    tables: SimStaticTables
    lower_params: ActorCriticParams
    lower_popart_state: PopArtState


class _LowerTickSample(NamedTuple):
    """Per-tick L0 transition emitted by the inner decision-stride scan."""

    obs: jax.Array  # [policy_batch, lower_obs_dim] normalized (bf16 if use_bf16 else fp32)
    action: jax.Array  # [policy_batch, lower_action_dim] fp32
    raw_action: jax.Array  # [policy_batch, lower_action_dim] fp32
    log_prob: jax.Array  # [policy_batch] fp32
    value: jax.Array  # [policy_batch] fp32
    reward: jax.Array  # [policy_batch] fp32
    terminated: jax.Array  # [policy_batch] bool
    truncated: jax.Array  # [policy_batch] bool
    prev_done: jax.Array  # [policy_batch] bool
    valid_mask: jax.Array  # [policy_batch] bool
    ord_mask: jax.Array  # [policy_batch, NUM_ORD_KINDS] bool


class _LowerChunkBatch(NamedTuple):
    """Stride-chunked L0 rollout batch for shuffled minibatch recurrent PPO."""

    obs: jax.Array  # [stride, num_chunks, lower_obs_dim]
    action: jax.Array  # [stride, num_chunks, lower_action_dim]
    raw_action: jax.Array  # [stride, num_chunks, lower_action_dim]
    old_log_prob: jax.Array  # [stride, num_chunks]
    old_value: jax.Array  # [stride, num_chunks]
    advantage: jax.Array  # [stride, num_chunks]
    returns: jax.Array  # [stride, num_chunks]
    prev_done: jax.Array  # [stride, num_chunks]
    valid_mask: jax.Array  # [stride, num_chunks]
    ord_mask: jax.Array  # [stride, num_chunks, NUM_ORD_KINDS]
    hidden_init: jax.Array  # [num_chunks, lower_h_dim]


def build_lower_trainer_config(
    lower_policy: LoadedCorePolicy,
    cfg: CoreTrainConfig,
    *,
    stride: int,
) -> TrainerConfig:
    """Construct the :class:`TrainerConfig` matching ``lower_policy`` for joint L0 fine-tuning."""
    meta = lower_policy.meta
    meta_cfg = meta.get("config", {}) if isinstance(meta.get("config"), dict) else {}
    hidden_dim = int(lower_policy.params.enc_b1.shape[0])
    v_out_dim = int(lower_policy.params.v_b.shape[0])
    raw_vmode = str(meta_cfg.get("value_mode", "symlog" if v_out_dim > 1 else "popart"))
    value_mode: ValueMode = "symlog" if (raw_vmode == "symlog" or v_out_dim > 1) else "popart"

    raw_dist = action_dist_from_meta(meta)
    action_dist: ActionDistMode = (
        "hybrid_bernoulli" if raw_dist == "hybrid_bernoulli" else ("beta" if raw_dist == "beta" else "tanh_gaussian")
    )
    binary_indices = binary_action_indices_from_meta(meta)
    cat_slices = categorical_action_slices_from_meta(meta)
    obs_min_std = obs_min_std_from_meta(meta)
    enemy_set_k, enemy_slot_dim, enemy_set_start = enemy_set_spec_from_meta(meta)
    use_enemy_qk_norm_gate = enemy_qk_norm_gate_from_meta(meta)
    use_enemy_ste_top1 = enemy_ste_top1_from_meta(meta)
    scale_enemy_slot_features = scale_enemy_slot_features_from_meta(meta)
    use_encoder_rmsnorm_silu = encoder_rmsnorm_silu_from_meta(meta)
    mup_base_width = mup_base_width_from_meta(meta)

    return TrainerConfig(
        horizon=max(1, int(stride)),
        hidden_dim=hidden_dim,
        value_mode=value_mode,
        action_dist=action_dist,
        use_bf16=cfg.use_bf16,
        num_minibatches=max(1, cfg.num_minibatches),
        num_epochs=cfg.num_epochs,
        target_kl=cfg.target_kl,
        clip_eps=cfg.clip_eps,
        vf_clip_eps=cfg.vf_clip_eps,
        vf_coef=cfg.vf_coef,
        ent_coef=cfg.lower_ent_coef,
        gamma=cfg.gamma,
        gae_lambda=cfg.gae_lambda,
        max_grad_norm=cfg.max_grad_norm,
        learning_rate=float(cfg.learning_rate) * float(cfg.unfreeze_lower_lr_scale),
        use_obs_norm=bool(meta_cfg.get("use_obs_norm", True)),
        popart_beta=cfg.popart_beta,
        twohot_bins=int(meta_cfg.get("twohot_bins", v_out_dim if v_out_dim > 1 else 255)),
        twohot_low=float(meta_cfg.get("twohot_low", -20.0)),
        twohot_high=float(meta_cfg.get("twohot_high", 20.0)),
        obs_clip=float(meta_cfg.get("obs_clip", cfg.obs_clip)),
        obs_min_std=obs_min_std,
        log_std_min=float(meta_cfg.get("log_std_min", -5.0)),
        log_std_max=float(meta_cfg.get("log_std_max", 0.5)),
        binary_action_indices=binary_indices,
        categorical_action_slices=cat_slices,
        action_mean_hinge_coef=cfg.action_mean_hinge_coef,
        action_mean_hinge_limit=cfg.action_mean_hinge_limit,
        enemy_set_k=enemy_set_k,
        enemy_slot_dim=enemy_slot_dim,
        enemy_set_start=enemy_set_start,
        use_enemy_qk_norm_gate=use_enemy_qk_norm_gate,
        use_enemy_ste_top1=use_enemy_ste_top1,
        scale_enemy_slot_features=scale_enemy_slot_features,
        use_encoder_rmsnorm_silu=use_encoder_rmsnorm_silu,
        mup_base_width=mup_base_width,
    )


def build_lower_actor_critic(
    lower_policy: LoadedCorePolicy,
    lower_rl_cfg: TrainerConfig,
    *,
    policy_batch: int,
) -> RecurrentActorCritic:
    """Build the :class:`RecurrentActorCritic` matching ``lower_policy`` dimensions."""
    lower_obs_dim = int(lower_policy.meta["obs_dim"])
    lower_act_dim = int(lower_policy.meta["action_dim"])
    lower_spec = EnvSpec(
        obs_spec=ArraySpec(shape=(lower_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(lower_act_dim,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=policy_batch,
        num_agents=1,
        max_episode_steps=1,
    )
    return RecurrentActorCritic.from_spec(lower_spec, lower_rl_cfg)


def init_joint_train_state(
    base_state: TrainState,
    lower_policy: LoadedCorePolicy,
    lower_rl_cfg: TrainerConfig,
) -> JointTrainState:
    """Wrap an initialized L1 :class:`TrainState` with live L0 parameters and optimizer state."""
    lower_params = _clone_distinct_buffers(lower_policy.params)
    lower_opt_state = _make_optimizer(lower_rl_cfg).init(cast(optax.Params, lower_params))
    lower_popart = _clone_distinct_buffers(lower_policy.popart_state)
    return _clone_distinct_buffers(
        JointTrainState(
            params=base_state.params,
            opt_state=base_state.opt_state,
            obs_stats=base_state.obs_stats,
            popart_state=base_state.popart_state,
            carry=base_state.carry,
            step=base_state.step,
            lower_params=lower_params,
            lower_opt_state=lower_opt_state,
            lower_popart_state=lower_popart,
        )
    )


def resolve_lower_num_minibatches(
    num_chunks: int,
    chunk_len: int,
    base_minibatches: int,
    requested: int | None = None,
    *,
    target_tokens_per_mb: int = _LOWER_TARGET_TOKENS_PER_MB,
) -> int:
    """Pick a minibatch count dividing ``num_chunks`` while bounding tokens per minibatch."""
    if num_chunks < 1:
        raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")
    if requested is not None:
        if requested < 1 or num_chunks % requested != 0:
            raise ValueError(f"lower_num_minibatches ({requested}) must divide num_chunks ({num_chunks})")
        return requested
    min_mb = max(1, base_minibatches, math.ceil((num_chunks * chunk_len) / max(1, target_tokens_per_mb)))
    if min_mb >= num_chunks:
        return num_chunks
    for candidate in range(min_mb, num_chunks + 1):
        if num_chunks % candidate == 0:
            return candidate
    return num_chunks


def _lower_directive_move_and_utility_shaping(
    prev_state: SimState,
    next_state: SimState,
    directive: L1Directive,
    *,
    directive_move_reward: float,
    directive_utility_reward: float,
    n_att: int | None,
    controlled_agent: int,
    tables: SimStaticTables | None = None,
    already_fulfilled: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-agent smooth route progress and typed utility obedience for unfrozen L0."""
    prev_ag, next_ag = prev_state.agents, next_state.agents
    sl: slice | int = slice(None, n_att) if n_att is not None else controlled_agent
    has_dir = directive.has_directive[:, sl]
    target_xy = directive.target_xy[:, sl, :].astype(jnp.float32)
    prev_xy = prev_ag.pos[:, sl, :2].astype(jnp.float32)
    next_xy = next_ag.pos[:, sl, :2].astype(jnp.float32)
    zero = jnp.zeros(has_dir.shape, dtype=jnp.float32)
    if directive_move_reward > 0.0:
        dist_delta, _, _ = _order_route_progress(
            prev_xy,
            next_xy,
            prev_ag.area_idx[:, sl],
            next_ag.area_idx[:, sl],
            target_xy,
            tables=tables,
            delta_clip=_DIRECTIVE_MOVE_DELTA_CLIP,
        )
        urg = jnp.clip(directive.urgency[:, sl].astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0))
        move_rew = jnp.where(
            has_dir,
            jnp.float32(directive_move_reward) * dist_delta * (jnp.float32(0.5) + jnp.float32(0.5) * urg),
            jnp.float32(0.0),
        )
    else:
        move_rew = zero
    if directive_utility_reward > 0.0:
        deployed_kind = detect_deployed_ordnance_kind(prev_state, next_state)[:, sl]
        prev_ck = prev_ag.cooking_kind[:, sl].astype(jnp.int8)
        was_cooking = (prev_ck > jnp.int8(ORD_NONE)) & (prev_ck < jnp.int8(NUM_ORD_KINDS))
        uk = jnp.where(was_cooking, prev_ck, directive.utility_kind[:, sl]).astype(jnp.int8)
        eff_has_dir = has_dir | was_cooking
        util_rew = jnp.float32(directive_utility_reward) * _directive_utility_obedience_term(
            deployed_kind,
            next_pos_xy=next_xy,
            next_yaw=next_ag.yaw[:, sl].astype(jnp.float32),
            has_dir=eff_has_dir,
            target_xy=target_xy,
            utility_kind=uk,
            already_fulfilled=already_fulfilled,
            next_pitch=next_ag.pitch[:, sl].astype(jnp.float32),
        )
        matched_util = eff_has_dir & (uk > jnp.int8(ORD_NONE)) & (deployed_kind == uk)
    else:
        util_rew = zero
        matched_util = jnp.zeros(has_dir.shape, dtype=jnp.bool_)
    return (move_rew + util_rew).astype(jnp.float32), matched_util


def _lower_watch_yaw_and_pitch_shaping(
    prev_state: SimState,
    next_state: SimState,
    directive: L1Directive,
    *,
    watch_yaw_reward: float,
    move_speed_reward: float = 0.0,
    directive_move_reward: float = 0.0,
    directive_utility_reward: float = 0.0,
    no_vis_spin_penalty: float = _NO_VIS_SPIN_PENALTY,
    no_vis_transit_crouch_penalty: float = _NO_VIS_TRANSIT_CROUCH_PENALTY,
    n_att: int | None = None,
    controlled_agent: int = 0,
    tables: SimStaticTables | None = None,
    already_fulfilled: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array]:
    """Compute per-agent directive-obedience, watch-yaw, speed, and pitch shaping for unfrozen L0."""
    prev_ag, next_ag = prev_state.agents, next_state.agents
    sl: slice | int = slice(None, n_att) if n_att is not None else controlled_agent
    alive = prev_ag.alive[:, sl] & next_ag.alive[:, sl] & prev_ag.active_mask[:, sl]
    ctrl_team = next_ag.team[:, sl]
    sight = next_state.perception.sight_matrix[:, sl, :]
    if n_att is not None:
        enemy_vis = (
            sight
            & next_ag.active_mask[:, None, :]
            & next_ag.alive[:, None, :]
            & (next_ag.team[:, None, :] != ctrl_team[:, :, None])
            & (next_ag.team[:, None, :] != jnp.int8(TEAM_NONE))
        )
    else:
        enemy_vis = (
            sight
            & next_ag.active_mask
            & next_ag.alive
            & (next_ag.team != ctrl_team[:, None])
            & (next_ag.team != jnp.int8(TEAM_NONE))
        )
    no_enemy_vis = ~jnp.any(enemy_vis, axis=-1)
    has_dir = directive.has_directive[:, sl]
    yaw_err = wrap_yaw(next_ag.yaw[:, sl].astype(jnp.float32) - directive.watch_yaw[:, sl].astype(jnp.float32))
    pitch_deg = next_ag.pitch[:, sl].astype(jnp.float32)
    diff_xy = directive.target_xy[:, sl, :].astype(jnp.float32) - next_ag.pos[:, sl, :2].astype(jnp.float32)
    vel_xy = next_ag.vel[:, sl, :2].astype(jnp.float32)

    watch_rew = (
        jnp.where(
            has_dir & no_enemy_vis,
            jnp.float32(watch_yaw_reward) * jnp.cos(jnp.deg2rad(yaw_err)) * jnp.cos(jnp.deg2rad(pitch_deg)),
            jnp.float32(0.0),
        )
        if watch_yaw_reward > 0.0
        else jnp.zeros_like(pitch_deg)
    )
    if move_speed_reward > 0.0:
        dist = jnp.hypot(diff_xy[..., 0], diff_xy[..., 1])
        unit_xy = diff_xy / jnp.maximum(dist, jnp.float32(1.0))[..., None]
        proj_speed = jnp.sum(vel_xy * unit_xy, axis=-1)
        speed_rew = jnp.where(
            has_dir & no_enemy_vis & (dist >= jnp.float32(16.0)),
            jnp.float32(move_speed_reward)
            * jnp.clip(proj_speed / jnp.float32(145.0), jnp.float32(0.0), jnp.float32(1.5)),
            jnp.float32(0.0),
        )
    else:
        speed_rew = jnp.zeros_like(pitch_deg)
    if directive_move_reward > 0.0 or directive_utility_reward > 0.0:
        dir_obed_rew, matched_util = _lower_directive_move_and_utility_shaping(
            prev_state,
            next_state,
            directive,
            directive_move_reward=directive_move_reward,
            directive_utility_reward=directive_utility_reward,
            n_att=n_att,
            controlled_agent=controlled_agent,
            tables=tables,
            already_fulfilled=already_fulfilled,
        )
    else:
        dir_obed_rew = jnp.zeros_like(pitch_deg)
        matched_util = jnp.zeros(has_dir.shape, dtype=jnp.bool_)
    pitch_excess = jnp.clip(
        (jnp.abs(pitch_deg) - jnp.float32(_NO_VIS_PITCH_LIMIT_DEG)) / jnp.float32(90.0 - _NO_VIS_PITCH_LIMIT_DEG),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    pitch_pen = jnp.where(
        no_enemy_vis,
        jnp.float32(_NO_VIS_EXTREME_PITCH_PENALTY) * pitch_excess,
        jnp.float32(0.0),
    )
    yaw_delta_norm = jnp.clip(
        jnp.abs(wrap_yaw(next_ag.yaw[:, sl].astype(jnp.float32) - prev_ag.yaw[:, sl].astype(jnp.float32)))
        / jnp.float32(MAX_YAW_DELTA_DEG),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    spin_pen = (
        jnp.where(
            no_enemy_vis,
            -jnp.float32(no_vis_spin_penalty) * (yaw_delta_norm * yaw_delta_norm),
            jnp.float32(0.0),
        )
        if no_vis_spin_penalty > 0.0
        else jnp.zeros_like(pitch_deg)
    )
    transit_dist = jnp.hypot(diff_xy[..., 0], diff_xy[..., 1])
    transit_crouch_pen = (
        jnp.where(
            no_enemy_vis
            & has_dir
            & (transit_dist > jnp.float32(_NO_VIS_TRANSIT_DIST_U))
            & (next_ag.stance[:, sl] > jnp.int8(STANCE_STAND)),
            -jnp.float32(no_vis_transit_crouch_penalty),
            jnp.float32(0.0),
        )
        if no_vis_transit_crouch_penalty > 0.0
        else jnp.zeros_like(pitch_deg)
    )
    shaping = jnp.where(
        alive,
        watch_rew + speed_rew + dir_obed_rew + pitch_pen + spin_pen + transit_crouch_pen,
        jnp.float32(0.0),
    ).astype(jnp.float32)
    return shaping, alive & matched_util


def _l1_target_stability_penalty(
    prev_directive: L1Directive,
    cur_directive: L1Directive,
    tick: jax.Array,
    *,
    penalty_scale: float,
    n_att: int | None = None,
    controlled_agent: int = 0,
) -> jax.Array:
    """Compute per-agent L1 target jump and ``has_directive`` flicker penalty (zero at tick 0)."""
    if n_att is not None:
        prev_has = prev_directive.has_directive[:, :n_att]
        cur_has = cur_directive.has_directive[:, :n_att]
        prev_xy = prev_directive.target_xy[:, :n_att, :].astype(jnp.float32)
        cur_xy = cur_directive.target_xy[:, :n_att, :].astype(jnp.float32)
        has_prev = (tick > jnp.int32(0))[:, None]
    else:
        prev_has = prev_directive.has_directive[:, controlled_agent]
        cur_has = cur_directive.has_directive[:, controlled_agent]
        prev_xy = prev_directive.target_xy[:, controlled_agent, :].astype(jnp.float32)
        cur_xy = cur_directive.target_xy[:, controlled_agent, :].astype(jnp.float32)
        has_prev = tick > jnp.int32(0)

    if penalty_scale <= 0.0:
        return jnp.zeros(prev_has.shape, dtype=jnp.float32)
    jump_dist = jnp.hypot(cur_xy[..., 0] - prev_xy[..., 0], cur_xy[..., 1] - prev_xy[..., 1])
    jump_pen = jnp.where(
        prev_has & cur_has, jnp.minimum(jump_dist / jnp.float32(512.0), jnp.float32(1.0)), jnp.float32(0.0)
    )
    flip_pen = (prev_has ^ cur_has).astype(jnp.float32)
    return jnp.where(has_prev, jnp.float32(penalty_scale) * (jump_pen + flip_pen), jnp.float32(0.0)).astype(jnp.float32)


def _categorical_kl_sum(
    cur_raw: jax.Array,
    ref_raw: jax.Array,
    slices: tuple[tuple[int, int], ...],
    categorical_masks: tuple[jax.Array | None, ...],
) -> jax.Array:
    """Sum analytical categorical ``KL(p || q)`` across masked categorical action slices."""
    total = jnp.zeros(cur_raw.shape[:-1], dtype=jnp.float32)
    for idx, (s, e) in enumerate(slices):
        cur_logits = cur_raw[..., s:e]
        ref_logits = ref_raw[..., s:e]
        mask = categorical_masks[idx] if idx < len(categorical_masks) else None
        if mask is not None:
            m = mask.astype(jnp.bool_)
            cur_logits = jnp.where(m, cur_logits, jnp.float32(-1e9))
            ref_logits = jnp.where(m, ref_logits, jnp.float32(-1e9))
        log_p = jax.nn.log_softmax(cur_logits, axis=-1)
        log_q = jax.nn.log_softmax(ref_logits, axis=-1)
        total = total + jnp.maximum(jnp.sum(jnp.exp(log_p) * (log_p - log_q), axis=-1), jnp.float32(0.0))
    return total


def _policy_kl_divergence(
    model: RecurrentActorCritic,
    params: ActorCriticParams,
    pi_raw: jax.Array,
    ref_params: ActorCriticParams,
    ref_pi_raw: jax.Array,
    *,
    categorical_masks: tuple[jax.Array | None, ...] = (),
) -> jax.Array:
    """Compute exact analytical ``KL(pi || pi_ref)`` summed over the trailing action axis."""
    cfg = model.config
    cur_raw = pi_raw.astype(jnp.float32)
    ref_raw = ref_pi_raw.astype(jnp.float32)

    if model.is_discrete:
        log_p = jax.nn.log_softmax(cur_raw, axis=-1)
        log_q = jax.nn.log_softmax(ref_raw, axis=-1)
        return jnp.sum(jnp.exp(log_p) * (log_p - log_q), axis=-1)

    if cfg.action_dist == "hybrid_bernoulli":
        assert params.pi_log_std is not None
        assert ref_params.pi_log_std is not None
        bin_set = set(model.binary_action_indices)
        cat_set: set[int] = set()
        for s, e in model.categorical_action_slices:
            cat_set.update(range(s, e))
        cont_idx = jnp.asarray(
            [i for i in range(model.action_dim) if i not in bin_set and i not in cat_set], dtype=jnp.int32
        )
        bin_idx = jnp.asarray(list(model.binary_action_indices), dtype=jnp.int32)

        total_kl = jnp.zeros(cur_raw.shape[:-1], dtype=jnp.float32)
        if int(cont_idx.shape[0]) > 0:
            mu = jnp.take(cur_raw, cont_idx, axis=-1)
            mu_ref = jnp.take(ref_raw, cont_idx, axis=-1)
            ls = jnp.clip(params.pi_log_std.astype(jnp.float32), cfg.log_std_min, cfg.log_std_max)
            ls_ref = jnp.clip(ref_params.pi_log_std.astype(jnp.float32), cfg.log_std_min, cfg.log_std_max)
            var = jnp.exp(jnp.float32(2.0) * ls)
            var_ref = jnp.exp(jnp.float32(2.0) * ls_ref)
            kl_cont = (ls_ref - ls) + (var + jnp.square(mu - mu_ref)) / (jnp.float32(2.0) * var_ref) - jnp.float32(0.5)
            total_kl = total_kl + jnp.sum(jnp.maximum(kl_cont, jnp.float32(0.0)), axis=-1)

        if int(bin_idx.shape[0]) > 0:
            b_cur = jnp.take(cur_raw, bin_idx, axis=-1)
            b_ref = jnp.take(ref_raw, bin_idx, axis=-1)
            p_cur = jax.nn.sigmoid(b_cur)
            kl_bin = p_cur * (jax.nn.log_sigmoid(b_cur) - jax.nn.log_sigmoid(b_ref)) + (jnp.float32(1.0) - p_cur) * (
                jax.nn.log_sigmoid(-b_cur) - jax.nn.log_sigmoid(-b_ref)
            )
            total_kl = total_kl + jnp.sum(jnp.maximum(kl_bin, jnp.float32(0.0)), axis=-1)

        if model.categorical_action_slices:
            total_kl = total_kl + _categorical_kl_sum(
                cur_raw, ref_raw, model.categorical_action_slices, categorical_masks
            )

        return total_kl

    if cfg.action_dist == "tanh_gaussian":
        assert params.pi_log_std is not None
        assert ref_params.pi_log_std is not None
        ls = jnp.clip(params.pi_log_std.astype(jnp.float32), cfg.log_std_min, cfg.log_std_max)
        ls_ref = jnp.clip(ref_params.pi_log_std.astype(jnp.float32), cfg.log_std_min, cfg.log_std_max)
        var = jnp.exp(jnp.float32(2.0) * ls)
        var_ref = jnp.exp(jnp.float32(2.0) * ls_ref)
        kl = (ls_ref - ls) + (var + jnp.square(cur_raw - ref_raw)) / (jnp.float32(2.0) * var_ref) - jnp.float32(0.5)
        return jnp.sum(jnp.maximum(kl, jnp.float32(0.0)), axis=-1)

    a, b = model._beta_params(cur_raw)
    ar, br = model._beta_params(ref_raw)
    kl_beta = (
        jax.lax.lgamma(a + b)
        - jax.lax.lgamma(a)
        - jax.lax.lgamma(b)
        - jax.lax.lgamma(ar + br)
        + jax.lax.lgamma(ar)
        + jax.lax.lgamma(br)
        + (a - ar) * (jax.lax.digamma(a) - jax.lax.digamma(a + b))
        + (b - br) * (jax.lax.digamma(b) - jax.lax.digamma(a + b))
    )
    return jnp.sum(jnp.maximum(kl_beta, jnp.float32(0.0)), axis=-1)


def _sample_lower_tick(
    key: PRNGKey,
    *,
    lower_model: RecurrentActorCritic,
    lower_params: ActorCriticParams,
    lower_obs_norm: RunningStats,
    lower_popart: PopArtState,
    raw_obs: jax.Array,
    suffix: jax.Array,
    hidden_in: jax.Array,
    prev_done: jax.Array,
    target_obs_dim: int,
    allow_pickup_pad: bool,
    use_bf16: bool,
    ord_mask: jax.Array | None = None,
    obs_layout_version: int = OBS_LAYOUT_VERSION,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run one stochastic L0 forward step and return ``(obs_stored, act, raw_act, lp, val, next_h)``."""
    aligned = _align_lower_obs(
        raw_obs,
        target_obs_dim,
        suffix=suffix,
        allow_pickup_pad=allow_pickup_pad,
        obs_layout_version=obs_layout_version,
    )
    normed = lower_model._norm_obs(aligned, lower_obs_norm)
    if use_bf16:
        fwd_params = cast_params_for_bf16_forward(lower_params)
        enc = lower_model.encode(fwd_params, cast_bf16(normed))
        next_h_raw, feat = lower_model.gru_step(fwd_params.gru, hidden_in.astype(jnp.bfloat16), enc, prev_done)
    else:
        fwd_params = lower_params
        enc = lower_model.encode(fwd_params, normed)
        next_h_raw, feat = lower_model.gru_step(fwd_params.gru, hidden_in.astype(jnp.float32), enc, prev_done)
    next_h = next_h_raw.astype(jnp.float32)
    cat_masks: tuple[jax.Array | None, ...] = (
        (ord_mask,)
        if (
            ord_mask is not None
            and lower_model.categorical_action_slices
            and (lower_model.categorical_action_slices[0][1] - lower_model.categorical_action_slices[0][0])
            == int(ord_mask.shape[-1])
        )
        else ()
    )
    act, lp, raw_act = lower_model._sample_action(key, fwd_params, feat, categorical_masks=cat_masks)
    val = lower_model.decode_value(lower_model._raw_value(fwd_params, feat), lower_popart)
    obs_stored = normed.astype(jnp.bfloat16) if use_bf16 else normed.astype(jnp.float32)
    return obs_stored, act.astype(jnp.float32), raw_act.astype(jnp.float32), lp, val, next_h


def _carry_joint_utility_fulfilled(
    prev_state: HierarchicalEnvState,
    new_directive: L1Directive,
) -> jax.Array:
    """Carry ``utility_fulfilled[B, A]`` across L1 strides; reset only when L1 issues a new utility order."""
    prev_fulfilled = (
        jnp.zeros(prev_state.sim_state.agents.alive.shape, dtype=jnp.bool_)
        if prev_state.utility_fulfilled is None
        else prev_state.utility_fulfilled.astype(jnp.bool_)
    )
    prev_kind = prev_state.active_directive.utility_kind.astype(jnp.int8)
    new_kind = new_directive.utility_kind.astype(jnp.int8)
    same_active_order = (
        prev_state.active_directive.has_directive
        & new_directive.has_directive
        & (new_kind > jnp.int8(ORD_NONE))
        & (new_kind == prev_kind)
    )
    return jnp.where(same_active_order, prev_fulfilled, jnp.bool_(False))


def _update_hier_team_stride_carry(
    carry: _HierStrideCarry,
    *,
    stepped_state: SimState,
    next_lower_h: jax.Array,
    step_obs_att: jax.Array,
    step_reward: jax.Array,
    out: StepOut,
) -> _HierStrideCarry:
    """Update full-team :class:`_HierStrideCarry` for one inner tick while freezing done lanes."""
    was_done = carry.done
    active = ~was_done
    return _HierStrideCarry(
        state=_select_lane_mask(was_done, carry.state, stepped_state),
        lower_hidden=jnp.where(was_done[:, None, None], carry.lower_hidden, next_lower_h),
        l0_hidden=carry.l0_hidden,
        last_lower_action=carry.last_lower_action,
        active_directive=carry.active_directive,
        final_obs=jnp.where(was_done[:, None, None], carry.final_obs, step_obs_att),
        reward=jnp.where(was_done[:, None], carry.reward, carry.reward + step_reward),
        terminated=jnp.where(was_done, carry.terminated, out.terminated),
        truncated=jnp.where(was_done, carry.truncated, out.truncated),
        done=jnp.logical_or(was_done, jnp.logical_or(out.terminated, out.truncated)),
        stage_captured=carry.stage_captured | (active & out.info["stage_captured"]),
        kills=jnp.where(active[:, None], carry.kills + out.info["kills"], carry.kills),
        team_kills=jnp.where(active[:, None], carry.team_kills + out.info["team_kills"], carry.team_kills),
        deaths=jnp.where(active[:, None], carry.deaths + out.info["deaths"], carry.deaths),
        damage_dealt=jnp.where(active[:, None], carry.damage_dealt + out.info["damage_dealt"], carry.damage_dealt),
        team_damage=jnp.where(active[:, None], carry.team_damage + out.info["team_damage"], carry.team_damage),
        blast_damage=jnp.where(active[:, None], carry.blast_damage + out.info["blast_damage"], carry.blast_damage),
        cache_damage=jnp.where(active, carry.cache_damage + out.info["cache_damage"], carry.cache_damage),
    )


def _make_joint_level1_team_step_fn(
    config: SimConfig,
    *,
    lower_model: RecurrentActorCritic,
    lower_obs_norm: RunningStats,
    lower_h_dim: int,
    lower_obs_dim: int,
    allow_pickup_pad: bool,
    lower_obs_layout_version: int = OBS_LAYOUT_VERSION,
    lower_action_layout_version: int = ACTION_LAYOUT_VERSION,
    decision_stride: int,
    resolved_batch: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    base_obs_dim: int,
    step_obs_dim: int,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
    reward_shaping: DenseRewardShaping | None,
    randomize_stage: bool,
    randomize_round_clock: bool,
    watch_yaw_reward: float,
    move_speed_reward: float,
    l1_target_jump_penalty: float,
    use_bf16: bool,
    directive_move_reward: float = 0.0,
    directive_utility_reward: float = 0.0,
    no_vis_spin_penalty: float = _NO_VIS_SPIN_PENALTY,
    no_vis_transit_crouch_penalty: float = _NO_VIS_TRANSIT_CROUCH_PENALTY,
    include_l2_order: bool = False,
    l2_order_dropout_prob: float = 0.25,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
    use_l0_only_obs: bool = False,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, _JointEnvParams],
]:
    """Build full-team Level-1 hierarchical env accepting live ``lower_params`` and logging L0 ticks."""
    num_agents = config.caps.agents
    n_att = num_agents // 2
    if n_att < 1:
        raise ValueError(f"control_full_team requires num_agents >= 2, got {num_agents}")
    policy_batch, pad_slots = resolved_batch * n_att, num_agents - n_att
    lower_raw_obs_dim = l0_obs_dim(config.caps) if use_l0_only_obs else base_obs_dim
    lane_m = npc_scripted_lane_mask(npc_policy, resolved_batch)
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(L1_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=policy_batch,
        num_agents=1,
        max_episode_steps=max(1, math.ceil(resolved_max_ticks / decision_stride)),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def team_reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[HierarchicalEnvState, jax.Array]:
        return _build_l1_reset_state_and_obs(
            key,
            params,
            config,
            resolved_batch=resolved_batch,
            active_rules=active_rules,
            resolved_max_ticks=resolved_max_ticks,
            lower_h_dim=lower_h_dim,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            n_att=n_att,
            npc_policy=npc_policy,
        )

    def team_step_fn(
        key: PRNGKey,
        state: HierarchicalEnvState,
        action: jax.Array,
        params: _JointEnvParams,
    ) -> tuple[HierarchicalEnvState, StepOut]:
        tbl, lp, lpa = params.tables, params.lower_params, params.lower_popart_state
        l1_act_flat = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
        l1_full = jnp.pad(l1_act_flat.reshape((resolved_batch, n_att, L1_ACTION_DIM)), [(0, 0), (0, pad_slots), (0, 0)])
        anchored_directive = decode_l1_directive(l1_full, state.sim_state.agents)

        k_scan_base, reset_key = jax.random.split(key)
        scan_key, renew_key = jax.random.split(k_scan_base) if include_l2_order else (k_scan_base, k_scan_base)
        valid_mask, l0_hidden_init = (
            (state.sim_state.agents.active_mask[:, :n_att] & state.sim_state.agents.alive[:, :n_att]).reshape(
                (policy_batch,)
            ),
            state.lower_hidden[:, :n_att, :].reshape((policy_batch, lower_h_dim)),
        )
        init_carry = _init_hier_team_stride_carry(
            state._replace(active_directive=anchored_directive, last_lower_action=l1_full),
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )

        anchored_att, dir_target_area_att = _slice_and_resolve_team_directive(anchored_directive, n_att, tbl)

        def _body(
            scan_carry: tuple[_HierStrideCarry, jax.Array], tick_key: PRNGKey
        ) -> tuple[tuple[_HierStrideCarry, jax.Array], _LowerTickSample]:
            carry, util_fulfilled = scan_carry
            k_l0, k_sim = jax.random.split(tick_key)
            obs_att = build_obs_agents(
                carry.state,
                config,
                start_agent=0,
                stop_agent=n_att,
                max_ticks=resolved_max_ticks,
                tables=tbl,
                l0_only=use_l0_only_obs,
            )
            ord_mask_att = ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world)[
                :, :n_att, :
            ].reshape((policy_batch, -1))
            done_flat = jnp.broadcast_to(carry.done[:, None], (resolved_batch, n_att)).reshape((policy_batch,))
            obs_stored, l0_act_flat, l0_raw_act, l0_lp, l0_val, next_att_h_flat = _sample_lower_tick(
                k_l0,
                lower_model=lower_model,
                lower_params=lp,
                lower_obs_norm=lower_obs_norm,
                lower_popart=lpa,
                raw_obs=obs_att.reshape((policy_batch, lower_raw_obs_dim)),
                suffix=project_l1_directive_obs_xy_yaw(
                    anchored_att,
                    carry.state.agents.pos[:, :n_att, :2],
                    carry.state.agents.yaw[:, :n_att],
                    cur_area=carry.state.agents.area_idx[:, :n_att],
                    tables=tbl,
                    target_area=dir_target_area_att,
                ).reshape((policy_batch, L1_DIRECTIVE_DIM)),
                hidden_in=carry.lower_hidden[:, :n_att, :].reshape((policy_batch, lower_h_dim)),
                prev_done=done_flat,
                target_obs_dim=lower_obs_dim,
                allow_pickup_pad=allow_pickup_pad,
                use_bf16=use_bf16,
                ord_mask=ord_mask_att,
                obs_layout_version=lower_obs_layout_version,
            )
            next_lower_h = carry.lower_hidden.at[:, :n_att, :].set(
                next_att_h_flat.reshape((resolved_batch, n_att, lower_h_dim))
            )
            l0_att = slice_flat_action_for_layout(
                l0_act_flat, action_layout_version=lower_action_layout_version
            ).reshape((resolved_batch, n_att, -1))
            ctrl_action = decode_per_agent_flat_actions_for_layout(
                jnp.pad(l0_att, [(0, 0), (0, pad_slots), (0, 0)]),
                action_layout_version=lower_action_layout_version,
                ordered_utility_kind=latch_ordered_utility_kind(
                    anchored_directive.utility_kind, carry.state.agents.cooking_kind
                ),
                detonate_c4=(anchored_directive.utility_kind == jnp.int8(ORD_DETONATE_C4)),
            )
            if carry.state.gear is None:
                ctrl_action = ctrl_action._replace(gear_toggles=None)
            att_mask = carry.state.agents.active_mask & (
                carry.state.agents.team == jnp.int8(active_rules.attacking_team)
            )
            step_key, tick_action = _resolve_tick_action(
                k_sim,
                carry.state,
                ctrl_action,
                tbl,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=0,
                controlled_mask=att_mask,
                npc_policy=npc_policy,
                throw_policy=throw_policy,
            )
            stepped_state, out = sim_step_fn(
                step_key,
                carry.state,
                tick_action,
                tbl,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
                scripted_viewer_mask=None if lane_m is None else (lane_m[:, None] & (~att_mask)),
                skip_obs=True,
            )
            was_done = carry.done
            step_reward = out.reward[:, :n_att].astype(jnp.float32)
            if reward_shaping is not None:
                step_reward = (
                    step_reward
                    + compute_dense_step_shaping_per_agent(
                        carry.state,
                        stepped_state,
                        out.info,
                        attacking_team=active_rules.attacking_team,
                        shaping=reward_shaping,
                        tables=tbl,
                        max_ticks=resolved_max_ticks,
                        move_xy=tick_action.move.move_xy,
                    )[:, :n_att]
                )
            l1_step_reward = (
                step_reward
                + _l2_order_progress_reward(
                    carry.state,
                    stepped_state,
                    state.active_orders,
                    tables=tbl,
                    n_att=n_att,
                )
                if include_l2_order
                else step_reward
            )
            l0_extra, matched_util = _lower_watch_yaw_and_pitch_shaping(
                carry.state,
                stepped_state,
                anchored_directive,
                watch_yaw_reward=watch_yaw_reward,
                move_speed_reward=move_speed_reward,
                directive_move_reward=directive_move_reward,
                directive_utility_reward=directive_utility_reward,
                no_vis_spin_penalty=no_vis_spin_penalty,
                no_vis_transit_crouch_penalty=no_vis_transit_crouch_penalty,
                n_att=n_att,
                tables=tbl,
                already_fulfilled=util_fulfilled,
            )
            next_fulfilled = jnp.where(was_done[:, None], util_fulfilled, util_fulfilled | matched_util)
            l0_reward = jnp.where(was_done[:, None], jnp.float32(0.0), step_reward + l0_extra)
            l0_valid = (
                (~was_done)[:, None] & carry.state.agents.active_mask[:, :n_att] & carry.state.agents.alive[:, :n_att]
            )
            next_carry = _update_hier_team_stride_carry(
                carry,
                stepped_state=stepped_state,
                next_lower_h=next_lower_h,
                step_obs_att=carry.final_obs,
                step_reward=l1_step_reward,
                out=out,
            )
            return (next_carry, next_fulfilled), _LowerTickSample(
                obs=obs_stored,
                action=l0_act_flat,
                raw_action=l0_raw_act,
                log_prob=l0_lp.astype(jnp.float32),
                value=l0_val.astype(jnp.float32),
                reward=l0_reward.reshape((policy_batch,)),
                terminated=jnp.broadcast_to(
                    jnp.where(was_done, jnp.bool_(False), out.terminated)[:, None], (resolved_batch, n_att)
                ).reshape((policy_batch,)),
                truncated=jnp.broadcast_to(
                    jnp.where(was_done, jnp.bool_(False), out.truncated)[:, None], (resolved_batch, n_att)
                ).reshape((policy_batch,)),
                prev_done=done_flat,
                valid_mask=l0_valid.reshape((policy_batch,)),
                ord_mask=ord_mask_att,
            )

        init_fulfilled_ba = _carry_joint_utility_fulfilled(state, anchored_directive)
        (final_carry, final_fulfilled_att), l0_ticks = jax.lax.scan(
            _body,
            (init_carry, init_fulfilled_ba[:, :n_att]),
            jax.random.split(scan_key, decision_stride),
        )
        next_orders, final_carry = _finalize_l1_stride_obs(
            final_carry,
            state.active_orders,
            prev_tick=state.sim_state.tick,
            renew_key=renew_key,
            config=config,
            params=tbl,
            resolved_max_ticks=resolved_max_ticks,
            base_obs_dim=base_obs_dim,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            n_att=n_att,
        )
        final_carry = final_carry._replace(
            reward=final_carry.reward
            - _l1_target_stability_penalty(
                state.active_directive,
                anchored_directive,
                state.sim_state.tick,
                penalty_scale=l1_target_jump_penalty,
                n_att=n_att,
            ),
        )
        next_hier, out = _finalize_hier_team_step_out(
            final_carry,
            next_orders,
            resolved_batch=resolved_batch,
            n_att=n_att,
            step_obs_dim=step_obs_dim,
            valid_mask=valid_mask,
            auto_reset=True,
            reset_key=reset_key,
            reset_fn=team_reset_fn,
            params=tbl,
            utility_fulfilled=init_fulfilled_ba.at[:, :n_att].set(final_fulfilled_att),
        )
        return next_hier, make_step_out(
            out.obs,
            out.reward,
            out.terminated,
            out.truncated,
            info={
                **out.info,
                "l0_ticks": l0_ticks,
                "l0_hidden_init": l0_hidden_init,
                "directive_active": anchored_directive.has_directive[:, :n_att].reshape((policy_batch,)),
            },
        )

    return spec, team_reset_fn, team_step_fn


def _make_joint_level1_single_step_fn(
    config: SimConfig,
    *,
    lower_model: RecurrentActorCritic,
    lower_obs_norm: RunningStats,
    lower_h_dim: int,
    lower_obs_dim: int,
    allow_pickup_pad: bool,
    lower_obs_layout_version: int = OBS_LAYOUT_VERSION,
    lower_action_layout_version: int = ACTION_LAYOUT_VERSION,
    decision_stride: int,
    resolved_batch: int,
    active_rules: ObjectiveRules,
    resolved_max_ticks: int,
    base_obs_dim: int,
    step_obs_dim: int,
    controlled_agent: int,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
    reward_shaping: DenseRewardShaping | None,
    randomize_stage: bool,
    randomize_round_clock: bool,
    watch_yaw_reward: float,
    move_speed_reward: float,
    l1_target_jump_penalty: float,
    use_bf16: bool,
    directive_move_reward: float = 0.0,
    directive_utility_reward: float = 0.0,
    no_vis_spin_penalty: float = _NO_VIS_SPIN_PENALTY,
    no_vis_transit_crouch_penalty: float = _NO_VIS_TRANSIT_CROUCH_PENALTY,
    include_l2_order: bool = False,
    l2_order_dropout_prob: float = 0.25,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
    use_l0_only_obs: bool = False,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, _JointEnvParams],
]:
    """Build single-agent Level-1 hierarchical env accepting live ``lower_params`` and logging L0 ticks."""
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)
    l1_single_scripted = _single_agent_scripted_mask(npc_policy, resolved_batch, num_agents, controlled_agent)
    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(step_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(L1_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=resolved_batch,
        num_agents=1,
        max_episode_steps=max(1, math.ceil(resolved_max_ticks / decision_stride)),
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def single_reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[HierarchicalEnvState, jax.Array]:
        return _build_l1_reset_state_and_obs(
            key,
            params,
            config,
            resolved_batch=resolved_batch,
            active_rules=active_rules,
            resolved_max_ticks=resolved_max_ticks,
            lower_h_dim=lower_h_dim,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            n_att=None,
            controlled_agent=controlled_agent,
            npc_policy=npc_policy,
        )

    def single_step_fn(
        key: PRNGKey,
        state: HierarchicalEnvState,
        action: jax.Array,
        params: _JointEnvParams,
    ) -> tuple[HierarchicalEnvState, StepOut]:
        tbl, lp, lpa = params.tables, params.lower_params, params.lower_popart_state
        l1_act = jnp.clip(jnp.asarray(action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
        l1_full = (
            jnp.zeros((resolved_batch, num_agents, L1_ACTION_DIM), dtype=jnp.float32)
            .at[:, controlled_agent, :]
            .set(l1_act)
        )
        anchored_directive = decode_l1_directive(l1_full, state.sim_state.agents)
        k_scan_base, reset_key = jax.random.split(key)
        scan_key, renew_key = jax.random.split(k_scan_base) if include_l2_order else (k_scan_base, k_scan_base)
        l0_hidden_init = state.lower_hidden[:, controlled_agent, :]
        init_carry = _init_hier_stride_carry(
            state._replace(active_directive=anchored_directive, last_lower_action=l1_full),
            resolved_batch=resolved_batch,
            step_obs_dim=step_obs_dim,
            num_agents=num_agents,
        )

        dir_target_area_ctrl = _resolve_target_area_xy(
            anchored_directive.target_xy[:, controlled_agent : controlled_agent + 1, :], tbl
        )[:, 0]

        def _body(
            scan_carry: tuple[_HierStrideCarry, jax.Array], tick_key: PRNGKey
        ) -> tuple[tuple[_HierStrideCarry, jax.Array], _LowerTickSample]:
            carry, util_fulfilled = scan_carry
            k_l0, k_sim = jax.random.split(tick_key)
            obs_ctrl = build_obs_single(
                carry.state,
                config,
                agent_idx=controlled_agent,
                max_ticks=resolved_max_ticks,
                tables=tbl,
                l0_only=use_l0_only_obs,
            )
            dir_obs_ctrl = project_l1_directive_obs_agent(
                anchored_directive,
                carry.state.agents,
                controlled_agent,
                tables=tbl,
                target_area=dir_target_area_ctrl,
            )
            ord_mask_ctrl = ordnance_action_mask(carry.state.agents, carry.state.pickups, carry.state.world)[
                :, controlled_agent, :
            ]
            obs_stored, l0_act, l0_raw_act, l0_lp, l0_val, next_ctrl_h = _sample_lower_tick(
                k_l0,
                lower_model=lower_model,
                lower_params=lp,
                lower_obs_norm=lower_obs_norm,
                lower_popart=lpa,
                raw_obs=obs_ctrl,
                suffix=dir_obs_ctrl,
                hidden_in=carry.lower_hidden[:, controlled_agent, :],
                prev_done=carry.done,
                target_obs_dim=lower_obs_dim,
                allow_pickup_pad=allow_pickup_pad,
                use_bf16=use_bf16,
                ord_mask=ord_mask_ctrl,
                obs_layout_version=lower_obs_layout_version,
            )
            next_lower_h = carry.lower_hidden.at[:, controlled_agent, :].set(next_ctrl_h)
            ctrl_action = decode_flat_action_for_layout(
                l0_act,
                resolved_batch,
                num_agents,
                controlled_agent=controlled_agent,
                action_layout_version=lower_action_layout_version,
                ordered_utility_kind=latch_ordered_utility_kind(
                    anchored_directive.utility_kind, carry.state.agents.cooking_kind
                ),
                detonate_c4=(anchored_directive.utility_kind == jnp.int8(ORD_DETONATE_C4)),
            )
            if carry.state.gear is None:
                ctrl_action = ctrl_action._replace(gear_toggles=None)
            step_key, tick_action = _resolve_tick_action(
                k_sim,
                carry.state,
                ctrl_action,
                tbl,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                controlled_mask=None,
                npc_policy=npc_policy,
                throw_policy=throw_policy,
            )
            stepped_state, out = sim_step_fn(
                step_key,
                carry.state,
                tick_action,
                tbl,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
                scripted_viewer_mask=l1_single_scripted,
                skip_obs=True,
            )
            step_reward = _compute_hier_step_reward(
                carry.state,
                stepped_state,
                out,
                controlled_agent=controlled_agent,
                attacking_team=active_rules.attacking_team,
                reward_shaping=reward_shaping,
                controlled_mask=None,
                tables=tbl,
                move_xy=tick_action.move.move_xy,
            )
            l1_step_reward = (
                step_reward
                + _l2_order_progress_reward(
                    carry.state,
                    stepped_state,
                    state.active_orders,
                    tables=tbl,
                    n_att=None,
                    controlled_agent=controlled_agent,
                )
                if include_l2_order
                else step_reward
            )
            was_done = carry.done
            l0_extra, matched_util = _lower_watch_yaw_and_pitch_shaping(
                carry.state,
                stepped_state,
                anchored_directive,
                watch_yaw_reward=watch_yaw_reward,
                move_speed_reward=move_speed_reward,
                directive_move_reward=directive_move_reward,
                directive_utility_reward=directive_utility_reward,
                no_vis_spin_penalty=no_vis_spin_penalty,
                no_vis_transit_crouch_penalty=no_vis_transit_crouch_penalty,
                n_att=None,
                controlled_agent=controlled_agent,
                tables=tbl,
                already_fulfilled=util_fulfilled,
            )
            next_fulfilled = jnp.where(was_done, util_fulfilled, util_fulfilled | matched_util)
            l0_reward = jnp.where(was_done, jnp.float32(0.0), step_reward + l0_extra)
            l0_valid = (
                (~was_done)
                & carry.state.agents.active_mask[:, controlled_agent]
                & carry.state.agents.alive[:, controlled_agent]
            )
            next_carry = _update_hier_stride_carry(
                carry,
                stepped_state=stepped_state,
                next_lower_h=next_lower_h,
                next_l0_h=carry.l0_hidden,
                step_obs=carry.final_obs,
                step_reward=l1_step_reward,
                out=out,
            )
            return (next_carry, next_fulfilled), _LowerTickSample(
                obs=obs_stored,
                action=l0_act,
                raw_action=l0_raw_act,
                log_prob=l0_lp.astype(jnp.float32),
                value=l0_val.astype(jnp.float32),
                reward=l0_reward.astype(jnp.float32),
                terminated=jnp.where(was_done, jnp.bool_(False), out.terminated),
                truncated=jnp.where(was_done, jnp.bool_(False), out.truncated),
                prev_done=carry.done,
                valid_mask=l0_valid,
                ord_mask=ord_mask_ctrl,
            )

        init_fulfilled_ba = _carry_joint_utility_fulfilled(state, anchored_directive)
        (final_carry, final_fulfilled_ctrl), l0_ticks = jax.lax.scan(
            _body,
            (init_carry, init_fulfilled_ba[:, controlled_agent]),
            jax.random.split(scan_key, decision_stride),
        )
        next_orders, final_carry = _finalize_l1_stride_obs(
            final_carry,
            state.active_orders,
            prev_tick=state.sim_state.tick,
            renew_key=renew_key,
            config=config,
            params=tbl,
            resolved_max_ticks=resolved_max_ticks,
            base_obs_dim=base_obs_dim,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            n_att=None,
            controlled_agent=controlled_agent,
        )
        final_carry = final_carry._replace(
            reward=final_carry.reward
            - _l1_target_stability_penalty(
                state.active_directive,
                anchored_directive,
                state.sim_state.tick,
                penalty_scale=l1_target_jump_penalty,
                n_att=None,
                controlled_agent=controlled_agent,
            )
        )
        post_hier = HierarchicalEnvState(
            sim_state=final_carry.state,
            lower_hidden=final_carry.lower_hidden,
            l0_hidden=final_carry.l0_hidden,
            active_orders=next_orders,
            last_lower_action=final_carry.last_lower_action,
            active_directive=final_carry.active_directive,
            utility_fulfilled=init_fulfilled_ba.at[:, controlled_agent].set(final_fulfilled_ctrl),
        )
        done_b = jnp.logical_or(final_carry.terminated, final_carry.truncated)
        reset_hier, reset_obs = single_reset_fn(reset_key, tbl)
        next_hier = _select_lane_mask(done_b, reset_hier, post_hier)
        next_obs = jnp.where(done_b[:, None], reset_obs, final_carry.final_obs)
        base_info: dict[str, Any] = {
            "outcome": final_carry.state.objectives.outcome,
            "tick": final_carry.state.tick,
            "stage_captured": final_carry.stage_captured,
            "kills": final_carry.kills,
            "team_kills": final_carry.team_kills,
            "deaths": final_carry.deaths,
            "damage_dealt": final_carry.damage_dealt,
            "team_damage": final_carry.team_damage,
            "blast_damage": final_carry.blast_damage,
            "cache_damage": final_carry.cache_damage,
            "episode_return": final_carry.state.episode_return,
            "terminal_timeout": final_carry.truncated,
            "l0_ticks": l0_ticks,
            "l0_hidden_init": l0_hidden_init,
            "directive_active": anchored_directive.has_directive[:, controlled_agent],
        }
        info = _finalize_step_info(base_info, final_carry.final_obs, None)
        return next_hier, make_step_out(
            next_obs, final_carry.reward, final_carry.terminated, final_carry.truncated, info=info
        )

    return spec, single_reset_fn, single_step_fn


def _make_joint_level1_step_fn(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    lower_policy: LoadedCorePolicy,
    lower_model: RecurrentActorCritic,
    decision_stride: int,
    batch_size: int | None,
    rules: ObjectiveRules | None,
    max_ticks: int | None,
    controlled_agent: int,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
    reward_shaping: DenseRewardShaping | None,
    control_full_team: bool,
    randomize_stage: bool,
    randomize_round_clock: bool,
    watch_yaw_reward: float,
    move_speed_reward: float,
    l1_target_jump_penalty: float,
    use_bf16: bool,
    directive_move_reward: float = 0.0,
    directive_utility_reward: float = 0.0,
    no_vis_spin_penalty: float = _NO_VIS_SPIN_PENALTY,
    no_vis_transit_crouch_penalty: float = _NO_VIS_TRANSIT_CROUCH_PENALTY,
    include_l2_order: bool = False,
    l2_order_dropout_prob: float = 0.25,
    cache_stage_prob: float = 0.0,
    cache_near_spawn_prob: float = 0.0,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    StepFn[HierarchicalEnvState, jax.Array, _JointEnvParams],
]:
    """Build a Level-1 hierarchical env whose step accepts live ``lower_params`` and logs L0 ticks."""
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    validate_lower_policy_obs_dim(lower_policy, config.caps, role="lower policy")
    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    base_obs_dim = obs_dim(config.caps)
    step_obs_dim = l1_order_obs_dim(config.caps) if include_l2_order else base_obs_dim
    lower_h_dim = policy_hidden_dim(lower_policy)
    lower_obs_dim = int(lower_policy.meta["obs_dim"])
    lower_obs_layout_version = policy_obs_layout_version(lower_policy, config.caps)
    lower_action_layout_version = policy_action_layout_version(lower_policy, config.caps)
    meta_cfg = lower_policy.meta.get("config", {}) if isinstance(lower_policy.meta.get("config"), dict) else {}
    allow_pickup_pad = float(meta_cfg.get("pickup_order_prob", 0.0)) > 0.0
    lower_obs_norm = jax.lax.stop_gradient(lower_policy.obs_norm)
    use_l0_only_obs = can_use_l0_only_obs(lower_policy, config.caps)

    if control_full_team:
        return _make_joint_level1_team_step_fn(
            config,
            lower_model=lower_model,
            lower_obs_norm=lower_obs_norm,
            lower_h_dim=lower_h_dim,
            lower_obs_dim=lower_obs_dim,
            allow_pickup_pad=allow_pickup_pad,
            lower_obs_layout_version=lower_obs_layout_version,
            lower_action_layout_version=lower_action_layout_version,
            decision_stride=decision_stride,
            resolved_batch=resolved_batch,
            active_rules=active_rules,
            resolved_max_ticks=resolved_max_ticks,
            base_obs_dim=base_obs_dim,
            step_obs_dim=step_obs_dim,
            npc_policy=npc_policy,
            throw_policy=throw_policy,
            reward_shaping=reward_shaping,
            randomize_stage=randomize_stage,
            randomize_round_clock=randomize_round_clock,
            watch_yaw_reward=watch_yaw_reward,
            move_speed_reward=move_speed_reward,
            l1_target_jump_penalty=l1_target_jump_penalty,
            use_bf16=use_bf16,
            directive_move_reward=directive_move_reward,
            directive_utility_reward=directive_utility_reward,
            no_vis_spin_penalty=no_vis_spin_penalty,
            no_vis_transit_crouch_penalty=no_vis_transit_crouch_penalty,
            include_l2_order=include_l2_order,
            l2_order_dropout_prob=l2_order_dropout_prob,
            cache_stage_prob=cache_stage_prob,
            cache_near_spawn_prob=cache_near_spawn_prob,
            use_l0_only_obs=use_l0_only_obs,
        )
    return _make_joint_level1_single_step_fn(
        config,
        lower_model=lower_model,
        lower_obs_norm=lower_obs_norm,
        lower_h_dim=lower_h_dim,
        lower_obs_dim=lower_obs_dim,
        allow_pickup_pad=allow_pickup_pad,
        lower_obs_layout_version=lower_obs_layout_version,
        lower_action_layout_version=lower_action_layout_version,
        decision_stride=decision_stride,
        resolved_batch=resolved_batch,
        active_rules=active_rules,
        resolved_max_ticks=resolved_max_ticks,
        base_obs_dim=base_obs_dim,
        step_obs_dim=step_obs_dim,
        controlled_agent=controlled_agent,
        npc_policy=npc_policy,
        throw_policy=throw_policy,
        reward_shaping=reward_shaping,
        randomize_stage=randomize_stage,
        randomize_round_clock=randomize_round_clock,
        watch_yaw_reward=watch_yaw_reward,
        move_speed_reward=move_speed_reward,
        l1_target_jump_penalty=l1_target_jump_penalty,
        use_bf16=use_bf16,
        directive_move_reward=directive_move_reward,
        directive_utility_reward=directive_utility_reward,
        no_vis_spin_penalty=no_vis_spin_penalty,
        no_vis_transit_crouch_penalty=no_vis_transit_crouch_penalty,
        include_l2_order=include_l2_order,
        l2_order_dropout_prob=l2_order_dropout_prob,
        cache_stage_prob=cache_stage_prob,
        cache_near_spawn_prob=cache_near_spawn_prob,
        use_l0_only_obs=use_l0_only_obs,
    )


def _lower_ppo_chunk_loss(
    p_fp32: ActorCriticParams,
    mb: _LowerChunkBatch,
    *,
    model: RecurrentActorCritic,
    ref_params: ActorCriticParams,
    hp: PPOHyperParams,
    lower_kl_coef: float,
) -> tuple[jax.Array, LowerLossAux]:
    """Compute clipped PPO loss plus analytical KL anchor ``KL(pi_lower || pi_ref)`` for L0."""
    cfg = model.config
    h_init = jax.lax.stop_gradient(mb.hidden_init)
    ref_sg = jax.lax.stop_gradient(ref_params)
    cat_masks: tuple[jax.Array | None, ...] = (
        (mb.ord_mask,)
        if (
            model.categorical_action_slices
            and (model.categorical_action_slices[0][1] - model.categorical_action_slices[0][0])
            == int(mb.ord_mask.shape[-1])
        )
        else ()
    )
    if hp.use_bf16:
        obs_in = cast_bf16(mb.obs)
        h_in = h_init.astype(jnp.float32)
        lp_raw, v_raw, ent_raw, pi_raw = model.eval_sequence_with_raw(
            cast_params_for_bf16_forward(p_fp32),
            h_in,
            obs_in,
            mb.action,
            mb.prev_done,
            raw_action_seq=mb.raw_action,
            categorical_masks=cat_masks,
        )
        _, _, _, ref_pi_raw = model.eval_sequence_with_raw(
            cast_params_for_bf16_forward(ref_sg),
            h_in,
            obs_in,
            mb.action,
            mb.prev_done,
            raw_action_seq=mb.raw_action,
            categorical_masks=cat_masks,
        )
    else:
        obs_in = mb.obs.astype(jnp.float32)
        h_in = h_init.astype(jnp.float32)
        lp_raw, v_raw, ent_raw, pi_raw = model.eval_sequence_with_raw(
            p_fp32,
            h_in,
            obs_in,
            mb.action,
            mb.prev_done,
            raw_action_seq=mb.raw_action,
            categorical_masks=cat_masks,
        )
        _, _, _, ref_pi_raw = model.eval_sequence_with_raw(
            ref_sg,
            h_in,
            obs_in,
            mb.action,
            mb.prev_done,
            raw_action_seq=mb.raw_action,
            categorical_masks=cat_masks,
        )

    mask = mb.valid_mask.astype(jnp.float32)
    log_ratio = lp_raw.astype(jnp.float32) - mb.old_log_prob
    ratio = jnp.exp(jnp.clip(log_ratio, -20.0, 20.0))
    pg_loss = _masked_mean(
        jnp.maximum(-mb.advantage * ratio, -mb.advantage * jnp.clip(ratio, 1.0 - hp.clip_eps, 1.0 + hp.clip_eps)),
        mask,
    )
    if cfg.value_mode == "popart":
        v = v_raw.astype(jnp.float32)
        v_clip = mb.old_value + jnp.clip(v - mb.old_value, -hp.value_clip_eps, hp.value_clip_eps)
        v_loss = jnp.float32(0.5) * _masked_mean(
            jnp.maximum(jnp.square(v - mb.returns), jnp.square(v_clip - mb.returns)), mask
        )
    else:
        t_probs = twohot_encode(
            mb.returns, num_bins=cfg.twohot_bins, low=cfg.twohot_low, high=cfg.twohot_high, use_symlog=True
        )
        v_loss = -_masked_mean(jnp.sum(t_probs * jax.nn.log_softmax(v_raw.astype(jnp.float32), axis=-1), axis=-1), mask)

    ent_mean = _masked_mean(ent_raw.astype(jnp.float32), mask)
    approx_kl = _masked_mean((ratio - jnp.float32(1.0)) - log_ratio, mask)
    clip_frac = _masked_mean((jnp.abs(ratio - jnp.float32(1.0)) > hp.clip_eps).astype(jnp.float32), mask)

    kl_ref_per_step = _policy_kl_divergence(
        model,
        p_fp32,
        pi_raw,
        ref_sg,
        jax.lax.stop_gradient(ref_pi_raw),
        categorical_masks=cat_masks,
    )
    kl_ref_mean = _masked_mean(kl_ref_per_step, mask)

    total_loss = (
        pg_loss + hp.value_coef * v_loss - hp.entropy_coef * ent_mean + jnp.float32(lower_kl_coef) * kl_ref_mean
    )
    if (
        hp.action_mean_hinge_coef > 0.0
        and not model.is_discrete
        and cfg.action_dist in ("tanh_gaussian", "hybrid_bernoulli")
    ):
        if cfg.action_dist == "hybrid_bernoulli":
            non_cont = set(model.binary_action_indices)
            for s, e in model.categorical_action_slices:
                non_cont.update(range(s, e))
            cont_idx = jnp.asarray([i for i in range(model.action_dim) if i not in non_cont], dtype=jnp.int32)
            cont_mean = jnp.take(pi_raw, cont_idx, axis=-1)
        else:
            cont_mean = pi_raw
        excess = jnp.maximum(
            jnp.abs(cont_mean.astype(jnp.float32)) - jnp.float32(hp.action_mean_hinge_limit),
            jnp.float32(0.0),
        )
        hinge_loss = _masked_mean(jnp.mean(jnp.square(excess), axis=-1), mask)
        total_loss = total_loss + jnp.float32(hp.action_mean_hinge_coef) * hinge_loss

    aux: LowerLossAux = (pg_loss, v_loss, ent_mean, approx_kl, clip_frac, kl_ref_mean)
    return total_loss, aux


def _slice_lower_minibatch(batch: _LowerChunkBatch, mb_idx: jax.Array) -> _LowerChunkBatch:
    """Slice ``(stride, num_chunks, ...)`` and ``(num_chunks, H)`` along the chunk axis."""
    return _LowerChunkBatch(
        obs=batch.obs[:, mb_idx],
        action=batch.action[:, mb_idx],
        raw_action=batch.raw_action[:, mb_idx],
        old_log_prob=batch.old_log_prob[:, mb_idx],
        old_value=batch.old_value[:, mb_idx],
        advantage=batch.advantage[:, mb_idx],
        returns=batch.returns[:, mb_idx],
        prev_done=batch.prev_done[:, mb_idx],
        valid_mask=batch.valid_mask[:, mb_idx],
        ord_mask=batch.ord_mask[:, mb_idx],
        hidden_init=batch.hidden_init[mb_idx],
    )


def _run_lower_ppo_epochs(
    key: PRNGKey,
    params: ActorCriticParams,
    opt_state: optax.OptState,
    batch: _LowerChunkBatch,
    *,
    model: RecurrentActorCritic,
    ref_params: ActorCriticParams,
    optimizer: optax.GradientTransformation,
    num_minibatches: int,
    lower_kl_coef: float,
) -> tuple[ActorCriticParams, optax.OptState, LowerLossAux, jax.Array]:
    """Run shuffled-chunk PPO epochs with KL anchor for the unfrozen L0 policy."""
    cfg = model.config
    hp = cfg.ppo_hyperparams()
    num_chunks = int(batch.hidden_init.shape[0])
    chunks_per_mb = num_chunks // num_minibatches

    loss_and_grad = jax.value_and_grad(
        lambda p, mb: _lower_ppo_chunk_loss(
            p, mb, model=model, ref_params=ref_params, hp=hp, lower_kl_coef=lower_kl_coef
        ),
        has_aux=True,
    )
    target_kl = float(hp.target_kl) if (hp.target_kl is not None and hp.target_kl > 0.0) else 0.0
    use_kl_stop = jnp.asarray(hp.target_kl is not None and hp.target_kl > 0.0, dtype=jnp.bool_)
    target_kl_arr = jnp.asarray(target_kl, dtype=jnp.float32)

    def _mb_step(
        carry: tuple[ActorCriticParams, optax.OptState], mb_idx: jax.Array
    ) -> tuple[tuple[ActorCriticParams, optax.OptState], LowerLossAux]:
        p, opt_s = carry
        mb = _slice_lower_minibatch(batch, mb_idx)
        (_, aux), grads = loss_and_grad(p, mb)
        updates, new_opt_s = optimizer.update(cast_fp32(grads), opt_s, cast(optax.Params, p))
        return (cast(ActorCriticParams, optax.apply_updates(cast(optax.Params, p), updates)), new_opt_s), aux

    def _run_epoch(ec: LowerEpochCarry) -> LowerEpochCarry:
        rng, p, opt_s, _, epochs_run, sums = ec
        rng, perm_key = jax.random.split(rng)
        perm = jax.random.permutation(perm_key, num_chunks).reshape((num_minibatches, chunks_per_mb))
        (new_p, new_opt_s), mb_aux = jax.lax.scan(_mb_step, (p, opt_s), perm)
        pg_l, v_l, ent_m, kl_m, clip_f, kl_ref = (jnp.mean(x) for x in mb_aux)
        new_sums: LowerLossAux = (
            sums[0] + pg_l,
            sums[1] + v_l,
            sums[2] + ent_m,
            sums[3] + kl_m,
            sums[4] + clip_f,
            sums[5] + kl_ref,
        )
        return (rng, new_p, new_opt_s, use_kl_stop & (kl_m > target_kl_arr), epochs_run + jnp.float32(1.0), new_sums)

    z = jnp.asarray(0.0, dtype=jnp.float32)
    init_ec: LowerEpochCarry = (key, params, opt_state, jnp.asarray(False), z, (z, z, z, z, z, z))
    (_, new_p, new_opt, _, epochs_run, sums), _ = jax.lax.scan(
        lambda ec, _: (jax.lax.cond(ec[3], lambda c: c, _run_epoch, ec), None),
        init_ec,
        xs=None,
        length=cfg.num_epochs,
    )
    return new_p, new_opt, sums, epochs_run


def _to_stride_chunks(arr: jax.Array, horizon: int, stride: int, policy_batch: int) -> jax.Array:
    """Reorder ``(H, stride, N, ...)`` into ``(stride, H * N, ...)``."""
    tail = arr.shape[3:]
    return jnp.swapaxes(arr, 0, 1).reshape((stride, horizon * policy_batch, *tail))


def _update_lower_from_rollout(
    key: PRNGKey,
    *,
    state: JointTrainState,
    l0_ticks: _LowerTickSample,
    l0_hidden_init: jax.Array,
    l0_boot_v: jax.Array,
    lower_model: RecurrentActorCritic,
    ref_lower_params: ActorCriticParams,
    lower_optimizer: optax.GradientTransformation,
    lower_rl_cfg: TrainerConfig,
    horizon: int,
    stride: int,
    policy_batch: int,
    lower_num_mb: int,
    lower_kl_coef: float,
) -> tuple[ActorCriticParams, optax.OptState, PopArtState, dict[str, jax.Array]]:
    """Compute GAE, PopArt update, and KL-anchored recurrent PPO epochs for unfrozen L0."""
    total_t = horizon * stride
    l0_rew_t = l0_ticks.reward.reshape((total_t, policy_batch))
    l0_val_t = l0_ticks.value.reshape((total_t, policy_batch))
    l0_term_t = l0_ticks.terminated.reshape((total_t, policy_batch))
    l0_trunc_t = l0_ticks.truncated.reshape((total_t, policy_batch))
    l0_valid_t = l0_ticks.valid_mask.reshape((total_t, policy_batch))

    l0_gae_term = l0_term_t | l0_trunc_t
    l0_gae_trunc = jnp.zeros_like(l0_trunc_t)
    l0_adv, l0_returns = compute_gae(
        l0_rew_t,
        l0_val_t,
        l0_boot_v,
        l0_gae_term,
        l0_gae_trunc,
        gamma=lower_rl_cfg.gamma,
        gae_lambda=lower_rl_cfg.gae_lambda,
    )
    l0_adv_norm = (l0_adv - _masked_mean(l0_adv, l0_valid_t)) / jnp.sqrt(
        _masked_var(l0_adv, l0_valid_t) + jnp.float32(1e-8)
    )
    if lower_rl_cfg.value_mode == "popart":
        new_l0_pa, new_l0_vw, new_l0_vb = popart_update(
            state.lower_popart_state,
            state.lower_params.v_w,
            state.lower_params.v_b,
            l0_returns,
            beta=lower_rl_cfg.popart_beta,
            mask=l0_valid_t,
        )
        l0_p_ppo = state.lower_params._replace(v_w=new_l0_vw, v_b=new_l0_vb)
        l0_old_v_ppo = popart_normalize(l0_val_t, new_l0_pa)
        l0_ret_ppo = popart_normalize(l0_returns, new_l0_pa)
    else:
        new_l0_pa = state.lower_popart_state
        l0_p_ppo = state.lower_params
        l0_old_v_ppo = l0_val_t
        l0_ret_ppo = l0_returns

    l0_batch = _LowerChunkBatch(
        obs=_to_stride_chunks(l0_ticks.obs, horizon, stride, policy_batch),
        action=_to_stride_chunks(l0_ticks.action, horizon, stride, policy_batch),
        raw_action=_to_stride_chunks(l0_ticks.raw_action, horizon, stride, policy_batch),
        old_log_prob=_to_stride_chunks(l0_ticks.log_prob, horizon, stride, policy_batch),
        old_value=_to_stride_chunks(
            l0_old_v_ppo.reshape((horizon, stride, policy_batch)), horizon, stride, policy_batch
        ),
        advantage=_to_stride_chunks(
            l0_adv_norm.reshape((horizon, stride, policy_batch)), horizon, stride, policy_batch
        ),
        returns=_to_stride_chunks(l0_ret_ppo.reshape((horizon, stride, policy_batch)), horizon, stride, policy_batch),
        prev_done=_to_stride_chunks(l0_ticks.prev_done, horizon, stride, policy_batch),
        valid_mask=_to_stride_chunks(l0_ticks.valid_mask, horizon, stride, policy_batch),
        ord_mask=_to_stride_chunks(l0_ticks.ord_mask, horizon, stride, policy_batch),
        hidden_init=l0_hidden_init,
    )
    new_l0_p, new_l0_opt, l0_sums, l0_epochs = _run_lower_ppo_epochs(
        key,
        l0_p_ppo,
        state.lower_opt_state,
        l0_batch,
        model=lower_model,
        ref_params=ref_lower_params,
        optimizer=lower_optimizer,
        num_minibatches=lower_num_mb,
        lower_kl_coef=lower_kl_coef,
    )
    d0 = jnp.maximum(l0_epochs, jnp.float32(1.0))
    l0_names = (
        "lower_policy_loss",
        "lower_value_loss",
        "lower_entropy",
        "lower_approx_kl",
        "lower_clip_fraction",
        "lower_kl_ref",
    )
    metrics: dict[str, jax.Array] = {k: v / d0 for k, v in zip(l0_names, l0_sums, strict=True)}
    metrics["lower_mean_reward"] = _masked_mean(l0_rew_t, l0_valid_t)
    metrics["lower_epochs_run"] = l0_epochs
    return new_l0_p, new_l0_opt, new_l0_pa, metrics


def _make_l1_policy_kwargs_fn(
    l1_model: RecurrentActorCritic,
    *,
    control_full_team: bool,
    controlled_agent: int,
    n_att: int,
    policy_batch: int,
) -> Callable[[Any], dict[str, Any]] | None:
    """Build an optional ``rollout_scan`` kwargs callback supplying L1's exact utility action mask."""
    if not l1_model.categorical_action_slices:
        return None
    s0, s1 = l1_model.categorical_action_slices[0]
    use_l1_10way = (s1 - s0) == NUM_L1_UTILITY_CHOICES

    def _l1_policy_kwargs(env_state: Any) -> dict[str, Any]:
        sim_s = env_state.sim_state
        mask_all = (
            l1_utility_action_mask(sim_s.agents, sim_s.pickups, sim_s.world)
            if use_l1_10way
            else ordnance_action_mask(sim_s.agents, sim_s.pickups, sim_s.world)
        )
        mask = (
            mask_all[:, :n_att, :].reshape((policy_batch, -1))
            if control_full_team
            else mask_all[:, controlled_agent, :]
        )
        return {"categorical_masks": (mask,)}

    return _l1_policy_kwargs


def make_joint_level1_train_step_with_params(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    lower_policy: LoadedCorePolicy,
    rl_cfg: TrainerConfig,
    lower_rl_cfg: TrainerConfig,
    cfg: CoreTrainConfig,
    stride: int,
    rules: ObjectiveRules | None = None,
    npc_policy: NpcPolicyFn | None = None,
    throw_policy: ThrowPolicyFn | None = None,
    reward_shaping: DenseRewardShaping | None = DEFAULT_DENSE_SHAPING,
) -> tuple[
    EnvSpec,
    ResetFn[HierarchicalEnvState, jax.Array, SimStaticTables],
    Callable[[PRNGKey, JointTrainState, SimStaticTables], tuple[JointTrainState, dict[str, jax.Array]]],
]:
    """Build a donated ``jax.jit`` joint L0+L1 rollout+PPO step for ``unfreeze_lower_lr_scale > 0``."""
    num_agents = config.caps.agents
    n_att = num_agents // 2 if cfg.control_full_team else 1
    policy_batch = _resolve_batch_size(tables, cfg.batch_size) * n_att
    _, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, cfg.max_ticks)
    lower_obs_dim = int(lower_policy.meta["obs_dim"])
    lower_obs_layout_version = policy_obs_layout_version(lower_policy, config.caps)
    meta_cfg = lower_policy.meta.get("config", {}) if isinstance(lower_policy.meta.get("config"), dict) else {}
    allow_pickup_pad = float(meta_cfg.get("pickup_order_prob", 0.0)) > 0.0
    lower_obs_norm = jax.lax.stop_gradient(lower_policy.obs_norm)
    ref_lower_params = jax.lax.stop_gradient(_clone_distinct_buffers(lower_policy.params))

    lower_model = build_lower_actor_critic(lower_policy, lower_rl_cfg, policy_batch=policy_batch)
    spec, reset_fn, joint_step_fn = _make_joint_level1_step_fn(
        tables,
        config,
        lower_policy=lower_policy,
        lower_model=lower_model,
        decision_stride=stride,
        batch_size=cfg.batch_size,
        rules=rules,
        max_ticks=cfg.max_ticks,
        controlled_agent=cfg.controlled_agent,
        npc_policy=npc_policy,
        throw_policy=throw_policy,
        reward_shaping=reward_shaping,
        control_full_team=cfg.control_full_team,
        randomize_stage=cfg.randomize_stage,
        randomize_round_clock=cfg.randomize_round_clock,
        watch_yaw_reward=cfg.lower_watch_yaw_reward,
        move_speed_reward=cfg.lower_move_speed_reward,
        l1_target_jump_penalty=cfg.l1_target_jump_penalty,
        use_bf16=cfg.use_bf16,
        directive_move_reward=cfg.lower_directive_move_reward,
        directive_utility_reward=cfg.lower_directive_utility_reward,
        no_vis_spin_penalty=cfg.l0_no_vis_spin_penalty,
        no_vis_transit_crouch_penalty=cfg.l0_no_vis_transit_crouch_penalty,
        include_l2_order=cfg.include_l2_order,
        l2_order_dropout_prob=cfg.l2_order_dropout_prob,
        cache_stage_prob=cfg.cache_stage_prob,
        cache_near_spawn_prob=cfg.cache_near_spawn_prob,
    )

    l1_model = RecurrentActorCritic.from_spec(spec, rl_cfg)
    l1_optimizer = _make_optimizer(rl_cfg)
    l1_chunk_len = _resolve_chunk_len(rl_cfg.horizon, spec.batch_size, rl_cfg.num_minibatches, rl_cfg.chunk_len)

    lower_optimizer = _make_optimizer(lower_rl_cfg)
    num_lower_chunks = rl_cfg.horizon * policy_batch
    lower_num_mb = resolve_lower_num_minibatches(
        num_lower_chunks, stride, cfg.num_minibatches, cfg.lower_num_minibatches
    )

    def _compute_lower_bootstrap(
        final_hier: HierarchicalEnvState,
        lower_params: ActorCriticParams,
        lower_popart: PopArtState,
        tbl: SimStaticTables,
    ) -> jax.Array:
        dir_obs_all = project_l1_directive_obs(final_hier.active_directive, final_hier.sim_state.agents, tables=tbl)
        if cfg.control_full_team:
            raw_obs = build_obs_agents(
                final_hier.sim_state,
                config,
                start_agent=0,
                stop_agent=n_att,
                max_ticks=resolved_max_ticks,
                tables=tbl,
            ).reshape((policy_batch, -1))
            suf = dir_obs_all[:, :n_att, :].reshape((policy_batch, L1_DIRECTIVE_DIM))
            h_final = final_hier.lower_hidden[:, :n_att, :].reshape((policy_batch, -1))
        else:
            raw_obs = build_obs_single(
                final_hier.sim_state,
                config,
                agent_idx=cfg.controlled_agent,
                max_ticks=resolved_max_ticks,
                tables=tbl,
            )
            suf = dir_obs_all[:, cfg.controlled_agent, :]
            h_final = final_hier.lower_hidden[:, cfg.controlled_agent, :]
        aligned = _align_lower_obs(
            raw_obs,
            lower_obs_dim,
            suffix=suf,
            allow_pickup_pad=allow_pickup_pad,
            obs_layout_version=lower_obs_layout_version,
        )
        return lower_model.predict_value((lower_params, lower_obs_norm, lower_popart), h_final, aligned)

    def _joint_train_step(
        key: PRNGKey,
        state: JointTrainState,
        env_tables: SimStaticTables,
    ) -> tuple[JointTrainState, dict[str, jax.Array]]:
        k_roll, k_l1_upd, k_l0_upd = jax.random.split(key, 3)
        l1_bundle: PolicyBundle = (state.params, state.obs_stats, state.popart_state)
        joint_env_params = _JointEnvParams(
            tables=env_tables,
            lower_params=state.lower_params,
            lower_popart_state=state.lower_popart_state,
        )
        final_carry, traj = rollout_scan(
            k_roll,
            state.carry,
            l1_bundle,
            joint_env_params,
            step_fn=joint_step_fn,
            policy_fn=l1_model.step,
            horizon=rl_cfg.horizon,
            reset_policy_state_fn=_reset_recurrent_state,
            policy_kwargs_fn=_make_l1_policy_kwargs_fn(
                l1_model,
                control_full_team=cfg.control_full_team,
                controlled_agent=cfg.controlled_agent,
                n_att=n_att,
                policy_batch=policy_batch,
            ),
            obs_dtype=jnp.bfloat16 if rl_cfg.use_bf16 else None,
        )

        # --- L1 PPO Update ---
        l1_view = TrainState(
            params=state.params,
            opt_state=state.opt_state,
            obs_stats=state.obs_stats,
            popart_state=state.popart_state,
            carry=state.carry,
            step=state.step,
        )
        l1_chunks, l1_p_ppo, new_l1_pa, l1_returns, l1_old_v, l1_valid = _prepare_rollout_chunks(
            l1_view, traj, traj.reward, model=l1_model, config=rl_cfg
        )
        new_l1_p, new_l1_opt, l1_sums, l1_epochs = _run_ppo_epochs(
            k_l1_upd,
            l1_p_ppo,
            state.opt_state,
            l1_chunks,
            model=l1_model,
            optimizer=l1_optimizer,
            chunk_len=l1_chunk_len,
        )
        new_obs_stats = (
            update_running_stats(state.obs_stats, traj.obs, mask=l1_valid) if rl_cfg.use_obs_norm else state.obs_stats
        )

        # --- L0 KL-Anchored PPO Update ---
        l0_boot_v = _compute_lower_bootstrap(
            cast(HierarchicalEnvState, final_carry.env_state),
            state.lower_params,
            state.lower_popart_state,
            env_tables,
        )
        new_l0_p, new_l0_opt, new_l0_pa, l0_metrics = _update_lower_from_rollout(
            k_l0_upd,
            state=state,
            l0_ticks=cast(_LowerTickSample, traj.info["l0_ticks"]),
            l0_hidden_init=traj.info["l0_hidden_init"].reshape((num_lower_chunks, -1)),
            l0_boot_v=l0_boot_v,
            lower_model=lower_model,
            ref_lower_params=ref_lower_params,
            lower_optimizer=lower_optimizer,
            lower_rl_cfg=lower_rl_cfg,
            horizon=rl_cfg.horizon,
            stride=stride,
            policy_batch=policy_batch,
            lower_num_mb=lower_num_mb,
            lower_kl_coef=cfg.lower_kl_coef,
        )

        # --- Metrics ---
        d1 = jnp.maximum(l1_epochs, jnp.float32(1.0))
        l1_names = ("policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction")
        metrics: dict[str, jax.Array] = {k: v / d1 for k, v in zip(l1_names, l1_sums, strict=True)}
        metrics |= {
            "explained_variance": _explained_variance(l1_returns, l1_old_v, l1_valid),
            "epochs_run": l1_epochs,
            "mean_reward": jnp.mean(traj.reward.astype(jnp.float32)),
            "directive_active_frac": _masked_mean(traj.info["directive_active"].astype(jnp.float32), l1_valid),
        }
        if "cache_damage" in traj.info:
            metrics["train_cache_damage"] = jnp.sum(traj.info["cache_damage"].astype(jnp.float32))
        metrics |= l0_metrics

        next_state = JointTrainState(
            params=new_l1_p,
            opt_state=new_l1_opt,
            obs_stats=new_obs_stats,
            popart_state=new_l1_pa,
            carry=final_carry,
            step=state.step + jnp.int32(1),
            lower_params=new_l0_p,
            lower_opt_state=new_l0_opt,
            lower_popart_state=new_l0_pa,
        )
        return next_state, metrics

    return spec, reset_fn, make_donated_update(_joint_train_step, donate_argnums=(1,))


__all__ = [
    "JointTrainState",
    "build_lower_actor_critic",
    "build_lower_trainer_config",
    "init_joint_train_state",
    "make_joint_level1_train_step_with_params",
    "resolve_lower_num_minibatches",
]
