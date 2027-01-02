"""Hierarchical L0 -> L1 -> L2 execution and Team Commander adapters for the unified JAX core.

Provides pure-JAX, branchless, 32-bit-only goal-conditioned hierarchical policy execution with zero
nested ``jax.jit`` calls, zero action blending, and zero legacy simulator imports:

- Frozen lower-level policy evaluation (:func:`eval_frozen_policy_single` and
  :func:`eval_frozen_policy_per_agent`) wrapped in ``jax.lax.stop_gradient`` so lower-level
  weights are never updated by higher-level optimizers while their recurrent carry is threaded
  through the environment state PyTree and reset on episode completion.
- World-anchored Level-1 -> Level-0 tactical directives (:class:`L1Directive`,
  :func:`decode_l1_directive`, :func:`project_l1_directive_obs`) re-projected into each agent's
  body frame at every 0.1 s tick, plus synthetic directive sampling
  (:func:`sample_synthetic_l1_directives`) for standalone goal-conditioned Level-0 training.
- Level-1 hierarchical wrapper (:func:`make_level1_hierarchical_env`) that outputs 6-dim directives
  at the L1 stride and passes the 8-dim body-relative directive observation to a frozen Level-0
  policy at every inner 0.1 s tick so only Level-0 outputs raw 10 Hz controls.
- Level-2 Team Commander environment (:func:`make_level2_commander_env` and
  :func:`make_level2_commander_env_from_map_spec`) with composable multi-group orders
  (:data:`COMMANDER_ACTION_DIM`), leak-free team observations via
  :func:`~mapgen.sim.core.adapters.extract_commander_obs`, 10-dim body-relative order projection
  (:func:`project_l2_order_obs`) into Level-1 -> Level-0 execution, and per-episode partial control
  (:func:`make_partial_control_mask_fn`).
- Optional differential-LR optimizer (:func:`build_differential_lr_optimizer`) for low-LR
  lower-layer unfreezing.

This module performs no JAX array allocation at import time and serves as the stable
public facade over :mod:`mapgen.sim.core.hierarchy_directives`,
:mod:`mapgen.sim.core.hierarchy_frozen`, :mod:`mapgen.sim.core.hierarchy_l1`, and
:mod:`mapgen.sim.core.hierarchy_l2`.
"""

from __future__ import annotations

from mapgen.sim.core.hierarchy_directives import (
    _DIRECTIVE_LOOK_ALIGN_REWARD,  # noqa: F401
    _DIRECTIVE_MOVE_DELTA_CLIP,  # noqa: F401
    _DIRECTIVE_MOVE_PROGRESS_SCALE,  # noqa: F401
    _DIRECTIVE_UNCOMMANDED_THROW_PENALTY,  # noqa: F401
    _DIRECTIVE_UTILITY_THROW_REWARD,  # noqa: F401
    _DIRECTIVE_WRONG_UTILITY_PENALTY,  # noqa: F401
    _NO_VIS_EXTREME_PITCH_PENALTY,  # noqa: F401
    _NO_VIS_PITCH_LIMIT_DEG,  # noqa: F401
    _STUCK_WALK_BASE_SPEED,  # noqa: F401
    _STUCK_WALK_CMD_THRESHOLD,  # noqa: F401
    _STUCK_WALK_MIN_SPEED,  # noqa: F401
    _STUCK_WALK_PENALTY,  # noqa: F401
    _STUCK_WALK_SPEED_FRAC,  # noqa: F401
    _SYNTH_NO_DIRECTIVE_PROB,  # noqa: F401
    _SYNTH_TACTICAL_DIRECTIVE_PROB,  # noqa: F401
    COMMANDER_ACTION_DIM,
    COMMANDER_ASSIGN_SLOTS,
    COMMANDER_GROUP_ORDER_DIM,
    COMMANDER_KEEP_DIM,
    COMMANDER_TARGET_OFFSET_SCALE,
    GOAL_HOLD,
    GOAL_LEAVE,
    GOAL_MOVE,
    GOAL_TAKE,
    HIERARCHY_VERSION,
    L1_ACTION_DIM,
    L1_BINARY_ACTION_INDICES,
    L1_CATEGORICAL_ACTION_SLICES,
    L1_DIRECTIVE_DIM,
    L1_TARGET_SCALE,
    L1_UTILITY_SLICE,
    L2_ORDER_DIM,
    L2_ORDER_DIST_SCALE,
    LEGACY_L1_ACTION_DIM,
    LEGACY_L1_DIRECTIVE_DIM,
    LEGACY_V2_L1_ACTION_DIM,
    MAX_COMMANDER_GROUPS,
    BotOrder,
    HierarchicalEnvState,
    L0DirectiveEnvState,
    L1Directive,
    _bot_order_to_l1_directive,  # noqa: F401
    _directive_obedience_shaping,  # noqa: F401
    _directive_utility_obedience_term,  # noqa: F401
    _HierStrideCarry,  # noqa: F401
    _l2_order_progress_reward,  # noqa: F401
    _resolve_synth_objective_and_nav_xy,  # noqa: F401
    decode_l1_directive,
    decode_l1_directive_xy_yaw,
    detect_deployed_ordnance_kind,
    empty_bot_order,
    empty_l1_directive,
    l0_directive_obs_dim,
    l1_order_obs_dim,
    project_l1_directive_obs,
    project_l1_directive_obs_agent,
    project_l1_directive_obs_v5,
    project_l1_directive_obs_xy_yaw,
    project_l1_directive_obs_xy_yaw_v5,
    project_l2_order_obs,
    sample_synthetic_l1_directives,
    sample_synthetic_l2_orders,
    slice_l1_directive_agent,
    wrap_level0_env_with_synthetic_directives,
)
from mapgen.sim.core.hierarchy_frozen import (
    _align_lower_obs,  # noqa: F401
    _decode_per_agent_flat_actions,  # noqa: F401
    _eval_frozen_forward,  # noqa: F401
    blend_order_and_lower_action,
    build_differential_lr_optimizer,
    eval_frozen_policy_per_agent,
    eval_frozen_policy_single,
    make_l0_throw_policy,
    modulate_l0_action_with_l1,
    policy_action_layout_version,
    policy_hidden_dim,
    validate_lower_policy_obs_dim,
)
from mapgen.sim.core.hierarchy_joint import (
    JointTrainState,
    build_lower_actor_critic,
    build_lower_trainer_config,
    init_joint_train_state,
    make_joint_level1_train_step_with_params,
    resolve_lower_num_minibatches,
)
from mapgen.sim.core.hierarchy_l1 import (
    _compute_hier_step_reward,  # noqa: F401
    _finalize_hier_team_step_out,  # noqa: F401
    _init_hier_stride_carry,  # noqa: F401
    _init_hier_team_stride_carry,  # noqa: F401
    _make_level1_hierarchical_team_env,  # noqa: F401
    _reset_level1_sim_state,  # noqa: F401
    _update_hier_stride_carry,  # noqa: F401
    make_level1_hierarchical_env,
)
from mapgen.sim.core.hierarchy_l2 import (
    _DEFAULT_LEVEL1_STRIDE,  # noqa: F401
    _ORDER_HOLD_ARRIVE_RADIUS,  # noqa: F401
    _ORDER_LEDGE_JUMP_DELTA_Z,  # noqa: F401
    _ORDER_MOVE_ARRIVE_RADIUS,  # noqa: F401
    _ORDER_STALL_NUDGE_PERIOD,  # noqa: F401
    _ORDER_STALL_SPEED_THRESHOLD,  # noqa: F401
    _ORDER_TAKE_ARRIVE_RADIUS,  # noqa: F401
    _ORDER_THROW_FLIGHT_S,  # noqa: F401
    _ORDER_THROW_HEIGHT,  # noqa: F401
    _ORDER_THROW_RANGE,  # noqa: F401
    _ORDER_WALL_AVOID_WEIGHT,  # noqa: F401
    _commander_tick_ctrl_action,  # noqa: F401
    _CommanderEnvCtx,  # noqa: F401
    _compute_order_aim,  # noqa: F401
    _order_ordnance_action,  # noqa: F401
    _reset_commander_sim_state,  # noqa: F401
    _resolve_lower_policy_stride,  # noqa: F401
    _resolve_order_nav_direction,  # noqa: F401
    _validate_commander_lower_policies,  # noqa: F401
    decode_commander_action,
    make_level2_commander_env,
    make_level2_commander_env_from_map_spec,
    make_partial_control_mask_fn,
    order_following_sim_action,
)

__all__ = [
    "COMMANDER_ACTION_DIM",
    "COMMANDER_ASSIGN_SLOTS",
    "COMMANDER_GROUP_ORDER_DIM",
    "COMMANDER_KEEP_DIM",
    "COMMANDER_TARGET_OFFSET_SCALE",
    "GOAL_HOLD",
    "GOAL_LEAVE",
    "GOAL_MOVE",
    "GOAL_TAKE",
    "HIERARCHY_VERSION",
    "L1_ACTION_DIM",
    "L1_BINARY_ACTION_INDICES",
    "L1_CATEGORICAL_ACTION_SLICES",
    "L1_DIRECTIVE_DIM",
    "L1_TARGET_SCALE",
    "L1_UTILITY_SLICE",
    "L2_ORDER_DIM",
    "L2_ORDER_DIST_SCALE",
    "LEGACY_L1_ACTION_DIM",
    "LEGACY_L1_DIRECTIVE_DIM",
    "LEGACY_V2_L1_ACTION_DIM",
    "MAX_COMMANDER_GROUPS",
    "BotOrder",
    "HierarchicalEnvState",
    "JointTrainState",
    "L0DirectiveEnvState",
    "L1Directive",
    "blend_order_and_lower_action",
    "build_differential_lr_optimizer",
    "build_lower_actor_critic",
    "build_lower_trainer_config",
    "decode_commander_action",
    "decode_l1_directive",
    "decode_l1_directive_xy_yaw",
    "detect_deployed_ordnance_kind",
    "empty_bot_order",
    "empty_l1_directive",
    "eval_frozen_policy_per_agent",
    "eval_frozen_policy_single",
    "init_joint_train_state",
    "l0_directive_obs_dim",
    "l1_order_obs_dim",
    "make_joint_level1_train_step_with_params",
    "make_l0_throw_policy",
    "make_level1_hierarchical_env",
    "make_level2_commander_env",
    "make_level2_commander_env_from_map_spec",
    "make_partial_control_mask_fn",
    "modulate_l0_action_with_l1",
    "order_following_sim_action",
    "policy_action_layout_version",
    "policy_hidden_dim",
    "project_l1_directive_obs",
    "project_l1_directive_obs_agent",
    "project_l1_directive_obs_v5",
    "project_l1_directive_obs_xy_yaw",
    "project_l1_directive_obs_xy_yaw_v5",
    "project_l2_order_obs",
    "resolve_lower_num_minibatches",
    "sample_synthetic_l1_directives",
    "sample_synthetic_l2_orders",
    "slice_l1_directive_agent",
    "validate_lower_policy_obs_dim",
    "wrap_level0_env_with_synthetic_directives",
]
