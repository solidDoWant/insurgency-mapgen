"""Flat continuous-action L0/L1/L2 ``env_contract`` adapters over the unified JAX core.

Maps flat ``float32[B, FLAT_ACTION_DIM]`` policy outputs in ``[-1.0, 1.0]`` into batched
:class:`~mapgen.sim.core.step.SimAction` PyTrees for controlled agent slots (leaving
uncontrolled slots to ``npc_policy`` or idle) and returns ``(EnvSpec, ResetFn, StepFn)`` tuples
compatible with :mod:`mapgen.sim.rl_trainer_core` without any legacy shim.

Tier wrappers:
- :func:`make_level0_env`: 1-tick control stride (0.1 s at default ``SimConfig.dt = 0.1`` s / 10 Hz)
  with ray ring required.
- :func:`make_level1_env`: multi-tick inner ``jax.lax.scan`` (default 6 ticks, 0.6 s at default
  ``SimConfig.dt = 0.1`` s / 10 Hz).
- :func:`make_level2_env`: multi-tick inner ``jax.lax.scan`` (default 10 ticks, 1.0 s at default
  ``SimConfig.dt = 0.1`` s / 10 Hz).

Optional extensions:
- Partial control (``partial_control=True``, ``controlled_mask``, or per-episode
  ``controlled_mask_fn``) masks commander actions onto controlled slots only, routes uncontrolled
  teammates through ``npc_policy`` (or idle when ``None``), emits ``info["controlled_mask"]``
  (``bool[B, A]``), and appends per-teammate ``[pos_x, pos_y, pos_z, alive, is_controlled]``
  blocks after ``obs_dim(caps)`` with non-teammate slots zeroed. Team outcome rewards stay
  strictly shared across the whole team.
- Optional ``throw_policy`` (:class:`ThrowPolicyFn`) delegates requested ordnance throws inside the
  pure-JAX tick loop so learned L0 throw policies override aim, velocity, kind, and release timing.

All wrappers preserve pre-reset observations in ``info["final_obs"]`` and avoid
``while_loop``, ``lax.cond``, 64-bit arithmetic, and host callbacks. This module performs no
JAX array allocation at import time and serves as the stable public facade over
:mod:`mapgen.sim.core.adapters_shaping`, :mod:`mapgen.sim.core.adapters_obs`,
:mod:`mapgen.sim.core.adapters_actions`, and :mod:`mapgen.sim.core.adapters_envs`.
"""

from __future__ import annotations

from mapgen.sim.core.adapters_actions import (
    _TERNARY_THRESHOLD,  # noqa: F401
    _THROW_THRESHOLD,  # noqa: F401
    ACTION_LAYOUT_VERSION,
    FLAT_ACTION_DIM,
    FLAT_BINARY_ACTION_INDICES,
    FLAT_CATEGORICAL_ACTION_SLICES,
    FLAT_DEPLOY_UTILITY_IDX,
    FLAT_FIRE_IDX,
    FLAT_JUMP_IDX,
    FLAT_LEAN_IDX,
    FLAT_ORDNANCE_SLICE,
    FLAT_RELOAD_IDX,
    FLAT_SIDERAIL_IDX,
    FLAT_SIGHTS_IDX,
    FLAT_SLIDE_IDX,
    FLAT_SPRINT_IDX,
    FLAT_STANCE_SLICE,
    FLAT_THROW_UNDERHAND_IDX,
    FLAT_WEAPON_SLOT_SLICE,
    GEAR_TOGGLE_DIM,
    LEGACY_ACTION_LAYOUT_VERSION,
    LEGACY_FLAT_ACTION_DIM,
    LEGACY_PICKUP_ACTION_DIM,
    LEGACY_V2_ACTION_LAYOUT_VERSION,
    LEGACY_V2_FLAT_ACTION_DIM,
    LEGACY_V2_PICKUP_ACTION_DIM,
    LEGACY_V3_ACTION_LAYOUT_VERSION,
    LEGACY_V3_FLAT_ACTION_DIM,
    LEGACY_V3_PICKUP_ACTION_DIM,
    LEGACY_V4_ACTION_LAYOUT_VERSION,
    LEGACY_V4_FLAT_ACTION_DIM,
    LEGACY_V4_PICKUP_ACTION_DIM,
    LEGACY_V4_SIDERAIL_IDX,
    LEGACY_V4_WEAPON_SLOT_SLICE,
    MAX_PITCH_DELTA_DEG,
    MAX_YAW_DELTA_DEG,
    NUM_STANCE_CHOICES,
    NUM_WEAPON_SLOT_CHOICES,
    PICKUP_ACTION_DIM,
    ControlledMaskFn,
    NpcPolicyFn,
    ThrowPolicyFn,
    _apply_throw_policy,  # noqa: F401
    _decode_step_action,  # noqa: F401
    _decode_team_step_action,  # noqa: F401
    _finalize_step_info,  # noqa: F401
    _merge_controlled_action,  # noqa: F401
    _resolve_static_control_mask,  # noqa: F401
    _resolve_step_control_mask,  # noqa: F401
    _resolve_tick_action,  # noqa: F401
    _select_lane_mask,  # noqa: F401
    _StrideCarry,  # noqa: F401
    action_layout_version_from_meta,
    decode_flat_action,
    decode_flat_action_for_layout,
    decode_flat_ordnance_kind,
    decode_per_agent_flat_actions,
    decode_per_agent_flat_actions_for_layout,
    flat_action_dim_for_layout,
    flat_binary_action_indices,
    flat_categorical_action_slices,
    flat_deploy_utility_idx_for_layout,
    flat_throw_underhand_idx_for_layout,
    slice_flat_action_for_layout,
)
from mapgen.sim.core.adapters_envs import (
    _apply_variable_defenders,  # noqa: F401
    _attach_pickup_reward_and_info,  # noqa: F401
    _finalize_team_step_out,  # noqa: F401
    _init_team_stride_carry,  # noqa: F401
    _make_flat_env,  # noqa: F401
    _make_flat_team_env,  # noqa: F401
    _make_reset_fn,  # noqa: F401
    _make_single_step_fn,  # noqa: F401
    _resolve_level1_npc_policy,  # noqa: F401
    _validate_defender_range,  # noqa: F401
    _validate_pickup_config,  # noqa: F401
    make_level0_env,
    make_level0_env_from_map_spec,
    make_level1_env,
    make_level1_env_from_map_spec,
    make_level2_env,
    make_level2_env_from_map_spec,
)
from mapgen.sim.core.adapters_obs import (
    _COMMANDER_POS_SCALE,  # noqa: F401
    _PICKUP_GRENADE_KINDS,  # noqa: F401
    _PICKUP_REL_POS_SCALE,  # noqa: F401
    COMMANDER_ENEMY_SUMMARY_DIM,
    COMMANDER_GLOBAL_DIM,
    COMMANDER_TEAMMATE_STRIDE,
    DEFAULT_PICKUP_GRENADE_PROB,
    DEFAULT_PICKUP_REWARD,
    DEFAULT_PICKUP_SPAWN_RADIUS,
    GEAR_OBS_DIM,
    PICKUP_ORDER_OBS_DIM,
    TEAMMATE_OBS_STRIDE,
    _build_gear_obs,  # noqa: F401
    _build_pickup_order_obs,  # noqa: F401
    _build_team_commander_obs,  # noqa: F401
    _build_team_gear_obs,  # noqa: F401
    _build_team_pickup_order_obs,  # noqa: F401
    _build_teammate_obs,  # noqa: F401
    _commander_global_summary,  # noqa: F401
    _extract_commander_obs,  # noqa: F401
    _resolve_controlled_mask_tensor,  # noqa: F401
    _sample_l0_pickup_state,  # noqa: F401
    _validate_controlled_agent,  # noqa: F401
    commander_obs_dim,
    extract_commander_obs,
    gear_toggle_obs_dim,
    partial_control_obs_dim,
    pickup_order_obs_dim,
)
from mapgen.sim.core.adapters_shaping import (
    _NAV_DIST_FINITE_LIMIT,  # noqa: F401
    _NAV_PROGRESS_DELTA_CLIP,  # noqa: F401
    DEFAULT_DENSE_SHAPING,
    DenseRewardShaping,
    _objective_nav_progress_per_agent,  # noqa: F401
    compute_dense_step_shaping,
    compute_dense_step_shaping_per_agent,
)

__all__ = [
    "ACTION_LAYOUT_VERSION",
    "COMMANDER_ENEMY_SUMMARY_DIM",
    "COMMANDER_GLOBAL_DIM",
    "COMMANDER_TEAMMATE_STRIDE",
    "DEFAULT_DENSE_SHAPING",
    "DEFAULT_PICKUP_GRENADE_PROB",
    "DEFAULT_PICKUP_REWARD",
    "DEFAULT_PICKUP_SPAWN_RADIUS",
    "FLAT_ACTION_DIM",
    "FLAT_BINARY_ACTION_INDICES",
    "FLAT_CATEGORICAL_ACTION_SLICES",
    "FLAT_DEPLOY_UTILITY_IDX",
    "FLAT_FIRE_IDX",
    "FLAT_JUMP_IDX",
    "FLAT_LEAN_IDX",
    "FLAT_ORDNANCE_SLICE",
    "FLAT_RELOAD_IDX",
    "FLAT_SIDERAIL_IDX",
    "FLAT_SIGHTS_IDX",
    "FLAT_SLIDE_IDX",
    "FLAT_SPRINT_IDX",
    "FLAT_STANCE_SLICE",
    "FLAT_THROW_UNDERHAND_IDX",
    "FLAT_WEAPON_SLOT_SLICE",
    "GEAR_OBS_DIM",
    "GEAR_TOGGLE_DIM",
    "LEGACY_ACTION_LAYOUT_VERSION",
    "LEGACY_FLAT_ACTION_DIM",
    "LEGACY_PICKUP_ACTION_DIM",
    "LEGACY_V2_ACTION_LAYOUT_VERSION",
    "LEGACY_V2_FLAT_ACTION_DIM",
    "LEGACY_V2_PICKUP_ACTION_DIM",
    "LEGACY_V3_ACTION_LAYOUT_VERSION",
    "LEGACY_V3_FLAT_ACTION_DIM",
    "LEGACY_V3_PICKUP_ACTION_DIM",
    "LEGACY_V4_ACTION_LAYOUT_VERSION",
    "LEGACY_V4_FLAT_ACTION_DIM",
    "LEGACY_V4_PICKUP_ACTION_DIM",
    "LEGACY_V4_SIDERAIL_IDX",
    "LEGACY_V4_WEAPON_SLOT_SLICE",
    "MAX_PITCH_DELTA_DEG",
    "MAX_YAW_DELTA_DEG",
    "NUM_STANCE_CHOICES",
    "NUM_WEAPON_SLOT_CHOICES",
    "PICKUP_ACTION_DIM",
    "PICKUP_ORDER_OBS_DIM",
    "TEAMMATE_OBS_STRIDE",
    "ControlledMaskFn",
    "DenseRewardShaping",
    "NpcPolicyFn",
    "ThrowPolicyFn",
    "action_layout_version_from_meta",
    "commander_obs_dim",
    "compute_dense_step_shaping",
    "compute_dense_step_shaping_per_agent",
    "decode_flat_action",
    "decode_flat_action_for_layout",
    "decode_flat_ordnance_kind",
    "decode_per_agent_flat_actions",
    "decode_per_agent_flat_actions_for_layout",
    "extract_commander_obs",
    "flat_action_dim_for_layout",
    "flat_binary_action_indices",
    "flat_categorical_action_slices",
    "flat_deploy_utility_idx_for_layout",
    "flat_throw_underhand_idx_for_layout",
    "gear_toggle_obs_dim",
    "make_level0_env",
    "make_level0_env_from_map_spec",
    "make_level1_env",
    "make_level1_env_from_map_spec",
    "make_level2_env",
    "make_level2_env_from_map_spec",
    "partial_control_obs_dim",
    "pickup_order_obs_dim",
    "slice_flat_action_for_layout",
]
