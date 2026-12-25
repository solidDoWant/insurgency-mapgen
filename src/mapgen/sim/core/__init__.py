"""Unified GPU-native simulator state types, fused step pipeline, and bucketing helpers."""

from __future__ import annotations

from mapgen.sim.core.adapters import (
    FLAT_ACTION_DIM,
    decode_flat_action,
    make_level0_env,
    make_level1_env,
    make_level2_env,
)
from mapgen.sim.core.ballistics import CombatAction, CombatStepOut, step_ballistics
from mapgen.sim.core.explosives import ExplosivesStepOut, OrdnanceAction, step_explosives
from mapgen.sim.core.movement import MoveAction, idle_move_action, step_movement
from mapgen.sim.core.objectives import ObjectiveRules, ObjectiveStepOut, step_objectives
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    AgentState,
    BucketCaps,
    MotorSubState,
    ObjectiveState,
    PerceptionState,
    SimConfig,
    SimState,
    SimStaticTables,
    WeaponSubState,
    WorldDynamicState,
    bucket_caps_for,
    init_empty_state,
    pad_to_cap,
    state_nbytes,
    valid_mask,
)
from mapgen.sim.core.step import (
    SimAction,
    idle_sim_action,
    make_sim_env,
    obs_dim,
    sim_reset,
    sim_step,
)

__all__ = [
    "FLAT_ACTION_DIM",
    "AgentState",
    "BucketCaps",
    "CombatAction",
    "CombatStepOut",
    "ExplosivesStepOut",
    "MotorSubState",
    "MoveAction",
    "ObjectiveRules",
    "ObjectiveState",
    "ObjectiveStepOut",
    "OrdnanceAction",
    "PerceptionState",
    "SimAction",
    "SimConfig",
    "SimState",
    "SimStaticTables",
    "WeaponSubState",
    "WorldDynamicState",
    "bucket_caps_for",
    "decode_flat_action",
    "idle_move_action",
    "idle_sim_action",
    "init_empty_state",
    "make_level0_env",
    "make_level1_env",
    "make_level2_env",
    "make_sim_env",
    "obs_dim",
    "pad_to_cap",
    "sim_reset",
    "sim_step",
    "state_nbytes",
    "step_ballistics",
    "step_explosives",
    "step_movement",
    "step_objectives",
    "step_perception",
    "valid_mask",
]
