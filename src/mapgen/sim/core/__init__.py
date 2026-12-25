"""Unified GPU-native simulator state types and bucketing helpers."""

from __future__ import annotations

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

__all__ = [
    "AgentState",
    "BucketCaps",
    "MotorSubState",
    "ObjectiveState",
    "PerceptionState",
    "SimConfig",
    "SimState",
    "SimStaticTables",
    "WeaponSubState",
    "WorldDynamicState",
    "bucket_caps_for",
    "init_empty_state",
    "pad_to_cap",
    "state_nbytes",
    "valid_mask",
]
