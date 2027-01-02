"""Flat action decoding, callback protocols, and tick-action merging for unified-core adapters.

Defines the flat continuous action space (:data:`FLAT_ACTION_DIM`), callback protocols
(:class:`NpcPolicyFn`, :class:`ControlledMaskFn`, :class:`ThrowPolicyFn`), PyTree stride
carry (:class:`_StrideCarry`), flat action decoders (:func:`decode_flat_action`,
:func:`decode_per_agent_flat_actions`), and NPC/throw-policy action merging helpers.
This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Final, NamedTuple, Protocol

import jax
import jax.numpy as jnp

from mapgen.sim.core._movement_constants import MoveAction, idle_move_action
from mapgen.sim.core.adapters_obs import (
    _resolve_controlled_mask_tensor,
    _validate_controlled_agent,
)
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.explosives import (
    DEFAULT_C4_THROW_SPEED,
    DEFAULT_GL_LAUNCH_SPEED,
    DEFAULT_ROCKET_START_SPEED,
    NUM_ORD_KINDS,
    ORD_C4,
    ORD_FRAG,
    ORD_GL_40MM,
    ORD_GL_40MM_SMOKE,
    ORD_NONE,
    ORD_ROCKET,
    UNDERHAND_C4_THROW_SPEED,
    UNDERHAND_C4_UP_VEL,
    UNDERHAND_THROW_SPEED,
    UNDERHAND_UP_VEL,
    OrdnanceAction,
    make_ordnance_action,
    view_throw_velocity,
)
from mapgen.sim.core.objectives import ObjectiveRules
from mapgen.sim.core.state import (
    NO_INDEX,
    STANCE_CROUCH,
    STANCE_PRONE,
    STANCE_STAND,
    SimConfig,
    SimState,
    SimStaticTables,
)
from mapgen.sim.core.step_actions import SimAction
from mapgen.sim.env_contract import PRNGKey

# Action layout version written to checkpoint meta.json:
#   1: legacy 16-dim flat / 6-dim L1
#   2: legacy 25-dim flat (16..24 9-way ordnance) / 13-dim L1 (4..12 9-way utility_kind)
#   3: legacy 16-dim motor flat (12=deploy_ordered_utility, 13=throw_underhand, 14=continuous switch_slot, 15=siderail)
#   4: legacy 19-dim motor flat (4=continuous stance, 14..17 4-way categorical weapon_slot, 18=siderail)
#   5: 21-dim motor flat (4..6 3-way categorical stance [stand, crouch, prone], 16..19 4-way categorical weapon_slot,
#      20=siderail)
ACTION_LAYOUT_VERSION: Final[int] = 5
LEGACY_V4_ACTION_LAYOUT_VERSION: Final[int] = 4
LEGACY_V3_ACTION_LAYOUT_VERSION: Final[int] = 3
LEGACY_V2_ACTION_LAYOUT_VERSION: Final[int] = 2
LEGACY_ACTION_LAYOUT_VERSION: Final[int] = 1

# Flat action vector width (compact purely-motor L0 action space, layout v5):
#   0: move_x                  [-1, 1] -> lateral/forward input x
#   1: move_y                  [-1, 1] -> lateral/forward input y
#   2: yaw_delta               [-1, 1] -> scaled by MAX_YAW_DELTA_DEG
#   3: pitch_delta             [-1, 1] -> scaled by MAX_PITCH_DELTA_DEG
#   4..6: stance               3-way categorical [0=stand, 1=crouch, 2=prone]
#   7: lean                    < -1/3 left (-1), > 1/3 right (+1), else center (0)
#   8: sprint                  > 0.0 -> True
#   9: jump                    > 0.0 -> True
#  10: slide                   > 0.0 -> True
#  11: fire                    > 0.0 -> True (fires gun or swings knife when holding slot 2)
#  12: reload                  > 0.0 -> True
#  13: sights_up               > 0.0 -> True
#  14: deploy_ordered_utility  > 0.0 -> True (gated on L1 directive.utility_kind != ORD_NONE; hold-to-cook grenades)
#  15: throw_underhand         > 0.0 -> True (underhand lob vs overhand throw)
#  16..19: weapon_slot         4-way categorical [0=keep (-1), 1=primary (0), 2=secondary (1), 3=knife (2)]
#  20: siderail_on             > 0.0 -> True (shared flashlight/laser siderail toggle; gated by has_light/has_laser)
FLAT_STANCE_SLICE: Final[tuple[int, int]] = (4, 7)
NUM_STANCE_CHOICES: Final[int] = 3
FLAT_LEAN_IDX: Final = 7
FLAT_SPRINT_IDX: Final = 8
FLAT_JUMP_IDX: Final = 9
FLAT_SLIDE_IDX: Final = 10
FLAT_FIRE_IDX: Final = 11
FLAT_RELOAD_IDX: Final = 12
FLAT_SIGHTS_IDX: Final = 13
FLAT_DEPLOY_UTILITY_IDX: Final = 14
FLAT_THROW_UNDERHAND_IDX: Final = 15
FLAT_WEAPON_SLOT_SLICE: Final[tuple[int, int]] = (16, 20)
NUM_WEAPON_SLOT_CHOICES: Final[int] = 4
FLAT_SIDERAIL_IDX: Final = 20
FLAT_ACTION_DIM: Final = 21
LEGACY_V4_FLAT_ACTION_DIM: Final = 19
LEGACY_V4_PICKUP_ACTION_DIM: Final = LEGACY_V4_FLAT_ACTION_DIM + 1
LEGACY_V4_WEAPON_SLOT_SLICE: Final[tuple[int, int]] = (14, 18)
LEGACY_V4_SIDERAIL_IDX: Final = 18
LEGACY_V3_FLAT_ACTION_DIM: Final = 16
LEGACY_FLAT_ACTION_DIM: Final = 16
LEGACY_V2_FLAT_ACTION_DIM: Final = LEGACY_FLAT_ACTION_DIM + NUM_ORD_KINDS
LEGACY_V3_PICKUP_ACTION_DIM: Final = LEGACY_V3_FLAT_ACTION_DIM + 1
LEGACY_PICKUP_ACTION_DIM: Final = LEGACY_FLAT_ACTION_DIM + 1
LEGACY_V2_PICKUP_ACTION_DIM: Final = LEGACY_V2_FLAT_ACTION_DIM + 1
# Legacy v2 9-way ordnance slice kept for loading v2 checkpoints cleanly.
FLAT_ORDNANCE_SLICE: Final[tuple[int, int]] = (LEGACY_FLAT_ACTION_DIM, LEGACY_V2_FLAT_ACTION_DIM)

# Scaling constants for continuous view deltas and discrete action thresholds.
MAX_YAW_DELTA_DEG: Final = 15.0
MAX_PITCH_DELTA_DEG: Final = 10.0
_TERNARY_THRESHOLD: Final = 1.0 / 3.0
_THROW_THRESHOLD: Final = 0.5
# Action width appended when light/laser/NVG orders are enabled:
# action [light_on, laser_on, nvg_on] (> 0.5 sets ON if equipped, <= 0.5 sets OFF).
GEAR_TOGGLE_DIM: Final = 3
# Action width when L0 pickup orders are enabled (appended pickup trigger > 0.0).
PICKUP_ACTION_DIM: Final = FLAT_ACTION_DIM + 1

# Binary trigger indices in FLAT_ACTION_DIM that use independent Bernoulli (sigmoid) heads
# under the hybrid_bernoulli action distribution:
#   8: sprint, 9: jump, 10: slide, 11: fire, 12: reload, 13: sights_up,
#  14: deploy_ordered_utility, 15: throw_underhand, 20: siderail_on.
FLAT_BINARY_ACTION_INDICES: Final[tuple[int, ...]] = (8, 9, 10, 11, 12, 13, 14, 15, 20)
# L0 owns the discrete 3-way stance [stand, crouch, prone] and 4-way weapon_slot heads.
FLAT_CATEGORICAL_ACTION_SLICES: Final[tuple[tuple[int, int], ...]] = (FLAT_STANCE_SLICE, FLAT_WEAPON_SLOT_SLICE)


def decode_flat_ordnance_kind(flat_action: jax.Array) -> jax.Array:
    """Decode legacy v2 9-way ordnance slice ``[..., 16:25]`` (or deploy-slot fallback) into ``0..8``."""
    start, end = FLAT_ORDNANCE_SLICE
    if int(flat_action.shape[-1]) >= end:
        ord_slice = flat_action[..., start:end].astype(jnp.float32)
        has_cat = jnp.max(ord_slice, axis=-1) > jnp.min(ord_slice, axis=-1)
        cat_kind = jnp.argmax(ord_slice, axis=-1).astype(jnp.int8)
        legacy_kind = jnp.where(
            flat_action[..., 12].astype(jnp.float32) > jnp.float32(0.0),
            jnp.int8(ORD_FRAG),
            jnp.int8(ORD_NONE),
        )
        return jnp.where(has_cat, cat_kind, legacy_kind).astype(jnp.int8)
    deploy_idx = FLAT_DEPLOY_UTILITY_IDX if int(flat_action.shape[-1]) == FLAT_ACTION_DIM else 12
    return jnp.where(
        flat_action[..., deploy_idx].astype(jnp.float32) > jnp.float32(0.0),
        jnp.int8(ORD_FRAG),
        jnp.int8(ORD_NONE),
    ).astype(jnp.int8)


def flat_action_dim_for_layout(action_layout_version: int) -> int:
    """Return the flat motor action width (16 v1/v3, 25 v2, 19 v4, 21 v5+) for ``action_layout_version``."""
    if action_layout_version == LEGACY_V2_ACTION_LAYOUT_VERSION:
        return LEGACY_V2_FLAT_ACTION_DIM
    if action_layout_version <= LEGACY_V3_ACTION_LAYOUT_VERSION:
        return LEGACY_V3_FLAT_ACTION_DIM
    if action_layout_version == LEGACY_V4_ACTION_LAYOUT_VERSION:
        return LEGACY_V4_FLAT_ACTION_DIM
    return FLAT_ACTION_DIM


def flat_deploy_utility_idx_for_layout(action_layout_version: int) -> int:
    """Return the ``deploy_ordered_utility`` channel index (12 for v3/v4, 14 for v5+)."""
    return FLAT_DEPLOY_UTILITY_IDX if action_layout_version >= ACTION_LAYOUT_VERSION else 12


def flat_throw_underhand_idx_for_layout(action_layout_version: int) -> int:
    """Return the ``throw_underhand`` channel index (13 for v3/v4, 15 for v5+)."""
    return FLAT_THROW_UNDERHAND_IDX if action_layout_version >= ACTION_LAYOUT_VERSION else 13


def action_layout_version_from_meta(
    meta: Mapping[str, Any] | None,
    *,
    obs_layout_version: int | None = None,
) -> int:
    """Infer ``action_layout_version`` from checkpoint metadata (or legacy ``action_dim``/``obs_layout_version``)."""
    if not isinstance(meta, Mapping):
        return ACTION_LAYOUT_VERSION
    extra_meta = meta.get("extra_meta")
    raw_act_ver = extra_meta.get("action_layout_version") if isinstance(extra_meta, Mapping) else None
    if isinstance(raw_act_ver, int) and not isinstance(raw_act_ver, bool):
        return raw_act_ver
    act_dim = int(meta.get("action_dim", FLAT_ACTION_DIM))
    if act_dim in (LEGACY_V2_FLAT_ACTION_DIM, LEGACY_V2_PICKUP_ACTION_DIM, 13):
        inferred = LEGACY_V2_ACTION_LAYOUT_VERSION
    elif obs_layout_version == 5:
        inferred = LEGACY_ACTION_LAYOUT_VERSION
    elif act_dim in (LEGACY_V3_FLAT_ACTION_DIM, LEGACY_V3_PICKUP_ACTION_DIM):
        inferred = LEGACY_V3_ACTION_LAYOUT_VERSION
    elif act_dim in (LEGACY_V4_FLAT_ACTION_DIM, LEGACY_V4_PICKUP_ACTION_DIM):
        inferred = LEGACY_V4_ACTION_LAYOUT_VERSION
    else:
        inferred = ACTION_LAYOUT_VERSION
    return inferred


def slice_flat_action_for_layout(
    raw_action: jax.Array,
    *,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
) -> jax.Array:
    """Slice ``raw_action[..., :flat_dim]`` strictly according to ``action_layout_version``."""
    flat_dim = flat_action_dim_for_layout(action_layout_version)
    if int(raw_action.shape[-1]) < flat_dim:
        raise ValueError(
            f"Expected action width >= {flat_dim} for action_layout_version={action_layout_version}, "
            f"got {raw_action.shape}"
        )
    return raw_action[..., :flat_dim]


def flat_binary_action_indices(action_dim: int = FLAT_ACTION_DIM) -> tuple[int, ...]:
    """Return sorted binary trigger channel indices for a flat bot action vector of width ``action_dim``.

    Includes :data:`FLAT_BINARY_ACTION_INDICES` plus any appended binary trigger channels
    (such as pickup trigger at index 16 or gear toggles).
    """
    if action_dim < FLAT_ACTION_DIM:
        raise ValueError(f"action_dim must be >= {FLAT_ACTION_DIM}, got {action_dim}")
    extra = tuple(range(FLAT_ACTION_DIM, action_dim))
    return FLAT_BINARY_ACTION_INDICES + extra


def flat_categorical_action_slices(action_dim: int = FLAT_ACTION_DIM) -> tuple[tuple[int, int], ...]:
    """Return categorical head slices for a flat bot action vector of width ``action_dim``."""
    if action_dim < FLAT_ACTION_DIM:
        raise ValueError(f"action_dim must be >= {FLAT_ACTION_DIM}, got {action_dim}")
    return FLAT_CATEGORICAL_ACTION_SLICES


class _StrideCarry(NamedTuple):
    """Loop carry threaded across ticks inside a multi-tick decision ``jax.lax.scan``."""

    state: SimState
    final_obs: jax.Array
    reward: jax.Array
    terminated: jax.Array
    truncated: jax.Array
    done: jax.Array
    stage_captured: jax.Array
    kills: jax.Array
    team_kills: jax.Array
    deaths: jax.Array
    damage_dealt: jax.Array
    team_damage: jax.Array
    blast_damage: jax.Array
    cache_damage: jax.Array


class NpcPolicyFn(Protocol):
    """Pure-JAX policy producing full multi-agent :class:`SimAction` for non-controlled slots."""

    def __call__(
        self,
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
        *,
        rules: ObjectiveRules | None = None,
    ) -> SimAction: ...


class ControlledMaskFn(Protocol):
    """Pure-JAX per-episode sampler returning a boolean control mask of shape ``bool[B, A]``."""

    def __call__(
        self,
        key: PRNGKey,
        state: SimState,
        tables: SimStaticTables,
        config: SimConfig,
    ) -> jax.Array: ...


class ThrowPolicyFn(Protocol):
    """Pure-JAX L0 throw policy overriding requested ordnance throws inside the tick loop.

    Receives ``(state, key, agent_indices, target_xy)`` where ``agent_indices`` has shape
    ``int32[A]`` and ``target_xy`` has shape ``float32[B, A, 2]``, and returns a per-agent
    :class:`OrdnanceAction` with shapes ``(int8[B, A], float32[B, A, 3], bool[B, A])``.
    """

    def __call__(
        self,
        state: SimState,
        key: PRNGKey,
        agent_indices: jax.Array,
        target_xy: jax.Array,
    ) -> OrdnanceAction: ...


def _decode_flat_throw_vel(
    throw_kind_ba: jax.Array,
    slot_mask: jax.Array,
    *,
    batch_size: int,
    num_agents: int,
    yaw_deg: jax.Array | None,
    pitch_deg: jax.Array | None,
    underhand_ba: jax.Array | None = None,
) -> jax.Array:
    """Compute per-kind 3D launch velocity grid when view angles are provided, else zeros."""
    if yaw_deg is None and pitch_deg is None:
        return jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32)
    yaw_arr = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
        if yaw_deg is None
        else jnp.broadcast_to(jnp.asarray(yaw_deg, dtype=jnp.float32), (batch_size, num_agents))
    )
    pitch_arr = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
        if pitch_deg is None
        else jnp.broadcast_to(jnp.asarray(pitch_deg, dtype=jnp.float32), (batch_size, num_agents))
    )
    hand_vel = view_throw_velocity(
        yaw_arr,
        pitch_arr,
        underhand=underhand_ba,
        underhand_speed=UNDERHAND_THROW_SPEED,
        underhand_up_vel=UNDERHAND_UP_VEL,
    )
    c4_vel = view_throw_velocity(
        yaw_arr,
        pitch_arr,
        speed=DEFAULT_C4_THROW_SPEED,
        underhand=underhand_ba,
        underhand_speed=UNDERHAND_C4_THROW_SPEED,
        underhand_up_vel=UNDERHAND_C4_UP_VEL,
    )
    gl_vel = view_throw_velocity(yaw_arr, pitch_arr, speed=DEFAULT_GL_LAUNCH_SPEED)
    rocket_vel = view_throw_velocity(yaw_arr, pitch_arr, speed=DEFAULT_ROCKET_START_SPEED)
    is_gl = (throw_kind_ba == jnp.int8(ORD_GL_40MM)) | (throw_kind_ba == jnp.int8(ORD_GL_40MM_SMOKE))
    is_rocket = throw_kind_ba == jnp.int8(ORD_ROCKET)
    is_c4 = throw_kind_ba == jnp.int8(ORD_C4)
    view_vel = jnp.where(
        is_gl[..., None],
        gl_vel,
        jnp.where(is_rocket[..., None], rocket_vel, jnp.where(is_c4[..., None], c4_vel, hand_vel)),
    )
    throw_on = throw_kind_ba > jnp.int8(ORD_NONE)
    return jnp.where(
        (slot_mask & throw_on)[..., None],
        view_vel,
        jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
    )


def _decode_legacy_ordnance_kind(act: jax.Array, *, action_layout_version: int) -> jax.Array:
    """Decode legacy v2 9-way ordnance head ``[..., 16:25]`` (with slot-12 fallback) or v1 slot-12 frag."""
    legacy_frag = jnp.where(
        act[..., 12] > jnp.float32(_THROW_THRESHOLD), jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE)
    ).astype(jnp.int8)
    if int(act.shape[-1]) >= LEGACY_V2_FLAT_ACTION_DIM and action_layout_version == LEGACY_V2_ACTION_LAYOUT_VERSION:
        ord_slice = act[..., LEGACY_FLAT_ACTION_DIM:LEGACY_V2_FLAT_ACTION_DIM]
        has_cat = jnp.max(ord_slice, axis=-1) > jnp.min(ord_slice, axis=-1)
        cat_kind = jnp.argmax(ord_slice, axis=-1).astype(jnp.int8)
        return jnp.where(has_cat, cat_kind, legacy_frag).astype(jnp.int8)
    return legacy_frag


def _decode_flat_stance(act: jax.Array, *, action_layout_version: int) -> jax.Array:
    """Decode ``want_stance[...]`` (0=stand, 1=crouch, 2=prone) for v5 (3-way categorical) or legacy v1..v4."""
    is_v5 = action_layout_version >= ACTION_LAYOUT_VERSION and int(act.shape[-1]) == FLAT_ACTION_DIM
    if is_v5:
        start, end = FLAT_STANCE_SLICE
        stance_slice = act[..., start:end]
        has_cat = jnp.max(stance_slice, axis=-1) > jnp.min(stance_slice, axis=-1)
        cat_choice = jnp.argmax(stance_slice, axis=-1).astype(jnp.int8)
        return jnp.where(has_cat, cat_choice, jnp.int8(STANCE_STAND)).astype(jnp.int8)
    stance_raw = act[..., 4]
    return jnp.where(
        stance_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(STANCE_CROUCH),
        jnp.where(
            stance_raw > jnp.float32(_TERNARY_THRESHOLD),
            jnp.int8(STANCE_PRONE),
            jnp.int8(STANCE_STAND),
        ),
    ).astype(jnp.int8)


def _decode_flat_weapon_slot_and_siderail(
    act: jax.Array,
    *,
    action_layout_version: int,
) -> tuple[jax.Array, jax.Array]:
    """Decode ``(switch_slot[...], siderail_on[...])`` for v5, v4 (4-way discrete slot), or legacy v1/v2/v3."""
    is_v5 = action_layout_version >= ACTION_LAYOUT_VERSION and int(act.shape[-1]) == FLAT_ACTION_DIM
    if is_v5:
        start, end = FLAT_WEAPON_SLOT_SLICE
        slot_slice = act[..., start:end]
        has_cat = jnp.max(slot_slice, axis=-1) > jnp.min(slot_slice, axis=-1)
        cat_choice = jnp.argmax(slot_slice, axis=-1).astype(jnp.int8)
        # 0 -> -1 (keep/NO_INDEX), 1 -> 0 (primary), 2 -> 1 (secondary), 3 -> 2 (knife)
        switch_slot = jnp.where(has_cat, cat_choice - jnp.int8(1), jnp.int8(NO_INDEX)).astype(jnp.int8)
        siderail_on = act[..., FLAT_SIDERAIL_IDX] > jnp.float32(0.0)
        return switch_slot, siderail_on
    is_v4 = action_layout_version == LEGACY_V4_ACTION_LAYOUT_VERSION and int(act.shape[-1]) == LEGACY_V4_FLAT_ACTION_DIM
    if is_v4:
        start, end = LEGACY_V4_WEAPON_SLOT_SLICE
        slot_slice = act[..., start:end]
        has_cat = jnp.max(slot_slice, axis=-1) > jnp.min(slot_slice, axis=-1)
        cat_choice = jnp.argmax(slot_slice, axis=-1).astype(jnp.int8)
        # 0 -> -1 (keep/NO_INDEX), 1 -> 0 (primary), 2 -> 1 (secondary), 3 -> 2 (knife)
        switch_slot = jnp.where(has_cat, cat_choice - jnp.int8(1), jnp.int8(NO_INDEX)).astype(jnp.int8)
        siderail_on = act[..., LEGACY_V4_SIDERAIL_IDX] > jnp.float32(0.0)
        return switch_slot, siderail_on
    switch_raw = act[..., 14]
    switch_slot = jnp.where(
        switch_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(0),
        jnp.where(switch_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(NO_INDEX)),
    ).astype(jnp.int8)
    siderail_on = act[..., 15] > jnp.float32(0.0)
    return switch_slot, siderail_on


def _resolve_flat_ordnance_fields(
    act: jax.Array,
    slot_mask: jax.Array,
    *,
    batch_size: int,
    num_agents: int,
    yaw_deg: jax.Array | None,
    pitch_deg: jax.Array | None,
    ordered_utility_kind: jax.Array | None,
    detonate_c4: jax.Array | None,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
    immediate_ordered_utility: bool = False,
) -> OrdnanceAction:
    """Decode ordnance channels for v3/v4 (deploy/underhand) or legacy v2/v1 (9-way/frag + slot-13 C4 detonate)."""
    is_legacy = (
        action_layout_version < LEGACY_V3_ACTION_LAYOUT_VERSION or int(act.shape[-1]) == LEGACY_V2_FLAT_ACTION_DIM
    )
    if is_legacy:
        eff_ver = (
            LEGACY_V2_ACTION_LAYOUT_VERSION
            if int(act.shape[-1]) == LEGACY_V2_FLAT_ACTION_DIM
            else action_layout_version
        )
        throw_one = _decode_legacy_ordnance_kind(act, action_layout_version=eff_ver)
        throw_kind_ba = jnp.where(slot_mask, throw_one[:, None], jnp.int8(ORD_NONE)).astype(jnp.int8)
        det_one = act[:, 13] > jnp.float32(_THROW_THRESHOLD)
        detonate_ba = slot_mask & det_one[:, None]
        throw_vel_grid = _decode_flat_throw_vel(
            throw_kind_ba,
            slot_mask,
            batch_size=batch_size,
            num_agents=num_agents,
            yaw_deg=yaw_deg,
            pitch_deg=pitch_deg,
            underhand_ba=None,
        )
        return make_ordnance_action(throw_kind=throw_kind_ba, throw_vel=throw_vel_grid, detonate_c4=detonate_ba)

    is_v5 = action_layout_version >= ACTION_LAYOUT_VERSION and int(act.shape[-1]) == FLAT_ACTION_DIM
    deploy_idx = FLAT_DEPLOY_UTILITY_IDX if is_v5 else 12
    underhand_idx = FLAT_THROW_UNDERHAND_IDX if is_v5 else 13
    deploy_one = act[:, deploy_idx] > jnp.float32(_THROW_THRESHOLD)
    underhand_one = act[:, underhand_idx] > jnp.float32(0.0)
    throw_underhand_ba = jnp.where(
        slot_mask,
        underhand_one[:, None],
        jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
    )
    if ordered_utility_kind is not None:
        ord_k_raw = jnp.asarray(ordered_utility_kind, dtype=jnp.int8)
        ord_k_ba = (
            jnp.broadcast_to(ord_k_raw[:, None], (batch_size, num_agents))
            if ord_k_raw.ndim == 1
            else jnp.broadcast_to(ord_k_raw, (batch_size, num_agents))
        )
        valid_order = (ord_k_ba > jnp.int8(ORD_NONE)) & (ord_k_ba < jnp.int8(NUM_ORD_KINDS))
        eff_deploy_ba = slot_mask & deploy_one[:, None] & valid_order
        throw_kind_ba = jnp.where(eff_deploy_ba, ord_k_ba, jnp.int8(ORD_NONE)).astype(jnp.int8)
        if immediate_ordered_utility:
            hold_cook_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
            immediate_ba = eff_deploy_ba
        else:
            hold_cook_ba = eff_deploy_ba
            immediate_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    else:
        throw_kind_ba = jnp.where(slot_mask & deploy_one[:, None], jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE)).astype(
            jnp.int8
        )
        hold_cook_ba = throw_kind_ba > jnp.int8(ORD_NONE)
        immediate_ba = jnp.ones((batch_size, num_agents), dtype=jnp.bool_)
    throw_vel_grid = _decode_flat_throw_vel(
        throw_kind_ba,
        slot_mask,
        batch_size=batch_size,
        num_agents=num_agents,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        underhand_ba=throw_underhand_ba,
    )
    if detonate_c4 is not None:
        det_raw = jnp.asarray(detonate_c4, dtype=jnp.bool_)
        det_ba = (
            jnp.broadcast_to(det_raw[:, None], (batch_size, num_agents))
            if det_raw.ndim == 1
            else jnp.broadcast_to(det_raw, (batch_size, num_agents))
        )
        detonate_ba = slot_mask & det_ba
    else:
        detonate_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    return make_ordnance_action(
        throw_kind=throw_kind_ba,
        throw_vel=throw_vel_grid,
        detonate_c4=detonate_ba,
        hold_cook=hold_cook_ba,
        throw_underhand=throw_underhand_ba,
        immediate_throw=immediate_ba,
    )


def decode_flat_action(
    flat_action: jax.Array,
    batch_size: int,
    num_agents: int,
    controlled_agent: int = 0,
    *,
    controlled_mask: jax.Array | None = None,
    yaw_deg: jax.Array | None = None,
    pitch_deg: jax.Array | None = None,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
    immediate_ordered_utility: bool = False,
) -> SimAction:
    """Decode ``float32[B, FLAT_ACTION_DIM]`` (or legacy v2 25-dim) into a ``SimAction`` for controlled slots."""
    _validate_controlled_agent(controlled_agent, num_agents)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    act = jnp.clip(jnp.asarray(flat_action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if (
        act.ndim != 2
        or act.shape[0] != batch_size
        or act.shape[1]
        not in (
            FLAT_ACTION_DIM,
            LEGACY_V4_FLAT_ACTION_DIM,
            LEGACY_V3_FLAT_ACTION_DIM,
            LEGACY_V2_FLAT_ACTION_DIM,
        )
    ):
        raise ValueError(
            f"Expected flat_action shape {(batch_size, FLAT_ACTION_DIM)}, "
            f"{(batch_size, LEGACY_V4_FLAT_ACTION_DIM)}, "
            f"{(batch_size, LEGACY_V3_FLAT_ACTION_DIM)}, or {(batch_size, LEGACY_V2_FLAT_ACTION_DIM)}, "
            f"got {act.shape}"
        )

    if controlled_mask is None:
        slot_mask = (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]
    else:
        slot_mask = _resolve_controlled_mask_tensor(controlled_mask, batch_size, num_agents)

    is_v5 = action_layout_version >= ACTION_LAYOUT_VERSION and int(act.shape[-1]) == FLAT_ACTION_DIM
    shift = 2 if is_v5 else 0
    move_xy_one = act[:, 0:2]
    yaw_one = act[:, 2] * jnp.float32(MAX_YAW_DELTA_DEG)
    pitch_one = act[:, 3] * jnp.float32(MAX_PITCH_DELTA_DEG)
    stance_one = _decode_flat_stance(act, action_layout_version=action_layout_version)
    lean_raw = act[:, 5 + shift]
    lean_one = jnp.where(
        lean_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(-1),
        jnp.where(lean_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(0)),
    )
    sprint_one = act[:, 6 + shift] > jnp.float32(0.0)
    jump_one = act[:, 7 + shift] > jnp.float32(0.0)
    slide_one = act[:, 8 + shift] > jnp.float32(0.0)
    fire_one = act[:, 9 + shift] > jnp.float32(0.0)
    reload_one = act[:, 10 + shift] > jnp.float32(0.0)
    sights_one = act[:, 11 + shift] > jnp.float32(0.0)
    ordnance = _resolve_flat_ordnance_fields(
        act,
        slot_mask,
        batch_size=batch_size,
        num_agents=num_agents,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
        action_layout_version=action_layout_version,
        immediate_ordered_utility=immediate_ordered_utility,
    )
    switch_one, siderail_one = _decode_flat_weapon_slot_and_siderail(act, action_layout_version=action_layout_version)

    base_move = idle_move_action(batch_size, num_agents)
    move = MoveAction(
        move_xy=jnp.where(slot_mask[..., None], move_xy_one[:, None, :], base_move.move_xy),
        yaw_delta=jnp.where(slot_mask, yaw_one[:, None], base_move.yaw_delta),
        pitch_delta=jnp.where(slot_mask, pitch_one[:, None], base_move.pitch_delta),
        want_stance=jnp.where(slot_mask, stance_one[:, None], base_move.want_stance),
        want_sprint=jnp.where(slot_mask, sprint_one[:, None], base_move.want_sprint),
        want_jump=jnp.where(slot_mask, jump_one[:, None], base_move.want_jump),
        want_slide=jnp.where(slot_mask, slide_one[:, None], base_move.want_slide),
        want_lean=jnp.where(slot_mask, lean_one[:, None], base_move.want_lean),
    )
    combat = CombatAction(
        fire=jnp.where(slot_mask, fire_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
        reload=jnp.where(slot_mask, reload_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
        switch_slot=jnp.where(
            slot_mask,
            switch_one[:, None],
            jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
        ),
        sights_up=jnp.where(slot_mask, sights_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )
    siderail_grid = jnp.where(slot_mask, siderail_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_))
    gear_toggles = (
        jnp.zeros((batch_size, num_agents, GEAR_TOGGLE_DIM), dtype=jnp.bool_)
        .at[..., 0]
        .set(siderail_grid)
        .at[..., 1]
        .set(siderail_grid)
    )
    return SimAction(move=move, combat=combat, ordnance=ordnance, gear_toggles=gear_toggles)


def decode_per_agent_flat_actions(
    flat_actions: jax.Array,
    *,
    gear_toggles: jax.Array | None = None,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
    immediate_ordered_utility: bool = False,
) -> SimAction:
    """Decode ``float32[B, A, FLAT_ACTION_DIM]`` (or legacy v2 25-dim) into a batched multi-agent :class:`SimAction`."""
    act = jnp.clip(jnp.asarray(flat_actions, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.ndim != 3 or act.shape[-1] not in (
        FLAT_ACTION_DIM,
        LEGACY_V4_FLAT_ACTION_DIM,
        LEGACY_V3_FLAT_ACTION_DIM,
        LEGACY_V2_FLAT_ACTION_DIM,
    ):
        raise ValueError(
            f"Expected flat_actions shape (B, A, {FLAT_ACTION_DIM}), (B, A, {LEGACY_V4_FLAT_ACTION_DIM}), "
            f"(B, A, {LEGACY_V3_FLAT_ACTION_DIM}), or (B, A, {LEGACY_V2_FLAT_ACTION_DIM}), got {act.shape}"
        )
    batch_size, num_agents, _ = act.shape
    is_v5 = action_layout_version >= ACTION_LAYOUT_VERSION and int(act.shape[-1]) == FLAT_ACTION_DIM
    shift = 2 if is_v5 else 0
    want_stance = _decode_flat_stance(act, action_layout_version=action_layout_version)
    lean_raw = act[..., 5 + shift]
    want_lean = jnp.where(
        lean_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(-1),
        jnp.where(lean_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(0)),
    )
    switch_slot, siderail_on = _decode_flat_weapon_slot_and_siderail(act, action_layout_version=action_layout_version)
    move = MoveAction(
        move_xy=act[..., 0:2],
        yaw_delta=act[..., 2] * jnp.float32(MAX_YAW_DELTA_DEG),
        pitch_delta=act[..., 3] * jnp.float32(MAX_PITCH_DELTA_DEG),
        want_stance=want_stance,
        want_sprint=act[..., 6 + shift] > jnp.float32(0.0),
        want_jump=act[..., 7 + shift] > jnp.float32(0.0),
        want_slide=act[..., 8 + shift] > jnp.float32(0.0),
        want_lean=want_lean,
    )
    combat = CombatAction(
        fire=act[..., 9 + shift] > jnp.float32(0.0),
        reload=act[..., 10 + shift] > jnp.float32(0.0),
        switch_slot=switch_slot,
        sights_up=act[..., 11 + shift] > jnp.float32(0.0),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )
    is_legacy = (
        action_layout_version < LEGACY_V3_ACTION_LAYOUT_VERSION or int(act.shape[-1]) == LEGACY_V2_FLAT_ACTION_DIM
    )
    if is_legacy:
        eff_ver = (
            LEGACY_V2_ACTION_LAYOUT_VERSION
            if int(act.shape[-1]) == LEGACY_V2_FLAT_ACTION_DIM
            else action_layout_version
        )
        throw_kind_ba = _decode_legacy_ordnance_kind(act, action_layout_version=eff_ver)
        det_ba = act[..., 13] > jnp.float32(_THROW_THRESHOLD)
        ordnance = make_ordnance_action(
            throw_kind=throw_kind_ba,
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=det_ba,
        )
    else:
        deploy_idx = FLAT_DEPLOY_UTILITY_IDX if is_v5 else 12
        underhand_idx = FLAT_THROW_UNDERHAND_IDX if is_v5 else 13
        deploy_ba = act[..., deploy_idx] > jnp.float32(_THROW_THRESHOLD)
        underhand_ba = act[..., underhand_idx] > jnp.float32(0.0)
        if ordered_utility_kind is not None:
            ord_k = jnp.asarray(ordered_utility_kind, dtype=jnp.int8)
            valid_order = (ord_k > jnp.int8(ORD_NONE)) & (ord_k < jnp.int8(NUM_ORD_KINDS))
            eff_deploy = deploy_ba & valid_order
            throw_kind_ba = jnp.where(eff_deploy, ord_k, jnp.int8(ORD_NONE)).astype(jnp.int8)
            if immediate_ordered_utility:
                hold_cook_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
                immediate_ba = eff_deploy
            else:
                hold_cook_ba = eff_deploy
                immediate_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        else:
            throw_kind_ba = jnp.where(deploy_ba, jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE)).astype(jnp.int8)
            hold_cook_ba = throw_kind_ba > jnp.int8(ORD_NONE)
            immediate_ba = jnp.ones((batch_size, num_agents), dtype=jnp.bool_)
        det_ba = (
            jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
            if detonate_c4 is None
            else jnp.broadcast_to(jnp.asarray(detonate_c4, dtype=jnp.bool_), (batch_size, num_agents))
        )
        ordnance = make_ordnance_action(
            throw_kind=throw_kind_ba,
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=det_ba,
            hold_cook=hold_cook_ba,
            throw_underhand=underhand_ba,
            immediate_throw=immediate_ba,
        )
    if gear_toggles is None:
        resolved_gear: jax.Array | None = (
            jnp.zeros((batch_size, num_agents, GEAR_TOGGLE_DIM), dtype=jnp.bool_)
            .at[..., 0]
            .set(siderail_on)
            .at[..., 1]
            .set(siderail_on)
        )
    else:
        resolved_gear = gear_toggles
    return SimAction(move=move, combat=combat, ordnance=ordnance, gear_toggles=resolved_gear)


def decode_flat_action_for_layout(
    raw_action: jax.Array,
    batch_size: int,
    num_agents: int,
    controlled_agent: int = 0,
    *,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
    controlled_mask: jax.Array | None = None,
    yaw_deg: jax.Array | None = None,
    pitch_deg: jax.Array | None = None,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
    immediate_ordered_utility: bool = False,
) -> SimAction:
    """Slice and decode ``raw_action[B, >=flat_dim]`` strictly by ``action_layout_version``."""
    sliced = slice_flat_action_for_layout(raw_action, action_layout_version=action_layout_version)
    return decode_flat_action(
        sliced,
        batch_size,
        num_agents,
        controlled_agent=controlled_agent,
        controlled_mask=controlled_mask,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
        action_layout_version=action_layout_version,
        immediate_ordered_utility=immediate_ordered_utility,
    )


def decode_per_agent_flat_actions_for_layout(
    raw_actions: jax.Array,
    *,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
    gear_toggles: jax.Array | None = None,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
    immediate_ordered_utility: bool = False,
) -> SimAction:
    """Slice and decode ``raw_actions[B, A, >=flat_dim]`` strictly by ``action_layout_version``."""
    sliced = slice_flat_action_for_layout(raw_actions, action_layout_version=action_layout_version)
    return decode_per_agent_flat_actions(
        sliced,
        gear_toggles=gear_toggles,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
        action_layout_version=action_layout_version,
        immediate_ordered_utility=immediate_ordered_utility,
    )


def _select_lane_mask[TreeT](mask: jax.Array, on_true: TreeT, on_false: TreeT) -> TreeT:
    """Broadcast lane mask ``bool[B]`` over leading axis of every leaf in ``on_true``/``on_false``."""
    batch_shape = mask.shape

    def _pick(true_leaf: jax.Array, false_leaf: jax.Array) -> jax.Array:
        expanded = mask.reshape(batch_shape + (1,) * (true_leaf.ndim - 1))
        return jnp.where(expanded, true_leaf, false_leaf)

    return jax.tree.map(_pick, on_true, on_false)


def _merge_ordnance_actions(
    ctrl_ord: OrdnanceAction,
    npc_ord: OrdnanceAction,
    slot_mask: jax.Array,
) -> OrdnanceAction:
    """Merge controlled and NPC :class:`OrdnanceAction` leaves, always returning materialized bool arrays."""
    c_ord = make_ordnance_action(
        ctrl_ord.throw_kind,
        ctrl_ord.throw_vel,
        ctrl_ord.detonate_c4,
        hold_cook=ctrl_ord.hold_cook,
        throw_underhand=ctrl_ord.throw_underhand,
        immediate_throw=(
            jnp.full_like(ctrl_ord.throw_kind, ctrl_ord.hold_cook is None, dtype=jnp.bool_)
            if ctrl_ord.immediate_throw is None
            else ctrl_ord.immediate_throw
        ),
    )
    n_ord = make_ordnance_action(
        npc_ord.throw_kind,
        npc_ord.throw_vel,
        npc_ord.detonate_c4,
        hold_cook=npc_ord.hold_cook,
        throw_underhand=npc_ord.throw_underhand,
        immediate_throw=(
            jnp.full_like(npc_ord.throw_kind, npc_ord.hold_cook is None, dtype=jnp.bool_)
            if npc_ord.immediate_throw is None
            else npc_ord.immediate_throw
        ),
    )
    assert c_ord.hold_cook is not None
    assert n_ord.hold_cook is not None
    assert c_ord.throw_underhand is not None
    assert n_ord.throw_underhand is not None
    assert c_ord.immediate_throw is not None
    assert n_ord.immediate_throw is not None
    return OrdnanceAction(
        throw_kind=jnp.where(slot_mask, c_ord.throw_kind, n_ord.throw_kind),
        throw_vel=jnp.where(slot_mask[..., None], c_ord.throw_vel, n_ord.throw_vel),
        detonate_c4=jnp.where(slot_mask, c_ord.detonate_c4, n_ord.detonate_c4),
        hold_cook=jnp.where(slot_mask, c_ord.hold_cook, n_ord.hold_cook),
        throw_underhand=jnp.where(slot_mask, c_ord.throw_underhand, n_ord.throw_underhand),
        immediate_throw=jnp.where(slot_mask, c_ord.immediate_throw, n_ord.immediate_throw),
    )


def _merge_controlled_action(
    ctrl_action: SimAction,
    npc_action: SimAction,
    num_agents: int,
    controlled_agent: int,
    controlled_mask: jax.Array | None = None,
) -> SimAction:
    """Select ``ctrl_action`` for controlled slots and ``npc_action`` for all other slots."""
    if controlled_mask is None:
        slot_mask = (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]
        lead_shape = (1, num_agents)
    else:
        slot_mask = controlled_mask
        lead_shape = controlled_mask.shape

    def _pick_slot(ctrl_leaf: jax.Array, npc_leaf: jax.Array) -> jax.Array:
        expanded = slot_mask.reshape(lead_shape + (1,) * (ctrl_leaf.ndim - 2))
        return jnp.where(expanded, ctrl_leaf, npc_leaf)

    merged_ord = _merge_ordnance_actions(ctrl_action.ordnance, npc_action.ordnance, slot_mask)
    merged_core = jax.tree.map(
        _pick_slot,
        ctrl_action._replace(ordnance=merged_ord, pickup=None, gear_toggles=None),
        npc_action._replace(ordnance=merged_ord, pickup=None, gear_toggles=None),
    )
    ctrl_pickup = ctrl_action.pickup
    npc_pickup = npc_action.pickup
    if ctrl_pickup is None and npc_pickup is None:
        merged_pickup: jax.Array | None = None
    else:
        ref = ctrl_pickup if ctrl_pickup is not None else npc_pickup
        assert ref is not None
        zeros = jnp.zeros_like(ref, dtype=jnp.bool_)
        c_p = zeros if ctrl_pickup is None else ctrl_pickup.astype(jnp.bool_)
        n_p = zeros if npc_pickup is None else npc_pickup.astype(jnp.bool_)
        merged_pickup = jnp.where(slot_mask, c_p, n_p)
    ctrl_gear = ctrl_action.gear_toggles
    npc_gear = npc_action.gear_toggles
    if ctrl_gear is None and npc_gear is None:
        merged_gear: jax.Array | None = None
    else:
        ref_g = ctrl_gear if ctrl_gear is not None else npc_gear
        assert ref_g is not None
        zeros_g = jnp.zeros_like(ref_g, dtype=jnp.bool_)
        c_g = zeros_g if ctrl_gear is None else ctrl_gear.astype(jnp.bool_)
        n_g = zeros_g if npc_gear is None else npc_gear.astype(jnp.bool_)
        merged_gear = jnp.where(slot_mask[..., None], c_g, n_g)
    return merged_core._replace(pickup=merged_pickup, gear_toggles=merged_gear)


def _apply_throw_policy(
    key: PRNGKey,
    state: SimState,
    action: SimAction,
    *,
    num_agents: int,
    throw_policy: ThrowPolicyFn,
) -> tuple[PRNGKey, SimAction]:
    """Delegate requested throws and active cooks to ``throw_policy``, leaving non-throw slots intact."""
    throw_key, step_key = jax.random.split(key)
    agent_indices = jnp.arange(num_agents, dtype=jnp.int32)
    default_vel = view_throw_velocity(
        state.agents.yaw,
        state.agents.pitch,
        state.agents.stance,
        thrower_vel=state.agents.vel,
    )
    vel_sq = jnp.sum(action.ordnance.throw_vel * action.ordnance.throw_vel, axis=-1)
    eff_vel = jnp.where((vel_sq > jnp.float32(1e-6))[..., None], action.ordnance.throw_vel, default_vel)
    target_xy = state.agents.pos[..., :2] + eff_vel[..., :2]
    override = throw_policy(state, throw_key, agent_indices, target_xy)
    wants_throw = action.ordnance.throw_kind > jnp.int8(ORD_NONE)
    was_cooking = (state.agents.cooking_kind > jnp.int8(ORD_NONE)) & (
        state.agents.cooking_kind < jnp.int8(NUM_ORD_KINDS)
    )
    override_mask = wants_throw | was_cooking
    base_ord = make_ordnance_action(
        action.ordnance.throw_kind,
        action.ordnance.throw_vel,
        action.ordnance.detonate_c4,
        hold_cook=action.ordnance.hold_cook,
        throw_underhand=action.ordnance.throw_underhand,
        immediate_throw=(
            jnp.full_like(action.ordnance.throw_kind, action.ordnance.hold_cook is None, dtype=jnp.bool_)
            if action.ordnance.immediate_throw is None
            else action.ordnance.immediate_throw
        ),
    )
    ov_ord = make_ordnance_action(
        override.throw_kind,
        override.throw_vel,
        override.detonate_c4,
        hold_cook=override.hold_cook,
        throw_underhand=override.throw_underhand,
        immediate_throw=(
            jnp.full_like(override.throw_kind, override.hold_cook is None, dtype=jnp.bool_)
            if override.immediate_throw is None
            else override.immediate_throw
        ),
    )
    assert base_ord.hold_cook is not None
    assert ov_ord.hold_cook is not None
    assert base_ord.throw_underhand is not None
    assert ov_ord.throw_underhand is not None
    assert base_ord.immediate_throw is not None
    assert ov_ord.immediate_throw is not None
    new_ordnance = OrdnanceAction(
        throw_kind=jnp.where(override_mask, ov_ord.throw_kind, base_ord.throw_kind),
        throw_vel=jnp.where(override_mask[..., None], ov_ord.throw_vel, base_ord.throw_vel),
        detonate_c4=jnp.where(override_mask, ov_ord.detonate_c4, base_ord.detonate_c4),
        hold_cook=jnp.where(override_mask, ov_ord.hold_cook, base_ord.hold_cook),
        throw_underhand=jnp.where(override_mask, ov_ord.throw_underhand, base_ord.throw_underhand),
        immediate_throw=jnp.where(override_mask, ov_ord.immediate_throw, base_ord.immediate_throw),
    )
    return step_key, action._replace(ordnance=new_ordnance)


def _resolve_tick_action(
    key: PRNGKey,
    state: SimState,
    ctrl_action: SimAction,
    params: SimStaticTables,
    *,
    config: SimConfig,
    active_rules: ObjectiveRules | None,
    num_agents: int,
    controlled_agent: int,
    controlled_mask: jax.Array | None,
    npc_policy: NpcPolicyFn | None,
    throw_policy: ThrowPolicyFn | None,
) -> tuple[PRNGKey, SimAction]:
    """Return ``(step_key, merged_action)`` combining RL, optional throw policy, and optional NPC."""
    step_key = key
    resolved_ctrl = ctrl_action
    if throw_policy is not None:
        step_key, resolved_ctrl = _apply_throw_policy(
            step_key,
            state,
            resolved_ctrl,
            num_agents=num_agents,
            throw_policy=throw_policy,
        )
    merged_action = resolved_ctrl
    if npc_policy is not None:
        npc_key, step_key = jax.random.split(step_key)
        npc_action = npc_policy(npc_key, state, params, config, rules=active_rules)
        merged_action = _merge_controlled_action(
            resolved_ctrl,
            npc_action,
            num_agents,
            controlled_agent,
            controlled_mask=controlled_mask,
        )
    return step_key, merged_action


def _resolve_static_control_mask(
    *,
    is_partial: bool,
    controlled_mask: jax.Array | None,
    controlled_mask_fn: ControlledMaskFn | None,
    resolved_batch: int,
    num_agents: int,
    controlled_agent: int,
) -> jax.Array | None:
    """Resolve the static ``bool[B, A]`` control mask when no dynamic sampler is used."""
    if not is_partial or controlled_mask_fn is not None:
        return None
    if controlled_mask is not None:
        return _resolve_controlled_mask_tensor(controlled_mask, resolved_batch, num_agents)
    default_row = jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent)
    return jnp.broadcast_to(default_row[None, :], (resolved_batch, num_agents))


def _resolve_step_control_mask(
    state: SimState,
    *,
    is_partial: bool,
    uses_mask_fn: bool,
    static_mask: jax.Array | None,
) -> jax.Array | None:
    """Return the active ``bool[B, A]`` control mask for a step, or ``None`` when disabled."""
    if not is_partial:
        return None
    if uses_mask_fn:
        if state.controlled_mask is None:
            raise ValueError("state.controlled_mask is None; reset state via reset_fn when using controlled_mask_fn")
        return state.controlled_mask & state.agents.active_mask
    return None if static_mask is None else (static_mask & state.agents.active_mask)


def _finalize_step_info(
    base_info: dict[str, Any],
    final_obs: jax.Array,
    active_mask: jax.Array | None,
) -> dict[str, Any]:
    """Attach ``final_obs`` and optional ``controlled_mask`` to step info."""
    info = dict(base_info)
    info["final_obs"] = final_obs
    if active_mask is not None:
        info["controlled_mask"] = active_mask
    return info


def _decode_step_action(
    action: jax.Array,
    *,
    resolved_batch: int,
    step_action_dim: int,
    num_agents: int,
    controlled_agent: int,
    active_mask: jax.Array | None,
    enable_pickups: bool,
    enable_gear_toggles: bool = False,
    has_gear: bool = True,
    ordered_utility_kind: jax.Array | None = None,
    detonate_c4: jax.Array | None = None,
    action_layout_version: int = ACTION_LAYOUT_VERSION,
    immediate_ordered_utility: bool = False,
) -> SimAction:
    """Validate and decode a flat policy action (with optional pickup and gear toggles) into ``SimAction``."""
    act_arr = jnp.asarray(action, dtype=jnp.float32)
    if act_arr.shape != (resolved_batch, step_action_dim):
        raise ValueError(f"Expected action shape {(resolved_batch, step_action_dim)}, got {act_arr.shape}")
    flat_dim = flat_action_dim_for_layout(action_layout_version)
    ctrl_action = decode_flat_action_for_layout(
        act_arr,
        resolved_batch,
        num_agents,
        controlled_agent=controlled_agent,
        action_layout_version=action_layout_version,
        controlled_mask=active_mask,
        ordered_utility_kind=ordered_utility_kind,
        detonate_c4=detonate_c4,
        immediate_ordered_utility=immediate_ordered_utility,
    )
    if not enable_gear_toggles and not has_gear:
        ctrl_action = ctrl_action._replace(gear_toggles=None)
    if not enable_pickups and not enable_gear_toggles:
        return ctrl_action
    slot_mask = (
        (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]
        if active_mask is None
        else active_mask
    )
    offset = flat_dim
    if enable_pickups:
        pickup_flag = jnp.clip(act_arr[:, offset], jnp.float32(-1.0), jnp.float32(1.0)) > jnp.float32(0.0)
        pickup_mask = jnp.where(slot_mask, pickup_flag[:, None], jnp.zeros((resolved_batch, num_agents), jnp.bool_))
        ctrl_action = ctrl_action._replace(pickup=pickup_mask)
        offset += 1
    if enable_gear_toggles:
        gear_flags = act_arr[:, offset : offset + GEAR_TOGGLE_DIM] > jnp.float32(0.5)
        gear_mask = jnp.where(
            slot_mask[..., None],
            gear_flags[:, None, :],
            jnp.zeros((resolved_batch, num_agents, GEAR_TOGGLE_DIM), dtype=jnp.bool_),
        )
        ctrl_action = ctrl_action._replace(gear_toggles=gear_mask)
    return ctrl_action


def _decode_team_step_action(
    action: jax.Array,
    *,
    resolved_batch: int,
    n_att: int,
    num_agents: int,
    step_action_dim: int,
    enable_pickups: bool = False,
    enable_gear_toggles: bool = False,
    ordered_utility_kind: jax.Array | None = None,
    immediate_ordered_utility: bool = False,
) -> SimAction:
    """Decode ``float32[B * N_att, step_action_dim]`` into a multi-agent ``SimAction`` over ``[B, A]``."""
    policy_batch = resolved_batch * n_att
    act_arr = jnp.asarray(action, dtype=jnp.float32)
    if act_arr.shape != (policy_batch, step_action_dim):
        raise ValueError(f"Expected action shape {(policy_batch, step_action_dim)}, got {act_arr.shape}")
    att_act = act_arr.reshape((resolved_batch, n_att, step_action_dim))
    pad_slots = num_agents - n_att
    full_flat = jnp.pad(att_act[..., :FLAT_ACTION_DIM], [(0, 0), (0, pad_slots), (0, 0)])
    full_ord_kind: jax.Array | None = None
    if ordered_utility_kind is not None:
        ord_arr = jnp.asarray(ordered_utility_kind, dtype=jnp.int8)
        if ord_arr.shape == (policy_batch,):
            ord_arr = ord_arr.reshape((resolved_batch, n_att))
        full_ord_kind = jnp.pad(ord_arr, [(0, 0), (0, pad_slots)], constant_values=jnp.int8(ORD_NONE))
    offset = FLAT_ACTION_DIM
    pickup_mask: jax.Array | None = None
    if enable_pickups:
        att_pickup = jnp.clip(att_act[..., offset], jnp.float32(-1.0), jnp.float32(1.0)) > jnp.float32(0.0)
        pickup_mask = jnp.pad(att_pickup, [(0, 0), (0, pad_slots)], constant_values=False)
        offset += 1
    gear_mask: jax.Array | None = None
    if enable_gear_toggles:
        att_gear = att_act[..., offset : offset + GEAR_TOGGLE_DIM] > jnp.float32(0.5)
        gear_mask = jnp.pad(att_gear, [(0, 0), (0, pad_slots), (0, 0)], constant_values=False)
    ctrl_action = decode_per_agent_flat_actions(
        full_flat,
        gear_toggles=gear_mask,
        ordered_utility_kind=full_ord_kind,
        immediate_ordered_utility=immediate_ordered_utility,
    )
    if pickup_mask is not None:
        ctrl_action = ctrl_action._replace(pickup=pickup_mask)
    return ctrl_action
