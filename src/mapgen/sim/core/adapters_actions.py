"""Flat action decoding, callback protocols, and tick-action merging for unified-core adapters.

Defines the flat continuous action space (:data:`FLAT_ACTION_DIM`), callback protocols
(:class:`NpcPolicyFn`, :class:`ControlledMaskFn`, :class:`ThrowPolicyFn`), PyTree stride
carry (:class:`_StrideCarry`), flat action decoders (:func:`decode_flat_action`,
:func:`decode_per_agent_flat_actions`), and NPC/throw-policy action merging helpers.
This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from typing import Any, Final, NamedTuple, Protocol

import jax
import jax.numpy as jnp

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
    OrdnanceAction,
    view_throw_velocity,
)
from mapgen.sim.core.movement import MoveAction, idle_move_action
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
#   2: 25-dim flat (0..15 unchanged, 16..24 9-way ordnance) / 14-dim L1 (5..13 9-way utility_kind)
ACTION_LAYOUT_VERSION: Final[int] = 2
LEGACY_ACTION_LAYOUT_VERSION: Final[int] = 1

# Flat action vector width:
#   0: move_x           [-1, 1] -> lateral/forward input x
#   1: move_y           [-1, 1] -> lateral/forward input y
#   2: yaw_delta        [-1, 1] -> scaled by MAX_YAW_DELTA_DEG
#   3: pitch_delta      [-1, 1] -> scaled by MAX_PITCH_DELTA_DEG
#   4: stance           < -1/3 crouch, > 1/3 prone, else stand
#   5: lean             < -1/3 left (-1), > 1/3 right (+1), else center (0)
#   6: sprint           > 0.0 -> True
#   7: jump             > 0.0 -> True
#   8: slide            > 0.0 -> True
#   9: fire             > 0.0 -> True
#  10: reload           > 0.0 -> True
#  11: sights_up        > 0.0 -> True
#  12: throw_frag       legacy frag trigger (used only when 16..24 is all-equal/unset)
#  13: detonate_c4      > 0.5 -> True
#  14: switch_slot      < -1/3 slot 0 (primary), > 1/3 slot 1 (secondary), else -1 (keep)
#  15: siderail_on      > 0.0 -> True (shared flashlight/laser siderail toggle; gated by has_light/has_laser)
#  16..24: ordnance     9-way mutually-exclusive categorical choice (argmax -> ORD_NONE=0 .. ORD_GL_40MM_SMOKE=8)
FLAT_ORDNANCE_SLICE: Final[tuple[int, int]] = (16, 16 + NUM_ORD_KINDS)
FLAT_ACTION_DIM: Final = 16 + NUM_ORD_KINDS
LEGACY_FLAT_ACTION_DIM: Final = 16
LEGACY_PICKUP_ACTION_DIM: Final = LEGACY_FLAT_ACTION_DIM + 1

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
#   6: sprint, 7: jump, 8: slide, 9: fire, 10: reload, 11: sights_up,
#  12: throw_frag (legacy), 13: detonate_c4, 15: siderail_on.
FLAT_BINARY_ACTION_INDICES: Final[tuple[int, ...]] = (6, 7, 8, 9, 10, 11, 12, 13, 15)
# Mutually-exclusive categorical slice(s) in FLAT_ACTION_DIM: 9-way ordnance choice [16:25].
FLAT_CATEGORICAL_ACTION_SLICES: Final[tuple[tuple[int, int], ...]] = (FLAT_ORDNANCE_SLICE,)


def decode_flat_ordnance_kind(flat_action: jax.Array) -> jax.Array:
    """Decode the 9-way ordnance slice ``[..., 16:25]`` (with slot-12 fallback) into ``0..8``."""
    start, end = FLAT_ORDNANCE_SLICE
    ord_slice = flat_action[..., start:end].astype(jnp.float32)
    has_cat = jnp.max(ord_slice, axis=-1) > jnp.min(ord_slice, axis=-1)
    cat_kind = jnp.argmax(ord_slice, axis=-1).astype(jnp.int8)
    legacy_kind = jnp.where(
        flat_action[..., 12].astype(jnp.float32) > jnp.float32(_THROW_THRESHOLD),
        jnp.int8(ORD_FRAG),
        jnp.int8(ORD_NONE),
    )
    return jnp.where(has_cat, cat_kind, legacy_kind).astype(jnp.int8)


def flat_binary_action_indices(action_dim: int = FLAT_ACTION_DIM) -> tuple[int, ...]:
    """Return sorted binary trigger channel indices for a flat bot action vector of width ``action_dim``.

    Includes :data:`FLAT_BINARY_ACTION_INDICES` plus any appended binary trigger channels
    (such as pickup trigger at index 25 or gear toggles; indices 16..24 are the 9-way ordnance choice).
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
    throw_kind_one: jax.Array,
    slot_mask: jax.Array,
    *,
    batch_size: int,
    num_agents: int,
    yaw_deg: jax.Array | None,
    pitch_deg: jax.Array | None,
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
    hand_vel = view_throw_velocity(yaw_arr, pitch_arr)
    c4_vel = view_throw_velocity(yaw_arr, pitch_arr, speed=DEFAULT_C4_THROW_SPEED)
    gl_vel = view_throw_velocity(yaw_arr, pitch_arr, speed=DEFAULT_GL_LAUNCH_SPEED)
    rocket_vel = view_throw_velocity(yaw_arr, pitch_arr, speed=DEFAULT_ROCKET_START_SPEED)
    kind_ba = throw_kind_one[:, None]
    is_gl = (kind_ba == jnp.int8(ORD_GL_40MM)) | (kind_ba == jnp.int8(ORD_GL_40MM_SMOKE))
    is_rocket = kind_ba == jnp.int8(ORD_ROCKET)
    is_c4 = kind_ba == jnp.int8(ORD_C4)
    view_vel = jnp.where(
        is_gl[..., None],
        gl_vel,
        jnp.where(is_rocket[..., None], rocket_vel, jnp.where(is_c4[..., None], c4_vel, hand_vel)),
    )
    throw_on = throw_kind_one > jnp.int8(ORD_NONE)
    return jnp.where(
        (slot_mask & throw_on[:, None])[..., None],
        view_vel,
        jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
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
) -> SimAction:
    """Decode ``float32[B, FLAT_ACTION_DIM]`` into a ``SimAction`` for controlled agent slots.

    Values outside ``[-1.0, 1.0]`` are clipped safely before decoding. When ``controlled_mask``
    is provided (shape ``(A,)`` or ``(B, A)``), all True slots receive the decoded action and
    False slots stay idle; otherwise only ``controlled_agent`` receives the decoded action.
    When ``yaw_deg`` or ``pitch_deg`` is provided, frag throw velocity is computed along that
    3D view direction; otherwise ``throw_vel`` is left zero so ``step_explosives`` derives it
    from the thrower's post-movement view direction.
    """
    _validate_controlled_agent(controlled_agent, num_agents)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    act = jnp.clip(jnp.asarray(flat_action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.shape != (batch_size, FLAT_ACTION_DIM):
        raise ValueError(f"Expected flat_action shape {(batch_size, FLAT_ACTION_DIM)}, got {act.shape}")

    if controlled_mask is None:
        slot_mask = (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]
    else:
        slot_mask = _resolve_controlled_mask_tensor(controlled_mask, batch_size, num_agents)

    move_xy_one = act[:, 0:2]
    yaw_one = act[:, 2] * jnp.float32(MAX_YAW_DELTA_DEG)
    pitch_one = act[:, 3] * jnp.float32(MAX_PITCH_DELTA_DEG)
    stance_raw = act[:, 4]
    stance_one = jnp.where(
        stance_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(STANCE_CROUCH),
        jnp.where(
            stance_raw > jnp.float32(_TERNARY_THRESHOLD),
            jnp.int8(STANCE_PRONE),
            jnp.int8(STANCE_STAND),
        ),
    )
    lean_raw = act[:, 5]
    lean_one = jnp.where(
        lean_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(-1),
        jnp.where(lean_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(0)),
    )
    sprint_one = act[:, 6] > jnp.float32(0.0)
    jump_one = act[:, 7] > jnp.float32(0.0)
    slide_one = act[:, 8] > jnp.float32(0.0)
    fire_one = act[:, 9] > jnp.float32(0.0)
    reload_one = act[:, 10] > jnp.float32(0.0)
    sights_one = act[:, 11] > jnp.float32(0.0)
    throw_kind_one = decode_flat_ordnance_kind(act)
    throw_vel_grid = _decode_flat_throw_vel(
        throw_kind_one,
        slot_mask,
        batch_size=batch_size,
        num_agents=num_agents,
        yaw_deg=yaw_deg,
        pitch_deg=pitch_deg,
    )
    detonate_one = act[:, 13] > jnp.float32(_THROW_THRESHOLD)
    switch_raw = act[:, 14]
    switch_one = jnp.where(
        switch_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(0),
        jnp.where(switch_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(NO_INDEX)),
    )
    siderail_one = act[:, 15] > jnp.float32(0.0)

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
    ordnance = OrdnanceAction(
        throw_kind=jnp.where(slot_mask, throw_kind_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.int8)),
        throw_vel=throw_vel_grid,
        detonate_c4=jnp.where(slot_mask, detonate_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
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
) -> SimAction:
    """Decode ``float32[B, A, FLAT_ACTION_DIM]`` into a batched multi-agent :class:`SimAction`."""
    act = jnp.clip(jnp.asarray(flat_actions, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.ndim != 3 or act.shape[-1] != FLAT_ACTION_DIM:
        raise ValueError(f"Expected flat_actions shape (B, A, {FLAT_ACTION_DIM}), got {act.shape}")
    batch_size, num_agents, _ = act.shape
    stance_raw = act[..., 4]
    want_stance = jnp.where(
        stance_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(STANCE_CROUCH),
        jnp.where(
            stance_raw > jnp.float32(_TERNARY_THRESHOLD),
            jnp.int8(STANCE_PRONE),
            jnp.int8(STANCE_STAND),
        ),
    )
    lean_raw = act[..., 5]
    want_lean = jnp.where(
        lean_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(-1),
        jnp.where(lean_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(0)),
    )
    switch_raw = act[..., 14]
    switch_slot = jnp.where(
        switch_raw < jnp.float32(-_TERNARY_THRESHOLD),
        jnp.int8(0),
        jnp.where(switch_raw > jnp.float32(_TERNARY_THRESHOLD), jnp.int8(1), jnp.int8(NO_INDEX)),
    )
    move = MoveAction(
        move_xy=act[..., 0:2],
        yaw_delta=act[..., 2] * jnp.float32(MAX_YAW_DELTA_DEG),
        pitch_delta=act[..., 3] * jnp.float32(MAX_PITCH_DELTA_DEG),
        want_stance=want_stance,
        want_sprint=act[..., 6] > jnp.float32(0.0),
        want_jump=act[..., 7] > jnp.float32(0.0),
        want_slide=act[..., 8] > jnp.float32(0.0),
        want_lean=want_lean,
    )
    combat = CombatAction(
        fire=act[..., 9] > jnp.float32(0.0),
        reload=act[..., 10] > jnp.float32(0.0),
        switch_slot=switch_slot,
        sights_up=act[..., 11] > jnp.float32(0.0),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )
    ordnance = OrdnanceAction(
        throw_kind=decode_flat_ordnance_kind(act),
        throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        detonate_c4=act[..., 13] > jnp.float32(_THROW_THRESHOLD),
    )
    if gear_toggles is None:
        siderail_on = act[..., 15] > jnp.float32(0.0)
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


def _select_lane_mask[TreeT](mask: jax.Array, on_true: TreeT, on_false: TreeT) -> TreeT:
    """Broadcast lane mask ``bool[B]`` over leading axis of every leaf in ``on_true``/``on_false``."""
    batch_shape = mask.shape

    def _pick(true_leaf: jax.Array, false_leaf: jax.Array) -> jax.Array:
        expanded = mask.reshape(batch_shape + (1,) * (true_leaf.ndim - 1))
        return jnp.where(expanded, true_leaf, false_leaf)

    return jax.tree.map(_pick, on_true, on_false)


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

    merged_core = jax.tree.map(
        _pick_slot,
        ctrl_action._replace(pickup=None, gear_toggles=None),
        npc_action._replace(pickup=None, gear_toggles=None),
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
    """Delegate requested ordnance throws to ``throw_policy`` while keeping non-throw slots intact."""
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
    new_ordnance = OrdnanceAction(
        throw_kind=jnp.where(wants_throw, override.throw_kind.astype(jnp.int8), action.ordnance.throw_kind),
        throw_vel=jnp.where(
            wants_throw[..., None],
            override.throw_vel.astype(jnp.float32),
            action.ordnance.throw_vel,
        ),
        detonate_c4=jnp.where(
            wants_throw,
            override.detonate_c4.astype(jnp.bool_),
            action.ordnance.detonate_c4,
        ),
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
    """Return ``(step_key, merged_action)`` combining RL, optional NPC, and optional throw policy."""
    step_key = key
    merged_action = ctrl_action
    if npc_policy is not None:
        npc_key, step_key = jax.random.split(step_key)
        npc_action = npc_policy(npc_key, state, params, config, rules=active_rules)
        merged_action = _merge_controlled_action(
            ctrl_action,
            npc_action,
            num_agents,
            controlled_agent,
            controlled_mask=controlled_mask,
        )
    if throw_policy is not None:
        step_key, merged_action = _apply_throw_policy(
            step_key,
            state,
            merged_action,
            num_agents=num_agents,
            throw_policy=throw_policy,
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
) -> SimAction:
    """Validate and decode a flat policy action (with optional pickup and gear toggles) into ``SimAction``."""
    act_arr = jnp.asarray(action, dtype=jnp.float32)
    if act_arr.shape != (resolved_batch, step_action_dim):
        raise ValueError(f"Expected action shape {(resolved_batch, step_action_dim)}, got {act_arr.shape}")
    ctrl_action = decode_flat_action(
        act_arr[:, :FLAT_ACTION_DIM],
        resolved_batch,
        num_agents,
        controlled_agent=controlled_agent,
        controlled_mask=active_mask,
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
    offset = FLAT_ACTION_DIM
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
    enable_gear_toggles: bool = False,
) -> SimAction:
    """Decode ``float32[B * N_att, step_action_dim]`` into a multi-agent ``SimAction`` over ``[B, A]``."""
    policy_batch = resolved_batch * n_att
    act_arr = jnp.asarray(action, dtype=jnp.float32)
    if act_arr.shape != (policy_batch, step_action_dim):
        raise ValueError(f"Expected action shape {(policy_batch, step_action_dim)}, got {act_arr.shape}")
    att_act = act_arr.reshape((resolved_batch, n_att, step_action_dim))
    pad_slots = num_agents - n_att
    full_flat = jnp.pad(att_act[..., :FLAT_ACTION_DIM], [(0, 0), (0, pad_slots), (0, 0)])
    gear_mask: jax.Array | None = None
    if enable_gear_toggles:
        att_gear = att_act[..., FLAT_ACTION_DIM : FLAT_ACTION_DIM + GEAR_TOGGLE_DIM] > jnp.float32(0.5)
        gear_mask = jnp.pad(att_gear, [(0, 0), (0, pad_slots), (0, 0)], constant_values=False)
    return decode_per_agent_flat_actions(full_flat, gear_toggles=gear_mask)
