"""Flat continuous-action L0/L1/L2 ``env_contract`` adapters over the unified JAX core.

Maps flat ``float32[B, FLAT_ACTION_DIM]`` policy outputs in ``[-1.0, 1.0]`` into batched
:class:`~mapgen.sim.core.step.SimAction` PyTrees for a single controlled agent slot (leaving
all other agent slots idle) and returns ``(EnvSpec, ResetFn, StepFn)`` tuples compatible with
:mod:`mapgen.sim.rl_trainer_core` without any legacy shim.

Tier wrappers:
- :func:`make_level0_env`: 1-tick control stride with ray ring required.
- :func:`make_level1_env`: multi-tick inner ``jax.lax.scan`` (default 6 ticks, 10 Hz at 60 Hz).
- :func:`make_level2_env`: multi-tick inner ``jax.lax.scan`` (default 60 ticks, 1 Hz at 60 Hz).

All wrappers preserve pre-reset observations in ``info["final_obs"]`` and avoid
``while_loop``, ``lax.cond``, 64-bit arithmetic, and host callbacks. This module performs no
JAX array allocation at import time.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Final, NamedTuple, Protocol

import jax
import jax.numpy as jnp

if TYPE_CHECKING:
    from mapgen.sim.core.map_bridge import MapSpec

from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.explosives import ORD_FRAG, ORD_NONE, OrdnanceAction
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
from mapgen.sim.core.step import (
    SimAction,
    _resolve_batch_size,
    _resolve_rules_and_max_ticks,
    obs_dim,
    sim_reset,
    sim_step,
)
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    ResetFn,
    StepFn,
    StepOut,
    auto_reset_step,
    make_step_out,
)

# Flat continuous action vector width in [-1.0, 1.0]:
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
#  12: throw_frag       > 0.5 -> ORD_FRAG with XY direction from (move_x, move_y)
#  13: detonate_c4      > 0.5 -> True
FLAT_ACTION_DIM: Final = 14

# Scaling constants for continuous view deltas and ordnance launch velocity.
MAX_YAW_DELTA_DEG: Final = 15.0
MAX_PITCH_DELTA_DEG: Final = 10.0
_ORDNANCE_THROW_XY_SPEED: Final = 400.0
_ORDNANCE_THROW_Z_SPEED: Final = 200.0
_TERNARY_THRESHOLD: Final = 1.0 / 3.0
_THROW_THRESHOLD: Final = 0.5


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
    deaths: jax.Array
    damage_dealt: jax.Array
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


def _validate_controlled_agent(controlled_agent: int, num_agents: int) -> None:
    if controlled_agent < 0 or controlled_agent >= num_agents:
        raise ValueError(f"controlled_agent must be in [0, {num_agents}), got {controlled_agent}")


def decode_flat_action(
    flat_action: jax.Array,
    batch_size: int,
    num_agents: int,
    controlled_agent: int = 0,
) -> SimAction:
    """Decode ``float32[B, FLAT_ACTION_DIM]`` into a ``SimAction`` for one controlled agent.

    Values outside ``[-1.0, 1.0]`` are clipped safely before decoding. All agent slots other
    than ``controlled_agent`` receive idle movement, combat, and ordnance actions.
    """
    _validate_controlled_agent(controlled_agent, num_agents)
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    act = jnp.clip(jnp.asarray(flat_action, dtype=jnp.float32), jnp.float32(-1.0), jnp.float32(1.0))
    if act.shape != (batch_size, FLAT_ACTION_DIM):
        raise ValueError(f"Expected flat_action shape {(batch_size, FLAT_ACTION_DIM)}, got {act.shape}")

    slot_mask = (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]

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
    throw_on = act[:, 12] > jnp.float32(_THROW_THRESHOLD)
    throw_kind_one = jnp.where(throw_on, jnp.int8(ORD_FRAG), jnp.int8(ORD_NONE))
    throw_vel_xy = move_xy_one * jnp.float32(_ORDNANCE_THROW_XY_SPEED)
    throw_vel_z = jnp.full((batch_size, 1), jnp.float32(_ORDNANCE_THROW_Z_SPEED), dtype=jnp.float32)
    throw_vel_one = jnp.where(
        throw_on[:, None],
        jnp.concatenate([throw_vel_xy, throw_vel_z], axis=-1),
        jnp.zeros((batch_size, 3), dtype=jnp.float32),
    )
    detonate_one = act[:, 13] > jnp.float32(_THROW_THRESHOLD)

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
        switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
        sights_up=jnp.where(slot_mask, sights_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
        aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
    )
    ordnance = OrdnanceAction(
        throw_kind=jnp.where(slot_mask, throw_kind_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.int8)),
        throw_vel=jnp.where(
            slot_mask[..., None],
            throw_vel_one[:, None, :],
            jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
        ),
        detonate_c4=jnp.where(slot_mask, detonate_one[:, None], jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)),
    )
    return SimAction(move=move, combat=combat, ordnance=ordnance)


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
) -> SimAction:
    """Select ``ctrl_action`` for ``controlled_agent`` and ``npc_action`` for all other slots."""
    slot_mask = (jnp.arange(num_agents, dtype=jnp.int32) == jnp.int32(controlled_agent))[None, :]

    def _pick_slot(ctrl_leaf: jax.Array, npc_leaf: jax.Array) -> jax.Array:
        expanded = slot_mask.reshape((1, num_agents) + (1,) * (ctrl_leaf.ndim - 2))
        return jnp.where(expanded, ctrl_leaf, npc_leaf)

    return jax.tree.map(_pick_slot, ctrl_action, npc_action)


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
    npc_policy: NpcPolicyFn | None,
) -> tuple[PRNGKey, SimAction]:
    """Return ``(step_key, merged_action)`` combining controlled RL action with optional NPC policy."""
    if npc_policy is None:
        return key, ctrl_action
    npc_key, step_key = jax.random.split(key)
    npc_action = npc_policy(npc_key, state, params, config, rules=active_rules)
    return step_key, _merge_controlled_action(ctrl_action, npc_action, num_agents, controlled_agent)


def _make_flat_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int,
    batch_size: int | None,
    rules: ObjectiveRules | None,
    max_ticks: int | None,
    controlled_agent: int,
    auto_reset: bool,
    npc_policy: NpcPolicyFn | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a flat continuous-action ``env_contract`` wrapper with arbitrary tick stride."""
    if decision_stride < 1:
        raise ValueError(f"decision_stride must be >= 1, got {decision_stride}")
    num_agents = config.caps.agents
    _validate_controlled_agent(controlled_agent, num_agents)

    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max_ticks = _resolve_rules_and_max_ticks(rules, max_ticks)
    per_agent_obs_dim = obs_dim(config.caps)
    max_decision_steps = max(1, math.ceil(resolved_max_ticks / decision_stride))

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(per_agent_obs_dim,), dtype=jnp.float32),
        action_spec=ArraySpec(shape=(FLAT_ACTION_DIM,), dtype=jnp.float32, low=-1.0, high=1.0),
        batch_size=resolved_batch,
        num_agents=1,
        max_episode_steps=max_decision_steps,
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        state, full_obs = sim_reset(key, params, config, batch_size=resolved_batch, rules=active_rules)
        return state, full_obs[:, controlled_agent, :]

    def _raw_single_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        ctrl_action = decode_flat_action(action, resolved_batch, num_agents, controlled_agent=controlled_agent)
        step_key, sim_action = _resolve_tick_action(
            key,
            state,
            ctrl_action,
            params,
            config=config,
            active_rules=active_rules,
            num_agents=num_agents,
            controlled_agent=controlled_agent,
            npc_policy=npc_policy,
        )
        next_state, out = sim_step(
            step_key,
            state,
            sim_action,
            params,
            config,
            rules=active_rules,
            max_ticks=resolved_max_ticks,
        )
        ctrl_obs = out.obs[:, controlled_agent, :]
        ctrl_reward = out.reward[:, controlled_agent]
        info = dict(out.info)
        info["final_obs"] = ctrl_obs
        return next_state, make_step_out(ctrl_obs, ctrl_reward, out.terminated, out.truncated, info=info)

    def _raw_strided_step(
        key: PRNGKey,
        state: SimState,
        action: jax.Array,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        ctrl_action = decode_flat_action(action, resolved_batch, num_agents, controlled_agent=controlled_agent)
        sub_keys = jax.random.split(key, decision_stride)

        init_carry = _StrideCarry(
            state=state,
            final_obs=jnp.zeros((resolved_batch, per_agent_obs_dim), dtype=jnp.float32),
            reward=jnp.zeros((resolved_batch,), dtype=jnp.float32),
            terminated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            truncated=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            done=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            stage_captured=jnp.zeros((resolved_batch,), dtype=jnp.bool_),
            kills=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
            deaths=jnp.zeros((resolved_batch, num_agents), dtype=jnp.int32),
            damage_dealt=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
            blast_damage=jnp.zeros((resolved_batch, num_agents), dtype=jnp.float32),
            cache_damage=jnp.zeros((resolved_batch,), dtype=jnp.float32),
        )

        def _body(carry: _StrideCarry, tick_key: PRNGKey) -> tuple[_StrideCarry, None]:
            step_key, tick_action = _resolve_tick_action(
                tick_key,
                carry.state,
                ctrl_action,
                params,
                config=config,
                active_rules=active_rules,
                num_agents=num_agents,
                controlled_agent=controlled_agent,
                npc_policy=npc_policy,
            )
            stepped_state, out = sim_step(
                step_key,
                carry.state,
                tick_action,
                params,
                config,
                rules=active_rules,
                max_ticks=resolved_max_ticks,
            )
            was_done = carry.done
            active = ~was_done
            step_obs = out.obs[:, controlled_agent, :]
            step_reward = out.reward[:, controlled_agent]
            next_state = _select_lane_mask(was_done, carry.state, stepped_state)
            next_obs = jnp.where(was_done[:, None], carry.final_obs, step_obs)
            next_reward = jnp.where(was_done, carry.reward, carry.reward + step_reward)
            next_term = jnp.where(was_done, carry.terminated, out.terminated)
            next_trunc = jnp.where(was_done, carry.truncated, out.truncated)
            next_done = jnp.logical_or(was_done, jnp.logical_or(out.terminated, out.truncated))
            next_carry = _StrideCarry(
                state=next_state,
                final_obs=next_obs,
                reward=next_reward,
                terminated=next_term,
                truncated=next_trunc,
                done=next_done,
                stage_captured=carry.stage_captured | (active & out.info["stage_captured"]),
                kills=jnp.where(active[:, None], carry.kills + out.info["kills"], carry.kills),
                deaths=jnp.where(active[:, None], carry.deaths + out.info["deaths"], carry.deaths),
                damage_dealt=jnp.where(
                    active[:, None],
                    carry.damage_dealt + out.info["damage_dealt"],
                    carry.damage_dealt,
                ),
                blast_damage=jnp.where(
                    active[:, None],
                    carry.blast_damage + out.info["blast_damage"],
                    carry.blast_damage,
                ),
                cache_damage=jnp.where(active, carry.cache_damage + out.info["cache_damage"], carry.cache_damage),
            )
            return next_carry, None

        final_carry, _ = jax.lax.scan(_body, init_carry, sub_keys)
        info: dict[str, Any] = {
            "outcome": final_carry.state.objectives.outcome,
            "tick": final_carry.state.tick,
            "stage_captured": final_carry.stage_captured,
            "kills": final_carry.kills,
            "deaths": final_carry.deaths,
            "damage_dealt": final_carry.damage_dealt,
            "blast_damage": final_carry.blast_damage,
            "cache_damage": final_carry.cache_damage,
            "episode_return": final_carry.state.episode_return,
            "final_obs": final_carry.final_obs,
        }
        return final_carry.state, make_step_out(
            final_carry.final_obs,
            final_carry.reward,
            final_carry.terminated,
            final_carry.truncated,
            info=info,
        )

    raw_step_fn = _raw_single_step if decision_stride == 1 else _raw_strided_step
    step_fn: StepFn[SimState, jax.Array, SimStaticTables] = (
        auto_reset_step(raw_step_fn, reset_fn) if auto_reset else raw_step_fn
    )
    return spec, reset_fn, step_fn


def make_level0_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a single-tick flat-action environment with local ray ring enabled."""
    if not config.enable_rays or config.caps.rays < 1:
        raise ValueError(
            f"make_level0_env requires enable_rays=True and caps.rays >= 1, "
            f"got enable_rays={config.enable_rays}, rays={config.caps.rays}"
        )
    return _make_flat_env(
        tables,
        config,
        decision_stride=1,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
    )


def make_level1_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int = 6,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a 10 Hz (default 6-tick stride) flat-action environment with inner ``lax.scan``."""
    return _make_flat_env(
        tables,
        config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
    )


def make_level2_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decision_stride: int = 60,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a 1 Hz (default 60-tick stride) flat-action environment with inner ``lax.scan``."""
    return _make_flat_env(
        tables,
        config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
    )


def make_level0_env_from_map_spec(
    spec: MapSpec,
    *,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a level-0 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level0_env(
        spec.tables,
        spec.config,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
    )


def make_level1_env_from_map_spec(
    spec: MapSpec,
    *,
    decision_stride: int = 6,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a level-1 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level1_env(
        spec.tables,
        spec.config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
    )


def make_level2_env_from_map_spec(
    spec: MapSpec,
    *,
    decision_stride: int = 60,
    batch_size: int | None = None,
    max_ticks: int | None = None,
    controlled_agent: int = 0,
    auto_reset: bool = True,
    npc_policy: NpcPolicyFn | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, jax.Array, SimStaticTables]]:
    """Build a level-2 flat-action environment directly from a real-map :class:`MapSpec`."""
    return make_level2_env(
        spec.tables,
        spec.config,
        decision_stride=decision_stride,
        batch_size=batch_size,
        rules=spec.rules,
        max_ticks=max_ticks,
        controlled_agent=controlled_agent,
        auto_reset=auto_reset,
        npc_policy=npc_policy,
    )


__all__ = [
    "FLAT_ACTION_DIM",
    "MAX_PITCH_DELTA_DEG",
    "MAX_YAW_DELTA_DEG",
    "NpcPolicyFn",
    "decode_flat_action",
    "make_level0_env",
    "make_level0_env_from_map_spec",
    "make_level1_env",
    "make_level1_env_from_map_spec",
    "make_level2_env",
    "make_level2_env_from_map_spec",
]
