"""Action PyTrees, pickup resolution, and gear toggle helpers for the unified JAX core.

This leaf submodule has no dependencies on other ``step_*`` modules and performs no
JAX array allocation at import time.
"""

from __future__ import annotations

from typing import Final, NamedTuple, cast

import jax
import jax.numpy as jnp

from mapgen.sim.core._movement_constants import MoveAction, idle_move_action
from mapgen.sim.core.ballistics import CombatAction
from mapgen.sim.core.explosives import (
    NUM_ORD_KINDS,
    ORD_FRAG,
    ORD_INCENDIARY,
    ORD_NONE,
    OrdnanceAction,
    make_ordnance_action,
    ordnance_action_mask,
)
from mapgen.sim.core.state import (
    NO_INDEX,
    PICKUP_FIREARM,
    PICKUP_GRENADE,
    PICKUP_NONE,
    PICKUP_RANGE,
    UNDERBARREL_NONE,
    WEAPON_SLOT_KNIFE,
    AgentState,
    GearToggleState,
    PickupState,
    SimConfig,
    WorldDynamicState,
)
from mapgen.sim.env_contract import ArraySpec

# Per-ordnance-kind carry limits indexed by ORD_* codes
# (none, frag, smoke, flash, incendiary, c4, rocket, gl_40mm, gl_40mm_smoke).
DEFAULT_GRENADE_CARRY_LIMITS: Final[tuple[int, ...]] = (0, 4, 4, 4, 3, 1, 1, 3, 3)


class PickupStepOut(NamedTuple):
    """Outputs produced by ``step_pickups`` for a single simulator tick."""

    pickups: PickupState
    picked_up: jax.Array  # bool[B, A]  True for agents that picked up an item this tick
    pickup_ordered: jax.Array  # bool[B]  True once when a lane's pickup order is first emitted
    pickup_completed: jax.Array  # bool[B]  True once when a lane's ordered pickup succeeds
    agents: AgentState | None = None  # updated AgentState after firearm/underbarrel swap


class SimAction(NamedTuple):
    """Combined per-agent action PyTree consumed by ``sim_step``."""

    move: MoveAction
    combat: CombatAction
    ordnance: OrdnanceAction
    pickup: jax.Array | None = None  # optional bool[B, A] pickup trigger
    gear_toggles: jax.Array | None = None  # optional bool/float[B, A, 3] desired (light, laser, nvg) states


def step_gear_toggles(
    agents: AgentState,
    gear: GearToggleState,
    gear_toggles: jax.Array | None,
) -> GearToggleState:
    """Apply explicit per-agent weapon light, laser, and NVG on/off orders for live agents.

    When ``gear_toggles`` is ``None``, existing gear state is left unchanged.
    Otherwise, entries with value ``> 0.5`` (or ``True`` for boolean tensors)
    request the gear ON and ``<= 0.5`` (or ``False``) request it OFF. Activation
    is gated on ownership (``has_light``, ``has_laser``, ``has_nvg``), and dead
    or inactive agents keep their previous state frozen.
    """
    if gear_toggles is None:
        return gear
    raw = jnp.asarray(gear_toggles)
    desired = raw if raw.dtype == jnp.bool_ else (raw > jnp.asarray(0.5, dtype=raw.dtype))
    live = agents.alive & agents.active_mask
    return GearToggleState(
        light_on=jnp.where(live, desired[..., 0] & gear.has_light, gear.light_on),
        laser_on=jnp.where(live, desired[..., 1] & gear.has_laser, gear.laser_on),
        nvg_on=jnp.where(live, desired[..., 2] & gear.has_nvg, gear.nvg_on),
        has_light=gear.has_light,
        has_laser=gear.has_laser,
        has_nvg=gear.has_nvg,
    )


def _apply_firearm_pickup_and_drop(
    agents: AgentState,
    pickups: PickupState,
    *,
    win_matrix: jax.Array,
    agent_picked: jax.Array,
    picked_kind: jax.Array,
    picked_item_mask: jax.Array,
    next_item_active: jax.Array,
) -> tuple[AgentState, PickupState]:
    """Swap primary rifle and bound underbarrel on firearm pickup, dropping the old primary rifle."""
    is_picked_firearm = agent_picked & (picked_kind == jnp.int8(PICKUP_FIREARM))
    picked_weapon_id = jnp.sum(
        jnp.where(win_matrix, pickups.item_weapon_id[:, None, :].astype(jnp.int32), jnp.int32(0)),
        axis=2,
    ).astype(jnp.int32)
    picked_weapon_id = jnp.where(is_picked_firearm, picked_weapon_id, jnp.int32(NO_INDEX))
    picked_ub_kind = jnp.sum(
        jnp.where(win_matrix, pickups.item_underbarrel_kind[:, None, :].astype(jnp.int32), jnp.int32(0)),
        axis=2,
    ).astype(jnp.int8)
    picked_ub_ammo = jnp.sum(
        jnp.where(win_matrix, pickups.item_underbarrel_ammo[:, None, :].astype(jnp.int32), jnp.int32(0)),
        axis=2,
    ).astype(jnp.int16)

    w = agents.weapon
    on_primary = (w.slot == jnp.int8(0)) | (w.slot == jnp.int8(WEAPON_SLOT_KNIFE))
    old_primary_wid = jnp.where(on_primary, w.weapon_id, w.other_slot_weapon_id).astype(jnp.int32)
    old_ub_kind = w.underbarrel_kind
    old_ub_ammo = w.underbarrel_ammo

    replace_primary_wid = is_picked_firearm & (picked_weapon_id >= jnp.int32(0))
    next_agents = agents._replace(
        weapon=w._replace(
            weapon_id=jnp.where(replace_primary_wid & on_primary, picked_weapon_id, w.weapon_id).astype(jnp.int32),
            other_slot_weapon_id=jnp.where(
                replace_primary_wid & (~on_primary),
                picked_weapon_id,
                w.other_slot_weapon_id,
            ).astype(jnp.int32),
            racked=jnp.where(
                replace_primary_wid & (w.slot == jnp.int8(WEAPON_SLOT_KNIFE)),
                jnp.bool_(False),
                w.racked,
            ),
            other_slot_racked=jnp.where(
                replace_primary_wid & (~on_primary),
                jnp.bool_(False),
                w.other_slot_racked,
            ),
            uncocked=jnp.where(
                replace_primary_wid & on_primary,
                jnp.bool_(False),
                w.uncocked,
            ),
            other_slot_uncocked=jnp.where(
                replace_primary_wid & (~on_primary),
                jnp.bool_(False),
                w.other_slot_uncocked,
            ),
            underbarrel_kind=jnp.where(is_picked_firearm, picked_ub_kind, old_ub_kind).astype(jnp.int8),
            underbarrel_ammo=jnp.where(is_picked_firearm, picked_ub_ammo, old_ub_ammo).astype(jnp.int16),
        )
    )

    has_old_primary = (old_primary_wid >= jnp.int32(0)) | (old_ub_kind != jnp.int8(UNDERBARREL_NONE))
    agent_dropped = is_picked_firearm & has_old_primary
    drop_rank = jnp.cumsum(agent_dropped.astype(jnp.int32), axis=1) - jnp.int32(1)
    orig_free = ~pickups.item_active
    orig_free_count = jnp.sum(orig_free.astype(jnp.int32), axis=1, keepdims=True)
    slot_rank = jnp.where(
        orig_free,
        jnp.cumsum(orig_free.astype(jnp.int32), axis=1) - jnp.int32(1),
        orig_free_count + jnp.cumsum(picked_item_mask.astype(jnp.int32), axis=1) - jnp.int32(1),
    )
    drop_match = (
        agent_dropped[:, :, None]
        & (orig_free | picked_item_mask)[:, None, :]
        & (drop_rank[:, :, None] == slot_rank[:, None, :])
    )
    slot_got_drop = jnp.any(drop_match, axis=1)

    dropped_pos = jnp.sum(
        jnp.where(drop_match[..., None], agents.pos[:, :, None, :].astype(jnp.float32), jnp.float32(0.0)),
        axis=1,
    ).astype(jnp.float32)
    dropped_wid = jnp.sum(
        jnp.where(drop_match, old_primary_wid[:, :, None].astype(jnp.int32), jnp.int32(0)),
        axis=1,
    ).astype(jnp.int32)
    dropped_ub_kind = jnp.sum(
        jnp.where(drop_match, old_ub_kind[:, :, None].astype(jnp.int32), jnp.int32(0)),
        axis=1,
    ).astype(jnp.int8)
    dropped_ub_ammo = jnp.sum(
        jnp.where(drop_match, old_ub_ammo[:, :, None].astype(jnp.int32), jnp.int32(0)),
        axis=1,
    ).astype(jnp.int16)

    updated_pickups = pickups._replace(
        item_pos=jnp.where(slot_got_drop[..., None], dropped_pos, pickups.item_pos).astype(jnp.float32),
        item_kind=jnp.where(slot_got_drop, jnp.int8(PICKUP_FIREARM), pickups.item_kind).astype(jnp.int8),
        item_ordnance_kind=jnp.where(slot_got_drop, jnp.int8(ORD_NONE), pickups.item_ordnance_kind).astype(jnp.int8),
        item_active=next_item_active | slot_got_drop,
        item_weapon_id=jnp.where(slot_got_drop, dropped_wid, pickups.item_weapon_id).astype(jnp.int32),
        item_underbarrel_kind=jnp.where(slot_got_drop, dropped_ub_kind, pickups.item_underbarrel_kind).astype(jnp.int8),
        item_underbarrel_ammo=jnp.where(slot_got_drop, dropped_ub_ammo, pickups.item_underbarrel_ammo).astype(
            jnp.int16
        ),
        item_impact_detonate=jnp.where(slot_got_drop, jnp.bool_(False), pickups.item_impact_detonate),
    )
    return next_agents, updated_pickups


def step_pickups(
    agents: AgentState,
    pickups: PickupState,
    want_pickup: jax.Array | None,
    *,
    pickup_range: float = PICKUP_RANGE,
    carry_limits: tuple[int, ...] = DEFAULT_GRENADE_CARRY_LIMITS,
) -> PickupStepOut:
    """Resolve one tick of branchless ground-item pickups and pickup-order tracking.

    Each live, active agent requesting pickup selects its nearest active eligible item
    within ``pickup_range``. Contested items go deterministically to the lowest agent index
    so an item can never be double-picked. Grenade pickups increment per-kind
    ``grenade_stock`` up to ``carry_limits``.
    """
    batch_size, num_agents = agents.alive.shape
    k_pick = int(pickups.item_active.shape[1])
    num_ord = int(pickups.grenade_stock.shape[2])

    order_announced_now = pickups.order_active & (~pickups.order_announced)
    next_order_announced = pickups.order_announced | order_announced_now

    if want_pickup is None or k_pick == 0:
        return PickupStepOut(
            pickups=pickups._replace(order_announced=next_order_announced),
            picked_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            pickup_ordered=order_announced_now,
            pickup_completed=jnp.zeros((batch_size,), dtype=jnp.bool_),
            agents=agents,
        )

    want_agent = agents.active_mask & agents.alive & jnp.asarray(want_pickup, dtype=jnp.bool_)
    item_avail = pickups.item_active & (pickups.item_kind != jnp.int8(PICKUP_NONE))

    diff = pickups.item_pos[:, None, :, :].astype(jnp.float32) - agents.pos[:, :, None, :].astype(jnp.float32)
    dist_sq = jnp.sum(diff * diff, axis=-1)
    in_range = dist_sq <= jnp.float32(pickup_range * pickup_range)

    # Enforce per-kind grenade carry limits before matching so full agents do not consume items.
    if len(carry_limits) < num_ord:
        raise ValueError(f"carry_limits must have at least {num_ord} entries, got {len(carry_limits)}")
    limit_arr = jnp.asarray(carry_limits[:num_ord], dtype=jnp.int16)
    safe_item_ord = jnp.clip(pickups.item_ordnance_kind.astype(jnp.int32), 0, num_ord - 1)
    item_limit = limit_arr[safe_item_ord]  # int16[B, K]
    agent_stock_for_item = jnp.take_along_axis(
        pickups.grenade_stock,
        jnp.broadcast_to(safe_item_ord[:, None, :], (batch_size, num_agents, k_pick)),
        axis=2,
    )
    is_grenade_item = pickups.item_kind == jnp.int8(PICKUP_GRENADE)
    is_frag_item = is_grenade_item & (safe_item_ord == jnp.int32(ORD_FRAG))
    effective_stock = jnp.where(
        is_frag_item[:, None, :],
        jnp.maximum(agent_stock_for_item, agents.frag_stock[:, :, None]),
        agent_stock_for_item,
    )
    can_carry = (~is_grenade_item[:, None, :]) | (effective_stock < item_limit[:, None, :])

    candidate = want_agent[:, :, None] & item_avail[:, None, :] & in_range & can_carry
    masked_dist_sq = jnp.where(candidate, dist_sq, jnp.float32(jnp.inf))
    agent_has_cand = jnp.any(candidate, axis=2)
    chosen_item = jnp.argmin(masked_dist_sq, axis=2).astype(jnp.int32)

    item_idx_grid = jnp.arange(k_pick, dtype=jnp.int32)[None, None, :]
    agent_claims = agent_has_cand[:, :, None] & (chosen_item[:, :, None] == item_idx_grid)
    item_claimed = jnp.any(agent_claims, axis=1)
    winning_agent = jnp.argmax(agent_claims.astype(jnp.int32), axis=1).astype(jnp.int32)
    agent_idx_grid = jnp.arange(num_agents, dtype=jnp.int32)[None, :, None]
    win_matrix = item_claimed[:, None, :] & (winning_agent[:, None, :] == agent_idx_grid)

    picked_item_mask = jnp.any(win_matrix, axis=1)
    next_item_active = pickups.item_active & (~picked_item_mask)

    agent_picked = jnp.any(win_matrix, axis=2)
    picked_kind = jnp.sum(
        jnp.where(win_matrix, pickups.item_kind[:, None, :].astype(jnp.int32), jnp.int32(0)),
        axis=2,
    ).astype(jnp.int8)
    picked_ord_kind = jnp.sum(
        jnp.where(win_matrix, pickups.item_ordnance_kind[:, None, :].astype(jnp.int32), jnp.int32(0)),
        axis=2,
    ).astype(jnp.int8)
    picked_item_idx = jnp.where(
        agent_picked,
        jnp.argmax(win_matrix.astype(jnp.int32), axis=2).astype(jnp.int32),
        jnp.int32(NO_INDEX),
    )

    is_picked_grenade = agent_picked & (picked_kind == jnp.int8(PICKUP_GRENADE))
    safe_picked_ord = jnp.clip(picked_ord_kind.astype(jnp.int32), 0, num_ord - 1)
    ord_one_hot = jax.nn.one_hot(safe_picked_ord, num_ord, dtype=jnp.int16)
    delta_stock = jnp.where(is_picked_grenade[..., None], ord_one_hot, jnp.int16(0))
    next_grenade_stock = jnp.minimum(
        pickups.grenade_stock + delta_stock,
        limit_arr[None, None, :],
    ).astype(jnp.int16)

    next_agents, dropped_pickups = _apply_firearm_pickup_and_drop(
        agents,
        pickups,
        win_matrix=win_matrix,
        agent_picked=agent_picked,
        picked_kind=picked_kind,
        picked_item_mask=picked_item_mask,
        next_item_active=next_item_active,
    )
    next_agents = next_agents._replace(
        incendiary_impact_detonate=jnp.where(
            is_picked_grenade & (picked_ord_kind == jnp.int8(ORD_INCENDIARY)),
            jnp.any(win_matrix & pickups.item_impact_detonate[:, None, :], axis=2),
            next_agents.incendiary_impact_detonate,
        ),
    )

    order_match = (
        pickups.order_active[:, None]
        & (~pickups.order_completed[:, None])
        & (pickups.order_item_idx[:, None] >= jnp.int32(0))
        & agent_picked
        & (picked_item_idx == pickups.order_item_idx[:, None])
    )
    just_completed = jnp.any(order_match, axis=1)
    next_order_completed = pickups.order_completed | just_completed

    next_pickups = dropped_pickups._replace(
        grenade_stock=next_grenade_stock,
        order_completed=next_order_completed,
        order_announced=next_order_announced,
    )
    return PickupStepOut(
        pickups=next_pickups,
        picked_up=agent_picked,
        pickup_ordered=order_announced_now,
        pickup_completed=just_completed,
        agents=next_agents,
    )


def idle_sim_action(batch_size: int, num_agents: int) -> SimAction:
    """Return a no-op ``SimAction`` with stand-still movement and idle weapon/ordnance."""
    return SimAction(
        move=idle_move_action(batch_size, num_agents),
        combat=CombatAction(
            fire=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            reload=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            switch_slot=jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int8),
            sights_up=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
            aim_group=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
        ),
        ordnance=make_ordnance_action(
            throw_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        ),
    )


def _mask_fire_on_throw_start(
    agents: AgentState,
    action: SimAction,
    config: SimConfig,
    *,
    pickups: PickupState | None = None,
    world: WorldDynamicState | None = None,
    enforce_all_stocks: bool = False,
) -> tuple[CombatAction, jax.Array]:
    """Block firing and return ``will_start_throw`` on the tick an agent initiates a valid ordnance throw."""
    if not config.enable_explosives:
        return action.combat, jnp.zeros_like(agents.alive, dtype=jnp.bool_)
    if pickups is None and not enforce_all_stocks:
        is_frag_req = action.ordnance.throw_kind == jnp.int8(ORD_FRAG)
        has_stock = (~is_frag_req) | (agents.frag_stock > jnp.int16(0))
    else:
        valid_ord = ordnance_action_mask(agents, pickups, world)
        safe_kind = jnp.clip(action.ordnance.throw_kind.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)
        has_stock = jnp.take_along_axis(valid_ord, safe_kind[..., None], axis=-1)[..., 0]
    cannot_throw = (
        (agents.motor.sprint_time > jnp.float32(0.0)) | (agents.motor.slide_ticks > jnp.int16(0)) | agents.on_ladder
    )
    is_cooking = agents.cooking_kind > jnp.int8(ORD_NONE)
    will_start_throw = (
        agents.active_mask
        & agents.alive
        & (
            is_cooking
            | (
                (agents.throw_busy_timer <= jnp.float32(0.0))
                & (action.ordnance.throw_kind > jnp.int8(ORD_NONE))
                & (action.ordnance.throw_kind < jnp.int8(NUM_ORD_KINDS))
                & has_stock
                & (~cannot_throw)
            )
        )
    )
    return action.combat._replace(fire=action.combat.fire & ~will_start_throw), will_start_throw


def _apply_frag_pickup_stock(
    agents: AgentState,
    prev_pickups: PickupState,
    next_pickups: PickupState,
) -> AgentState:
    """Sync newly picked-up ground ordnance into ``agents.frag_stock`` and ``agents.ordnance_stock``."""
    picked_delta = jnp.maximum(
        next_pickups.grenade_stock.astype(jnp.int16) - prev_pickups.grenade_stock.astype(jnp.int16),
        jnp.int16(0),
    )
    limits = jnp.asarray(DEFAULT_GRENADE_CARRY_LIMITS[:NUM_ORD_KINDS], dtype=jnp.int16)
    updated_ord_stock = jnp.minimum(
        agents.ordnance_stock.astype(jnp.int16) + picked_delta, limits[None, None, :]
    ).astype(jnp.int16)
    max_frag = jnp.int16(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG])
    updated_frag_stock = jnp.minimum(agents.frag_stock + picked_delta[:, :, ORD_FRAG], max_frag).astype(jnp.int16)
    return agents._replace(frag_stock=updated_frag_stock, ordnance_stock=updated_ord_stock)


def _step_optional_pickups(
    agents: AgentState,
    pickups: PickupState | None,
    pickup_action: jax.Array | None,
) -> tuple[AgentState, PickupState | None, PickupStepOut | None]:
    """Advance optional ground pickups and sync picked-up frag counts and underbarrel swaps."""
    if pickups is None:
        return agents, None, None
    pickup_out = step_pickups(agents, pickups, pickup_action)
    next_pickups = pickup_out.pickups
    agents_after = agents if pickup_out.agents is None else pickup_out.agents
    return _apply_frag_pickup_stock(agents_after, pickups, next_pickups), next_pickups, pickup_out


def _sim_action_spec(num_agents: int) -> SimAction:
    """Build a ``SimAction``-structured PyTree of per-lane ``ArraySpec`` descriptors."""
    return SimAction(
        move=MoveAction(
            move_xy=cast(jax.Array, ArraySpec(shape=(num_agents, 2), dtype=jnp.float32, low=-1.0, high=1.0)),
            yaw_delta=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.float32)),
            pitch_delta=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.float32)),
            want_stance=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.int8, low=0.0, high=2.0)),
            want_sprint=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            want_jump=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            want_slide=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            want_lean=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.int8, low=-1.0, high=1.0)),
        ),
        combat=CombatAction(
            fire=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            reload=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            switch_slot=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.int8, low=-1.0, high=7.0)),
            sights_up=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            aim_group=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.int8, low=0.0, high=2.0)),
        ),
        ordnance=OrdnanceAction(
            throw_kind=cast(
                jax.Array,
                ArraySpec(shape=(num_agents,), dtype=jnp.int8, low=0.0, high=float(NUM_ORD_KINDS - 1)),
            ),
            throw_vel=cast(jax.Array, ArraySpec(shape=(num_agents, 3), dtype=jnp.float32)),
            detonate_c4=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            hold_cook=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            throw_underhand=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
            immediate_throw=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
        ),
    )


__all__ = [
    "DEFAULT_GRENADE_CARRY_LIMITS",
    "PickupStepOut",
    "SimAction",
    "idle_sim_action",
    "step_gear_toggles",
    "step_pickups",
]
