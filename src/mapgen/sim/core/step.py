"""Fused pure-JAX simulator step pipeline and ``env_contract`` adapter.

Composes movement, perception, ballistics, explosives, and checkpoint objectives into a
single branchless step function compatible with ``jax.jit(..., donate_argnums=...)``,
``jax.lax.scan``, and ``mapgen.sim.env_contract``.

This module performs no JAX array allocation at import time and uses strictly
32-bit or narrower numeric dtypes (``float32``, ``int32``, ``int16``, ``int8``, ``bool``).
"""

from __future__ import annotations

from typing import Final, NamedTuple, cast

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.ballistics import (
    BallisticsTables,
    CombatAction,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.explosives import OrdnanceAction, step_explosives
from mapgen.sim.core.movement import (
    DEFAULT_LOADOUT_WEIGHT,
    STAND_EYE_HEIGHT,
    MoveAction,
    idle_move_action,
    step_movement,
    wrap_yaw,
)
from mapgen.sim.core.objectives import ObjectiveRules, step_objectives
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    NO_INDEX,
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    PICKUP_GRENADE,
    PICKUP_NONE,
    PICKUP_RANGE,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    GearToggleState,
    PickupState,
    SimConfig,
    SimState,
    SimStaticTables,
    init_empty_state,
    init_gear_state,
    valid_mask,
)
from mapgen.sim.env_contract import (
    ArraySpec,
    EnvSpec,
    PRNGKey,
    ResetFn,
    StepFn,
    StepOut,
    make_step_out,
)
from mapgen.sim.jaxsuppression import MAX_LEVEL
from mapgen.sim.stamina import stamina_max

# Fixed count of non-ray scalar features emitted per agent in the flat observation.
BASE_OBS_DIM: Final = 31
# Small spawn XY jitter (world units) so teammates do not stack on identical coordinates.
_SPAWN_JITTER_UNITS: Final = 8.0
# Per-ordnance-kind carry limits indexed by ORD_* codes (none, frag, smoke, flash, incendiary, c4, rocket).
DEFAULT_GRENADE_CARRY_LIMITS: Final[tuple[int, ...]] = (0, 4, 4, 4, 2, 1, 1)


class PickupStepOut(NamedTuple):
    """Outputs produced by ``step_pickups`` for a single simulator tick."""

    pickups: PickupState
    picked_up: jax.Array  # bool[B, A]  True for agents that picked up an item this tick
    pickup_ordered: jax.Array  # bool[B]  True once when a lane's pickup order is first emitted
    pickup_completed: jax.Array  # bool[B]  True once when a lane's ordered pickup succeeds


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
    can_carry = (~is_grenade_item[:, None, :]) | (agent_stock_for_item < item_limit[:, None, :])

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

    order_match = (
        pickups.order_active[:, None]
        & (~pickups.order_completed[:, None])
        & (pickups.order_item_idx[:, None] >= jnp.int32(0))
        & agent_picked
        & (picked_item_idx == pickups.order_item_idx[:, None])
    )
    just_completed = jnp.any(order_match, axis=1)
    next_order_completed = pickups.order_completed | just_completed

    next_pickups = pickups._replace(
        item_active=next_item_active,
        grenade_stock=next_grenade_stock,
        order_completed=next_order_completed,
        order_announced=next_order_announced,
    )
    return PickupStepOut(
        pickups=next_pickups,
        picked_up=agent_picked,
        pickup_ordered=order_announced_now,
        pickup_completed=just_completed,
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
        ordnance=OrdnanceAction(
            throw_kind=jnp.zeros((batch_size, num_agents), dtype=jnp.int8),
            throw_vel=jnp.zeros((batch_size, num_agents, 3), dtype=jnp.float32),
            detonate_c4=jnp.zeros((batch_size, num_agents), dtype=jnp.bool_),
        ),
    )


def obs_dim(caps: BucketCaps) -> int:
    """Return the flattened per-agent observation vector width for ``caps``."""
    return BASE_OBS_DIM + caps.rays * 3


def _build_obs(state: SimState, config: SimConfig, *, max_ticks: int) -> jax.Array:
    """Build a finite ``float32[B, A, obs_dim]`` observation array with fresh buffers."""
    agents = state.agents
    perc = state.perception
    obj = state.objectives
    batch_size, num_agents = agents.alive.shape

    yaw_rad = jnp.deg2rad(agents.yaw)
    stam_denom = jnp.maximum(agents.motor.stamina_max, jnp.float32(1.0))
    team_code = jnp.where(
        agents.team == TEAM_SECURITY,
        jnp.float32(1.0),
        jnp.where(agents.team == TEAM_INSURGENT, jnp.float32(-1.0), jnp.float32(0.0)),
    )

    enemy_pair = (
        (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
        & agents.alive[:, None, :]
    )
    vis_enemies = jnp.sum((perc.sight_matrix & enemy_pair).astype(jnp.float32), axis=-1)

    stage_bc = jnp.broadcast_to(obj.stage.astype(jnp.float32)[:, None], (batch_size, num_agents))
    cap_bc = jnp.broadcast_to(obj.capture_progress[:, None], (batch_size, num_agents))
    cache_bc = jnp.broadcast_to(
        (obj.cache_health / jnp.float32(FULL_HEALTH))[:, None],
        (batch_size, num_agents),
    )
    ctr_bc = jnp.broadcast_to(obj.counterattack.astype(jnp.float32)[:, None], (batch_size, num_agents))
    tick_denom = jnp.float32(max(max_ticks, 1))
    tick_bc = jnp.broadcast_to((state.tick.astype(jnp.float32) / tick_denom)[:, None], (batch_size, num_agents))

    scalars = jnp.stack(
        [
            jnp.sin(yaw_rad),
            jnp.cos(yaw_rad),
            agents.pitch / jnp.float32(90.0),
            agents.stance.astype(jnp.float32) / jnp.float32(2.0),
            agents.health / jnp.float32(FULL_HEALTH),
            agents.alive.astype(jnp.float32),
            agents.stamina / stam_denom,
            agents.on_ground.astype(jnp.float32),
            team_code,
            agents.active_mask.astype(jnp.float32),
            agents.motor.lean,
            agents.motor.crouch_frac,
            agents.weapon.sights_up,
            agents.weapon.ammo_in_clip.astype(jnp.float32) / jnp.float32(30.0),
            agents.weapon.ammo_reserve.astype(jnp.float32) / jnp.float32(120.0),
            (agents.weapon.reload_kind > 0).astype(jnp.float32),
            (perc.blind_ticks > 0).astype(jnp.float32),
            (perc.deaf_ticks > 0).astype(jnp.float32),
            perc.suppression / jnp.float32(MAX_LEVEL),
            vis_enemies,
            stage_bc,
            cap_bc,
            cache_bc,
            ctr_bc,
            tick_bc,
        ],
        axis=-1,
    ).astype(jnp.float32)

    parts = [agents.pos.astype(jnp.float32), agents.vel.astype(jnp.float32), scalars]
    if config.caps.rays > 0:
        rays_flat = perc.ray_ring.reshape(batch_size, num_agents, config.caps.rays * 3).astype(jnp.float32)
        parts.append(rays_flat)

    obs = jnp.concatenate(parts, axis=-1)
    obs = jnp.where(agents.active_mask[..., None], obs, jnp.float32(0.0))
    return jnp.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


def _select_spawn_centers(
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Extract stage-0 ``(attacker_spawn[B, 3], defender_spawn[B, 3])`` from ``tables``."""
    spawns = tables.spawn_zones
    if spawns is not None and spawns.ndim == 4:
        return spawns[:, 0, 0, :3].astype(jnp.float32), spawns[:, 0, 1, :3].astype(jnp.float32)
    if spawns is not None and spawns.ndim == 3:
        att = jnp.tile(spawns[0, 0, :3].astype(jnp.float32)[None, :], (batch_size, 1))
        dfn = jnp.tile(spawns[0, 1, :3].astype(jnp.float32)[None, :], (batch_size, 1))
        return att, dfn

    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    area_valid = valid_mask(tables.num_areas, area_cap)
    if centers.ndim == 3:
        last_idx = jnp.clip(tables.num_areas.astype(jnp.int32) - 1, 0, area_cap - 1)
        b_idx = jnp.arange(batch_size, dtype=jnp.int32)
        att = jnp.where(area_valid[:, 0:1], centers[:, 0, :], jnp.zeros((batch_size, 3), dtype=jnp.float32))
        dfn = jnp.where(
            area_valid[b_idx, last_idx][:, None],
            centers[b_idx, last_idx, :],
            jnp.zeros((batch_size, 3), dtype=jnp.float32),
        )
        return att, dfn

    last_idx_scalar = jnp.clip(tables.num_areas.astype(jnp.int32) - 1, 0, area_cap - 1)
    att_one = jnp.where(area_valid[0], centers[0], jnp.zeros((3,), dtype=jnp.float32))
    dfn_one = jnp.where(area_valid[last_idx_scalar], centers[last_idx_scalar], jnp.zeros((3,), dtype=jnp.float32))
    att = jnp.tile(att_one[None, :], (batch_size, 1))
    dfn = jnp.tile(dfn_one[None, :], (batch_size, 1))
    return att, dfn


def _nearest_area_indices(pos: jax.Array, tables: SimStaticTables) -> jax.Array:
    """Assign each position the nearest valid nav area index (or ``NO_INDEX`` if none)."""
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    area_valid = valid_mask(tables.num_areas, area_cap)
    if centers.ndim == 2:
        diff = pos[:, :, None, :] - centers[None, None, :, :]
        mask = area_valid[None, None, :]
    else:
        diff = pos[:, :, None, :] - centers[:, None, :, :]
        mask = area_valid[:, None, :]
    d2 = jnp.sum(diff * diff, axis=-1)
    masked_d2 = jnp.where(mask, d2, jnp.float32(jnp.inf))
    has_any = jnp.any(mask, axis=-1)
    return jnp.where(has_any, jnp.argmin(masked_d2, axis=-1).astype(jnp.int32), jnp.int32(NO_INDEX))


def _resolve_batch_size(tables: SimStaticTables, batch_size: int | None) -> int:
    """Infer batch size from ``tables`` when not provided explicitly."""
    if batch_size is not None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        return int(batch_size)
    if tables.area_centers.ndim == 3:
        return int(tables.area_centers.shape[0])
    return 1


def _resolve_rules_and_max_ticks(
    rules: ObjectiveRules | None,
    max_ticks: int | None,
) -> tuple[ObjectiveRules, int]:
    """Return concrete ``(ObjectiveRules, max_ticks)`` pair."""
    active_rules = ObjectiveRules() if rules is None else rules
    resolved_max = int(active_rules.round_time_ticks if max_ticks is None else max_ticks)
    if resolved_max < 1:
        raise ValueError(f"max_ticks must be >= 1, got {resolved_max}")
    return active_rules, resolved_max


def sim_reset(
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
) -> tuple[SimState, jax.Array]:
    """Allocate and populate a fresh batched ``SimState`` and initial observation.

    Every leaf array in the returned ``SimState`` is a distinct allocated buffer so
    subsequent calls to ``jax.jit(sim_step, donate_argnums=(1,))`` never alias donations.
    """
    b = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max = _resolve_rules_and_max_ticks(rules, None)
    caps = config.caps
    a = caps.agents

    k_state, k_jitter = jax.random.split(key)
    empty = init_empty_state(k_state, b, caps)

    att_team = active_rules.attacking_team
    def_team = TEAM_INSURGENT if att_team == TEAM_SECURITY else TEAM_SECURITY
    half = a // 2
    idx = jnp.arange(a, dtype=jnp.int32)
    is_att = idx < half
    team_row = jnp.where(is_att, jnp.int8(att_team), jnp.int8(def_team))
    team = jnp.tile(team_row[None, :], (b, 1)).astype(jnp.int8)

    att_spawn, def_spawn = _select_spawn_centers(tables, b)
    base_pos = jnp.where(is_att[None, :, None], att_spawn[:, None, :], def_spawn[:, None, :])
    jitter_xy = jax.random.uniform(
        k_jitter,
        (b, a, 2),
        dtype=jnp.float32,
        minval=-_SPAWN_JITTER_UNITS,
        maxval=_SPAWN_JITTER_UNITS,
    )
    jitter = jnp.concatenate([jitter_xy, jnp.zeros((b, a, 1), dtype=jnp.float32)], axis=-1)
    pos = (base_pos + jitter).astype(jnp.float32)

    target_pos = jnp.where(is_att[None, :, None], def_spawn[:, None, :], att_spawn[:, None, :])
    look_xy = target_pos[..., :2] - pos[..., :2]
    yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(look_xy[..., 1], look_xy[..., 0])))

    area_idx = _nearest_area_indices(pos, tables)
    default_stam = jnp.float32(stamina_max(DEFAULT_LOADOUT_WEIGHT))

    wt = tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    init_clip = wt.clip_size[0].astype(jnp.int16)
    init_spread = wt.spread_hip[0].astype(jnp.float32)

    motor = empty.agents.motor._replace(
        eye_height=jnp.full((b, a), STAND_EYE_HEIGHT, dtype=jnp.float32),
        stamina_max=jnp.full((b, a), default_stam, dtype=jnp.float32),
    )
    weapon = empty.agents.weapon._replace(
        weapon_id=jnp.zeros((b, a), dtype=jnp.int32),
        ammo_in_clip=jnp.full((b, a), init_clip, dtype=jnp.int16),
        ammo_reserve=jnp.full((b, a), jnp.int16(active_rules.resupply_reserve), dtype=jnp.int16),
        ammo_estimate=jnp.full((b, a), init_clip.astype(jnp.float32), dtype=jnp.float32),
        spread=jnp.full((b, a), init_spread, dtype=jnp.float32),
    )
    agents = empty.agents._replace(
        pos=pos,
        yaw=yaw,
        health=jnp.full((b, a), FULL_HEALTH, dtype=jnp.float32),
        alive=jnp.ones((b, a), dtype=jnp.bool_),
        stamina=jnp.full((b, a), default_stam, dtype=jnp.float32),
        area_idx=area_idx,
        team=team,
        active_mask=jnp.ones((b, a), dtype=jnp.bool_),
        motor=motor,
        weapon=weapon,
    )
    objectives = empty.objectives._replace(
        cache_health=jnp.full((b,), active_rules.initial_cache_health, dtype=jnp.float32),
        counter_ticks=jnp.full((b,), active_rules.round_time_ticks, dtype=jnp.int32),
    )
    state = empty._replace(agents=agents, objectives=objectives)
    obs = _build_obs(state, config, max_ticks=resolved_max)
    return state, obs


def _freeze_terminal_lanes[TreeT](was_terminal: jax.Array, prev_tree: TreeT, next_tree: TreeT) -> TreeT:
    """Keep leaves unchanged on lanes that were already terminal before this step."""
    batch_shape = was_terminal.shape

    def _pick(prev_leaf: jax.Array, next_leaf: jax.Array) -> jax.Array:
        mask = was_terminal.reshape(batch_shape + (1,) * (prev_leaf.ndim - 1))
        return jnp.where(mask, prev_leaf, next_leaf)

    return jax.tree.map(_pick, prev_tree, next_tree)


def _outcome_reward(
    *,
    was_terminal: jax.Array,
    next_outcome: jax.Array,
    active_mask: jax.Array,
    team: jax.Array,
    attacking_team: int,
) -> jax.Array:
    """Compute strictly outcome-only sparse terminal reward in ``{-1.0, 0.0, +1.0}``."""
    just_terminated = (~was_terminal) & (next_outcome != OUTCOME_ONGOING)
    att_team = jnp.int8(attacking_team)
    is_att = active_mask & (team == att_team)
    is_def = active_mask & (team != att_team) & (team != TEAM_NONE)
    att_won = just_terminated & (next_outcome == OUTCOME_ATTACK_WIN)
    def_won = just_terminated & (next_outcome == OUTCOME_DEFEND_WIN)
    att_rew = jnp.where(is_att, jnp.float32(1.0), jnp.where(is_def, jnp.float32(-1.0), jnp.float32(0.0)))
    def_rew = jnp.where(is_def, jnp.float32(1.0), jnp.where(is_att, jnp.float32(-1.0), jnp.float32(0.0)))
    return (
        jnp.where(att_won[:, None], att_rew, jnp.float32(0.0)) + jnp.where(def_won[:, None], def_rew, jnp.float32(0.0))
    ).astype(jnp.float32)


def sim_step(
    key: jax.Array,
    state: SimState,
    action: SimAction,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
) -> tuple[SimState, StepOut]:
    """Advance all parallel lanes by one fused tick and return ``(next_state, StepOut)``.

    Executes movement, perception, ballistics, explosives, and objectives in sequence
    without ``while_loop``, ``lax.cond``, 64-bit arithmetic, or host callbacks. Lanes
    whose ``objectives.outcome`` was already non-zero before the step remain frozen.
    """
    active_rules, resolved_max = _resolve_rules_and_max_ticks(rules, max_ticks)
    batch_size = int(state.tick.shape[0])
    k_perc, k_ball, k_expl, k_next = jax.random.split(key, 4)
    next_rng_keys = jax.random.split(k_next, batch_size)

    was_terminal = state.objectives.outcome != OUTCOME_ONGOING
    if state.gear is not None:
        gear_before: GearToggleState | None = state.gear
    elif action.gear_toggles is not None:
        gear_before = init_gear_state(batch_size, config.caps)
    else:
        gear_before = None

    # 1. Kinematic movement and wall-slide collision.
    agents_moved = step_movement(state.agents, action.move, tables, config)

    # 2. Visibility matrix, obscurants, sight memory, and optional SDF ray ring.
    perc_updated = step_perception(
        k_perc,
        agents_moved,
        state.perception,
        state.world,
        tables,
        config,
        tick=state.tick,
        gear=gear_before,
    )

    # 3. Weapon lifecycle and pairwise hit resolution.
    combat_out = step_ballistics(
        k_ball,
        agents_moved,
        perc_updated,
        action.combat,
        tables,
        config,
        attacking_team=active_rules.attacking_team,
    )
    perc_after_combat = perc_updated._replace(
        suppression=jnp.minimum(perc_updated.suppression + combat_out.suppression_added, jnp.float32(MAX_LEVEL)),
    )

    # 4. Ordnance pools, smoke/fire clouds, blasts, flashes, and cache damage.
    # Flash timers were already decremented once by step_perception this tick.
    expl_out = step_explosives(
        k_expl,
        combat_out.agents,
        perc_after_combat,
        state.world,
        action.ordnance,
        tables,
        config,
        decay_timers=False,
        stage_idx=state.objectives.stage,
        attacking_team=active_rules.attacking_team,
    )

    # 5. Checkpoint objectives, respawns, counterattack clock, and round outcome.
    obj_out = step_objectives(
        expl_out.agents,
        state.objectives,
        expl_out.cache_damage,
        tables,
        config,
        active_rules,
    )

    # 5b. Optional ground item pickups and per-episode pickup-order tracking.
    pickup_out: PickupStepOut | None = None
    next_pickups: PickupState | None = state.pickups
    if state.pickups is not None:
        pickup_out = step_pickups(obj_out.agents, state.pickups, action.pickup)
        next_pickups = pickup_out.pickups

    # 5c. Optional weapon light, laser, and NVG toggles (alive agents only).
    next_gear: GearToggleState | None = (
        step_gear_toggles(obj_out.agents, gear_before, action.gear_toggles) if gear_before is not None else None
    )

    # 6. Increment tick, freeze already-terminal lanes, compute outcome-only reward & obs.
    stepped_tick = state.tick + jnp.int32(1)
    reward = _outcome_reward(
        was_terminal=was_terminal,
        next_outcome=obj_out.objectives.outcome,
        active_mask=obj_out.agents.active_mask,
        team=obj_out.agents.team,
        attacking_team=active_rules.attacking_team,
    )
    stepped_return = state.episode_return + reward

    stepped_state = SimState(
        tick=stepped_tick,
        episode_return=stepped_return,
        rng_key=next_rng_keys,
        agents=obj_out.agents,
        perception=expl_out.perception,
        world=expl_out.world,
        objectives=obj_out.objectives,
        controlled_mask=state.controlled_mask,
        pickups=next_pickups,
        gear=next_gear,
    )
    prev_for_freeze = state if (state.gear is not None or gear_before is None) else state._replace(gear=gear_before)
    next_state = _freeze_terminal_lanes(was_terminal, prev_for_freeze, stepped_state)

    terminated = next_state.objectives.outcome != OUTCOME_ONGOING
    truncated = (~terminated) & (next_state.tick >= jnp.int32(resolved_max))
    obs = _build_obs(next_state, config, max_ticks=resolved_max)

    active_lane = ~was_terminal
    info = {
        "outcome": next_state.objectives.outcome,
        "tick": next_state.tick,
        "stage_captured": active_lane & obj_out.stage_captured,
        "kills": jnp.where(active_lane[:, None], combat_out.kills, jnp.int32(0)),
        "deaths": jnp.where(active_lane[:, None], combat_out.deaths, jnp.int32(0)),
        "damage_dealt": jnp.where(active_lane[:, None], combat_out.damage_dealt, jnp.float32(0.0)),
        "blast_damage": jnp.where(active_lane[:, None], expl_out.blast_damage, jnp.float32(0.0)),
        "cache_damage": jnp.where(active_lane, expl_out.cache_damage, jnp.float32(0.0)),
        "episode_return": next_state.episode_return,
    }
    if pickup_out is not None:
        info["pickup_ordered"] = active_lane & pickup_out.pickup_ordered
        info["pickup_completed"] = active_lane & pickup_out.pickup_completed
        info["item_picked_up"] = active_lane[:, None] & pickup_out.picked_up
    step_out = make_step_out(obs=obs, reward=reward, terminated=terminated, truncated=truncated, info=info)
    return next_state, step_out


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
            throw_kind=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.int8, low=0.0, high=6.0)),
            throw_vel=cast(jax.Array, ArraySpec(shape=(num_agents, 3), dtype=jnp.float32)),
            detonate_c4=cast(jax.Array, ArraySpec(shape=(num_agents,), dtype=jnp.bool_)),
        ),
    )


def make_sim_env(
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
) -> tuple[EnvSpec, ResetFn[SimState, jax.Array, SimStaticTables], StepFn[SimState, SimAction, SimStaticTables]]:
    """Build ``(EnvSpec, ResetFn, StepFn)`` conforming to ``mapgen.sim.env_contract``.

    The returned functions accept ``tables: SimStaticTables`` as the environment params
    argument and work directly with ``auto_reset_step``, ``rollout_scan``, and
    ``make_jitted_rollout(..., donate_carry=True)``.
    """
    resolved_batch = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max = _resolve_rules_and_max_ticks(rules, max_ticks)
    num_agents = config.caps.agents

    spec = EnvSpec(
        obs_spec=ArraySpec(shape=(num_agents, obs_dim(config.caps)), dtype=jnp.float32),
        action_spec=_sim_action_spec(num_agents),
        batch_size=resolved_batch,
        num_agents=num_agents,
        max_episode_steps=resolved_max,
        feature_mask_dims=config.caps.feature_mask_dims(),
    )

    def reset_fn(key: PRNGKey, params: SimStaticTables) -> tuple[SimState, jax.Array]:
        return sim_reset(key, params, config, batch_size=resolved_batch, rules=active_rules)

    def step_fn(
        key: PRNGKey,
        state: SimState,
        action: SimAction,
        params: SimStaticTables,
    ) -> tuple[SimState, StepOut]:
        return sim_step(key, state, action, params, config, rules=active_rules, max_ticks=resolved_max)

    return spec, reset_fn, step_fn


__all__ = [
    "BASE_OBS_DIM",
    "DEFAULT_GRENADE_CARRY_LIMITS",
    "PickupStepOut",
    "SimAction",
    "idle_sim_action",
    "make_sim_env",
    "obs_dim",
    "sim_reset",
    "sim_step",
    "step_gear_toggles",
    "step_pickups",
]
