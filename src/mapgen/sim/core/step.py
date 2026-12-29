"""Fused pure-JAX simulator step pipeline and ``env_contract`` adapter.

Composes movement, perception, ballistics, explosives, and checkpoint objectives into a
single branchless step function compatible with ``jax.jit(..., donate_argnums=...)``,
``jax.lax.scan``, and ``mapgen.sim.env_contract``.

This module performs no JAX array allocation at import time and uses strictly
32-bit or narrower numeric dtypes (``float32``, ``int32``, ``int16``, ``int8``, ``bool``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Final, NamedTuple, cast

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.ballistics import (
    PRONE_FLOOR_BLOCK_PITCH_DEG,
    BallisticsTables,
    CombatAction,
    CombatStepOut,
    default_ballistics_tables,
    step_ballistics,
)
from mapgen.sim.core.doors import initial_breakable_hp, step_doors_and_breakables
from mapgen.sim.core.explosives import (
    DEFAULT_THROW_BUSY_SECONDS,
    NUM_ORD_KINDS,
    ORD_FRAG,
    ORD_NONE,
    ExplosivesStepOut,
    OrdnanceAction,
    sample_kit_frag_stock,
    step_explosives,
)
from mapgen.sim.core.extensions import (
    ComposedExtensions,
    DamageEvent,
    DeathEvent,
    ExtensionState,
    PluginExtensionSpec,
    SpawnEvent,
    TickEvent,
    apply_damage_event,
    compose_extensions,
    ensure_extension_state,
    init_extension_state,
    run_on_damage,
    run_on_death,
    run_on_round_start,
    run_on_spawn,
    run_on_tick,
)
from mapgen.sim.core.movement import (
    CRAWL_LOWER_SECONDS,
    DEFAULT_LOADOUT_WEIGHT,
    STAND_EYE_HEIGHT,
    MoveAction,
    idle_move_action,
    step_movement,
    wrap_yaw,
)
from mapgen.sim.core.objectives import (
    DEFAULT_ZONE_RADIUS,
    ObjectiveRules,
    _extract_active_zone,
    _extract_spawn_centers,
    agents_in_objective_zone,
    step_objectives,
)
from mapgen.sim.core.sight import step_perception
from mapgen.sim.core.state import (
    DEFAULT_RAYS,
    NO_INDEX,
    OUTCOME_ATTACK_WIN,
    OUTCOME_DEFEND_WIN,
    OUTCOME_ONGOING,
    OUTCOME_TIMEOUT,
    PICKUP_GRENADE,
    PICKUP_NONE,
    PICKUP_RANGE,
    STANCE_PRONE,
    TEAM_INSURGENT,
    TEAM_NONE,
    TEAM_SECURITY,
    AgentState,
    BucketCaps,
    GearToggleState,
    ObjectiveState,
    PerceptionState,
    PickupState,
    SimConfig,
    SimState,
    SimStaticTables,
    WeaponSubState,
    WorldDynamicState,
    init_empty_state,
    init_gear_state,
    init_spare_mags,
    select_stage_spawn_slots,
    snap_pos_to_floor_z,
    spawn_slot_grid_offsets,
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
from mapgen.sim.jaxsuppression import HOLD_SECONDS, MAX_LEVEL
from mapgen.sim.map import MAX_RANGE
from mapgen.sim.stamina import stamina_max

# Observation layout version; increment whenever observation channel order, width, or semantics change.
OBS_LAYOUT_VERSION: Final[int] = 4
# Fixed count of non-ray scalar features emitted per agent in the flat observation.
BASE_OBS_DIM: Final = 45
# Macro/objective/meta scalar indices unused by Level-0 local combat and directive control:
#   13: team_code
#   36: stage_bc
#   37: cap_bc
#   38: cache_bc
#   39: ctr_bc
#   40: round_time_rem_bc
#   41: ctr_time_rem_bc
#   42: in_capture_zone
#   43: objective_contested
#   44: is_cache_ba
L0_MACRO_OBS_INDICES: Final[tuple[int, ...]] = (13, 36, 37, 38, 39, 40, 41, 42, 43, 44)
# Sparse binary flag scalar indices protected by a 1.0 std floor during obs normalization:
#   11: on_ladder, 30: blind, 31: deaf.
L0_CONSTANT_FLAG_OBS_INDICES: Final[tuple[int, ...]] = (11, 30, 31)
OBS_FLAG_MIN_STD: Final[float] = 1.0
OBS_RAY_CROUCH_MIN_STD: Final[float] = 0.25
# Flat observation indices for normalized frag stock and throw hand-busy timer.
OBS_FRAG_STOCK_IDX: Final = 34
OBS_THROW_BUSY_IDX: Final = 35
# Appended ego-relative tactical and directional hearing feature block widths (placed after the ray ring
# so existing scalar indices and ray-ring start offset remain unchanged).
ENEMY_OBS_DIM: Final = 7
OBJECTIVE_OBS_DIM: Final = 8
HEARING_OBS_DIM: Final = 6
TACTICAL_OBS_DIM: Final = ENEMY_OBS_DIM + OBJECTIVE_OBS_DIM + HEARING_OBS_DIM
# Normalized scalar stat features for each agent's equipped weapon appended after the tactical block.
WEAPON_OBS_DIM: Final = 10
# Visible teammates & team status block appended after the weapon block:
# [own_team_alive_frac, vis_allies_count_norm] + 3 nearest visible teammates * 6 floats.
TEAMMATE_OBS_K: Final = 3
TEAMMATE_OBS_DIM: Final = 2 + TEAMMATE_OBS_K * 6
# Column names corresponding to the normalized weapon features appended by ``_build_weapon_obs``.
WEAPON_OBS_COLUMNS: Final[tuple[str, ...]] = (
    "base_damage",
    "fire_interval",
    "clip_size",
    "reload_time_tactical",
    "reload_time_dry",
    "spread_hip",
    "spread_ads",
    "recoil_pitch_per_shot",
    "falloff_start",
    "falloff_end",
)
# Directional footstep attenuation curve: half volume at 500u, zero at 1500u, speed-independent above threshold.
FOOTSTEP_HALF_DIST: Final = 500.0
FOOTSTEP_MAX_DIST: Final = 1500.0
FOOTSTEP_ATTEN_EXP: Final = math.log(0.5) / math.log(1.0 - FOOTSTEP_HALF_DIST / FOOTSTEP_MAX_DIST)
FOOTSTEP_MIN_SPEED: Final = 10.0
# Directional gunshot attenuation curve (linear falloff to zero at GUNSHOT_MAX_DIST; shorter when suppressed).
GUNSHOT_MAX_DIST: Final = 2800.0
GUNSHOT_SUPPRESSED_SCALE: Final = 0.35
# Vertical error multiplier for Z-weighted 3D nav-area lookup.
_Z_DISTANCE_WEIGHT: Final = 2.0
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
    return BASE_OBS_DIM + caps.rays * 3 + TACTICAL_OBS_DIM + WEAPON_OBS_DIM + TEAMMATE_OBS_DIM


def default_core_obs_min_std(width: int, *, num_rays: int = DEFAULT_RAYS) -> tuple[float, ...]:
    """Return the per-channel observation std floor vector for a unified-core observation layout.

    Protects sparse binary flags (``on_ladder``, ``blind``, ``deaf``) and teammate channels with
    ``1.0`` and ray-crouch channels with ``0.25``, while leaving aiming, movement, and weapon
    channels at ``0.0`` for full precision.
    """
    if width < 0:
        raise ValueError(f"width must be >= 0, got {width}")
    if num_rays < 0:
        raise ValueError(f"num_rays must be >= 0, got {num_rays}")
    floor = [0.0] * width
    for idx in L0_CONSTANT_FLAG_OBS_INDICES:
        if idx < width:
            floor[idx] = OBS_FLAG_MIN_STD
    for ray_i in range(num_rays):
        crouch_idx = BASE_OBS_DIM + ray_i * 3 + 2
        if crouch_idx < width:
            floor[crouch_idx] = OBS_RAY_CROUCH_MIN_STD
    teammate_start = BASE_OBS_DIM + num_rays * 3 + TACTICAL_OBS_DIM + WEAPON_OBS_DIM
    for idx in range(teammate_start, min(teammate_start + TEAMMATE_OBS_DIM, width)):
        floor[idx] = OBS_FLAG_MIN_STD
    return tuple(floor)


def _ego_dir_and_dist(
    diff: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Rotate 3D world offset ``diff[..., 3]`` into ego ``(fwd, right, up, dist, dist_xy)``."""
    dx = diff[..., 0].astype(jnp.float32)
    dy = diff[..., 1].astype(jnp.float32)
    dz = diff[..., 2].astype(jnp.float32)
    dist_xy_sq = dx * dx + dy * dy
    dist_sq = dist_xy_sq + dz * dz
    dist_xy = jnp.sqrt(jnp.maximum(dist_xy_sq, jnp.float32(0.0)))
    dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.float32(0.0)))
    safe_dist = jnp.maximum(dist, jnp.float32(1e-4))
    has_dir = dist > jnp.float32(1e-4)
    ux = jnp.where(has_dir, dx / safe_dist, jnp.float32(0.0))
    uy = jnp.where(has_dir, dy / safe_dist, jnp.float32(0.0))
    uz = jnp.where(has_dir, dz / safe_dist, jnp.float32(0.0))
    dir_fwd = ux * fwd_xy[..., 0] + uy * fwd_xy[..., 1]
    dir_right = ux * right_xy[..., 0] + uy * right_xy[..., 1]
    return dir_fwd, dir_right, uz, dist, dist_xy


def _build_visible_enemy_obs(
    state: SimState,
    *,
    enemy_pair: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, ENEMY_OBS_DIM]`` for the nearest currently visible living enemy.

    Strictly gated by ``perception.sight_matrix`` so occluded enemies emit all zeros.
    Layout: ``[dir_fwd, dir_right, dir_up, dist_norm, yaw_err_norm, pitch_err_norm, stance_norm]``.
    """
    agents = state.agents
    batch_size = int(agents.alive.shape[0])
    vis_enemy = state.perception.sight_matrix & enemy_pair
    diff_aa = agents.pos[:, None, :, :].astype(jnp.float32) - agents.pos[:, :, None, :].astype(jnp.float32)
    dist_sq_aa = jnp.sum(diff_aa * diff_aa, axis=-1)
    masked_d2 = jnp.where(vis_enemy, dist_sq_aa, jnp.float32(jnp.inf))
    has_enemy = jnp.any(vis_enemy, axis=-1)
    nearest_idx = jnp.argmin(masked_d2, axis=-1).astype(jnp.int32)

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    target_pos = agents.pos[b_idx, nearest_idx, :].astype(jnp.float32)
    target_stance = agents.stance[b_idx, nearest_idx].astype(jnp.float32)
    diff = target_pos - agents.pos.astype(jnp.float32)
    dir_fwd, dir_right, dir_up, dist, dist_xy = _ego_dir_and_dist(diff, fwd_xy, right_xy)

    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))
    dist_norm = jnp.clip(dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    target_yaw_deg = jnp.rad2deg(jnp.arctan2(diff[..., 1], diff[..., 0]))
    yaw_err_norm = wrap_yaw(target_yaw_deg - agents.yaw.astype(jnp.float32)) / jnp.float32(180.0)
    target_pitch_deg = jnp.rad2deg(jnp.arctan2(diff[..., 2], jnp.maximum(dist_xy, jnp.float32(1e-4))))
    pitch_err_norm = jnp.clip(
        (target_pitch_deg - agents.pitch.astype(jnp.float32)) / jnp.float32(90.0),
        jnp.float32(-1.0),
        jnp.float32(1.0),
    )
    stance_norm = target_stance / jnp.float32(2.0)

    packed = jnp.stack(
        [dir_fwd, dir_right, dir_up, dist_norm, yaw_err_norm, pitch_err_norm, stance_norm],
        axis=-1,
    ).astype(jnp.float32)
    return jnp.where(has_enemy[..., None], packed, jnp.float32(0.0))


WAYPOINT_REACH_RADIUS: Final[float] = 24.0
WAYPOINT_MAX_Z_DIFF: Final[float] = 96.0
WAYPOINT_MAX_XY_DIST: Final[float] = 600.0
WAYPOINT_SEGMENT_MAX_XY_STEP: Final[float] = 128.0


def _resolve_stage_goal_area(
    tables: SimStaticTables,
    safe_stage: jax.Array,
    safe_obj_xyz: jax.Array,
    batch_size: int,
) -> jax.Array:
    """Resolve ``int32[B]`` nav area index for the active stage objective."""
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    if area_cap == 0:
        return jnp.full((batch_size,), NO_INDEX, dtype=jnp.int32)

    area_valid = valid_mask(tables.num_areas.astype(jnp.int32), area_cap)
    zw = jnp.float32(_Z_DISTANCE_WEIGHT)
    if centers.ndim == 3:
        c_diff = safe_obj_xyz[:, None, :] - centers
        valid_b = area_valid
    else:
        c_diff = safe_obj_xyz[:, None, :] - centers[None, :, :]
        valid_b = jnp.broadcast_to(area_valid[None, :], (batch_size, area_cap))

    c_d2 = c_diff[..., 0] ** 2 + c_diff[..., 1] ** 2 + (zw * c_diff[..., 2]) ** 2
    masked_c_d2 = jnp.where(valid_b, c_d2, jnp.float32(jnp.inf))
    fallback_goal = jnp.where(
        jnp.any(valid_b, axis=-1),
        jnp.argmin(masked_c_d2, axis=-1).astype(jnp.int32),
        jnp.int32(NO_INDEX),
    )
    if tables.objective_area_idx is not None and int(tables.objective_area_idx.shape[-1]) > 0:
        obj_areas = tables.objective_area_idx
        if obj_areas.ndim == 2:
            o_stage = jnp.clip(safe_stage, 0, int(obj_areas.shape[1]) - 1)
            precomputed_goal = obj_areas[jnp.arange(batch_size, dtype=jnp.int32), o_stage].astype(jnp.int32)
        else:
            o_stage = jnp.clip(safe_stage, 0, int(obj_areas.shape[0]) - 1)
            precomputed_goal = obj_areas[o_stage].astype(jnp.int32)
        return jnp.where(
            (precomputed_goal >= 0) & (precomputed_goal < area_cap),
            precomputed_goal,
            fallback_goal,
        ).astype(jnp.int32)
    return fallback_goal


def _waypoint_segment_reach_xy(
    pos: jax.Array,
    prev_pos: jax.Array,
    prev_center: jax.Array,
    d_xy: jax.Array,
) -> jax.Array:
    """Return 2D XY distance from ``prev_center`` to segment ``prev_pos -> pos`` (point-only on teleports)."""
    prev_p = prev_pos.astype(jnp.float32)
    seg_xy = pos[..., :2] - prev_p[..., :2]
    seg_len2 = seg_xy[..., 0] ** 2 + seg_xy[..., 1] ** 2
    seg_dz = jnp.abs(pos[..., 2] - prev_p[..., 2])
    seg_valid = (
        jnp.all(jnp.isfinite(prev_p), axis=-1)
        & (seg_len2 > jnp.float32(1e-6))
        & (seg_len2 <= jnp.float32(WAYPOINT_SEGMENT_MAX_XY_STEP**2))
        & (seg_dz <= jnp.float32(WAYPOINT_MAX_Z_DIFF))
    )
    ap_xy = prev_center[..., :2] - prev_p[..., :2]
    t = jnp.clip(
        (ap_xy[..., 0] * seg_xy[..., 0] + ap_xy[..., 1] * seg_xy[..., 1]) / jnp.maximum(seg_len2, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    closest_xy = prev_p[..., :2] + t[..., None] * seg_xy
    seg_d_xy = jnp.linalg.norm(prev_center[..., :2] - closest_xy, axis=-1)
    return jnp.where(seg_valid, seg_d_xy, d_xy)


def advance_waypoint_area_idx(
    agents: AgentState,
    tables: SimStaticTables | None,
    stage: jax.Array,
    *,
    reset_mask: jax.Array | None = None,
    prev_pos: jax.Array | None = None,
) -> jax.Array:
    """Update per-agent held nav waypoint ``int32[B, A]`` with reach hysteresis.

    Holds the current ``walk_next`` waypoint until the agent (or, when ``prev_pos`` is
    provided for a non-teleport tick, the 2D XY movement segment ``prev_pos -> pos``)
    comes within ``WAYPOINT_REACH_RADIUS`` in XY, changes floor beyond
    ``WAYPOINT_MAX_Z_DIFF``, drifts beyond ``WAYPOINT_MAX_XY_DIST``, or is reset
    (stage change / respawn). Eliminates back-and-forth waypoint oscillation across
    Voronoi area boundaries without reading ``walk_dist`` so live inference and
    training stay identical.
    """
    batch_size, num_agents = agents.alive.shape
    unset = jnp.full((batch_size, num_agents), NO_INDEX, dtype=jnp.int32)
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return unset
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cap = int(tables.walk_next.shape[-1])
    if area_cap == 0 or walk_cap == 0:
        return unset

    zones = tables.objective_zones
    stage_idx = stage.astype(jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[1]) - 1)
        obj_xyz = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :3].astype(jnp.float32)
    else:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[0]) - 1)
        obj_xyz = zones[safe_stage, :3].astype(jnp.float32)

    has_obj = jnp.all(jnp.isfinite(obj_xyz), axis=-1)
    safe_obj_xyz = jnp.where(has_obj[:, None], obj_xyz, jnp.float32(0.0))
    goal_area = _resolve_stage_goal_area(tables, safe_stage, safe_obj_xyz, batch_size)

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    cur_area = agents.area_idx.astype(jnp.int32)
    cur_valid = (cur_area >= 0) & (cur_area < walk_cap)
    goal_valid = (goal_area[:, None] >= 0) & (goal_area[:, None] < walk_cap)
    safe_cur = jnp.clip(cur_area, 0, walk_cap - 1)
    safe_goal = jnp.clip(goal_area[:, None], 0, walk_cap - 1)

    if tables.walk_next.ndim == 3:
        fresh_raw = tables.walk_next[b_idx, safe_cur, safe_goal].astype(jnp.int32)
    else:
        fresh_raw = tables.walk_next[safe_cur, safe_goal].astype(jnp.int32)
    fresh_valid = has_obj[:, None] & cur_valid & goal_valid & (fresh_raw >= 0) & (fresh_raw < area_cap)
    fresh_wp = jnp.where(fresh_valid, fresh_raw, jnp.int32(NO_INDEX))

    prev_wp = agents.waypoint_area_idx.astype(jnp.int32)
    if reset_mask is not None:
        prev_wp = jnp.where(reset_mask.astype(jnp.bool_), jnp.int32(NO_INDEX), prev_wp)
    prev_valid = (prev_wp >= 0) & (prev_wp < area_cap)
    safe_prev = jnp.clip(prev_wp, 0, area_cap - 1)
    prev_center = centers[b_idx, safe_prev, :] if centers.ndim == 3 else centers[safe_prev, :]

    pos = agents.pos.astype(jnp.float32)
    diff = prev_center - pos
    d_xy = jnp.linalg.norm(diff[..., :2], axis=-1)
    dz = jnp.abs(diff[..., 2])
    reach_d_xy = d_xy if prev_pos is None else _waypoint_segment_reach_xy(pos, prev_pos, prev_center, d_xy)
    need_new = (
        (~prev_valid)
        | (reach_d_xy < jnp.float32(WAYPOINT_REACH_RADIUS))
        | (dz > jnp.float32(WAYPOINT_MAX_Z_DIFF))
        | (d_xy > jnp.float32(WAYPOINT_MAX_XY_DIST))
    )
    next_wp = jnp.where(need_new, fresh_wp, prev_wp)
    live = agents.active_mask & agents.alive & has_obj[:, None]
    return jnp.where(live, next_wp, jnp.int32(NO_INDEX)).astype(jnp.int32)


def _next_waypoint_obs(
    agents: AgentState,
    tables: SimStaticTables,
    *,
    safe_stage: jax.Array,
    safe_obj_xyz: jax.Array,
    has_obj: jax.Array,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
    range_denom: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, 4]`` ego-relative direction and distance to next ``walk_next`` waypoint."""
    batch_size, num_agents = agents.alive.shape
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    walk_cap = int(tables.walk_next.shape[-1])
    if area_cap == 0 or walk_cap == 0:
        return jnp.zeros((batch_size, num_agents, 4), dtype=jnp.float32)

    goal_area = _resolve_stage_goal_area(tables, safe_stage, safe_obj_xyz, batch_size)

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    cur_area = agents.area_idx.astype(jnp.int32)
    cur_valid = (cur_area >= 0) & (cur_area < walk_cap)
    goal_valid = (goal_area[:, None] >= 0) & (goal_area[:, None] < walk_cap)
    safe_cur = jnp.clip(cur_area, 0, walk_cap - 1)
    safe_goal = jnp.clip(goal_area[:, None], 0, walk_cap - 1)

    if tables.walk_next.ndim == 3:
        direct_next = tables.walk_next[b_idx, safe_cur, safe_goal].astype(jnp.int32)
    else:
        direct_next = tables.walk_next[safe_cur, safe_goal].astype(jnp.int32)

    held_wp = agents.waypoint_area_idx.astype(jnp.int32)
    held_valid = (held_wp >= 0) & (held_wp < area_cap)
    raw_next = jnp.where(held_valid, held_wp, direct_next)

    next_valid = (raw_next >= 0) & (raw_next < area_cap)
    safe_next = jnp.clip(raw_next, 0, area_cap - 1)
    at_goal = safe_cur == safe_goal
    wp_center = centers[b_idx, safe_next, :] if centers.ndim == 3 else centers[safe_next, :]
    wp_xyz = jnp.where(at_goal[..., None], safe_obj_xyz[:, None, :], wp_center)
    has_wp = has_obj[:, None] & cur_valid & goal_valid & (next_valid | at_goal)

    wp_diff = wp_xyz - agents.pos.astype(jnp.float32)
    wp_fwd, wp_right, wp_up, wp_dist, _ = _ego_dir_and_dist(wp_diff, fwd_xy, right_xy)
    wp_dist_norm = jnp.clip(wp_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    return jnp.where(
        has_wp[..., None],
        jnp.stack([wp_fwd, wp_right, wp_up, wp_dist_norm], axis=-1),
        jnp.float32(0.0),
    ).astype(jnp.float32)


def _build_objective_waypoint_obs(
    state: SimState,
    tables: SimStaticTables | None,
    *,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, OBJECTIVE_OBS_DIM]`` for the active objective and next nav waypoint.

    Layout: ``[obj_fwd, obj_right, obj_up, obj_dist_norm, wp_fwd, wp_right, wp_up, wp_dist_norm]``.
    Safely emits zeros when objective zones or nav tables are absent or disconnected.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return jnp.zeros((batch_size, num_agents, OBJECTIVE_OBS_DIM), dtype=jnp.float32)

    zones = tables.objective_zones
    stage_idx = state.objectives.stage.astype(jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[1]) - 1)
        obj_xyz = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage, :3].astype(jnp.float32)
    else:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[0]) - 1)
        obj_xyz = zones[safe_stage, :3].astype(jnp.float32)

    has_obj = jnp.all(jnp.isfinite(obj_xyz), axis=-1)
    safe_obj_xyz = jnp.where(has_obj[:, None], obj_xyz, jnp.float32(0.0))
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))

    obj_diff = safe_obj_xyz[:, None, :] - agents.pos.astype(jnp.float32)
    obj_fwd, obj_right, obj_up, obj_dist, _ = _ego_dir_and_dist(obj_diff, fwd_xy, right_xy)
    obj_dist_norm = jnp.clip(obj_dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))
    obj_feats = jnp.where(
        has_obj[:, None, None],
        jnp.stack([obj_fwd, obj_right, obj_up, obj_dist_norm], axis=-1),
        jnp.float32(0.0),
    )
    wp_feats = _next_waypoint_obs(
        agents,
        tables,
        safe_stage=safe_stage,
        safe_obj_xyz=safe_obj_xyz,
        has_obj=has_obj,
        fwd_xy=fwd_xy,
        right_xy=right_xy,
        range_denom=range_denom,
    )
    return jnp.concatenate([obj_feats, wp_feats], axis=-1).astype(jnp.float32)


def _build_hearing_obs(
    state: SimState,
    config: SimConfig,
    *,
    fired: jax.Array | None,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, HEARING_OBS_DIM]`` for the loudest enemy gunshot and footstep.

    Layout: ``[shot_fwd, shot_right, shot_intensity, step_fwd, step_right, step_intensity]``.
    Returns all zeros when ``config.enable_sound_perception`` is ``False``, when the listener
    is flash-deafened, or when no enemy sound source is audible.
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    zeros = jnp.zeros((batch_size, num_agents, HEARING_OBS_DIM), dtype=jnp.float32)
    if not config.enable_sound_perception:
        return zeros

    is_enemy_active = (
        (agents.team[:, :, None] != agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & (agents.team[:, None, :] != TEAM_NONE)
        & agents.active_mask[:, None, :]
    )
    hearing_scale = jnp.where(
        state.perception.deaf_ticks > jnp.int16(0),
        jnp.clip(state.perception.deaf_hearing_scale.astype(jnp.float32), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(1.0),
    )
    listener_ok = agents.active_mask & agents.alive & (hearing_scale > jnp.float32(0.0))

    diff_aa = agents.pos[:, None, :, :].astype(jnp.float32) - agents.pos[:, :, None, :].astype(jnp.float32)
    dx = diff_aa[..., 0]
    dy = diff_aa[..., 1]
    dz = diff_aa[..., 2]
    dist_aa = jnp.sqrt(jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(0.0)))
    dist_xy_aa = jnp.sqrt(jnp.maximum(dx * dx + dy * dy, jnp.float32(0.0)))
    safe_xy = jnp.maximum(dist_xy_aa, jnp.float32(1e-4))
    has_xy = dist_xy_aa > jnp.float32(1e-4)
    ux_aa = jnp.where(has_xy, dx / safe_xy, jnp.float32(0.0))
    uy_aa = jnp.where(has_xy, dy / safe_xy, jnp.float32(0.0))
    dir_fwd_aa = ux_aa * fwd_xy[:, :, None, 0] + uy_aa * fwd_xy[:, :, None, 1]
    dir_right_aa = ux_aa * right_xy[:, :, None, 0] + uy_aa * right_xy[:, :, None, 1]

    # Gunshots: agents that discharged this tick or remain within their post-shot cooldown window.
    recent_fire = agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0)
    if fired is not None:
        fired_mask = jnp.asarray(fired, dtype=jnp.bool_)
        src_shooting = fired_mask | (agents.alive & recent_fire)
    else:
        src_shooting = agents.alive & recent_fire
    shot_max_per_src = jnp.where(
        agents.weapon.suppressed_weapon,
        jnp.float32(GUNSHOT_MAX_DIST * GUNSHOT_SUPPRESSED_SCALE),
        jnp.float32(GUNSHOT_MAX_DIST),
    )
    shot_raw = jnp.clip(
        jnp.float32(1.0)
        - dist_aa / jnp.maximum(shot_max_per_src[:, None, :] * hearing_scale[:, :, None], jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    shot_valid = is_enemy_active & src_shooting[:, None, :] & listener_ok[:, :, None]
    shot_intensity_aa = jnp.where(shot_valid, shot_raw, jnp.float32(0.0))
    loudest_shot = jnp.argmax(shot_intensity_aa, axis=-1).astype(jnp.int32)
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    a_idx = jnp.arange(num_agents, dtype=jnp.int32)[None, :]
    shot_int = shot_intensity_aa[b_idx, a_idx, loudest_shot]
    has_shot = shot_int > jnp.float32(0.0)
    shot_fwd = jnp.where(has_shot, dir_fwd_aa[b_idx, a_idx, loudest_shot], jnp.float32(0.0))
    shot_right = jnp.where(has_shot, dir_right_aa[b_idx, a_idx, loudest_shot], jnp.float32(0.0))

    # Footsteps: living grounded moving enemies, half volume at 500u and zero at 1500u.
    vel_xy = agents.vel[..., :2].astype(jnp.float32)
    horiz_speed = jnp.sqrt(jnp.maximum(jnp.sum(vel_xy * vel_xy, axis=-1), jnp.float32(0.0)))
    src_stepping = agents.alive & agents.on_ground & (horiz_speed > jnp.float32(FOOTSTEP_MIN_SPEED))
    eff_step_max = jnp.float32(FOOTSTEP_MAX_DIST) * hearing_scale[:, :, None]
    step_lin = jnp.clip(
        jnp.float32(1.0) - dist_aa / jnp.maximum(eff_step_max, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    step_raw = jnp.where(
        dist_aa < eff_step_max,
        jnp.power(jnp.maximum(step_lin, jnp.float32(1e-6)), jnp.float32(FOOTSTEP_ATTEN_EXP)),
        jnp.float32(0.0),
    )
    step_valid = is_enemy_active & src_stepping[:, None, :] & listener_ok[:, :, None]
    step_intensity_aa = jnp.where(step_valid, step_raw, jnp.float32(0.0))
    loudest_step = jnp.argmax(step_intensity_aa, axis=-1).astype(jnp.int32)
    step_int = step_intensity_aa[b_idx, a_idx, loudest_step]
    has_step = step_int > jnp.float32(0.0)
    step_fwd = jnp.where(has_step, dir_fwd_aa[b_idx, a_idx, loudest_step], jnp.float32(0.0))
    step_right = jnp.where(has_step, dir_right_aa[b_idx, a_idx, loudest_step], jnp.float32(0.0))

    return jnp.stack(
        [shot_fwd, shot_right, shot_int, step_fwd, step_right, step_int],
        axis=-1,
    ).astype(jnp.float32)


def _build_weapon_obs(
    state: SimState,
    tables: SimStaticTables | None,
) -> jax.Array:
    """Build ``float32[B, A, WEAPON_OBS_DIM]`` normalized stat features for each agent's equipped weapon.

    Layout: ``[base_damage/100, fire_interval, clip_size/100, reload_tactical/5, reload_dry/5,
    spread_hip*10, spread_ads*100, recoil_pitch/5, falloff_start/2500, falloff_end/5000]``.
    Agents with ``weapon_id < 0`` emit zeros.
    """
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    raw_wid = state.agents.weapon.weapon_id.astype(jnp.int32)
    has_weapon = raw_wid >= 0
    wid = jnp.clip(raw_wid, 0, max(0, num_weapons - 1))
    feats = jnp.stack(
        [
            wt.base_damage[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.fire_interval[wid].astype(jnp.float32),
            wt.clip_size[wid].astype(jnp.float32) / jnp.float32(100.0),
            wt.reload_time_tactical[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.reload_time_dry[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.spread_hip[wid].astype(jnp.float32) * jnp.float32(10.0),
            wt.spread_ads[wid].astype(jnp.float32) * jnp.float32(100.0),
            wt.recoil_pitch_per_shot[wid].astype(jnp.float32) / jnp.float32(5.0),
            wt.falloff_start[wid].astype(jnp.float32) / jnp.float32(2500.0),
            wt.falloff_end[wid].astype(jnp.float32) / jnp.float32(5000.0),
        ],
        axis=-1,
    ).astype(jnp.float32)
    return jnp.where(has_weapon[..., None], feats, jnp.float32(0.0))


def _build_teammate_obs(
    state: SimState,
    *,
    fwd_xy: jax.Array,
    right_xy: jax.Array,
) -> jax.Array:
    """Build ``float32[B, A, TEAMMATE_OBS_DIM]`` team status and nearest-3 visible teammates.

    Layout: ``[own_team_alive_frac, vis_allies_count_norm]`` followed by ``TEAMMATE_OBS_K``
    slots sorted nearest-first by 3D distance, each with
    ``[present, dir_fwd, dir_right, dir_up, dist_norm, stance_norm]`` (zeros when unfilled).
    """
    agents = state.agents
    batch_size, num_agents = agents.alive.shape

    same_team = (
        (agents.team[:, :, None] == agents.team[:, None, :])
        & (agents.team[:, :, None] != TEAM_NONE)
        & agents.active_mask[:, None, :]
    )
    own_team_total = jnp.sum(same_team.astype(jnp.float32), axis=-1)
    own_team_alive = jnp.sum((same_team & agents.alive[:, None, :]).astype(jnp.float32), axis=-1)
    own_team_alive_frac = jnp.clip(
        own_team_alive / jnp.maximum(own_team_total, jnp.float32(1.0)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )

    not_self = ~jnp.eye(num_agents, dtype=jnp.bool_)[None, :, :]
    ally_pair = same_team & not_self & agents.alive[:, None, :]
    vis_ally = state.perception.sight_matrix & ally_pair
    vis_allies = jnp.sum(vis_ally.astype(jnp.float32), axis=-1)
    vis_allies_count_norm = jnp.clip(vis_allies / jnp.float32(16.0), jnp.float32(0.0), jnp.float32(1.0))

    diff_aa = agents.pos[:, None, :, :].astype(jnp.float32) - agents.pos[:, :, None, :].astype(jnp.float32)
    dist_sq_aa = jnp.sum(diff_aa * diff_aa, axis=-1)
    masked_d2 = jnp.where(vis_ally, dist_sq_aa, jnp.float32(jnp.inf))
    order = jnp.argsort(masked_d2, axis=-1).astype(jnp.int32)

    k_take = min(TEAMMATE_OBS_K, num_agents)
    top_idx = order[..., :k_take]
    present = jnp.take_along_axis(vis_ally, top_idx, axis=-1)

    pos_bc = jnp.broadcast_to(agents.pos[:, None, :, :].astype(jnp.float32), (batch_size, num_agents, num_agents, 3))
    target_pos = jnp.take_along_axis(pos_bc, top_idx[..., None], axis=2)
    rel_diff = target_pos - agents.pos[:, :, None, :].astype(jnp.float32)
    dir_fwd, dir_right, dir_up, dist, _ = _ego_dir_and_dist(rel_diff, fwd_xy[:, :, None, :], right_xy[:, :, None, :])
    range_denom = jnp.float32(max(float(MAX_RANGE), 1.0))
    dist_norm = jnp.clip(dist / range_denom, jnp.float32(0.0), jnp.float32(1.0))

    stance_bc = jnp.broadcast_to(agents.stance[:, None, :].astype(jnp.float32), (batch_size, num_agents, num_agents))
    target_stance = jnp.take_along_axis(stance_bc, top_idx, axis=2)
    stance_norm = target_stance / jnp.float32(2.0)

    slot_feats = jnp.stack(
        [present.astype(jnp.float32), dir_fwd, dir_right, dir_up, dist_norm, stance_norm],
        axis=-1,
    ).astype(jnp.float32)
    slot_feats = jnp.where(present[..., None], slot_feats, jnp.float32(0.0))
    if k_take < TEAMMATE_OBS_K:
        slot_feats = jnp.pad(slot_feats, [(0, 0), (0, 0), (0, TEAMMATE_OBS_K - k_take), (0, 0)])
    slot_flat = slot_feats.reshape((batch_size, num_agents, TEAMMATE_OBS_K * 6))
    return jnp.concatenate(
        [own_team_alive_frac[..., None], vis_allies_count_norm[..., None], slot_flat],
        axis=-1,
    ).astype(jnp.float32)


def _objective_zone_obs_flags(
    state: SimState,
    tables: SimStaticTables | None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(in_capture_zone[B, A], objective_contested[B, A], is_cache[B, A])`` boolean masks."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape
    false_ba = jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
    if tables is None or tables.objective_zones is None or int(tables.objective_zones.shape[-2]) == 0:
        return false_ba, false_ba, false_ba

    zones = tables.objective_zones
    stage_idx = state.objectives.stage.astype(jnp.int32)
    if zones.ndim == 3:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[1]) - 1)
        row = zones[jnp.arange(batch_size, dtype=jnp.int32), safe_stage]
    else:
        safe_stage = jnp.clip(stage_idx, 0, int(zones.shape[0]) - 1)
        row = zones[safe_stage]

    cols = int(row.shape[-1])
    zone_center = row[:, :3].astype(jnp.float32)
    has_obj = jnp.all(jnp.isfinite(zone_center), axis=-1)
    zone_radius = (
        row[:, 3].astype(jnp.float32) if cols >= 4 else jnp.full((batch_size,), DEFAULT_ZONE_RADIUS, dtype=jnp.float32)
    )
    is_cache_b = (row[:, 4] > jnp.float32(0.5)) & has_obj if cols >= 5 else jnp.zeros((batch_size,), dtype=jnp.bool_)

    in_zone = agents_in_objective_zone(
        agents,
        stage_idx,
        tables,
        zone_center=zone_center,
        zone_radius=zone_radius,
        has_obj=has_obj,
    )

    sec_in = jnp.sum(
        (agents.active_mask & agents.alive & (agents.team == TEAM_SECURITY) & in_zone).astype(jnp.int32),
        axis=1,
    )
    ins_in = jnp.sum(
        (agents.active_mask & agents.alive & (agents.team == TEAM_INSURGENT) & in_zone).astype(jnp.int32),
        axis=1,
    )
    contested_b = has_obj & (~is_cache_b) & (sec_in > 0) & (ins_in > 0)
    contested_ba = jnp.broadcast_to(contested_b[:, None], (batch_size, num_agents))
    is_cache_ba = jnp.broadcast_to(is_cache_b[:, None], (batch_size, num_agents))
    return in_zone, contested_ba, is_cache_ba


def _weapon_posture_obs_features(
    state: SimState,
    tables: SimStaticTables | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Return weapon slot, reload, readiness, posture-lowering, and light scalar features."""
    agents = state.agents
    batch_size, num_agents = agents.alive.shape

    has_other_slot = agents.weapon.other_slot_weapon_id >= jnp.int32(0)
    other_slot_ammo_norm = jnp.where(
        has_other_slot,
        agents.weapon.other_slot_clip.astype(jnp.float32) / jnp.float32(30.0),
        jnp.float32(0.0),
    )
    is_reloading = agents.weapon.reload_kind > jnp.int8(0)
    reload_elapsed_norm = jnp.where(
        is_reloading,
        jnp.clip(
            agents.weapon.reload_elapsed.astype(jnp.float32) / jnp.float32(10.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
        jnp.float32(0.0),
    )
    weapon_ready_norm = jnp.where(
        is_reloading,
        jnp.float32(0.0),
        jnp.clip(
            jnp.maximum(agents.weapon.draw_timer.astype(jnp.float32), agents.weapon.fire_cooldown.astype(jnp.float32))
            / jnp.float32(3.0),
            jnp.float32(0.0),
            jnp.float32(1.0),
        ),
    )

    is_crawling = (agents.stance == STANCE_PRONE) & (
        (agents.motor.crawl_time >= jnp.float32(CRAWL_LOWER_SECONDS))
        | (agents.motor.weapon_ready_timer > jnp.float32(0.0))
    )
    prone_floor_blocked = (agents.stance == STANCE_PRONE) & (
        agents.pitch.astype(jnp.float32) < jnp.float32(PRONE_FLOOR_BLOCK_PITCH_DEG)
    )
    gun_lowered = (
        (agents.motor.weapon_ready_timer > jnp.float32(0.0))
        | (agents.weapon.draw_timer > jnp.float32(0.0))
        | agents.motor.wall_blocked
        | agents.on_ladder
        | (agents.motor.sprint_time > jnp.float32(0.0))
        | (~agents.on_ground)
        | is_crawling
        | prone_floor_blocked
    )
    wt = (
        tables.weapon_tables
        if (tables is not None and isinstance(tables.weapon_tables, BallisticsTables))
        else default_ballistics_tables()
    )
    num_weapons = int(wt.clip_size.shape[0])
    wid = jnp.clip(agents.weapon.weapon_id.astype(jnp.int32), 0, max(0, num_weapons - 1))
    allow_crawl = (
        jnp.zeros_like(wid, dtype=jnp.bool_)
        if wt.can_reload_crawl is None
        else wt.can_reload_crawl[wid].astype(jnp.bool_)
    )
    crawl_blocks_reload = is_crawling & (~allow_crawl)

    if state.gear is not None:
        has_light = state.gear.has_light.astype(jnp.float32)
        light_on = state.gear.light_on.astype(jnp.float32)
    else:
        has_light = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)
        light_on = jnp.zeros((batch_size, num_agents), dtype=jnp.float32)

    return (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        light_on,
    )


def build_obs(
    state: SimState,
    config: SimConfig,
    *,
    max_ticks: int,
    tables: SimStaticTables | None = None,
    fired: jax.Array | None = None,
) -> jax.Array:
    """Build a finite ``float32[B, A, obs_dim]`` observation array with fresh buffers."""
    del max_ticks
    agents = state.agents
    perc = state.perception
    obj = state.objectives
    batch_size, num_agents = agents.alive.shape

    yaw_rad = jnp.deg2rad(agents.yaw.astype(jnp.float32))
    sin_yaw = jnp.sin(yaw_rad)
    cos_yaw = jnp.cos(yaw_rad)
    fwd_xy = jnp.stack([cos_yaw, sin_yaw], axis=-1)
    right_xy = jnp.stack([sin_yaw, -cos_yaw], axis=-1)

    vel_xy = agents.vel[..., :2].astype(jnp.float32)
    vel_fwd = jnp.clip(jnp.sum(vel_xy * fwd_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_right = jnp.clip(jnp.sum(vel_xy * right_xy, axis=-1) / jnp.float32(300.0), jnp.float32(-1.0), jnp.float32(1.0))
    vel_up = jnp.clip(agents.vel[..., 2].astype(jnp.float32) / jnp.float32(300.0), jnp.float32(-2.0), jnp.float32(2.0))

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
    vis_enemies_count_norm = jnp.clip(vis_enemies / jnp.float32(16.0), jnp.float32(0.0), jnp.float32(1.0))

    (
        has_other_slot,
        other_slot_ammo_norm,
        is_reloading,
        reload_elapsed_norm,
        weapon_ready_norm,
        gun_lowered,
        crawl_blocks_reload,
        has_light,
        light_on,
    ) = _weapon_posture_obs_features(state, tables)

    in_capture_zone, objective_contested, is_cache_ba = _objective_zone_obs_flags(state, tables)

    stage_bc = jnp.broadcast_to(obj.stage.astype(jnp.float32)[:, None], (batch_size, num_agents))
    cap_bc = jnp.broadcast_to(obj.capture_progress[:, None], (batch_size, num_agents))
    cache_bc = jnp.where(
        is_cache_ba,
        jnp.broadcast_to((obj.cache_health / jnp.float32(FULL_HEALTH))[:, None], (batch_size, num_agents)),
        jnp.float32(0.0),
    )
    ctr_bc = jnp.broadcast_to(obj.counterattack.astype(jnp.float32)[:, None], (batch_size, num_agents))
    clock_sec = obj.counter_ticks.astype(jnp.float32) * jnp.float32(config.dt)
    round_time_rem = jnp.where(
        ~obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(900.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    ctr_time_rem = jnp.where(
        obj.counterattack,
        jnp.clip(clock_sec / jnp.float32(120.0), jnp.float32(0.0), jnp.float32(1.0)),
        jnp.float32(0.0),
    )
    round_time_rem_bc = jnp.broadcast_to(round_time_rem[:, None], (batch_size, num_agents))
    ctr_time_rem_bc = jnp.broadcast_to(ctr_time_rem[:, None], (batch_size, num_agents))

    scalars = jnp.stack(
        [
            vel_fwd,
            vel_right,
            vel_up,
            sin_yaw,
            cos_yaw,
            agents.pitch / jnp.float32(90.0),
            agents.stance.astype(jnp.float32) / jnp.float32(2.0),
            agents.health / jnp.float32(FULL_HEALTH),
            agents.alive.astype(jnp.float32),
            agents.stamina / stam_denom,
            agents.on_ground.astype(jnp.float32),
            agents.on_ladder.astype(jnp.float32),
            (agents.motor.stance_timer > jnp.float32(0.0)).astype(jnp.float32),
            team_code,
            agents.active_mask.astype(jnp.float32),
            agents.motor.lean,
            agents.motor.crouch_frac,
            agents.weapon.sights_up,
            agents.weapon.ammo_in_clip.astype(jnp.float32) / jnp.float32(30.0),
            agents.weapon.ammo_reserve.astype(jnp.float32) / jnp.float32(120.0),
            (agents.weapon.slot > jnp.int8(0)).astype(jnp.float32),
            has_other_slot.astype(jnp.float32),
            other_slot_ammo_norm,
            is_reloading.astype(jnp.float32),
            reload_elapsed_norm,
            weapon_ready_norm,
            gun_lowered.astype(jnp.float32),
            crawl_blocks_reload.astype(jnp.float32),
            has_light,
            light_on,
            (perc.blind_ticks > 0).astype(jnp.float32),
            (perc.deaf_ticks > 0).astype(jnp.float32),
            perc.suppression / jnp.float32(MAX_LEVEL),
            vis_enemies_count_norm,
            jnp.clip(
                agents.frag_stock.astype(jnp.float32) / jnp.float32(max(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG], 1)),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
            jnp.clip(
                agents.throw_busy_timer.astype(jnp.float32) / jnp.float32(DEFAULT_THROW_BUSY_SECONDS),
                jnp.float32(0.0),
                jnp.float32(1.0),
            ),
            stage_bc,
            cap_bc,
            cache_bc,
            ctr_bc,
            round_time_rem_bc,
            ctr_time_rem_bc,
            in_capture_zone.astype(jnp.float32),
            objective_contested.astype(jnp.float32),
            is_cache_ba.astype(jnp.float32),
        ],
        axis=-1,
    ).astype(jnp.float32)

    parts = [scalars]
    if config.caps.rays > 0:
        rays_flat = perc.ray_ring.reshape(batch_size, num_agents, config.caps.rays * 3).astype(jnp.float32)
        parts.append(rays_flat)

    parts.append(_build_visible_enemy_obs(state, enemy_pair=enemy_pair, fwd_xy=fwd_xy, right_xy=right_xy))
    parts.append(_build_objective_waypoint_obs(state, tables, fwd_xy=fwd_xy, right_xy=right_xy))
    parts.append(_build_hearing_obs(state, config, fired=fired, fwd_xy=fwd_xy, right_xy=right_xy))
    parts.append(_build_weapon_obs(state, tables))
    parts.append(_build_teammate_obs(state, fwd_xy=fwd_xy, right_xy=right_xy))

    obs = jnp.concatenate(parts, axis=-1)
    obs = jnp.where(agents.active_mask[..., None], obs, jnp.float32(0.0))
    return jnp.nan_to_num(obs, nan=0.0, posinf=0.0, neginf=0.0).astype(jnp.float32)


_build_obs = build_obs


def mask_obs_indices(obs: jax.Array, indices: Sequence[int]) -> jax.Array:
    """Zero the specified scalar observation channel indices on the last axis.

    Returns ``obs`` unchanged when ``indices`` is empty. Works on ``[..., obs_dim]``
    arrays of any leading batch or agent shape while keeping ``obs_dim`` unchanged.
    """
    if not indices:
        return obs
    idx = jnp.asarray(indices, dtype=jnp.int32)
    return obs.at[..., idx].set(jnp.float32(0.0))


def mask_l0_macro_obs(obs: jax.Array) -> jax.Array:
    """Zero macro/objective/meta scalar channels unused by Level-0 local combat and directives.

    Works on ``[..., obs_dim]`` arrays of any leading batch or agent shape while keeping
    ``obs_dim`` unchanged across all hierarchy levels.
    """
    return mask_obs_indices(obs, L0_MACRO_OBS_INDICES)


def obs_zero_mask_from_meta(meta: Mapping[str, Any]) -> tuple[int, ...]:
    """Extract ``obs_zero_mask`` channel indices from checkpoint ``meta`` or ``meta['extra_meta']``.

    Returns ``()`` when absent or empty so older checkpoints are never masked retroactively.
    """
    raw = meta.get("obs_zero_mask")
    if raw is None:
        extra = meta.get("extra_meta")
        if isinstance(extra, Mapping):
            raw = extra.get("obs_zero_mask")
    if not isinstance(raw, list | tuple) or not raw:
        return ()
    return tuple(int(i) for i in raw)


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


def _init_agent_weapons(
    empty_weapon: WeaponSubState,
    k_state: jax.Array,
    tables: SimStaticTables,
    *,
    batch_size: int,
    num_agents: int,
    resupply_reserve: int,
) -> WeaponSubState:
    """Assign distinct initial weapons per lane when multiple weapons exist in ``tables``."""
    wt = tables.weapon_tables if isinstance(tables.weapon_tables, BallisticsTables) else default_ballistics_tables()
    num_weapons = int(wt.clip_size.shape[0])
    if num_weapons > 1:
        k_weapon = jax.random.fold_in(k_state, 1)
        offsets = jax.random.randint(k_weapon, (batch_size, 1), minval=0, maxval=num_weapons, dtype=jnp.int32)
        idx = jnp.arange(num_agents, dtype=jnp.int32)
        weapon_id = ((offsets + idx[None, :]) % num_weapons).astype(jnp.int32)
    else:
        weapon_id = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
    init_clip = wt.clip_size[weapon_id].astype(jnp.int16)
    init_spread = wt.spread_hip[weapon_id].astype(jnp.float32)
    raw_reserve = jnp.full((batch_size, num_agents), jnp.int16(resupply_reserve), dtype=jnp.int16)
    is_single_round = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        if wt.single_round is None
        else wt.single_round[weapon_id].astype(jnp.bool_)
    )
    init_spares = jnp.where(
        is_single_round[..., None],
        jnp.zeros((batch_size, num_agents, empty_weapon.spare_mags.shape[-1]), dtype=jnp.int16),
        init_spare_mags(raw_reserve, init_clip, max_mags=empty_weapon.spare_mags.shape[-1]),
    )
    init_reserve = jnp.where(
        is_single_round,
        raw_reserve,
        jnp.sum(init_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
    )
    k_sec_has = jax.random.fold_in(k_state, 2)
    has_secondary = jax.random.uniform(k_sec_has, (batch_size, num_agents), dtype=jnp.float32) < jnp.float32(0.75)
    if wt.secondary_weapon_ids is not None and int(wt.secondary_weapon_ids.shape[0]) > 0:
        sec_pool = wt.secondary_weapon_ids.astype(jnp.int32)
        num_sec = int(sec_pool.shape[0])
        k_sec_wid = jax.random.fold_in(k_state, 3)
        pick = jax.random.randint(k_sec_wid, (batch_size, num_agents), minval=0, maxval=num_sec, dtype=jnp.int32)
        sec_wid = sec_pool[pick]
        if num_sec > 1:
            alt_wid = sec_pool[(pick + jnp.int32(1)) % jnp.int32(num_sec)]
            sec_wid = jnp.where(sec_wid == weapon_id, alt_wid, sec_wid)
        else:
            has_secondary = has_secondary & (sec_wid != weapon_id)
    elif num_weapons > 1:
        k_sec_wid = jax.random.fold_in(k_state, 3)
        sec_offset = jax.random.randint(
            k_sec_wid, (batch_size, num_agents), minval=1, maxval=num_weapons, dtype=jnp.int32
        )
        sec_wid = ((weapon_id + sec_offset) % jnp.int32(num_weapons)).astype(jnp.int32)
    else:
        sec_wid = jnp.zeros((batch_size, num_agents), dtype=jnp.int32)
    other_slot_weapon_id = jnp.where(has_secondary, sec_wid, jnp.int32(NO_INDEX))
    sec_clip_cap = wt.clip_size[sec_wid].astype(jnp.int16)
    other_slot_clip = jnp.where(has_secondary, sec_clip_cap, jnp.int16(0))
    sec_raw_reserve = (sec_clip_cap.astype(jnp.int32) * jnp.int32(2)).astype(jnp.int16)
    sec_is_single_round = (
        jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)
        if wt.single_round is None
        else wt.single_round[sec_wid].astype(jnp.bool_)
    )
    sec_spares = jnp.where(
        (has_secondary & ~sec_is_single_round)[..., None],
        init_spare_mags(sec_raw_reserve, sec_clip_cap, max_mags=empty_weapon.spare_mags.shape[-1]),
        jnp.zeros((batch_size, num_agents, empty_weapon.spare_mags.shape[-1]), dtype=jnp.int16),
    )
    other_slot_reserve = jnp.where(
        has_secondary,
        jnp.where(
            sec_is_single_round,
            sec_raw_reserve,
            jnp.sum(sec_spares.astype(jnp.int32), axis=-1).astype(jnp.int16),
        ),
        jnp.int16(0),
    )
    return empty_weapon._replace(
        weapon_id=weapon_id,
        ammo_in_clip=init_clip,
        ammo_reserve=init_reserve,
        spare_mags=init_spares,
        ammo_estimate=init_clip.astype(jnp.float32),
        other_slot_weapon_id=other_slot_weapon_id,
        other_slot_clip=other_slot_clip,
        other_slot_reserve=other_slot_reserve,
        other_slot_spare_mags=sec_spares,
        spread=init_spread,
    )


def _initial_spawn_positions(
    tables: SimStaticTables,
    *,
    batch_size: int,
    num_agents: int,
    half: int,
    idx: jax.Array,
    is_att: jax.Array,
    att_spawn: jax.Array,
    def_spawn: jax.Array,
) -> jax.Array:
    """Resolve non-overlapping, floor-snapped initial agent positions ``float32[B, A, 3]``."""
    is_att_b = jnp.broadcast_to(is_att[None, :], (batch_size, num_agents))
    slot_pos = select_stage_spawn_slots(tables, jnp.zeros((batch_size,), dtype=jnp.int32), is_att_b)
    if slot_pos is not None:
        return snap_pos_to_floor_z(slot_pos, tables)
    base_pos = jnp.where(is_att[None, :, None], att_spawn[:, None, :], def_spawn[:, None, :])
    max_team = max(1, half, num_agents - half)
    grid_xy = spawn_slot_grid_offsets(max_team)
    team_slot = jnp.clip(jnp.where(is_att, idx, idx - half), 0, max_team - 1)
    slot_xy = grid_xy[team_slot]
    slot_xyz = jnp.concatenate([slot_xy, jnp.zeros((num_agents, 1), dtype=jnp.float32)], axis=-1)
    return snap_pos_to_floor_z((base_pos + slot_xyz[None, :, :]).astype(jnp.float32), tables)


def sim_reset(
    key: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    batch_size: int | None = None,
    rules: ObjectiveRules | None = None,
    extensions: tuple[PluginExtensionSpec, ...] = (),
) -> tuple[SimState, jax.Array]:
    """Allocate and populate a fresh batched ``SimState`` and initial observation.

    Every leaf array in the returned ``SimState`` is a distinct allocated buffer so
    subsequent calls to ``jax.jit(sim_step, donate_argnums=(1,))`` never alias donations.
    When ``extensions`` is empty, ``SimState.ext_state`` remains ``None`` with zero
    extra arrays, RNG splits, or operations.
    """
    b = _resolve_batch_size(tables, batch_size)
    active_rules, resolved_max = _resolve_rules_and_max_ticks(rules, None)
    caps = config.caps
    a = caps.agents

    k_state, _k_spawn, k_kit, k_perc = jax.random.split(key, 4)
    empty = init_empty_state(k_state, b, caps)

    att_team = active_rules.attacking_team
    def_team = TEAM_INSURGENT if att_team == TEAM_SECURITY else TEAM_SECURITY
    half = a // 2
    idx = jnp.arange(a, dtype=jnp.int32)
    is_att = idx < half
    team_row = jnp.where(is_att, jnp.int8(att_team), jnp.int8(def_team))
    team = jnp.tile(team_row[None, :], (b, 1)).astype(jnp.int8)

    att_spawn, def_spawn = _select_spawn_centers(tables, b)
    pos = _initial_spawn_positions(
        tables,
        batch_size=b,
        num_agents=a,
        half=half,
        idx=idx,
        is_att=is_att,
        att_spawn=att_spawn,
        def_spawn=def_spawn,
    )

    target_pos = jnp.where(is_att[None, :, None], def_spawn[:, None, :], att_spawn[:, None, :])
    look_xy = target_pos[..., :2] - pos[..., :2]
    yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(look_xy[..., 1], look_xy[..., 0])))

    area_idx = _nearest_area_indices(pos, tables)
    default_stam = jnp.float32(stamina_max(DEFAULT_LOADOUT_WEIGHT))

    motor = empty.agents.motor._replace(
        eye_height=jnp.full((b, a), STAND_EYE_HEIGHT, dtype=jnp.float32),
        stamina_max=jnp.full((b, a), default_stam, dtype=jnp.float32),
    )
    weapon = _init_agent_weapons(
        empty.agents.weapon,
        k_state,
        tables,
        batch_size=b,
        num_agents=a,
        resupply_reserve=active_rules.resupply_reserve,
    )
    frag_stock = sample_kit_frag_stock(k_kit, team, tables, attacking_team=active_rules.attacking_team)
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
        frag_stock=frag_stock,
    )
    objectives = empty.objectives._replace(
        cache_health=jnp.full((b,), active_rules.initial_cache_health, dtype=jnp.float32),
        counter_ticks=jnp.full((b,), active_rules.round_time_ticks, dtype=jnp.int32),
    )
    world = (
        empty.world
        if tables.breakable_bounds is None
        else empty.world._replace(breakable_hp=initial_breakable_hp(tables, b, caps.breakables))
    )
    if config.enable_gear_toggles:
        k_gear = jax.random.fold_in(k_state, 4)
        has_light = jax.random.uniform(k_gear, (b, a), dtype=jnp.float32) < jnp.float32(0.5)
        gear: GearToggleState | None = init_gear_state(b, caps, has_light=has_light, has_laser=False, has_nvg=False)
    else:
        gear = None
    state = empty._replace(agents=agents, world=world, objectives=objectives, gear=gear)
    if extensions:
        composed_ext = compose_extensions(extensions)
        k_ext_init, k_ext_round, k_ext_spawn = jax.random.split(jax.random.split(k_state, 2)[1], 3)
        ext_state = init_extension_state(composed_ext, k_ext_init, b, config=config, tables=tables)
        if composed_ext.has_on_round_start:
            state, ext_state = run_on_round_start(
                composed_ext, k_ext_round, state, ext_state, tables=tables, config=config
            )
        if composed_ext.has_on_spawn:
            spawn_ev = SpawnEvent(
                spawned=state.agents.active_mask & state.agents.alive,
                is_round_start=jnp.ones((b,), dtype=jnp.bool_),
                stage=state.objectives.stage,
                counterattack=state.objectives.counterattack,
            )
            state, ext_state = run_on_spawn(
                composed_ext, k_ext_spawn, state, spawn_ev, ext_state, tables=tables, config=config
            )
        state = state._replace(ext_state=ext_state)
    perc_init = step_perception(
        k_perc,
        state.agents,
        state.perception,
        state.world,
        tables,
        config,
        tick=state.tick,
        gear=state.gear,
    )
    state = state._replace(
        agents=state.agents._replace(
            waypoint_area_idx=advance_waypoint_area_idx(
                state.agents,
                tables,
                state.objectives.stage,
                reset_mask=jnp.ones((b, a), dtype=jnp.bool_),
            )
        ),
        perception=perc_init,
    )
    obs = _build_obs(state, config, max_ticks=resolved_max, tables=tables)
    return state, obs


_DEFAULT_COUNTERATTACK_RESET_PROB: Final = 0.25


def _reposition_agents_for_stage(
    agents: AgentState,
    tables: SimStaticTables,
    stage: jax.Array,
    *,
    attacking_team: int,
    num_stages: int,
    zone_center: jax.Array,
) -> AgentState:
    """Reposition teams to ``stage`` spawn slots (with floor snapping) and face the opposing spawn."""
    b, a = agents.alive.shape
    is_att = agents.team == jnp.int8(attacking_team)
    spawn_pair = _extract_spawn_centers(tables, stage, b, num_stages)
    slot_pos = select_stage_spawn_slots(tables, stage, is_att)
    if slot_pos is None and spawn_pair is None:
        return agents
    if slot_pos is not None:
        pos = snap_pos_to_floor_z(slot_pos, tables)
    else:
        assert spawn_pair is not None
        att_spawn, def_spawn = spawn_pair
        base_pos = jnp.where(is_att[..., None], att_spawn[:, None, :], def_spawn[:, None, :])
        half = a // 2
        max_team = max(1, half, a - half)
        grid_xy = spawn_slot_grid_offsets(max_team)
        idx = jnp.arange(a, dtype=jnp.int32)
        team_slot = jnp.clip(jnp.where(is_att, idx[None, :], idx[None, :] - half), 0, max_team - 1)
        slot_xy = grid_xy[team_slot]
        slot_xyz = jnp.concatenate([slot_xy, jnp.zeros((b, a, 1), dtype=jnp.float32)], axis=-1)
        pos = snap_pos_to_floor_z((base_pos + slot_xyz).astype(jnp.float32), tables)
    if spawn_pair is not None:
        att_spawn, def_spawn = spawn_pair
        target_pos = jnp.where(is_att[..., None], def_spawn[:, None, :], att_spawn[:, None, :])
    else:
        target_pos = zone_center[:, None, :]
    look_xy = target_pos[..., :2] - pos[..., :2]
    yaw = wrap_yaw(jnp.rad2deg(jnp.arctan2(look_xy[..., 1], look_xy[..., 0])))
    area_idx = _nearest_area_indices(pos, tables)
    return agents._replace(
        pos=pos,
        yaw=yaw,
        area_idx=area_idx,
        waypoint_area_idx=jnp.full((b, a), NO_INDEX, dtype=jnp.int32),
    )


def randomize_episode_stage(
    key: jax.Array,
    state: SimState,
    tables: SimStaticTables,
    rules: ObjectiveRules,
    *,
    counterattack_prob: float = _DEFAULT_COUNTERATTACK_RESET_PROB,
    config: SimConfig | None = None,
) -> SimState:
    """Uniformly sample an active objective stage and reposition teams to its spawns.

    Pure JAX, branchless across lanes and agents, returning ``state`` unchanged when
    only a single stage exists. Updates ``agents.pos``, ``agents.yaw``,
    ``agents.area_idx``, ``objectives.stage``, ``objectives.cache_health``,
    ``objectives.capture_progress``, ``objectives.counterattack``, and
    ``objectives.counter_ticks``.
    """
    zones = tables.objective_zones
    if zones is not None:
        num_stages = int(zones.shape[1] if zones.ndim == 3 else zones.shape[0])
    else:
        num_stages = int(rules.num_stages)
    if num_stages <= 1:
        return state

    b = int(state.agents.alive.shape[0])
    k_stage, k_ctr = jax.random.split(key, 2)
    stage = jax.random.randint(k_stage, (b,), 0, num_stages, dtype=jnp.int32)

    zone_center, _, is_cache, _ = _extract_active_zone(tables, stage, b, rules)
    agents = _reposition_agents_for_stage(
        state.agents,
        tables,
        stage,
        attacking_team=rules.attacking_team,
        num_stages=num_stages,
        zone_center=zone_center,
    )

    cache_health = jnp.where(
        is_cache,
        jnp.float32(rules.initial_cache_health),
        jnp.float32(0.0),
    ).astype(jnp.float32)
    ctr_draw = jax.random.uniform(k_ctr, (b,), dtype=jnp.float32) < jnp.float32(counterattack_prob)
    counterattack = (~is_cache) & ctr_draw
    ctr_ticks = jnp.int32(max(1, int(rules.counterattack_duration_ticks)))
    counter_ticks = jnp.where(
        counterattack,
        ctr_ticks,
        jnp.int32(rules.round_time_ticks),
    ).astype(jnp.int32)
    capture_progress = jnp.where(counterattack, jnp.float32(1.0), jnp.float32(0.0)).astype(jnp.float32)

    objectives = state.objectives._replace(
        stage=stage.astype(jnp.int16),
        capture_progress=capture_progress,
        cache_health=cache_health,
        counterattack=counterattack,
        counter_ticks=counter_ticks,
    )
    next_state = state._replace(
        agents=agents._replace(
            waypoint_area_idx=advance_waypoint_area_idx(
                agents,
                tables,
                stage,
                reset_mask=jnp.ones(agents.alive.shape, dtype=jnp.bool_),
            )
        ),
        objectives=objectives,
    )
    if config is not None:
        k_perc = jax.random.fold_in(key, 1)
        perc_updated = step_perception(
            k_perc,
            next_state.agents,
            next_state.perception,
            next_state.world,
            tables,
            config,
            tick=next_state.tick,
            gear=next_state.gear,
        )
        next_state = next_state._replace(perception=perc_updated)
    return next_state


def randomize_episode_round_clock(
    key: jax.Array,
    state: SimState,
    rules: ObjectiveRules,
    *,
    max_ticks: int | None = None,
) -> SimState:
    """Uniformly sample the initial round clock ``counter_ticks`` across the round duration.

    Pure JAX, branchless across lanes. Only modifies non-counterattack lanes when
    ``rules.round_time_ticks > 1``, leaving counterattack timers intact. When
    ``max_ticks`` is shorter than ``rules.round_time_ticks``, the lower bound is set to
    ``max_ticks + 1`` so randomized clocks never prematurely trigger ``OUTCOME_TIMEOUT``
    before episode truncation while still spanning ``round_time_rem`` down to near zero
    over the episode. When ``max_ticks`` is omitted or ``>= rules.round_time_ticks``,
    the lower bound keeps at least 10% of ``rules.round_time_ticks`` (at least 1 tick)
    remaining.
    """
    hi = int(rules.round_time_ticks)
    if hi <= 1:
        return state
    lo = int(max_ticks) + 1 if max_ticks is not None and 1 <= int(max_ticks) < hi else max(1, hi // 10)
    if lo >= hi:
        return state
    b = int(state.objectives.counter_ticks.shape[0])
    sampled = jax.random.randint(key, (b,), lo, hi + 1, dtype=jnp.int32)
    new_ticks = jnp.where(state.objectives.counterattack, state.objectives.counter_ticks, sampled).astype(jnp.int32)
    return state._replace(objectives=state.objectives._replace(counter_ticks=new_ticks))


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
    just_truncated: jax.Array,
    active_mask: jax.Array,
    team: jax.Array,
    attacking_team: int,
) -> jax.Array:
    """Compute strictly outcome-only sparse terminal reward in ``{-1.0, 0.0, +1.0}``.

    Round clock expiration (``OUTCOME_TIMEOUT`` or ``max_ticks`` truncation without
    termination) is scored as a defender win (``+1.0`` defenders, ``-1.0`` attackers).
    """
    just_terminated = (~was_terminal) & (next_outcome != OUTCOME_ONGOING)
    att_team = jnp.int8(attacking_team)
    is_att = active_mask & (team == att_team)
    is_def = active_mask & (team != att_team) & (team != TEAM_NONE)
    att_won = just_terminated & (next_outcome == OUTCOME_ATTACK_WIN)
    def_won = (
        just_terminated & ((next_outcome == OUTCOME_DEFEND_WIN) | (next_outcome == OUTCOME_TIMEOUT))
    ) | just_truncated
    att_rew = jnp.where(is_att, jnp.float32(1.0), jnp.where(is_def, jnp.float32(-1.0), jnp.float32(0.0)))
    def_rew = jnp.where(is_def, jnp.float32(1.0), jnp.where(is_att, jnp.float32(-1.0), jnp.float32(0.0)))
    return (
        jnp.where(att_won[:, None], att_rew, jnp.float32(0.0)) + jnp.where(def_won[:, None], def_rew, jnp.float32(0.0))
    ).astype(jnp.float32)


def _freeze_base_state(
    state: SimState,
    *,
    gear_before: GearToggleState | None,
    ext_before: ExtensionState | None,
) -> SimState:
    """Ensure ``state`` shares PyTree structure with ``stepped_state`` before freezing terminal lanes."""
    base = state if (state.gear is not None or gear_before is None) else state._replace(gear=gear_before)
    if base.ext_state is None and ext_before is not None:
        base = base._replace(ext_state=ext_before)
    return base


def _prepare_step_extensions(
    extensions: tuple[PluginExtensionSpec, ...],
    state_ext: ExtensionState | None,
    k_next: jax.Array,
    batch_size: int,
    *,
    config: SimConfig,
    tables: SimStaticTables,
) -> tuple[ComposedExtensions | None, ExtensionState | None, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Compose optional extensions and prepare initial state and phase PRNG subkeys."""
    if not extensions:
        return None, state_ext, (k_next, k_next, k_next, k_next)
    composed = compose_extensions(extensions)
    k_init, k_dmg, k_death, k_spawn, k_tick = jax.random.split(jax.random.split(k_next, 2)[1], 5)
    ext_before = ensure_extension_state(state_ext, composed, k_init, batch_size, config=config, tables=tables)
    return composed, ext_before, (k_dmg, k_death, k_spawn, k_tick)


def _run_post_combat_ext_hooks(
    composed_ext: ComposedExtensions | None,
    *,
    k_dmg: jax.Array,
    k_death: jax.Array,
    state: SimState,
    agents_moved: AgentState,
    combat_out: CombatStepOut,
    expl_out: ExplosivesStepOut,
    gear_before: GearToggleState | None,
    cur_ext: ExtensionState | None,
    next_rng_keys: jax.Array,
    was_terminal: jax.Array,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[AgentState, PerceptionState, WorldDynamicState, ObjectiveState, jax.Array, ExtensionState | None]:
    """Run ``on_damage`` and ``on_death`` hooks and return reconciled post-combat state."""
    if composed_ext is None or not (composed_ext.has_on_damage or composed_ext.has_on_death):
        return expl_out.agents, expl_out.perception, expl_out.world, state.objectives, expl_out.cache_damage, cur_ext
    work_state = SimState(
        tick=state.tick,
        episode_return=state.episode_return,
        rng_key=next_rng_keys,
        agents=expl_out.agents,
        perception=expl_out.perception,
        world=expl_out.world,
        objectives=state.objectives,
        controlled_mask=state.controlled_mask,
        pickups=state.pickups,
        gear=gear_before,
        ext_state=cur_ext,
    )
    eff_cache_damage = expl_out.cache_damage
    if composed_ext.has_on_damage:
        orig_total_damage = combat_out.damage_taken + expl_out.blast_damage
        dmg_ev = DamageEvent(
            damage=orig_total_damage,
            bullet_damage=combat_out.damage_taken,
            blast_damage=expl_out.blast_damage,
            cache_damage=eff_cache_damage,
            pre_health=agents_moved.health,
            team_damage=combat_out.team_damage + expl_out.team_damage,
            damage_dealt=combat_out.damage_dealt + expl_out.damage_dealt,
        )
        dmg_ev, cur_ext = run_on_damage(composed_ext, k_dmg, work_state, dmg_ev, cur_ext, tables=tables, config=config)
        agents_reconciled = apply_damage_event(
            work_state.agents,
            dmg_ev,
            orig_total_damage=orig_total_damage,
            pre_alive=agents_moved.alive,
        )
        work_state = work_state._replace(agents=agents_reconciled, ext_state=cur_ext)
        eff_cache_damage = jnp.maximum(dmg_ev.cache_damage.astype(jnp.float32), jnp.float32(0.0))
    if composed_ext.has_on_death:
        died_mask = (
            (~was_terminal)[:, None] & state.agents.alive & work_state.agents.active_mask & (~work_state.agents.alive)
        )
        death_ev = DeathEvent(
            died=died_mask,
            bullet_kills=combat_out.kills,
            bullet_damage=combat_out.damage_taken,
            blast_damage=expl_out.blast_damage,
        )
        work_state, cur_ext = run_on_death(
            composed_ext, k_death, work_state, death_ev, cur_ext, tables=tables, config=config
        )
    return (
        work_state.agents,
        work_state.perception,
        work_state.world,
        work_state.objectives,
        eff_cache_damage,
        cur_ext,
    )


def _run_post_step_ext_hooks(
    composed_ext: ComposedExtensions,
    *,
    k_spawn: jax.Array,
    k_tick: jax.Array,
    work_state: SimState,
    pre_obj_alive: jax.Array,
    active_lane: jax.Array,
    stage_captured: jax.Array,
    eff_cache_damage: jax.Array,
    active_fired: jax.Array,
    cur_ext: ExtensionState | None,
    tables: SimStaticTables,
    config: SimConfig,
) -> tuple[SimState, ExtensionState | None]:
    """Run ``on_spawn`` and ``on_tick`` hooks after objective, door, pickup, and gear updates."""
    batch_size = int(work_state.tick.shape[0])
    if composed_ext.has_on_spawn:
        spawned_mask = active_lane[:, None] & (~pre_obj_alive) & work_state.agents.active_mask & work_state.agents.alive
        spawn_ev = SpawnEvent(
            spawned=spawned_mask,
            is_round_start=jnp.zeros((batch_size,), dtype=jnp.bool_),
            stage=work_state.objectives.stage,
            counterattack=work_state.objectives.counterattack,
        )
        work_state, cur_ext = run_on_spawn(
            composed_ext, k_spawn, work_state, spawn_ev, cur_ext, tables=tables, config=config
        )
    if composed_ext.has_on_tick:
        tick_ev = TickEvent(
            tick=work_state.tick,
            dt=config.dt,
            active_lane=active_lane,
            stage_captured=active_lane & stage_captured,
            cache_damage=jnp.where(active_lane, eff_cache_damage, jnp.float32(0.0)),
            fired=active_fired,
        )
        work_state, cur_ext = run_on_tick(
            composed_ext, k_tick, work_state, tick_ev, cur_ext, tables=tables, config=config
        )
    return work_state, cur_ext


def _mask_fire_on_throw_start(
    agents: AgentState,
    action: SimAction,
    config: SimConfig,
) -> tuple[CombatAction, jax.Array]:
    """Block firing and return ``will_start_throw`` on the tick an agent initiates a valid ordnance throw."""
    if not config.enable_explosives:
        return action.combat, jnp.zeros_like(agents.alive, dtype=jnp.bool_)
    is_frag_req = action.ordnance.throw_kind == jnp.int8(ORD_FRAG)
    has_frag_stock = (~is_frag_req) | (agents.frag_stock > jnp.int16(0))
    cannot_throw = (
        (agents.motor.sprint_time > jnp.float32(0.0)) | (agents.motor.slide_ticks > jnp.int16(0)) | agents.on_ladder
    )
    will_start_throw = (
        agents.active_mask
        & agents.alive
        & (agents.throw_busy_timer <= jnp.float32(0.0))
        & (action.ordnance.throw_kind > jnp.int8(ORD_NONE))
        & (action.ordnance.throw_kind < jnp.int8(NUM_ORD_KINDS))
        & has_frag_stock
        & (~cannot_throw)
    )
    return action.combat._replace(fire=action.combat.fire & ~will_start_throw), will_start_throw


def _apply_frag_pickup_stock(
    agents: AgentState,
    prev_pickups: PickupState,
    next_pickups: PickupState,
) -> AgentState:
    """Increment ``agents.frag_stock`` for newly picked-up ground frag grenades up to the carry cap."""
    picked_frag_delta = jnp.maximum(
        next_pickups.grenade_stock[:, :, ORD_FRAG] - prev_pickups.grenade_stock[:, :, ORD_FRAG],
        jnp.int16(0),
    )
    max_frag = jnp.int16(DEFAULT_GRENADE_CARRY_LIMITS[ORD_FRAG])
    updated_frag_stock = jnp.minimum(agents.frag_stock + picked_frag_delta, max_frag).astype(jnp.int16)
    return agents._replace(frag_stock=updated_frag_stock)


def _step_optional_pickups(
    agents: AgentState,
    pickups: PickupState | None,
    pickup_action: jax.Array | None,
) -> tuple[AgentState, PickupState | None, PickupStepOut | None]:
    """Advance optional ground pickups and sync picked-up frag counts into ``agents.frag_stock``."""
    if pickups is None:
        return agents, None, None
    pickup_out = step_pickups(agents, pickups, pickup_action)
    next_pickups = pickup_out.pickups
    return _apply_frag_pickup_stock(agents, pickups, next_pickups), next_pickups, pickup_out


def _update_step_waypoints(prev_state: SimState, work_state: SimState, tables: SimStaticTables) -> SimState:
    """Advance per-agent held nav waypoints, resetting on stage advance or death/respawn."""
    wp_reset = (
        (work_state.objectives.stage != prev_state.objectives.stage)[:, None]
        | (~work_state.agents.alive)
        | (work_state.agents.alive & (~prev_state.agents.alive))
    )
    next_wp = advance_waypoint_area_idx(
        work_state.agents,
        tables,
        work_state.objectives.stage,
        reset_mask=wp_reset,
        prev_pos=prev_state.agents.pos,
    )
    return work_state._replace(agents=work_state.agents._replace(waypoint_area_idx=next_wp))


def sim_step(
    key: jax.Array,
    state: SimState,
    action: SimAction,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    rules: ObjectiveRules | None = None,
    max_ticks: int | None = None,
    extensions: tuple[PluginExtensionSpec, ...] = (),
) -> tuple[SimState, StepOut]:
    """Advance all parallel lanes by one fused tick and return ``(next_state, StepOut)``.

    Executes movement, perception, ballistics, explosives, and objectives in sequence
    without ``while_loop``, ``lax.cond``, 64-bit arithmetic, or host callbacks. Lanes
    whose ``objectives.outcome`` was already non-zero before the step remain frozen.
    When ``extensions`` is empty, an exact zero-overhead fast path runs with no extra
    extension buffers, RNG splits, or operations.
    """
    active_rules, resolved_max = _resolve_rules_and_max_ticks(rules, max_ticks)
    batch_size = int(state.tick.shape[0])
    k_perc, k_ball, k_expl, k_obj, k_next = jax.random.split(key, 5)
    next_rng_keys = jax.random.split(k_next, batch_size)

    was_terminal = state.objectives.outcome != OUTCOME_ONGOING
    if state.gear is not None:
        gear_before: GearToggleState | None = state.gear
    elif action.gear_toggles is not None:
        gear_before = init_gear_state(batch_size, config.caps)
    else:
        gear_before = None

    composed_ext, ext_before, (k_ext_dmg, k_ext_death, k_ext_spawn, k_ext_tick) = _prepare_step_extensions(
        extensions, state.ext_state, k_next, batch_size, config=config, tables=tables
    )
    cur_ext: ExtensionState | None = ext_before

    # 1. Kinematic movement and wall-slide collision (including closed doors and intact breakables).
    agents_moved = step_movement(
        state.agents,
        action.move,
        tables,
        config,
        world=state.world,
        firing=action.combat.fire,
    )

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
    combat_action, will_start_throw = _mask_fire_on_throw_start(agents_moved, action, config)
    combat_out = step_ballistics(
        k_ball,
        agents_moved,
        perc_updated,
        combat_action,
        tables,
        config,
        world=state.world,
        attacking_team=active_rules.attacking_team,
        stage_idx=state.objectives.stage,
        will_start_throw=will_start_throw,
    )
    bullet_suppressed = combat_out.suppression_added > jnp.float32(0.0)
    perc_after_combat = perc_updated._replace(
        suppression=jnp.minimum(perc_updated.suppression + combat_out.suppression_added, jnp.float32(MAX_LEVEL)),
        suppression_hold_timer=jnp.where(
            bullet_suppressed,
            jnp.maximum(perc_updated.suppression_hold_timer, jnp.float32(HOLD_SECONDS)),
            perc_updated.suppression_hold_timer,
        ).astype(jnp.float32),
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

    # 4a. Optional plugin damage and death hooks (zero overhead when extensions is empty).
    agents_post_combat, perc_post_combat, world_post_combat, obj_post_combat, eff_cache_damage, cur_ext = (
        _run_post_combat_ext_hooks(
            composed_ext,
            k_dmg=k_ext_dmg,
            k_death=k_ext_death,
            state=state,
            agents_moved=agents_moved,
            combat_out=combat_out,
            expl_out=expl_out,
            gear_before=gear_before,
            cur_ext=cur_ext,
            next_rng_keys=next_rng_keys,
            was_terminal=was_terminal,
            tables=tables,
            config=config,
        )
    )

    # 5. Checkpoint objectives, respawns, counterattack clock, and round outcome.
    obj_out = step_objectives(
        agents_post_combat,
        obj_post_combat,
        eff_cache_damage,
        tables,
        config,
        active_rules,
        key=k_obj,
        perception=perc_post_combat,
    )
    perc_post_obj = perc_post_combat if obj_out.perception is None else obj_out.perception

    # 5a. Dynamic door opening (proximity / stage advance) and breakable HP updates.
    next_world = step_doors_and_breakables(
        obj_out.agents,
        world_post_combat,
        tables,
        stage_advanced=obj_out.stage_captured,
        bullet_breakable_damage=combat_out.breakable_damage,
        blast_breakable_damage=expl_out.breakable_damage,
    )

    # 5b. Optional ground item pickups and per-episode pickup-order tracking.
    agents_post_pickup, next_pickups, pickup_out = _step_optional_pickups(obj_out.agents, state.pickups, action.pickup)

    # 5c. Optional weapon light, laser, and NVG toggles (alive agents only).
    next_gear: GearToggleState | None = (
        step_gear_toggles(agents_post_pickup, gear_before, action.gear_toggles) if gear_before is not None else None
    )

    # 5d. Optional plugin spawn and tick hooks (zero overhead when extensions is empty).
    active_lane = ~was_terminal
    active_fired = jnp.where(active_lane[:, None], combat_out.fired, jnp.bool_(False))
    work_state = SimState(
        tick=state.tick,
        episode_return=state.episode_return,
        rng_key=next_rng_keys,
        agents=agents_post_pickup,
        perception=perc_post_obj,
        world=next_world,
        objectives=obj_out.objectives,
        controlled_mask=state.controlled_mask,
        pickups=next_pickups,
        gear=next_gear,
        ext_state=cur_ext,
    )
    if composed_ext is not None and (composed_ext.has_on_spawn or composed_ext.has_on_tick):
        work_state, cur_ext = _run_post_step_ext_hooks(
            composed_ext,
            k_spawn=k_ext_spawn,
            k_tick=k_ext_tick,
            work_state=work_state,
            pre_obj_alive=agents_post_combat.alive,
            active_lane=active_lane,
            stage_captured=obj_out.stage_captured,
            eff_cache_damage=eff_cache_damage,
            active_fired=active_fired,
            cur_ext=cur_ext,
            tables=tables,
            config=config,
        )

    # 5e. Advance per-agent held nav waypoint with reach hysteresis (reset on stage change or death/respawn).
    work_state = _update_step_waypoints(state, work_state, tables)

    # 6. Increment tick, freeze already-terminal lanes, compute outcome-only reward & obs.
    next_tick = state.tick + jnp.int32(1)
    just_truncated = (
        (~was_terminal)
        & (work_state.objectives.outcome == OUTCOME_ONGOING)
        & (state.tick < jnp.int32(resolved_max))
        & (next_tick >= jnp.int32(resolved_max))
    )
    reward = _outcome_reward(
        was_terminal=was_terminal,
        next_outcome=work_state.objectives.outcome,
        just_truncated=just_truncated,
        active_mask=work_state.agents.active_mask,
        team=work_state.agents.team,
        attacking_team=active_rules.attacking_team,
    )
    stepped_state = work_state._replace(
        tick=next_tick,
        episode_return=state.episode_return + reward,
        rng_key=next_rng_keys,
        ext_state=cur_ext,
    )
    prev_for_freeze = _freeze_base_state(state, gear_before=gear_before, ext_before=ext_before)
    next_state = _freeze_terminal_lanes(was_terminal, prev_for_freeze, stepped_state)

    terminated = next_state.objectives.outcome != OUTCOME_ONGOING
    truncated = (~terminated) & (next_state.tick >= jnp.int32(resolved_max))
    obs = _build_obs(next_state, config, max_ticks=resolved_max, tables=tables, fired=active_fired)
    died_any = active_lane[:, None] & state.agents.active_mask & state.agents.alive & (~agents_post_combat.alive)
    all_deaths = jnp.maximum(
        jnp.where(active_lane[:, None], combat_out.deaths, jnp.int32(0)),
        died_any.astype(jnp.int32),
    )
    info = {
        "outcome": next_state.objectives.outcome,
        "tick": next_state.tick,
        "stage_captured": active_lane & obj_out.stage_captured,
        "kills": jnp.where(active_lane[:, None], combat_out.kills + expl_out.kills, jnp.int32(0)),
        "team_kills": jnp.where(active_lane[:, None], combat_out.team_kills + expl_out.team_kills, jnp.int32(0)),
        "deaths": all_deaths,
        "damage_dealt": jnp.where(
            active_lane[:, None], combat_out.damage_dealt + expl_out.damage_dealt, jnp.float32(0.0)
        ),
        "team_damage": jnp.where(active_lane[:, None], combat_out.team_damage + expl_out.team_damage, jnp.float32(0.0)),
        "blast_damage": jnp.where(active_lane[:, None], expl_out.blast_damage, jnp.float32(0.0)),
        "cache_damage": jnp.where(active_lane, eff_cache_damage, jnp.float32(0.0)),
        "episode_return": next_state.episode_return,
        "terminal_timeout": truncated,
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
    "ENEMY_OBS_DIM",
    "FOOTSTEP_ATTEN_EXP",
    "FOOTSTEP_HALF_DIST",
    "FOOTSTEP_MAX_DIST",
    "FOOTSTEP_MIN_SPEED",
    "GUNSHOT_MAX_DIST",
    "GUNSHOT_SUPPRESSED_SCALE",
    "HEARING_OBS_DIM",
    "L0_CONSTANT_FLAG_OBS_INDICES",
    "L0_MACRO_OBS_INDICES",
    "OBJECTIVE_OBS_DIM",
    "OBS_FLAG_MIN_STD",
    "OBS_FRAG_STOCK_IDX",
    "OBS_LAYOUT_VERSION",
    "OBS_RAY_CROUCH_MIN_STD",
    "OBS_THROW_BUSY_IDX",
    "TACTICAL_OBS_DIM",
    "TEAMMATE_OBS_DIM",
    "TEAMMATE_OBS_K",
    "WEAPON_OBS_COLUMNS",
    "WEAPON_OBS_DIM",
    "PickupStepOut",
    "SimAction",
    "build_obs",
    "default_core_obs_min_std",
    "idle_sim_action",
    "make_sim_env",
    "mask_l0_macro_obs",
    "mask_obs_indices",
    "obs_dim",
    "obs_zero_mask_from_meta",
    "randomize_episode_round_clock",
    "randomize_episode_stage",
    "sim_reset",
    "sim_step",
    "step_doors_and_breakables",
    "step_gear_toggles",
    "step_pickups",
]
