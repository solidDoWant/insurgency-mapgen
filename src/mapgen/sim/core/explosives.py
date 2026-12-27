"""Pure-JAX fixed-capacity explosives, smoke, fire, and flash updates (zero while_loop).

Spawns thrown and launched ordnance into fixed-capacity pools using branchless
prefix-sum slot assignment, integrates ballistic trajectories with a statically unrolled
bounce loop, and resolves masked dense ``(B, K_ord, A)`` blasts, flashbang blinding and
deafening, cache destruction damage, and smoke/fire cloud TTL decay plus fire DoT.

This module performs no JAX array allocation at import time.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import jax
import jax.numpy as jnp

from mapgen.sim.constants import FULL_HEALTH
from mapgen.sim.core.doors import active_breakable_blocks, point_to_aabb_dist_sq
from mapgen.sim.core.movement import MAX_STEP_UP
from mapgen.sim.core.state import (
    STANCE_PRONE,
    TEAM_NONE,
    TEAM_SECURITY,
    AgentState,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.flash import FACING_ANGLES, SIDE_SECONDS
from mapgen.sim.hullfield import CELL
from mapgen.sim.jaxsuppression import BLAST_RISE, FLASH_RISE, FLASH_SIDE_SHARES, MAX_LEVEL

# Ordnance kind codes shared by OrdnanceAction.throw_kind and WorldDynamicState.ordnance_kind.
ORD_NONE: Final = 0
ORD_FRAG: Final = 1
ORD_SMOKE: Final = 2
ORD_FLASH: Final = 3
ORD_INCENDIARY: Final = 4
ORD_C4: Final = 5
ORD_ROCKET: Final = 6
NUM_ORD_KINDS: Final = 7

# Launch offset above agent feet (world units) when throwing or firing ordnance.
_THROW_HEIGHT: Final = 52.0
# Minimum vertical speed after a bounce before a grenade settles onto the floor.
_SETTLE_SPEED: Final = 15.0
# Default Source-engine gravity (units/s^2) and bounce damping.
DEFAULT_GRAVITY: Final = 800.0
DEFAULT_RESTITUTION: Final = 0.45
DEFAULT_FRICTION: Final = 0.65
DEFAULT_FRIENDLY_FIRE_SCALE: Final = 0.25
# Measured overhand frag pin pull + release (1.80 s) plus gun holster and redraw (~0.55 s each).
DEFAULT_THROW_BUSY_SECONDS: Final = 2.90
# Engine overhand throw speeds (world units/s): standing/crouch 1000, prone 620.
DEFAULT_THROW_SPEED: Final = 1000.0
PRONE_THROW_SPEED: Final = 620.0


class ExplosivesTables(NamedTuple):
    """Read-only ordnance physics, damage, cloud, and cache parameters.

    All float leaves use ``float32`` and integer leaves use ``int16`` or ``int8``.
    """

    fuse_ticks: jax.Array  # int16[7]  fuse ticks by kind (C4 uses manual trigger)
    blast_radius: jax.Array  # float32[7]  effect radius in world units by kind
    blast_damage: jax.Array  # float32[7]  center damage by kind
    smoke_ttl_ticks: jax.Array  # int16[]  lifetime of spawned smoke cloud in ticks
    fire_ttl_ticks: jax.Array  # int16[]  lifetime of spawned fire patch in ticks
    fire_radius: jax.Array  # float32[]  damage radius of active fire patch
    fire_dps: jax.Array  # float32[]  damage per second at fire center
    gravity: jax.Array  # float32[]  downward acceleration (units/s^2)
    floor_z: jax.Array  # float32[]  flat ground elevation fallback
    bounce_restitution: jax.Array  # float32[]  vertical velocity restitution on bounce
    ground_friction: jax.Array  # float32[]  horizontal velocity retention on floor bounce
    friendly_fire_scale: jax.Array  # float32[]  damage factor for owner's teammates
    flash_max_blind_ticks: jax.Array  # int16[]  max blind duration ticks at center
    flash_max_deaf_ticks: jax.Array  # int16[]  max deaf duration ticks at center
    attacking_team: jax.Array  # int8[]  team allowed to damage the defending cache
    cache_damage_mult: jax.Array  # float32[]  multiplier applied to cache blast damage
    use_sight_cover: bool = False  # if True, mask blasts by perception.sight_matrix[owner, target]
    cache_pos: jax.Array | None = None  # float32[3] or float32[B, 3] active cache position
    wall_bounds: jax.Array | None = None  # float32[4] optional (x_min, x_max, y_min, y_max)


class OrdnanceAction(NamedTuple):
    """Per-agent ordnance inputs for a single simulator tick."""

    throw_kind: jax.Array  # int8[B, A]  0=none, 1=frag, 2=smoke, 3=flash, 4=incendiary, 5=c4, 6=rocket
    throw_vel: jax.Array  # float32[B, A, 3]  initial velocity vector in world units/s
    detonate_c4: jax.Array  # bool[B, A]  manual remote trigger for owned C4 charges


class ExplosivesStepOut(NamedTuple):
    """Outputs produced by ``step_explosives`` for one tick."""

    agents: AgentState
    perception: PerceptionState
    world: WorldDynamicState
    blast_damage: jax.Array  # float32[B, A]  combined blast and fire DoT taken this tick
    cache_damage: jax.Array  # float32[B]  damage dealt to the active cache this tick
    breakable_damage: jax.Array | None = None  # optional float32[B, K_br] blast damage to breakables


def default_explosives_tables() -> ExplosivesTables:
    """Build default ``ExplosivesTables`` aligned with engine grenade/rocket values."""
    return ExplosivesTables(
        fuse_ticks=jnp.asarray([0, 35, 30, 15, 25, 0, 100], dtype=jnp.int16),
        blast_radius=jnp.asarray([0.0, 350.0, 0.0, 750.0, 180.0, 420.0, 300.0], dtype=jnp.float32),
        blast_damage=jnp.asarray([0.0, 180.0, 0.0, 0.0, 30.0, 260.0, 220.0], dtype=jnp.float32),
        smoke_ttl_ticks=jnp.asarray(250, dtype=jnp.int16),
        fire_ttl_ticks=jnp.asarray(180, dtype=jnp.int16),
        fire_radius=jnp.asarray(160.0, dtype=jnp.float32),
        fire_dps=jnp.asarray(30.0, dtype=jnp.float32),
        gravity=jnp.asarray(DEFAULT_GRAVITY, dtype=jnp.float32),
        floor_z=jnp.asarray(0.0, dtype=jnp.float32),
        bounce_restitution=jnp.asarray(DEFAULT_RESTITUTION, dtype=jnp.float32),
        ground_friction=jnp.asarray(DEFAULT_FRICTION, dtype=jnp.float32),
        friendly_fire_scale=jnp.asarray(DEFAULT_FRIENDLY_FIRE_SCALE, dtype=jnp.float32),
        flash_max_blind_ticks=jnp.asarray(50, dtype=jnp.int16),
        flash_max_deaf_ticks=jnp.asarray(40, dtype=jnp.int16),
        attacking_team=jnp.asarray(TEAM_SECURITY, dtype=jnp.int8),
        cache_damage_mult=jnp.asarray(1.0, dtype=jnp.float32),
        use_sight_cover=False,
    )


def _resolve_tables(tables: SimStaticTables) -> ExplosivesTables:
    """Return ``ExplosivesTables`` from ``tables.explosive_tables`` or defaults."""
    if isinstance(tables.explosive_tables, ExplosivesTables):
        return tables.explosive_tables
    return default_explosives_tables()


def _assign_free_slots(free_mask: jax.Array, want_mask: jax.Array) -> jax.Array:
    """Match wanting sources ``[B, S]`` one-to-one with free pool slots ``[B, K]``.

    Returns boolean assignment matrix ``[B, K, S]`` using branchless prefix sums
    (no ``while_loop``). Excess requests beyond free capacity remain unmatched.
    """
    slot_rank = jnp.cumsum(free_mask.astype(jnp.int32), axis=1) - 1  # [B, K]
    req_rank = jnp.cumsum(want_mask.astype(jnp.int32), axis=1) - 1  # [B, S]
    return free_mask[:, :, None] & want_mask[:, None, :] & (slot_rank[:, :, None] == req_rank[:, None, :])


def view_throw_velocity(
    yaw_deg: jax.Array,
    pitch_deg: jax.Array,
    stance: jax.Array | None = None,
    *,
    speed: float = DEFAULT_THROW_SPEED,
    prone_speed: float = PRONE_THROW_SPEED,
) -> jax.Array:
    """Compute 3D grenade launch velocity ``float32[..., 3]`` along the agent's view direction."""
    yaw_r = jnp.deg2rad(yaw_deg.astype(jnp.float32))
    pitch_r = jnp.deg2rad(pitch_deg.astype(jnp.float32))
    cos_p = jnp.cos(pitch_r)
    view_dir = jnp.stack([cos_p * jnp.cos(yaw_r), cos_p * jnp.sin(yaw_r), jnp.sin(pitch_r)], axis=-1)
    if stance is None:
        launch_speed = jnp.float32(speed)
    else:
        launch_speed = jnp.where(
            stance == jnp.int8(STANCE_PRONE),
            jnp.float32(prone_speed),
            jnp.float32(speed),
        )[..., None]
    return (view_dir * launch_speed).astype(jnp.float32)


def _spawn_ordnance(
    world: WorldDynamicState,
    agents: AgentState,
    action: OrdnanceAction,
    et: ExplosivesTables,
) -> tuple[WorldDynamicState, jax.Array]:
    """Insert newly thrown/launched ordnance into free ``ordnance_*`` pool slots.

    Returns ``(updated_world, agent_threw[B, A])`` marking agents that spawned ordnance.
    """
    is_frag = action.throw_kind == jnp.int8(ORD_FRAG)
    has_stock = (~is_frag) | (agents.frag_stock > jnp.int16(0))
    not_busy = agents.throw_busy_timer <= jnp.float32(0.0)
    want_throw = (
        agents.active_mask
        & agents.alive
        & (action.throw_kind > ORD_NONE)
        & (action.throw_kind < NUM_ORD_KINDS)
        & has_stock
        & not_busy
    )
    free_mask = ~world.ordnance_active
    assign = _assign_free_slots(free_mask, want_throw)  # [B, K_ord, A]
    slot_filled = jnp.any(assign, axis=2)  # [B, K_ord]
    agent_threw = jnp.any(assign, axis=1)  # [B, A]
    src_agent = jnp.argmax(assign.astype(jnp.int32), axis=2)  # [B, K_ord]

    # When throw_vel is zero (unspecified), derive launch velocity from the thrower's 3D view.
    default_vel = view_throw_velocity(agents.yaw, agents.pitch, agents.stance)
    vel_sq = jnp.sum(action.throw_vel * action.throw_vel, axis=-1)
    resolved_vel = jnp.where((vel_sq > jnp.float32(1e-6))[..., None], action.throw_vel, default_vel)

    b_idx = jnp.arange(agents.alive.shape[0], dtype=jnp.int32)[:, None]
    spawn_pos = agents.pos[b_idx, src_agent] + jnp.asarray([0.0, 0.0, _THROW_HEIGHT], dtype=jnp.float32)
    spawn_vel = resolved_vel[b_idx, src_agent]
    spawn_kind = action.throw_kind[b_idx, src_agent].astype(jnp.int8)
    spawn_fuse = et.fuse_ticks[jnp.clip(spawn_kind.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)]
    spawn_owner = src_agent.astype(jnp.int16)

    new_world = world._replace(
        ordnance_active=world.ordnance_active | slot_filled,
        ordnance_pos=jnp.where(slot_filled[..., None], spawn_pos, world.ordnance_pos),
        ordnance_vel=jnp.where(slot_filled[..., None], spawn_vel, world.ordnance_vel),
        ordnance_kind=jnp.where(slot_filled, spawn_kind, world.ordnance_kind),
        ordnance_fuse=jnp.where(slot_filled, spawn_fuse, world.ordnance_fuse),
        ordnance_owner=jnp.where(slot_filled, spawn_owner, world.ordnance_owner),
    )
    return new_world, agent_threw


def _sample_local_floor_z(
    pos_xy: jax.Array,
    hull_grid: jax.Array | None,
    fallback_z: jax.Array,
    *,
    cur_z: jax.Array | None = None,
) -> jax.Array:
    """Sample local floor elevation at projectile XY positions from ``hull_grid``.

    Uses ``CELL`` spacing with origin ``(0, 0)`` when ``hull_grid`` is a floating-point
    height grid:
    - 2D ``[W, H]``: single floor layer.
    - 3D ``[L, W, H]``: multi-floor layers; selects the highest finite floor
      ``<= cur_z + MAX_STEP_UP`` (or the lowest finite floor when ``cur_z`` is ``None``).
    - 4D ``[B, L, W, H]``: batched multi-floor layers.

    Falls back to ``fallback_z`` for out-of-bounds coordinates, non-finite cells, or
    mask/absent grids.
    """
    fallback = fallback_z.astype(jnp.float32)
    if hull_grid is None or not bool(jnp.issubdtype(hull_grid.dtype, jnp.floating)):
        return jnp.broadcast_to(fallback, pos_xy.shape[:-1])

    grid_w = int(hull_grid.shape[-2])
    grid_h = int(hull_grid.shape[-1])
    inv_cell = jnp.float32(1.0 / CELL)
    gx_f = jnp.floor(pos_xy[..., 0].astype(jnp.float32) * inv_cell).astype(jnp.int32)
    gy_f = jnp.floor(pos_xy[..., 1].astype(jnp.float32) * inv_cell).astype(jnp.int32)
    inside = (gx_f >= 0) & (gx_f < grid_w) & (gy_f >= 0) & (gy_f < grid_h)
    gx = jnp.clip(gx_f, 0, grid_w - 1)
    gy = jnp.clip(gy_f, 0, grid_h - 1)

    if hull_grid.ndim >= 3:
        if hull_grid.ndim == 4:
            layers = jax.vmap(lambda g, xi, yi: jnp.moveaxis(g[:, xi, yi], 0, -1))(hull_grid, gx, gy).astype(
                jnp.float32
            )
        else:
            layers = jnp.moveaxis(hull_grid[:, gx, gy], 0, -1).astype(jnp.float32)
        valid_layer = inside[..., None] & jnp.isfinite(layers)
        if cur_z is None:
            picked = jnp.min(jnp.where(valid_layer, layers, jnp.float32(jnp.inf)), axis=-1)
        else:
            limit_z = (cur_z.astype(jnp.float32) + jnp.float32(MAX_STEP_UP))[..., None]
            reachable = valid_layer & (layers <= limit_z)
            picked = jnp.max(jnp.where(reachable, layers, jnp.float32(-jnp.inf)), axis=-1)
        return jnp.where(jnp.isfinite(picked), picked, fallback).astype(jnp.float32)

    raw = hull_grid[gx, gy].astype(jnp.float32)
    valid = inside & jnp.isfinite(raw)
    return jnp.where(valid, raw, fallback).astype(jnp.float32)


def _advance_ballistics(
    world: WorldDynamicState,
    et: ExplosivesTables,
    dt: float,
    substeps: int,
    *,
    hull_grid: jax.Array | None = None,
) -> tuple[WorldDynamicState, jax.Array]:
    """Integrate active ordnance with statically unrolled bounce substeps.

    Returns ``(updated_world, rocket_impacted)``.
    """
    sub_dt = jnp.asarray(dt / float(substeps), dtype=jnp.float32)
    active = world.ordnance_active
    is_rocket = world.ordnance_kind == ORD_ROCKET
    is_c4 = world.ordnance_kind == ORD_C4
    pos = world.ordnance_pos
    vel = world.ordnance_vel
    rocket_impact = jnp.zeros_like(active)

    # Static Python unroll of bounded bounce substeps (zero while_loop in jaxpr).
    for _ in range(substeps):
        # Rockets fly flat; grenades and thrown C4 accelerate downward under gravity.
        vz_new = jnp.where(active & ~is_rocket, vel[..., 2] - et.gravity * sub_dt, vel[..., 2])
        vel_step = jnp.stack([vel[..., 0], vel[..., 1], vz_new], axis=-1)
        pos_next = jnp.where(active[..., None], pos + vel_step * sub_dt, pos)

        # Floor collision and damping (C4 sticks on contact; rockets explode on contact).
        local_floor = _sample_local_floor_z(pos_next[..., :2], hull_grid, et.floor_z, cur_z=pos[..., 2])
        below_floor = active & (pos_next[..., 2] < local_floor)
        z_reflected = local_floor + (local_floor - pos_next[..., 2]) * et.bounce_restitution
        z_clamped = jnp.maximum(jnp.where(is_c4 | is_rocket, local_floor, z_reflected), local_floor)
        pos_next = pos_next.at[..., 2].set(jnp.where(below_floor, z_clamped, pos_next[..., 2]))

        vx_floor = jnp.where(is_c4 | is_rocket, jnp.float32(0.0), vel_step[..., 0] * et.ground_friction)
        vy_floor = jnp.where(is_c4 | is_rocket, jnp.float32(0.0), vel_step[..., 1] * et.ground_friction)
        vz_bounce = jnp.abs(vel_step[..., 2]) * et.bounce_restitution
        vz_floor = jnp.where(
            is_c4 | is_rocket | (vz_bounce < jnp.float32(_SETTLE_SPEED)),
            jnp.float32(0.0),
            vz_bounce,
        )
        vel_next = jnp.where(
            below_floor[..., None],
            jnp.stack([vx_floor, vy_floor, vz_floor], axis=-1),
            vel_step,
        )

        wall_hit = jnp.zeros_like(active)
        if et.wall_bounds is not None:
            x_min, x_max, y_min, y_max = et.wall_bounds[0], et.wall_bounds[1], et.wall_bounds[2], et.wall_bounds[3]
            hit_x_lo = active & (pos_next[..., 0] < x_min)
            hit_x_hi = active & (pos_next[..., 0] > x_max)
            hit_y_lo = active & (pos_next[..., 1] < y_min)
            hit_y_hi = active & (pos_next[..., 1] > y_max)
            hit_x = hit_x_lo | hit_x_hi
            hit_y = hit_y_lo | hit_y_hi
            wall_hit = hit_x | hit_y

            x_new = jnp.where(hit_x_lo, x_min, jnp.where(hit_x_hi, x_max, pos_next[..., 0]))
            y_new = jnp.where(hit_y_lo, y_min, jnp.where(hit_y_hi, y_max, pos_next[..., 1]))
            pos_next = jnp.stack([x_new, y_new, pos_next[..., 2]], axis=-1)

            vx_new = jnp.where(hit_x, -vel_next[..., 0] * et.bounce_restitution, vel_next[..., 0])
            vy_new = jnp.where(hit_y, -vel_next[..., 1] * et.bounce_restitution, vel_next[..., 1])
            vel_next = jnp.stack([vx_new, vy_new, vel_next[..., 2]], axis=-1)

        rocket_impact = rocket_impact | (active & is_rocket & (below_floor | wall_hit))
        pos = pos_next
        vel = jnp.where(active[..., None], vel_next, vel)

    return world._replace(ordnance_pos=pos, ordnance_vel=vel), rocket_impact


def _spawn_clouds(
    active: jax.Array,
    pos: jax.Array,
    ttl: jax.Array,
    *,
    spawn_mask: jax.Array,
    spawn_pos: jax.Array,
    new_ttl: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Decay TTL on existing clouds and insert newly spawned clouds into free slots."""
    decayed_ttl = jnp.where(active, jnp.maximum(ttl - jnp.int16(1), jnp.int16(0)), jnp.int16(0))
    still_active = active & (decayed_ttl > 0)

    assign = _assign_free_slots(~still_active, spawn_mask)  # [B, K_cloud, K_ord]
    filled = jnp.any(assign, axis=2)  # [B, K_cloud]
    src_ord = jnp.argmax(assign.astype(jnp.int32), axis=2)  # [B, K_cloud]
    b_idx = jnp.arange(active.shape[0], dtype=jnp.int32)[:, None]

    out_active = still_active | filled
    out_pos = jnp.where(filled[..., None], spawn_pos[b_idx, src_ord], pos)
    out_ttl = jnp.where(filled, new_ttl, decayed_ttl)
    return out_active, out_pos, out_ttl


def _facing_side(angle_deg: jax.Array) -> jax.Array:
    """Classify horizontal angle off view into 0=front, 1=side, 2=behind."""
    off = jnp.abs(angle_deg)
    return (off >= jnp.float32(FACING_ANGLES[0])).astype(jnp.int32) + (off > jnp.float32(FACING_ANGLES[1])).astype(
        jnp.int32
    )


def _resolve_flash_effects(
    agents: AgentState,
    world: WorldDynamicState,
    *,
    hit_flash: jax.Array,
    falloff: jax.Array,
    dist: jax.Array,
    radius: jax.Array,
    et: ExplosivesTables,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute flashbang blind ticks, deaf ticks, and suppression with facing attenuation."""
    to_ord_xy = world.ordnance_pos[:, :, None, :2] - agents.pos[:, None, :, :2]
    flat_dist = jnp.linalg.norm(to_ord_xy, axis=-1)
    yaw_rad = jnp.deg2rad(agents.yaw[:, None, :])
    cos_angle = (to_ord_xy[..., 0] * jnp.cos(yaw_rad) + to_ord_xy[..., 1] * jnp.sin(yaw_rad)) / jnp.maximum(
        flat_dist,
        jnp.float32(1e-6),
    )
    angle_deg = jnp.where(
        flat_dist > jnp.float32(1e-6),
        jnp.rad2deg(jnp.arccos(jnp.clip(cos_angle, jnp.float32(-1.0), jnp.float32(1.0)))),
        jnp.float32(0.0),
    )
    side = _facing_side(angle_deg)
    side_secs = jnp.asarray(SIDE_SECONDS, dtype=jnp.float32)[side]
    side_supp = jnp.asarray(FLASH_SIDE_SHARES, dtype=jnp.float32)[side]
    dist_scale = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(jnp.float32(2.0) * radius[:, :, None], jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    blind_pair = jnp.where(
        hit_flash,
        jnp.round(et.flash_max_blind_ticks.astype(jnp.float32) * dist_scale * side_secs).astype(jnp.int16),
        jnp.int16(0),
    )
    deaf_pair = jnp.where(
        hit_flash,
        jnp.round(et.flash_max_deaf_ticks.astype(jnp.float32) * falloff).astype(jnp.int16),
        jnp.int16(0),
    )
    flash_supp = jnp.where(hit_flash, jnp.float32(FLASH_RISE) * falloff * side_supp, jnp.float32(0.0))
    return jnp.sum(blind_pair, axis=1, dtype=jnp.int16), jnp.sum(deaf_pair, axis=1, dtype=jnp.int16), flash_supp


def _resolve_cache_damage(
    world: WorldDynamicState,
    *,
    detonating: jax.Array,
    is_lethal_kind: jax.Array,
    from_attacker: jax.Array,
    radius: jax.Array,
    damage: jax.Array,
    et: ExplosivesTables,
    tables: SimStaticTables,
    stage_idx: jax.Array | None = None,
) -> jax.Array:
    """Compute cache destruction damage dealt by attackers' detonating lethal ordnance."""
    batch_size = world.ordnance_active.shape[0]
    cache_pos: jax.Array | None = et.cache_pos
    if cache_pos is None and tables.objective_zones is not None and tables.objective_zones.ndim >= 2:
        zones = tables.objective_zones
        if stage_idx is None:
            cache_pos = zones[..., 0, :3]
        elif zones.ndim == 3:
            num_stages = int(zones.shape[1])
            safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
            b_idx = jnp.arange(batch_size, dtype=jnp.int32)
            cache_pos = zones[b_idx, safe_stage, :3]
        else:
            num_stages = int(zones.shape[0])
            safe_stage = jnp.clip(stage_idx.astype(jnp.int32), 0, num_stages - 1)
            cache_pos = zones[safe_stage, :3]
    if cache_pos is None:
        return jnp.zeros((batch_size,), dtype=jnp.float32)

    cp = cache_pos[None, None, :] if cache_pos.ndim == 1 else cache_pos[:, None, :]
    cache_dist = jnp.linalg.norm(world.ordnance_pos - cp, axis=-1)
    cache_falloff = jnp.clip(
        jnp.float32(1.0) - cache_dist / jnp.maximum(radius, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    cache_hit = detonating & is_lethal_kind & from_attacker & (cache_dist <= radius)
    return jnp.sum(jnp.where(cache_hit, damage * cache_falloff * et.cache_damage_mult, jnp.float32(0.0)), axis=1)


def _resolve_detonations(
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    detonating: jax.Array,
    *,
    et: ExplosivesTables,
    tables: SimStaticTables,
    stage_idx: jax.Array | None = None,
    attacking_team: jax.Array | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate dense masked ``(B, K_ord, A)`` blasts, flashes, suppression, and cache damage."""
    batch_size, num_agents = agents.alive.shape
    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    kind_idx = jnp.clip(world.ordnance_kind.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)
    radius = et.blast_radius[kind_idx]
    damage = et.blast_damage[kind_idx]

    owner_i32 = world.ordnance_owner.astype(jnp.int32)
    valid_owner = (owner_i32 >= 0) & (owner_i32 < num_agents)
    safe_owner = jnp.clip(owner_i32, 0, num_agents - 1)
    owner_team = jnp.where(valid_owner, agents.team[b_idx, safe_owner], jnp.int8(TEAM_NONE))

    delta = agents.pos[:, None, :, :] - world.ordnance_pos[:, :, None, :]
    dist = jnp.linalg.norm(delta, axis=-1)
    in_radius = dist <= radius[:, :, None]

    agent_idx = jnp.arange(num_agents, dtype=jnp.int32)
    is_self = valid_owner[:, :, None] & (safe_owner[:, :, None] == agent_idx[None, None, :])
    if et.use_sight_cover:
        owner_sees = perception.sight_matrix[b_idx[:, :, None], safe_owner[:, :, None], agent_idx[None, None, :]]
        cover_clear = is_self | owner_sees
    else:
        cover_clear = jnp.ones((batch_size, world.ordnance_active.shape[1], num_agents), dtype=jnp.bool_)

    target_alive = (agents.active_mask & agents.alive)[:, None, :]
    is_lethal_kind = (
        (world.ordnance_kind == ORD_FRAG)
        | (world.ordnance_kind == ORD_INCENDIARY)
        | (world.ordnance_kind == ORD_C4)
        | (world.ordnance_kind == ORD_ROCKET)
    )
    hit_lethal = detonating[:, :, None] & is_lethal_kind[:, :, None] & in_radius & cover_clear & target_alive

    falloff = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(radius[:, :, None], jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    raw_dmg = damage[:, :, None] * falloff
    is_teammate = (
        valid_owner[:, :, None]
        & ~is_self
        & (owner_team[:, :, None] == agents.team[:, None, :])
        & (agents.team[:, None, :] != TEAM_NONE)
    )
    scaled_dmg = jnp.where(is_teammate, raw_dmg * et.friendly_fire_scale, raw_dmg)
    ord_blast_dmg = jnp.sum(jnp.where(hit_lethal, scaled_dmg, jnp.float32(0.0)), axis=1)

    hit_flash = (
        detonating[:, :, None] & (world.ordnance_kind == ORD_FLASH)[:, :, None] & in_radius & cover_clear & target_alive
    )
    blind_add, deaf_add, flash_supp = _resolve_flash_effects(
        agents,
        world,
        hit_flash=hit_flash,
        falloff=falloff,
        dist=dist,
        radius=radius,
        et=et,
    )
    blast_supp = jnp.where(hit_lethal, jnp.float32(BLAST_RISE), jnp.float32(0.0))
    supp_add = jnp.minimum(jnp.sum(blast_supp + flash_supp, axis=1), jnp.float32(MAX_LEVEL))
    att_team = et.attacking_team if attacking_team is None else attacking_team
    cache_dmg = _resolve_cache_damage(
        world,
        detonating=detonating,
        is_lethal_kind=is_lethal_kind,
        from_attacker=valid_owner & (owner_team == att_team),
        radius=radius,
        damage=damage,
        et=et,
        tables=tables,
        stage_idx=stage_idx,
    )
    return ord_blast_dmg, blind_add, deaf_add, supp_add, cache_dmg


def _resolve_breakable_blast_damage(
    world: WorldDynamicState,
    detonating: jax.Array,
    *,
    et: ExplosivesTables,
    tables: SimStaticTables,
) -> jax.Array | None:
    """Compute blast damage dealt by detonating lethal ordnance to intact breakables."""
    if tables.breakable_bounds is None:
        return None
    batch_size = int(world.ordnance_active.shape[0])
    brk_bounds, _, brk_intact = active_breakable_blocks(world, tables, batch_size)
    kind_idx = jnp.clip(world.ordnance_kind.astype(jnp.int32), 0, NUM_ORD_KINDS - 1)
    radius = et.blast_radius[kind_idx]
    damage = et.blast_damage[kind_idx]
    is_lethal_kind = (
        (world.ordnance_kind == ORD_FRAG)
        | (world.ordnance_kind == ORD_INCENDIARY)
        | (world.ordnance_kind == ORD_C4)
        | (world.ordnance_kind == ORD_ROCKET)
    )
    dist_sq = point_to_aabb_dist_sq(world.ordnance_pos[:, :, None, :], brk_bounds[:, None, :, :])
    dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.float32(0.0)))
    rad_bc = radius[:, :, None]
    in_radius = dist <= rad_bc
    falloff = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(rad_bc, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    hit = detonating[:, :, None] & is_lethal_kind[:, :, None] & brk_intact[:, None, :] & in_radius
    return jnp.sum(jnp.where(hit, damage[:, :, None] * falloff, jnp.float32(0.0)), axis=1).astype(jnp.float32)


def _compute_fire_dot(
    agents: AgentState,
    world: WorldDynamicState,
    et: ExplosivesTables,
    dt: float,
) -> jax.Array:
    """Compute fire damage-over-time for living agents standing inside active fire clouds."""
    delta = agents.pos[:, None, :, :] - world.fire_pos[:, :, None, :]  # [B, K_fir, A, 3]
    dist = jnp.linalg.norm(delta, axis=-1)  # [B, K_fir, A]
    target_alive = (agents.active_mask & agents.alive)[:, None, :]
    in_fire = world.fire_active[:, :, None] & target_alive & (dist <= et.fire_radius)
    falloff = jnp.clip(
        jnp.float32(1.0) - dist / jnp.maximum(et.fire_radius, jnp.float32(1e-6)),
        jnp.float32(0.0),
        jnp.float32(1.0),
    )
    tick_dmg = et.fire_dps * jnp.float32(dt) * falloff
    return jnp.sum(jnp.where(in_fire, tick_dmg, jnp.float32(0.0)), axis=1)


def step_explosives(  # noqa: PLR0917
    key: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    action: OrdnanceAction,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    decay_timers: bool = True,
    stage_idx: jax.Array | None = None,
    attacking_team: int | None = None,
) -> ExplosivesStepOut:
    """Advance ordnance pools, clouds, blasts, flashes, and fire DoT for one tick.

    Pure JAX with zero ``while_loop`` and statically unrolled bounce substeps.
    """
    del key  # reserved for future stochastic bounce/shrapnel extensions
    batch_size, num_agents = agents.alive.shape
    if not config.enable_explosives:
        return ExplosivesStepOut(
            agents=agents,
            perception=perception,
            world=world,
            blast_damage=jnp.zeros((batch_size, num_agents), dtype=jnp.float32),
            cache_damage=jnp.zeros((batch_size,), dtype=jnp.float32),
        )

    et = _resolve_tables(tables)
    substeps = config.max_bounce_substeps

    # 1. Spawn newly thrown/launched ordnance into free pool slots.
    world_spawned, agent_threw = _spawn_ordnance(world, agents, action, et)

    # 2. Bounded static-unroll ballistic integration and bounce damping.
    world_moved, rocket_impact = _advance_ballistics(
        world_spawned,
        et,
        config.dt,
        substeps,
        hull_grid=tables.hull_grid,
    )

    # 3. Fuse countdown and manual C4 trigger detection.
    is_c4 = world_moved.ordnance_kind == ORD_C4
    is_rocket = world_moved.ordnance_kind == ORD_ROCKET
    fuse_ticked = jnp.where(
        world_moved.ordnance_active & ~is_c4,
        jnp.maximum(world_moved.ordnance_fuse - jnp.int16(1), jnp.int16(0)),
        world_moved.ordnance_fuse,
    )
    fuse_det = world_moved.ordnance_active & ~is_c4 & ~is_rocket & (fuse_ticked <= 0)
    rocket_det = world_moved.ordnance_active & is_rocket & (rocket_impact | (fuse_ticked <= 0))

    b_idx = jnp.arange(batch_size, dtype=jnp.int32)[:, None]
    owner_i32 = world_moved.ordnance_owner.astype(jnp.int32)
    valid_owner = (owner_i32 >= 0) & (owner_i32 < num_agents)
    safe_owner = jnp.clip(owner_i32, 0, num_agents - 1)
    can_trigger = agents.active_mask & agents.alive & action.detonate_c4
    c4_det = world_moved.ordnance_active & is_c4 & valid_owner & can_trigger[b_idx, safe_owner]

    detonating = fuse_det | rocket_det | c4_det

    # 4. Dense masked (B, K_ord, A) blast, flash, suppression, cache, and breakable damage.
    att_team = et.attacking_team if attacking_team is None else jnp.asarray(attacking_team, dtype=jnp.int8)
    ord_blast_dmg, blind_add, deaf_add, supp_add, cache_dmg = _resolve_detonations(
        agents,
        perception,
        world_moved,
        detonating,
        et=et,
        tables=tables,
        stage_idx=stage_idx,
        attacking_team=att_team,
    )
    brk_blast_dmg = _resolve_breakable_blast_damage(
        world_moved,
        detonating,
        et=et,
        tables=tables,
    )

    # 5. Decay existing smoke/fire clouds and spawn new ones from detonations.
    smoke_active, smoke_pos, smoke_ttl = _spawn_clouds(
        world_moved.smoke_active,
        world_moved.smoke_pos,
        world_moved.smoke_ttl,
        spawn_mask=detonating & (world_moved.ordnance_kind == ORD_SMOKE),
        spawn_pos=world_moved.ordnance_pos,
        new_ttl=et.smoke_ttl_ticks,
    )
    fire_active, fire_pos, fire_ttl = _spawn_clouds(
        world_moved.fire_active,
        world_moved.fire_pos,
        world_moved.fire_ttl,
        spawn_mask=detonating & (world_moved.ordnance_kind == ORD_INCENDIARY),
        spawn_pos=world_moved.ordnance_pos,
        new_ttl=et.fire_ttl_ticks,
    )

    new_world = world_moved._replace(
        ordnance_active=world_moved.ordnance_active & ~detonating,
        ordnance_fuse=jnp.where(detonating, jnp.int16(0), fuse_ticked),
        smoke_active=smoke_active,
        smoke_pos=smoke_pos,
        smoke_ttl=smoke_ttl,
        fire_active=fire_active,
        fire_pos=fire_pos,
        fire_ttl=fire_ttl,
    )

    # 6. Fire DoT on agents standing inside active fire clouds.
    fire_dmg = _compute_fire_dot(agents, new_world, et, config.dt)
    total_blast_dmg = ord_blast_dmg + fire_dmg

    new_health = jnp.where(
        agents.active_mask & agents.alive,
        jnp.clip(agents.health - total_blast_dmg, jnp.float32(0.0), jnp.float32(FULL_HEALTH)),
        jnp.where(agents.active_mask, agents.health, jnp.float32(0.0)),
    )
    new_alive = agents.alive & (new_health > jnp.float32(0.0))
    threw_frag = agent_threw & (action.throw_kind == jnp.int8(ORD_FRAG))
    new_frag_stock = jnp.where(
        threw_frag,
        jnp.maximum(agents.frag_stock - jnp.int16(1), jnp.int16(0)),
        agents.frag_stock,
    ).astype(jnp.int16)
    raw_decayed_busy = agents.throw_busy_timer - jnp.float32(config.dt)
    decayed_busy = jnp.where(raw_decayed_busy <= jnp.float32(1e-4), jnp.float32(0.0), raw_decayed_busy)
    new_throw_busy = jnp.where(
        new_alive,
        jnp.where(agent_threw, jnp.float32(DEFAULT_THROW_BUSY_SECONDS), decayed_busy),
        jnp.float32(0.0),
    ).astype(jnp.float32)
    new_agents = agents._replace(
        health=new_health,
        alive=new_alive,
        frag_stock=new_frag_stock,
        throw_busy_timer=new_throw_busy,
    )

    # Decay existing flash timers when running standalone, and add new flash hits.
    if decay_timers:
        blind_base = jnp.maximum(perception.blind_ticks - jnp.int16(1), jnp.int16(0))
        deaf_base = jnp.maximum(perception.deaf_ticks - jnp.int16(1), jnp.int16(0))
    else:
        blind_base = perception.blind_ticks
        deaf_base = perception.deaf_ticks
    new_perception = perception._replace(
        blind_ticks=(blind_base + blind_add).astype(jnp.int16),
        deaf_ticks=(deaf_base + deaf_add).astype(jnp.int16),
        suppression=jnp.minimum(perception.suppression + supp_add, jnp.float32(MAX_LEVEL)),
    )

    return ExplosivesStepOut(
        agents=new_agents,
        perception=new_perception,
        world=new_world,
        blast_damage=total_blast_dmg,
        cache_damage=cache_dmg,
        breakable_damage=brk_blast_dmg,
    )


__all__ = [
    "DEFAULT_FRICTION",
    "DEFAULT_GRAVITY",
    "DEFAULT_RESTITUTION",
    "DEFAULT_THROW_BUSY_SECONDS",
    "DEFAULT_THROW_SPEED",
    "NUM_ORD_KINDS",
    "ORD_C4",
    "ORD_FLASH",
    "ORD_FRAG",
    "ORD_INCENDIARY",
    "ORD_NONE",
    "ORD_ROCKET",
    "ORD_SMOKE",
    "PRONE_THROW_SPEED",
    "ExplosivesStepOut",
    "ExplosivesTables",
    "OrdnanceAction",
    "default_explosives_tables",
    "step_explosives",
    "view_throw_velocity",
]
