"""Pure-JAX branchless dynamic doors, breakable windows/crates, and AABB queries.

Provides shared slab-intersection and overlap primitives used by sight, ballistics,
explosives, movement, and the fused step pipeline. When ``tables.door_bounds`` and
``tables.breakable_bounds`` are ``None``, callers skip all checks at trace time with
zero runtime overhead.

This module performs no JAX array allocation at import time and uses strictly
32-bit or narrower numeric dtypes (``float32``, ``int32``, ``int8``, ``bool``).
"""

from __future__ import annotations

from typing import Final

import jax
import jax.numpy as jnp

from mapgen.sim.core._cuda_ffi import cuda_ffi_available
from mapgen.sim.core._cuda_sim_step import cuda_doors_breakables_step
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    DEFAULT_BREAKABLE_CRATE_HP,
    DEFAULT_BREAKABLE_WINDOW_HP,
    DOOR_INTERACT_RANGE,
    AgentState,
    SimStaticTables,
    WorldDynamicState,
    valid_mask,
)

# Vertical offset above agent feet (world units) for door interaction distance checks.
_INTERACT_HEIGHT: Final = 36.0
# Epsilon for guarding parallel ray/segment components against division by zero.
_PARALLEL_EPS: Final = 1e-6


def _broadcast_bounds(raw: jax.Array, batch_size: int) -> jax.Array:
    """Normalize AABB bounds to ``float32[B, N, 6]`` ordered ``(mins, maxs)``."""
    arr = raw.astype(jnp.float32)
    if arr.ndim == 2:
        arr = jnp.broadcast_to(arr[None, :, :], (batch_size, arr.shape[0], 6))
    elif arr.ndim != 3 or arr.shape[-1] != 6:
        raise ValueError(f"Expected AABB bounds shape [N, 6] or [B, N, 6], got {raw.shape}")
    lo = jnp.minimum(arr[..., :3], arr[..., 3:])
    hi = jnp.maximum(arr[..., :3], arr[..., 3:])
    return jnp.concatenate([lo, hi], axis=-1).astype(jnp.float32)


def _broadcast_flag(
    raw: jax.Array | None,
    count: jax.Array,
    batch_size: int,
    cap: int,
) -> jax.Array:
    """Normalize validity flags to ``bool[B, cap]``, falling back to ``valid_mask(count, cap)``."""
    if raw is not None:
        arr = raw.astype(jnp.bool_)
        if arr.ndim == 1:
            return jnp.broadcast_to(arr[None, :], (batch_size, cap))
        return arr
    mask = jnp.asarray(valid_mask(count.astype(jnp.int32), cap), dtype=jnp.bool_)
    if mask.ndim == 1:
        return jnp.broadcast_to(mask[None, :], (batch_size, cap))
    return mask


def _broadcast_kind(raw: jax.Array | None, batch_size: int, cap: int) -> jax.Array:
    """Normalize breakable kind codes to ``int8[B, cap]`` (defaulting to window = 0)."""
    if raw is None:
        return jnp.zeros((batch_size, cap), dtype=jnp.int8)
    arr = raw.astype(jnp.int8)
    if arr.ndim == 1:
        return jnp.broadcast_to(arr[None, :], (batch_size, cap))
    return arr


def resolve_door_tables(tables: SimStaticTables, batch_size: int) -> tuple[jax.Array, jax.Array]:
    """Return batched ``(door_bounds[B, D, 6], door_valid[B, D])`` from ``tables``."""
    if tables.door_bounds is None:
        raise ValueError("tables.door_bounds must not be None")
    bounds = _broadcast_bounds(tables.door_bounds, batch_size)
    cap = int(bounds.shape[1])
    valid = _broadcast_flag(tables.door_valid, tables.num_doors, batch_size, cap)
    return bounds, valid


def _resolve_door_openable(tables: SimStaticTables, door_valid: jax.Array, batch_size: int) -> jax.Array:
    """Return batched ``bool[B, D]`` mask of valid doors that players may open."""
    if tables.door_player_openable is None:
        return door_valid
    arr = tables.door_player_openable.astype(jnp.bool_)
    if arr.ndim == 1:
        arr = jnp.broadcast_to(arr[None, :], (batch_size, int(door_valid.shape[1])))
    return door_valid & arr


def resolve_breakable_tables(
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return batched ``(bounds[B, K, 6], kind[B, K], valid[B, K])`` from ``tables``."""
    if tables.breakable_bounds is None:
        raise ValueError("tables.breakable_bounds must not be None")
    bounds = _broadcast_bounds(tables.breakable_bounds, batch_size)
    cap = int(bounds.shape[1])
    kind = _broadcast_kind(tables.breakable_kind, batch_size, cap)
    valid = _broadcast_flag(tables.breakable_valid, tables.num_breakables, batch_size, cap)
    return bounds, kind, valid


def active_door_blocks(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(door_bounds[B, D, 6], door_blocking[B, D])`` for currently closed valid doors."""
    bounds, valid = resolve_door_tables(tables, batch_size)
    d_cap = int(bounds.shape[1])
    if int(world.door_open.shape[1]) != d_cap:
        raise ValueError(f"door_open width {world.door_open.shape[1]} does not match door_bounds width {d_cap}")
    blocking = valid & (~world.door_open.astype(jnp.bool_))
    return bounds, blocking


def active_breakable_blocks(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch_size: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return ``(bounds[B, K, 6], kind[B, K], intact[B, K])`` for intact valid breakables."""
    bounds, kind, valid = resolve_breakable_tables(tables, batch_size)
    k_cap = int(bounds.shape[1])
    if int(world.breakable_hp.shape[1]) != k_cap:
        raise ValueError(
            f"breakable_hp width {world.breakable_hp.shape[1]} does not match breakable_bounds width {k_cap}"
        )
    intact = valid & (world.breakable_hp.astype(jnp.float32) > jnp.float32(0.0))
    return bounds, kind, intact


def initial_breakable_hp(tables: SimStaticTables, batch_size: int, cap: int) -> jax.Array:
    """Return starting ``float32[B, cap]`` HP for valid breakables (zeros when absent)."""
    if tables.breakable_bounds is None:
        return jnp.zeros((batch_size, cap), dtype=jnp.float32)
    _, kind, valid = resolve_breakable_tables(tables, batch_size)
    default_hp = jnp.where(
        kind == jnp.int8(BREAKABLE_CRATE),
        jnp.float32(DEFAULT_BREAKABLE_CRATE_HP),
        jnp.float32(DEFAULT_BREAKABLE_WINDOW_HP),
    )
    return jnp.where(valid, default_hp, jnp.float32(0.0)).astype(jnp.float32)


def ray_hits_aabb(
    origin: jax.Array,
    direction: jax.Array,
    max_dist: jax.Array,
    bounds: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Branchless slab-method ray-vs-AABB test returning ``(hit, t_enter)``.

    Args:
        origin: Ray origins ``[..., 3]``.
        direction: Ray directions ``[..., 3]`` (scaled so ``t`` matches ``max_dist`` units).
        max_dist: Maximum parametric distance ``[...]``.
        bounds: Axis-aligned boxes ``[..., 6]`` ordered ``(xmin, ymin, zmin, xmax, ymax, zmax)``.
    """
    orig = origin.astype(jnp.float32)
    d = direction.astype(jnp.float32)
    limit = jnp.asarray(max_dist, dtype=jnp.float32)
    lo = bounds[..., :3].astype(jnp.float32)
    hi = bounds[..., 3:].astype(jnp.float32)

    eps = jnp.float32(_PARALLEL_EPS)
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    pos_inf = jnp.float32(jnp.inf)
    neg_inf = jnp.float32(-jnp.inf)

    has_d = jnp.abs(d) > eps
    safe_d = jnp.where(has_d, d, one)
    t0 = (lo - orig) / safe_d
    t1 = (hi - orig) / safe_d
    inside_slab = (orig >= lo) & (orig <= hi)

    t_min_axis = jnp.where(has_d, jnp.minimum(t0, t1), jnp.where(inside_slab, zero, pos_inf))
    t_max_axis = jnp.where(has_d, jnp.maximum(t0, t1), jnp.where(inside_slab, limit[..., None], neg_inf))

    t_enter = jnp.maximum(zero, jnp.max(t_min_axis, axis=-1))
    t_exit = jnp.minimum(limit, jnp.min(t_max_axis, axis=-1))
    hit = t_enter <= t_exit
    return hit, jnp.where(hit, t_enter, pos_inf).astype(jnp.float32)


def segment_intersects_aabb(p0: jax.Array, p1: jax.Array, bounds: jax.Array) -> jax.Array:
    """Branchless slab-method test whether segment ``[p0, p1]`` intersects ``bounds``."""
    hit, _ = ray_hits_aabb(p0, p1 - p0, jnp.float32(1.0), bounds)
    return hit


def point_to_aabb_dist_sq(point: jax.Array, bounds: jax.Array) -> jax.Array:
    """Return squared Euclidean distance from ``point[..., 3]`` to AABB ``bounds[..., 6]``."""
    p = point.astype(jnp.float32)
    lo = bounds[..., :3].astype(jnp.float32)
    hi = bounds[..., 3:].astype(jnp.float32)
    clamped = jnp.clip(p, lo, hi)
    diff = p - clamped
    return jnp.sum(diff * diff, axis=-1).astype(jnp.float32)


def footprint_overlaps_aabb(
    xy: jax.Array,
    z_lo: jax.Array,
    z_hi: jax.Array,
    radius: float,
    bounds: jax.Array,
) -> jax.Array:
    """Test strict overlap between an agent axis-aligned box and obstacle AABBs.

    ``xy`` has shape ``[..., 2]``, ``z_lo``/``z_hi`` have shape ``[...]``, and
    ``bounds`` broadcasts with ``xy[..., None, :]`` over the trailing obstacle axis.
    """
    r = jnp.float32(radius)
    ax_lo = xy[..., None, 0] - r
    ax_hi = xy[..., None, 0] + r
    ay_lo = xy[..., None, 1] - r
    ay_hi = xy[..., None, 1] + r
    az_lo = z_lo[..., None].astype(jnp.float32)
    az_hi = z_hi[..., None].astype(jnp.float32)

    bx_lo = bounds[..., 0]
    by_lo = bounds[..., 1]
    bz_lo = bounds[..., 2]
    bx_hi = bounds[..., 3]
    by_hi = bounds[..., 4]
    bz_hi = bounds[..., 5]
    return (ax_hi > bx_lo) & (ax_lo < bx_hi) & (ay_hi > by_lo) & (ay_lo < by_hi) & (az_hi > bz_lo) & (az_lo < bz_hi)


def step_doors_and_breakables(
    agents: AgentState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    *,
    stage_advanced: jax.Array | None = None,
    bullet_breakable_damage: jax.Array | None = None,
    blast_breakable_damage: jax.Array | None = None,
    door_interact_range: float = DOOR_INTERACT_RANGE,
    use_cuda_ffi: bool | None = None,
) -> WorldDynamicState:
    """Update dynamic door open states and breakable hit points without branching.

    Closed valid player-openable doors open when any alive, active agent enters
    ``door_interact_range`` (or when ``stage_advanced`` is ``True`` for the lane).
    Non-openable doors (where ``tables.door_player_openable`` is ``False``) remain
    closed even on proximity or stage advance. When ``tables.door_player_openable``
    is ``None``, all valid doors are treated as player-openable. Intact valid
    breakables take accumulated bullet and explosive blast damage and clamp at
    ``0.0`` once broken. Returns ``world`` unchanged when both optional geometry
    tables are ``None``.
    """
    if tables.door_bounds is None and tables.breakable_bounds is None:
        return world

    if (
        use_cuda_ffi is not False
        and (not bool(jax.config.jax_disable_jit))
        and (use_cuda_ffi is True or cuda_ffi_available())
    ):
        return cuda_doors_breakables_step(
            agents,
            world,
            tables,
            stage_advanced=stage_advanced,
            bullet_breakable_damage=bullet_breakable_damage,
            blast_breakable_damage=blast_breakable_damage,
            door_interact_range=door_interact_range,
        )

    batch_size = int(agents.alive.shape[0])
    next_door_open = world.door_open
    next_breakable_hp = world.breakable_hp

    if tables.door_bounds is not None:
        door_bounds, door_valid = resolve_door_tables(tables, batch_size)
        can_open = _resolve_door_openable(tables, door_valid, batch_size)
        live = agents.active_mask & agents.alive
        torso = agents.pos.astype(jnp.float32) + jnp.asarray([0.0, 0.0, _INTERACT_HEIGHT], dtype=jnp.float32)
        dist_sq = point_to_aabb_dist_sq(torso[:, :, None, :], door_bounds[:, None, :, :])
        in_reach = live[:, :, None] & (dist_sq <= jnp.float32(door_interact_range * door_interact_range))
        agent_opens = jnp.any(in_reach, axis=1)
        if stage_advanced is not None:
            stage_opens = jnp.asarray(stage_advanced, dtype=jnp.bool_)[:, None]
            should_open = agent_opens | stage_opens
        else:
            should_open = agent_opens
        next_door_open = jnp.where(
            can_open,
            world.door_open.astype(jnp.bool_) | should_open,
            world.door_open.astype(jnp.bool_),
        ).astype(jnp.bool_)

    if tables.breakable_bounds is not None:
        _, _, brk_intact = active_breakable_blocks(world, tables, batch_size)
        _, _, brk_valid = resolve_breakable_tables(tables, batch_size)
        total_dmg = jnp.zeros_like(world.breakable_hp, dtype=jnp.float32)
        if bullet_breakable_damage is not None:
            total_dmg = total_dmg + jnp.maximum(bullet_breakable_damage.astype(jnp.float32), jnp.float32(0.0))
        if blast_breakable_damage is not None:
            total_dmg = total_dmg + jnp.maximum(blast_breakable_damage.astype(jnp.float32), jnp.float32(0.0))
        cur_hp = world.breakable_hp.astype(jnp.float32)
        damaged_hp = jnp.maximum(cur_hp - total_dmg, jnp.float32(0.0))
        next_breakable_hp = jnp.where(
            brk_intact,
            damaged_hp,
            jnp.where(brk_valid, jnp.float32(0.0), cur_hp),
        ).astype(jnp.float32)

    return world._replace(door_open=next_door_open, breakable_hp=next_breakable_hp)


__all__ = [
    "active_breakable_blocks",
    "active_door_blocks",
    "footprint_overlaps_aabb",
    "initial_breakable_hp",
    "point_to_aabb_dist_sq",
    "ray_hits_aabb",
    "resolve_breakable_tables",
    "resolve_door_tables",
    "segment_intersects_aabb",
    "step_doors_and_breakables",
]
