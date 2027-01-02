"""Fused Pallas-Triton GPU kernels for ``mapgen.sim.core.movement`` with CPU interpret support.

Accelerates the dominant memory-bound grid and table lookups inside ``step_movement``:
- ``sample_headroom_pallas``: multi-floor ``HullField`` ceiling headroom query with
  per-block short-circuiting when no agent in the block is rising.
- ``lean_wall_blocked_pallas``: 3-line lean sweep with per-block short-circuiting when no
  agent in the block requests a lean.
- ``integrate_substeps_pallas``: fused multi-substep velocity integration, wall-slide
  (with full -> X -> Y short-circuiting), dynamic door/breakable AABB checks (with
  per-lane obstacle flag early-out), airborne ceiling checks, gravity, landing, and fall
  damage in a single kernel launch.
- ``wall_slide_step_pallas``: fused single wall-slide step.
- ``update_area_indices_pallas``: fused ``area_grid`` K-slot candidate lookup and nearest
  nav-area center search in registers without materializing ``[B, A, K, 3]`` tensors.
- ``separation_slide_and_area_pallas``: per-lane fused pairwise separation + zero-delta-
  gated wall-slide + ``area_grid`` nearest-area search in one kernel launch.

All kernels process ``PALLAS_BLOCK_SIZE = 64`` agents per Triton program over flattened
``N = B * A`` agents with masked boundary loads and padded coalesced stores so arbitrary
``(B, A)`` shapes work cleanly on GPU and in CPU ``interpret=True`` mode.
"""

from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl

from mapgen.sim import jumping, settings, weightmotion
from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    resolve_breakable_tables,
    resolve_door_tables,
)
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import NO_INDEX, STANCE_CROUCH, SimStaticTables, WorldDynamicState
from mapgen.sim.hullfield import GRAVITY, STANCE_HEIGHTS, STEP_HEIGHT
from mapgen.sim.keepapart import PUSH as KEEPAPART_PUSH
from mapgen.sim.keepapart import REACH as KEEPAPART_REACH

PALLAS_BLOCK_SIZE: Final[int] = 64
_AIR_TOUCH_TOLERANCE: Final[float] = 1e-3
_LEAN_SHOT_LEFT_STAND_Y: Final[float] = 14.0
_LEAN_SHOT_LEFT_STAND_Z: Final[float] = -11.0
_LEAN_SHOT_LEFT_CROUCH_Y: Final[float] = 11.0
_LEAN_SHOT_LEFT_CROUCH_Z: Final[float] = -2.0
_LEAN_SHOT_RIGHT_STAND_Y: Final[float] = -27.0
_LEAN_SHOT_RIGHT_STAND_Z: Final[float] = -11.0
_LEAN_SHOT_RIGHT_CROUCH_Y: Final[float] = -25.0
_LEAN_SHOT_RIGHT_CROUCH_Z: Final[float] = -2.0
_LEAN_BOX_HALF: Final[float] = 12.0


@dataclass(frozen=True, slots=True)
class _HullCfg:
    batched: bool
    num_layers: int
    grid_w: int
    grid_h: int
    cell_size: float
    body_radius: float
    span: int


@dataclass(frozen=True, slots=True)
class _DynamicObstacles:
    num_doors: int
    doors_batched: bool
    door_bounds: jax.Array  # float32[D, 6] or [B*D, 6]
    door_blocking: jax.Array  # uint8[B, D]
    num_breakables: int
    breakables_batched: bool
    brk_bounds: jax.Array  # float32[K, 6] or [B*K, 6]
    brk_intact: jax.Array  # uint8[B, K]
    lane_obs_flags: jax.Array  # uint8[B]  bit0=any door blocking, bit1=any breakable intact


def _any_lane_triton(mask: jax.Array) -> jax.Array:
    """Triton-safe vector any-reduction avoiding ``jnp.any`` lowering issues."""
    return jnp.max(mask.astype(jnp.int32)) > jnp.int32(0)


def _compiler_params(*, interpret: bool, num_warps: int = 2) -> Any:
    """Build Pallas-Triton ``CompilerParams`` on GPU runs, or ``None`` for interpret mode."""
    if interpret or not pallas_triton_available():
        return None
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    return triton_mod.CompilerParams(num_warps=num_warps)


def supports_pallas_multifloor(tables: SimStaticTables) -> bool:
    """Return ``True`` when ``tables`` carries 3D/4D float ``hull_grid`` and matching ``hull_free``."""
    hg = tables.hull_grid
    hf = tables.hull_free
    if hg is None or hf is None:
        return False
    if hg.ndim not in (3, 4) or hf.shape != hg.shape:
        return False
    return bool(jnp.issubdtype(hg.dtype, jnp.floating)) and bool(jnp.issubdtype(hf.dtype, jnp.floating))


def supports_pallas_area_grid(tables: SimStaticTables) -> bool:
    """Return ``True`` when ``tables`` carries an ``area_grid`` and ``area_grid_meta``."""
    return (
        tables.area_grid is not None
        and tables.area_grid_meta is not None
        and tables.area_grid.ndim in (3, 4)
        and int(tables.area_grid.shape[-1]) >= 1
    )


def _flatten_hull_pair(
    hull_grid: jax.Array,
    hull_free: jax.Array,
    *,
    cell_size: float,
    body_radius: float,
) -> tuple[jax.Array, jax.Array, _HullCfg]:
    """Flatten 3D ``[L, W, H]`` or 4D ``[B, L, W, H]`` hull grids to 2D ``[*, H]``."""
    batched = hull_grid.ndim == 4
    if batched:
        b, num_layers, grid_w, grid_h = (int(d) for d in hull_grid.shape)
        g2d = hull_grid.astype(jnp.float32).reshape(b * num_layers * grid_w, grid_h)
        f2d = hull_free.astype(jnp.float32).reshape(b * num_layers * grid_w, grid_h)
    else:
        num_layers, grid_w, grid_h = (int(d) for d in hull_grid.shape)
        g2d = hull_grid.astype(jnp.float32).reshape(num_layers * grid_w, grid_h)
        f2d = hull_free.astype(jnp.float32).reshape(num_layers * grid_w, grid_h)
    span = max(1, round(2.0 * float(body_radius) / float(cell_size)) + 1)
    cfg = _HullCfg(
        batched=batched,
        num_layers=num_layers,
        grid_w=grid_w,
        grid_h=grid_h,
        cell_size=float(cell_size),
        body_radius=float(body_radius),
        span=span,
    )
    return g2d, f2d, cfg


def _prepare_dynamic_obstacles(
    tables: SimStaticTables,
    world: WorldDynamicState | None,
    batch_size: int,
) -> _DynamicObstacles:
    """Normalize optional doors and breakables into flat GPU-friendly buffers."""
    dummy_bounds = jnp.zeros((1, 6), dtype=jnp.float32)
    dummy_flags = jnp.zeros((batch_size, 1), dtype=jnp.uint8)

    if world is not None and tables.door_bounds is not None:
        door_bounds_b, door_blocking_b = active_door_blocks(world, tables, batch_size)
        num_doors = int(door_bounds_b.shape[1])
        doors_batched = tables.door_bounds.ndim == 3
        if doors_batched:
            door_bounds_flat = door_bounds_b.astype(jnp.float32).reshape(batch_size * num_doors, 6)
        else:
            raw_b, _ = resolve_door_tables(tables, 1)
            door_bounds_flat = raw_b[0].astype(jnp.float32)
        door_blocking_u8 = door_blocking_b.astype(jnp.uint8)
        has_door_u8 = jnp.any(door_blocking_b, axis=-1).astype(jnp.uint8)
    else:
        num_doors = 0
        doors_batched = False
        door_bounds_flat = dummy_bounds
        door_blocking_u8 = dummy_flags
        has_door_u8 = jnp.zeros((batch_size,), dtype=jnp.uint8)

    if world is not None and tables.breakable_bounds is not None:
        brk_bounds_b, _, brk_intact_b = active_breakable_blocks(world, tables, batch_size)
        num_breakables = int(brk_bounds_b.shape[1])
        breakables_batched = tables.breakable_bounds.ndim == 3
        if breakables_batched:
            brk_bounds_flat = brk_bounds_b.astype(jnp.float32).reshape(batch_size * num_breakables, 6)
        else:
            raw_k, _, _ = resolve_breakable_tables(tables, 1)
            brk_bounds_flat = raw_k[0].astype(jnp.float32)
        brk_intact_u8 = brk_intact_b.astype(jnp.uint8)
        has_brk_u8 = jnp.where(jnp.any(brk_intact_b, axis=-1), jnp.uint8(2), jnp.uint8(0))
    else:
        num_breakables = 0
        breakables_batched = False
        brk_bounds_flat = dummy_bounds
        brk_intact_u8 = dummy_flags
        has_brk_u8 = jnp.zeros((batch_size,), dtype=jnp.uint8)

    return _DynamicObstacles(
        num_doors=num_doors,
        doors_batched=doors_batched,
        door_bounds=door_bounds_flat,
        door_blocking=door_blocking_u8,
        num_breakables=num_breakables,
        breakables_batched=breakables_batched,
        brk_bounds=brk_bounds_flat,
        brk_intact=brk_intact_u8,
        lane_obs_flags=(has_door_u8 | has_brk_u8).astype(jnp.uint8),
    )


def _hull_row_index(b_idx: jax.Array, layer_idx: int, safe_gx: jax.Array, cfg: _HullCfg) -> jax.Array:
    """Compute flattened row index into ``[L*W, H]`` or ``[B*L*W, H]`` hull grid."""
    if cfg.batched:
        return (b_idx * jnp.int32(cfg.num_layers) + jnp.int32(layer_idx)) * jnp.int32(cfg.grid_w) + safe_gx
    return jnp.int32(layer_idx * cfg.grid_w) + safe_gx


def _triton_sample_hullfield_floor(
    hull_refs: tuple[Any, Any],
    *,
    px: jax.Array,
    py: jax.Array,
    cur_z: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    b_idx: jax.Array,
    max_rise: jax.Array,
    body_h: jax.Array,
    active_mask: jax.Array,
    cfg: _HullCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate multi-floor ``HullField`` walkability and support height in registers."""
    hull_grid_ref, hull_free_ref = hull_refs
    inv_cell = jnp.float32(1.0 / cfg.cell_size)
    cs = jnp.float32(cfg.cell_size)
    r = jnp.float32(cfg.body_radius)
    half = jnp.float32(0.5)
    air_tol = jnp.float32(_AIR_TOUCH_TOLERANCE)
    nan_f = jnp.float32(jnp.nan)
    neg_big = jnp.float32(-1e30)
    limit_z = cur_z + max_rise

    base_x = jnp.floor((px - r - ox) * inv_cell - half).astype(jnp.int32) + jnp.int32(1)
    base_y = jnp.floor((py - r - oy) * inv_cell - half).astype(jnp.int32) + jnp.int32(1)
    px_hi = px + r
    py_hi = py + r

    init_carry = (
        active_mask,
        jnp.zeros_like(active_mask),
        jnp.full_like(cur_z, neg_big),
    )

    def cell_body(
        cell_i: jax.Array,
        carry: tuple[jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array]:
        all_ok, has_sup, sup = carry
        ix_off = cell_i // jnp.int32(cfg.span)
        iy_off = cell_i - ix_off * jnp.int32(cfg.span)
        gx = base_x + ix_off
        gy = base_y + iy_off
        cx = ox + (gx.astype(jnp.float32) + half) * cs
        cy = oy + (gy.astype(jnp.float32) + half) * cs
        near = (cx <= px_hi) & (cy <= py_hi)
        inside = (
            (gx >= jnp.int32(0)) & (gx < jnp.int32(cfg.grid_w)) & (gy >= jnp.int32(0)) & (gy < jnp.int32(cfg.grid_h))
        )
        load_mask = all_ok & near & inside
        safe_gx = jnp.clip(gx, jnp.int32(0), jnp.int32(cfg.grid_w - 1))
        safe_gy = jnp.clip(gy, jnp.int32(0), jnp.int32(cfg.grid_h - 1))

        cell_ok = jnp.zeros_like(active_mask)
        pt_floor = jnp.full_like(cur_z, neg_big)
        for layer_idx in range(cfg.num_layers):
            row = _hull_row_index(b_idx, layer_idx, safe_gx, cfg)
            f_l = load_fn(hull_grid_ref.at[row, safe_gy], mask=load_mask, other=nan_f)
            free_l = load_fn(hull_free_ref.at[row, safe_gy], mask=load_mask, other=nan_f)
            reachable = load_mask & jnp.isfinite(f_l) & (f_l <= limit_z)
            clears = jnp.isfinite(free_l) & (((f_l + free_l) + air_tol) >= (jnp.maximum(cur_z, f_l) + body_h))
            layer_ok = reachable & clears
            pt_floor = jnp.where(layer_ok & ((~cell_ok) | (f_l > pt_floor)), f_l, pt_floor)
            cell_ok = cell_ok | layer_ok

        next_all_ok = all_ok & ((~near) | cell_ok)
        near_ok = all_ok & near & cell_ok
        next_sup = jnp.where(near_ok & ((~has_sup) | (pt_floor > sup)), pt_floor, sup)
        return next_all_ok, has_sup | near_ok, next_sup

    all_ok, has_sup, sup = jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.span * cfg.span), cell_body, init_carry)
    out_sup = jnp.where(has_sup, sup, cur_z)
    return all_ok & has_sup & (out_sup <= limit_z), out_sup


def _triton_sample_ceiling_and_headroom(
    hull_refs: tuple[Any, Any],
    *,
    px: jax.Array,
    py: jax.Array,
    cur_z: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    b_idx: jax.Array,
    max_rise: jax.Array,
    active_mask: jax.Array,
    cfg: _HullCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate multi-floor ``(ceiling_z, headroom)`` over footprint cells in registers."""
    hull_grid_ref, hull_free_ref = hull_refs
    inv_cell = jnp.float32(1.0 / cfg.cell_size)
    cs = jnp.float32(cfg.cell_size)
    r = jnp.float32(cfg.body_radius)
    half = jnp.float32(0.5)
    nan_f = jnp.float32(jnp.nan)
    pos_inf = jnp.float32(jnp.inf)
    neg_big = jnp.float32(-1e30)
    limit_z = cur_z + max_rise

    base_x = jnp.floor((px - r - ox) * inv_cell - half).astype(jnp.int32) + jnp.int32(1)
    base_y = jnp.floor((py - r - oy) * inv_cell - half).astype(jnp.int32) + jnp.int32(1)
    px_hi = px + r
    py_hi = py + r

    init_carry = (
        jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
        jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
    )

    def cell_body(cell_i: jax.Array, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        min_ceil, min_head = carry
        ix_off = cell_i // jnp.int32(cfg.span)
        iy_off = cell_i - ix_off * jnp.int32(cfg.span)
        gx = base_x + ix_off
        gy = base_y + iy_off
        cx = ox + (gx.astype(jnp.float32) + half) * cs
        cy = oy + (gy.astype(jnp.float32) + half) * cs
        near = (cx <= px_hi) & (cy <= py_hi)
        inside = (
            (gx >= jnp.int32(0)) & (gx < jnp.int32(cfg.grid_w)) & (gy >= jnp.int32(0)) & (gy < jnp.int32(cfg.grid_h))
        )
        load_mask = active_mask & near & inside
        safe_gx = jnp.clip(gx, jnp.int32(0), jnp.int32(cfg.grid_w - 1))
        safe_gy = jnp.clip(gy, jnp.int32(0), jnp.int32(cfg.grid_h - 1))

        has_layer = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        best_floor = jnp.full((PALLAS_BLOCK_SIZE,), neg_big, dtype=jnp.float32)
        best_free = jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32)
        for layer_idx in range(cfg.num_layers):
            row = _hull_row_index(b_idx, layer_idx, safe_gx, cfg)
            f_l = load_fn(hull_grid_ref.at[row, safe_gy], mask=load_mask, other=nan_f)
            free_l = load_fn(hull_free_ref.at[row, safe_gy], mask=load_mask, other=nan_f)
            ceil_l = f_l + free_l
            valid = load_mask & jnp.isfinite(f_l) & (f_l <= limit_z) & (ceil_l > cur_z)
            better = valid & ((~has_layer) | (f_l > best_floor))
            best_floor = jnp.where(better, f_l, best_floor)
            best_free = jnp.where(better, free_l, best_free)
            has_layer = has_layer | valid

        layer_ceil = best_floor + best_free
        layer_head = layer_ceil - jnp.maximum(cur_z, best_floor)
        return (
            jnp.where(has_layer, jnp.minimum(min_ceil, layer_ceil), min_ceil),
            jnp.where(has_layer, jnp.minimum(min_head, layer_head), min_head),
        )

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(cfg.span * cfg.span), cell_body, init_carry)


def _triton_check_aabb_list(
    bounds_ref: Any,
    flag_ref: Any,
    *,
    count: int,
    batched: bool,
    aabb: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    active_mask: jax.Array,
    blocked: jax.Array,
    load_fn: Any,
) -> jax.Array:
    """Loop over ``count`` dynamic AABB obstacles (doors or breakables) in registers."""
    if count <= 0:
        return blocked
    ax_lo, ax_hi, ay_lo, ay_hi, az_lo, az_hi = aabb
    zero = jnp.float32(0.0)

    def body(i: jax.Array, cur_blocked: jax.Array) -> jax.Array:
        need = active_mask & (~cur_blocked)
        flag_u8 = load_fn(flag_ref.at[b_idx, i], mask=need, other=jnp.uint8(0))
        chk = need & (flag_u8 != jnp.uint8(0))
        row = b_idx * jnp.int32(count) + i if batched else jnp.broadcast_to(i, b_idx.shape)
        bx_lo = load_fn(bounds_ref.at[row, 0], mask=chk, other=zero)
        by_lo = load_fn(bounds_ref.at[row, 1], mask=chk, other=zero)
        bz_lo = load_fn(bounds_ref.at[row, 2], mask=chk, other=zero)
        bx_hi = load_fn(bounds_ref.at[row, 3], mask=chk, other=zero)
        by_hi = load_fn(bounds_ref.at[row, 4], mask=chk, other=zero)
        bz_hi = load_fn(bounds_ref.at[row, 5], mask=chk, other=zero)
        hit = (
            chk
            & (ax_hi > bx_lo)
            & (ax_lo < bx_hi)
            & (ay_hi > by_lo)
            & (ay_lo < by_hi)
            & (az_hi > bz_lo)
            & (az_lo < bz_hi)
        )
        return cur_blocked | hit

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(count), body, blocked)


def _triton_check_footprint(
    hull_refs: tuple[Any, Any],
    obs_refs: tuple[Any, Any, Any, Any, Any],
    *,
    px: jax.Array,
    py: jax.Array,
    cur_z: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    b_idx: jax.Array,
    max_rise: jax.Array,
    body_h: jax.Array,
    active_mask: jax.Array,
    cfg: _HullCfg,
    obs: _DynamicObstacles,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Check multi-floor hull walkability plus dynamic door/breakable blocking."""
    base_ok, sup_z = _triton_sample_hullfield_floor(
        hull_refs,
        px=px,
        py=py,
        cur_z=cur_z,
        ox=ox,
        oy=oy,
        b_idx=b_idx,
        max_rise=max_rise,
        body_h=body_h,
        active_mask=active_mask,
        cfg=cfg,
        load_fn=load_fn,
    )
    if obs.num_doors == 0 and obs.num_breakables == 0:
        return base_ok, sup_z
    door_b_ref, door_blk_ref, brk_b_ref, brk_int_ref, lane_flags_ref = obs_refs
    lflags = load_fn(lane_flags_ref.at[b_idx], mask=base_ok, other=jnp.uint8(0)).astype(jnp.int32)
    has_door = (lflags & jnp.int32(1)) != jnp.int32(0)
    has_brk = (lflags & jnp.int32(2)) != jnp.int32(0)
    r = jnp.float32(cfg.body_radius)
    aabb = (px - r, px + r, py - r, py + r, cur_z + jnp.float32(1.0), cur_z + jnp.maximum(body_h, jnp.float32(2.0)))
    blocked = jnp.zeros_like(base_ok)
    if obs.num_doors > 0:
        door_active = base_ok & has_door
        blocked = jax.lax.cond(
            _any_lane_triton(door_active),
            lambda: _triton_check_aabb_list(
                door_b_ref,
                door_blk_ref,
                count=obs.num_doors,
                batched=obs.doors_batched,
                aabb=aabb,
                b_idx=b_idx,
                active_mask=door_active,
                blocked=blocked,
                load_fn=load_fn,
            ),
            lambda: blocked,
        )
    if obs.num_breakables > 0:
        brk_active = base_ok & (~blocked) & has_brk
        blocked = jax.lax.cond(
            _any_lane_triton(brk_active),
            lambda: _triton_check_aabb_list(
                brk_b_ref,
                brk_int_ref,
                count=obs.num_breakables,
                batched=obs.breakables_batched,
                aabb=aabb,
                b_idx=b_idx,
                active_mask=brk_active,
                blocked=blocked,
                load_fn=load_fn,
            ),
            lambda: blocked,
        )
    return base_ok & (~blocked), sup_z


def _triton_wall_slide_step(
    hull_refs: tuple[Any, Any],
    obs_refs: tuple[Any, Any, Any, Any, Any],
    *,
    px: jax.Array,
    py: jax.Array,
    dx: jax.Array,
    dy: jax.Array,
    cur_z: jax.Array,
    on_ground: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    b_idx: jax.Array,
    body_h: jax.Array,
    active_mask: jax.Array,
    cfg: _HullCfg,
    obs: _DynamicObstacles,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Attempt full move -> X slide -> Y slide -> stay with per-block short-circuiting."""
    max_rise = jnp.where(on_ground, jnp.float32(STEP_HEIGHT), jnp.float32(_AIR_TOUCH_TOLERANCE))
    cand_full_x = px + dx
    cand_full_y = py + dy

    def _chk(cx: jax.Array, cy: jax.Array, mask: jax.Array) -> tuple[jax.Array, jax.Array]:
        return _triton_check_footprint(
            hull_refs,
            obs_refs,
            px=cx,
            py=cy,
            cur_z=cur_z,
            ox=ox,
            oy=oy,
            b_idx=b_idx,
            max_rise=max_rise,
            body_h=body_h,
            active_mask=mask,
            cfg=cfg,
            obs=obs,
            load_fn=load_fn,
        )

    ok_full, z_full = _chk(cand_full_x, cand_full_y, active_mask)
    need_x = active_mask & (~ok_full)
    ok_x, z_x = jax.lax.cond(
        _any_lane_triton(need_x),
        lambda: _chk(cand_full_x, py, need_x),
        lambda: (jnp.zeros_like(active_mask), cur_z),
    )
    need_y = need_x & (~ok_x)
    ok_y, z_y = jax.lax.cond(
        _any_lane_triton(need_y),
        lambda: _chk(px, cand_full_y, need_y),
        lambda: (jnp.zeros_like(active_mask), cur_z),
    )

    new_x = jnp.where(ok_full, cand_full_x, jnp.where(ok_x, cand_full_x, px))
    new_y = jnp.where(ok_full, cand_full_y, jnp.where(ok_x, py, jnp.where(ok_y, cand_full_y, py)))
    new_z = jnp.where(ok_full, z_full, jnp.where(ok_x, z_x, jnp.where(ok_y, z_y, cur_z)))
    return new_x, new_y, new_z


def _triton_velocity_substep(
    vx: jax.Array,
    vy: jax.Array,
    *,
    udx: jax.Array,
    udy: jax.Array,
    wish_s: jax.Array,
    cap_s: jax.Array,
    og: jax.Array,
    live_m: jax.Array,
    low_stop: jax.Array,
    h_f: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Update horizontal velocity in registers with Source-style friction and acceleration."""
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    eps = jnp.float32(1e-6)
    speed = jnp.sqrt(vx * vx + vy * vy)
    stop_s = jnp.where(low_stop, jnp.float32(weightmotion.STOP_SPEED_LOW), jnp.float32(weightmotion.STOP_SPEED))
    control = jnp.maximum(speed, stop_s)
    drop = control * jnp.float32(weightmotion.FRICTION[0][1]) * h_f
    new_speed = jnp.maximum(speed - drop, zero)
    scale = jnp.where(speed > eps, new_speed / jnp.maximum(speed, eps), zero)
    gvx = vx * scale
    gvy = vy * scale

    cur_along = gvx * udx + gvy * udy
    add_s = jnp.maximum(wish_s - cur_along, zero)
    accel_s = jnp.minimum(
        jnp.float32(weightmotion.ACCELERATION[0][1])
        * jnp.maximum(wish_s, jnp.float32(weightmotion.ACCELERATE_FLOOR))
        * h_f,
        add_s,
    )
    gvx = gvx + udx * accel_s
    gvy = gvy + udy * accel_s

    air_along = vx * udx + vy * udy
    air_cap = jnp.minimum(wish_s, jnp.float32(weightmotion.AIR_GAIN_SPEED))
    air_add = jnp.maximum(air_cap - air_along, zero)
    air_step = jnp.minimum(jnp.float32(weightmotion.AIR_ACCELERATION) * wish_s * h_f, air_add)
    avx = vx + udx * air_step
    avy = vy + udy * air_step

    bvx = jnp.where(og, gvx, avx)
    bvy = jnp.where(og, gvy, avy)
    bspeed = jnp.sqrt(bvx * bvx + bvy * bvy)
    cscale = jnp.where(bspeed > cap_s, cap_s / jnp.maximum(bspeed, eps), one)
    return jnp.where(live_m, bvx * cscale, zero), jnp.where(live_m, bvy * cscale, zero)


def _triton_vertical_substep(
    hull_refs: tuple[Any, Any],
    *,
    new_x: jax.Array,
    new_y: jax.Array,
    pz: jax.Array,
    vz_v: jax.Array,
    floor_z: jax.Array,
    og: jax.Array,
    air_j: jax.Array,
    fall_z: jax.Array,
    on_lad: jax.Array,
    lad_v: jax.Array,
    live_m: jax.Array,
    init_og: jax.Array,
    init_air: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    b_idx: jax.Array,
    bh: jax.Array,
    h_f: jax.Array,
    cfg: _HullCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Advance vertical gravity, ceiling cap, landing, and fall damage for one substep."""
    zero = jnp.float32(0.0)
    half = jnp.float32(0.5)
    nan_f = jnp.float32(jnp.nan)
    pos_inf = jnp.float32(jnp.inf)
    step_h_f = jnp.float32(STEP_HEIGHT)
    fall_vals = settings.GAME_VALUES
    fall_safe_f = jnp.float32(fall_vals.fall_speed_safe)
    fall_scale_f = jnp.float32(jumping.FALL_FULL_HEALTH / (fall_vals.fall_speed_fatal - fall_vals.fall_speed_safe))
    fall_thresh_f = jnp.float32(fall_vals.fall_damage_threshold)

    next_vz_air = vz_v - jnp.float32(GRAVITY) * h_f
    pred_z_air = pz + half * (vz_v + next_vz_air) * h_f
    drops_off = og & ((pz - floor_z) > step_h_f)
    in_air = (~on_lad) & ((~og) | drops_off)
    tracked_fall = jnp.where(jnp.isfinite(fall_z), jnp.maximum(fall_z, pz), pz)
    fall_z_mid = jnp.where(drops_off, pz, jnp.where(in_air, tracked_fall, fall_z))

    need_ceil = live_m & in_air & (pred_z_air > pz)
    ceil_rise = jnp.where(og, step_h_f, jnp.float32(_AIR_TOUCH_TOLERANCE))
    ceiling_z = jax.lax.cond(
        _any_lane_triton(need_ceil),
        lambda: _triton_sample_ceiling_and_headroom(
            hull_refs,
            px=new_x,
            py=new_y,
            cur_z=pz,
            ox=ox,
            oy=oy,
            b_idx=b_idx,
            max_rise=ceil_rise,
            active_mask=need_ceil,
            cfg=cfg,
            load_fn=load_fn,
        )[0],
        lambda: jnp.full((PALLAS_BLOCK_SIZE,), pos_inf, dtype=jnp.float32),
    )
    ceil_cap_z = ceiling_z - bh
    hit_ceil = need_ceil & jnp.isfinite(ceiling_z) & (pred_z_air > ceil_cap_z)
    pred_z_air = jnp.where(hit_ceil, jnp.maximum(pz, jnp.minimum(pred_z_air, ceil_cap_z)), pred_z_air)
    next_vz_air = jnp.where(hit_ceil, jnp.minimum(next_vz_air, zero), next_vz_air)

    lands = in_air & (next_vz_air <= zero) & (pred_z_air <= floor_z)
    drop_h = jnp.maximum(pz - floor_z, zero)
    eff_vz = jnp.where(hit_ceil, jnp.minimum(vz_v, zero), vz_v)
    impact_speed = jnp.sqrt(jnp.maximum(eff_vz * eff_vz + jnp.float32(2.0 * GRAVITY) * drop_h, zero))
    lost = jnp.maximum(impact_speed - fall_safe_f, zero) * fall_scale_f
    step_dmg = jnp.where(lands & live_m, jnp.where(lost < fall_thresh_f, zero, lost), zero)

    z_ladder = pz + lad_v * h_f
    new_z = jnp.where(on_lad, z_ladder, jnp.where(lands, floor_z, jnp.where(in_air, pred_z_air, floor_z)))
    new_vz = jnp.where(on_lad, lad_v, jnp.where(lands, zero, jnp.where(in_air, next_vz_air, zero)))
    new_og = (~on_lad) & (lands | (~in_air))
    new_air = air_j & (~new_og) & (~on_lad)
    next_fall_z = jnp.where(new_og | on_lad, nan_f, fall_z_mid)
    return (
        jnp.where(live_m, new_z, pz),
        jnp.where(live_m, new_vz, zero),
        jnp.where(live_m, new_og, init_og),
        jnp.where(live_m, new_air, init_air),
        jnp.where(live_m, next_fall_z, fall_z),
        step_dmg,
    )


def sample_headroom_pallas(
    hull_grid: jax.Array,
    hull_free: jax.Array,
    pos: jax.Array,
    on_ground: jax.Array,
    live: jax.Array,
    *,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    interpret: bool = False,
) -> jax.Array:
    """Compute multi-floor ceiling headroom ``float32[B, A]`` via a fused Pallas-Triton kernel."""
    batch_size, num_agents = int(pos.shape[0]), int(pos.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return jnp.full((batch_size, num_agents), jnp.inf, dtype=jnp.float32)

    g2d, f2d, cfg = _flatten_hull_pair(hull_grid, hull_free, cell_size=cell_size, body_radius=body_radius)
    num_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_total = num_blocks * PALLAS_BLOCK_SIZE
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn, store_fn = triton_mod.load, triton_mod.store

    def kernel(  # noqa: PLR0917
        hg_ref: Any,
        hf_ref: Any,
        pos_ref: Any,
        og_ref: Any,
        live_ref: Any,
        orig_ref: Any,
        out_head_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(num_agents)

        zero = jnp.float32(0.0)
        live_u8 = load_fn(live_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0))
        active = in_bounds & (live_u8 != jnp.uint8(0))

        def _query() -> jax.Array:
            px = load_fn(pos_ref.at[safe_idx, 0], mask=active, other=zero)
            py = load_fn(pos_ref.at[safe_idx, 1], mask=active, other=zero)
            pz = load_fn(pos_ref.at[safe_idx, 2], mask=active, other=zero)
            og_u8 = load_fn(og_ref.at[safe_idx], mask=active, other=jnp.uint8(0))
            ox = load_fn(orig_ref.at[b_idx, 0], mask=active, other=zero)
            oy = load_fn(orig_ref.at[b_idx, 1], mask=active, other=zero)
            max_rise = jnp.where(og_u8 != jnp.uint8(0), jnp.float32(STEP_HEIGHT), jnp.float32(_AIR_TOUCH_TOLERANCE))
            _, head = _triton_sample_ceiling_and_headroom(
                (hg_ref, hf_ref),
                px=px,
                py=py,
                cur_z=pz,
                ox=ox,
                oy=oy,
                b_idx=b_idx,
                max_rise=max_rise,
                active_mask=active,
                cfg=cfg,
                load_fn=load_fn,
            )
            return head

        inf_vec = jnp.full((PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), dtype=jnp.float32)
        headroom = jax.lax.cond(_any_lane_triton(active), _query, lambda: inf_vec)
        store_fn(out_head_ref.at[idx], headroom)

    out_pad = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((padded_total,), jnp.float32),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="movement_sample_headroom_pallas",
    )(
        g2d,
        f2d,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        on_ground.astype(jnp.uint8).reshape(total_agents),
        live.astype(jnp.uint8).reshape(total_agents),
        origin_xy.astype(jnp.float32),
    )
    return out_pad[:total_agents].reshape(batch_size, num_agents)


def _triton_lean_sweep_line(
    hull_refs: tuple[Any, Any],
    *,
    sx: jax.Array,
    sy: jax.Array,
    eye_z: jax.Array,
    lean_vx: jax.Array,
    lean_vy: jax.Array,
    z_drop: jax.Array,
    ox: jax.Array,
    oy: jax.Array,
    b_idx: jax.Array,
    has_req: jax.Array,
    blocked: jax.Array,
    n_samples: int,
    cfg: _HullCfg,
    load_fn: Any,
) -> jax.Array:
    """Sweep one parallel line of ``n_samples`` lean points against multi-floor ``HullField``."""
    hg_ref, hf_ref = hull_refs
    inv_cell = jnp.float32(1.0 / cfg.cell_size)
    inv_n = jnp.float32(1.0 / float(n_samples))
    air_tol = jnp.float32(_AIR_TOUCH_TOLERANCE)
    nan_f = jnp.float32(jnp.nan)

    def sample_body(s_i: jax.Array, cur_blk: jax.Array) -> jax.Array:
        active = has_req & (~cur_blk)
        t = (s_i.astype(jnp.float32) + jnp.float32(1.0)) * inv_n
        qx = sx + lean_vx * t
        qy = sy + lean_vy * t
        qz = eye_z + z_drop * t
        gx = jnp.floor((qx - ox) * inv_cell).astype(jnp.int32)
        gy = jnp.floor((qy - oy) * inv_cell).astype(jnp.int32)
        inside = (
            (gx >= jnp.int32(0)) & (gx < jnp.int32(cfg.grid_w)) & (gy >= jnp.int32(0)) & (gy < jnp.int32(cfg.grid_h))
        )
        load_mask = active & inside
        safe_gx = jnp.clip(gx, jnp.int32(0), jnp.int32(cfg.grid_w - 1))
        safe_gy = jnp.clip(gy, jnp.int32(0), jnp.int32(cfg.grid_h - 1))

        pt_open = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        for layer_idx in range(cfg.num_layers):
            row = _hull_row_index(b_idx, layer_idx, safe_gx, cfg)
            f_l = load_fn(hg_ref.at[row, safe_gy], mask=load_mask, other=nan_f)
            free_l = load_fn(hf_ref.at[row, safe_gy], mask=load_mask, other=nan_f)
            layer_open = (
                load_mask & jnp.isfinite(f_l) & (~jnp.isnan(free_l)) & (f_l <= qz) & (qz <= (f_l + free_l) + air_tol)
            )
            pt_open = pt_open | layer_open
        return cur_blk | (active & (~pt_open))

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(n_samples), sample_body, blocked)


def lean_wall_blocked_pallas(
    hull_grid: jax.Array,
    hull_free: jax.Array,
    pos: jax.Array,
    yaw: jax.Array,
    *,
    eye_height: jax.Array,
    req_lean: jax.Array,
    next_stance: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
    interpret: bool = False,
) -> jax.Array:
    """Compute ``bool[B, A]`` lean wall-blocking with per-block short-circuit when idle."""
    batch_size, num_agents = int(pos.shape[0]), int(pos.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return jnp.zeros((batch_size, num_agents), dtype=jnp.bool_)

    g2d, f2d, cfg = _flatten_hull_pair(hull_grid, hull_free, cell_size=cell_size, body_radius=0.0)
    max_reach = max(_LEAN_SHOT_LEFT_STAND_Y, abs(_LEAN_SHOT_RIGHT_STAND_Y)) + _LEAN_BOX_HALF
    n_samples = max(8, math.ceil(max_reach / (0.5 * float(cell_size))))
    num_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_total = num_blocks * PALLAS_BLOCK_SIZE
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn, store_fn = triton_mod.load, triton_mod.store

    def kernel(  # noqa: PLR0917
        hg_ref: Any,
        hf_ref: Any,
        pos_ref: Any,
        yaw_ref: Any,
        eye_ref: Any,
        req_ref: Any,
        stance_ref: Any,
        orig_ref: Any,
        out_blk_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(num_agents)

        zero = jnp.float32(0.0)
        req = load_fn(req_ref.at[safe_idx], mask=in_bounds, other=zero)
        has_req = in_bounds & (jnp.abs(req) > zero)

        def _sweep() -> jax.Array:
            px = load_fn(pos_ref.at[safe_idx, 0], mask=has_req, other=zero)
            py = load_fn(pos_ref.at[safe_idx, 1], mask=has_req, other=zero)
            pz = load_fn(pos_ref.at[safe_idx, 2], mask=has_req, other=zero)
            yaw_deg = load_fn(yaw_ref.at[safe_idx], mask=has_req, other=zero)
            eye_h = load_fn(eye_ref.at[safe_idx], mask=has_req, other=zero)
            stance = load_fn(stance_ref.at[safe_idx], mask=has_req, other=jnp.int8(0))
            ox = load_fn(orig_ref.at[b_idx, 0], mask=has_req, other=zero)
            oy = load_fn(orig_ref.at[b_idx, 1], mask=has_req, other=zero)

            going_left = req < zero
            is_crouch = stance == jnp.int8(STANCE_CROUCH)
            y_reach = jnp.where(
                going_left,
                jnp.where(
                    is_crouch,
                    jnp.float32(_LEAN_SHOT_LEFT_CROUCH_Y + _LEAN_BOX_HALF),
                    jnp.float32(_LEAN_SHOT_LEFT_STAND_Y + _LEAN_BOX_HALF),
                ),
                jnp.where(
                    is_crouch,
                    jnp.float32(_LEAN_SHOT_RIGHT_CROUCH_Y - _LEAN_BOX_HALF),
                    jnp.float32(_LEAN_SHOT_RIGHT_STAND_Y - _LEAN_BOX_HALF),
                ),
            )
            z_drop = jnp.where(
                going_left,
                jnp.where(is_crouch, jnp.float32(_LEAN_SHOT_LEFT_CROUCH_Z), jnp.float32(_LEAN_SHOT_LEFT_STAND_Z)),
                jnp.where(is_crouch, jnp.float32(_LEAN_SHOT_RIGHT_CROUCH_Z), jnp.float32(_LEAN_SHOT_RIGHT_STAND_Z)),
            )

            rad = yaw_deg * jnp.float32(math.pi / 180.0)
            cos_r, sin_r = jnp.cos(rad), jnp.sin(rad)
            lean_vx, lean_vy = (zero - sin_r) * y_reach, cos_r * y_reach
            eye_z = pz + eye_h
            blocked = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
            for fwd_shift_f in (-_LEAN_BOX_HALF, 0.0, _LEAN_BOX_HALF):
                fs = jnp.float32(fwd_shift_f)
                blocked = _triton_lean_sweep_line(
                    (hg_ref, hf_ref),
                    sx=px + cos_r * fs,
                    sy=py + sin_r * fs,
                    eye_z=eye_z,
                    lean_vx=lean_vx,
                    lean_vy=lean_vy,
                    z_drop=z_drop,
                    ox=ox,
                    oy=oy,
                    b_idx=b_idx,
                    has_req=has_req,
                    blocked=blocked,
                    n_samples=n_samples,
                    cfg=cfg,
                    load_fn=load_fn,
                )
            return blocked

        out_blk = jax.lax.cond(
            _any_lane_triton(has_req),
            _sweep,
            lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        store_fn(out_blk_ref.at[idx], out_blk.astype(jnp.uint8))

    out_u8_pad = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((padded_total,), jnp.uint8),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="movement_lean_wall_blocked_pallas",
    )(
        g2d,
        f2d,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        yaw.astype(jnp.float32).reshape(total_agents),
        eye_height.astype(jnp.float32).reshape(total_agents),
        req_lean.astype(jnp.float32).reshape(total_agents),
        next_stance.astype(jnp.int8).reshape(total_agents),
        origin_xy.astype(jnp.float32),
    )
    return (out_u8_pad[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents)


def wall_slide_step_pallas(
    xy: jax.Array,
    delta_xy: jax.Array,
    cur_z: jax.Array,
    on_ground: jax.Array,
    tables: SimStaticTables,
    *,
    active_mask: jax.Array,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    world: WorldDynamicState | None = None,
    body_height: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run one fused multi-floor wall-slide step (full -> X -> Y -> stay) via Pallas-Triton."""
    assert tables.hull_grid is not None
    assert tables.hull_free is not None
    batch_size, num_agents = int(xy.shape[0]), int(xy.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return xy.astype(jnp.float32), cur_z.astype(jnp.float32)

    g2d, f2d, cfg = _flatten_hull_pair(tables.hull_grid, tables.hull_free, cell_size=cell_size, body_radius=body_radius)
    obs = _prepare_dynamic_obstacles(tables, world, batch_size)
    num_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_total = num_blocks * PALLAS_BLOCK_SIZE
    body_h_arr = (
        jnp.full((total_agents,), float(STANCE_HEIGHTS[0]), dtype=jnp.float32)
        if body_height is None
        else body_height.astype(jnp.float32).reshape(total_agents)
    )
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn, store_fn = triton_mod.load, triton_mod.store

    def kernel(  # noqa: PLR0917
        hg_ref: Any,
        hf_ref: Any,
        orig_ref: Any,
        door_b_ref: Any,
        door_blk_ref: Any,
        brk_b_ref: Any,
        brk_int_ref: Any,
        lane_flags_ref: Any,
        xy_ref: Any,
        dxy_ref: Any,
        cur_z_ref: Any,
        og_ref: Any,
        act_ref: Any,
        bh_ref: Any,
        out_x_ref: Any,
        out_y_ref: Any,
        out_z_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(num_agents)

        zero = jnp.float32(0.0)
        px = load_fn(xy_ref.at[safe_idx, 0], mask=in_bounds, other=zero)
        py = load_fn(xy_ref.at[safe_idx, 1], mask=in_bounds, other=zero)
        pz = load_fn(cur_z_ref.at[safe_idx], mask=in_bounds, other=zero)
        active = in_bounds & (load_fn(act_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        dx = load_fn(dxy_ref.at[safe_idx, 0], mask=active, other=zero)
        dy = load_fn(dxy_ref.at[safe_idx, 1], mask=active, other=zero)
        og = load_fn(og_ref.at[safe_idx], mask=active, other=jnp.uint8(0)) != jnp.uint8(0)
        bh = load_fn(bh_ref.at[safe_idx], mask=active, other=jnp.float32(STANCE_HEIGHTS[0]))
        ox = load_fn(orig_ref.at[b_idx, 0], mask=active, other=zero)
        oy = load_fn(orig_ref.at[b_idx, 1], mask=active, other=zero)

        new_x, new_y, new_z = _triton_wall_slide_step(
            (hg_ref, hf_ref),
            (door_b_ref, door_blk_ref, brk_b_ref, brk_int_ref, lane_flags_ref),
            px=px,
            py=py,
            dx=dx,
            dy=dy,
            cur_z=pz,
            on_ground=og,
            ox=ox,
            oy=oy,
            b_idx=b_idx,
            body_h=bh,
            active_mask=active,
            cfg=cfg,
            obs=obs,
            load_fn=load_fn,
        )
        store_fn(out_x_ref.at[idx], jnp.where(active, new_x, px))
        store_fn(out_y_ref.at[idx], jnp.where(active, new_y, py))
        store_fn(out_z_ref.at[idx], jnp.where(active, new_z, pz))

    out_spec = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    out_x, out_y, out_z = pl.pallas_call(
        kernel,
        out_shape=(out_spec, out_spec, out_spec),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="movement_wall_slide_step_pallas",
    )(
        g2d,
        f2d,
        origin_xy.astype(jnp.float32),
        obs.door_bounds,
        obs.door_blocking,
        obs.brk_bounds,
        obs.brk_intact,
        obs.lane_obs_flags,
        xy.astype(jnp.float32).reshape(total_agents, 2),
        delta_xy.astype(jnp.float32).reshape(total_agents, 2),
        cur_z.astype(jnp.float32).reshape(total_agents),
        on_ground.astype(jnp.uint8).reshape(total_agents),
        active_mask.astype(jnp.uint8).reshape(total_agents),
        body_h_arr,
    )
    out_xy = jnp.stack([out_x[:total_agents], out_y[:total_agents]], axis=-1).reshape(batch_size, num_agents, 2)
    return out_xy, out_z[:total_agents].reshape(batch_size, num_agents)


def _triton_load_substep_inputs(
    refs: tuple[Any, ...],
    *,
    safe_idx: jax.Array,
    b_idx: jax.Array,
    in_bounds: jax.Array,
    load_fn: Any,
) -> tuple[jax.Array, ...]:
    """Load per-agent state, flags, and movement targets for ``integrate_substeps_pallas``."""
    pos_ref, vel_xy_ref, vz_ref, fall_z_ref, dir_ref, wish_ref, cap_ref, ladder_v_ref, bh_ref, flags_ref, orig_ref = (
        refs
    )
    zero, eps = jnp.float32(0.0), jnp.float32(1e-6)
    px = load_fn(pos_ref.at[safe_idx, 0], mask=in_bounds, other=zero)
    py = load_fn(pos_ref.at[safe_idx, 1], mask=in_bounds, other=zero)
    pz = load_fn(pos_ref.at[safe_idx, 2], mask=in_bounds, other=zero)
    vx = load_fn(vel_xy_ref.at[safe_idx, 0], mask=in_bounds, other=zero)
    vy = load_fn(vel_xy_ref.at[safe_idx, 1], mask=in_bounds, other=zero)
    vz_v = load_fn(vz_ref.at[safe_idx], mask=in_bounds, other=zero)
    fall_z = load_fn(fall_z_ref.at[safe_idx], mask=in_bounds, other=jnp.float32(jnp.nan))

    og = load_fn(flags_ref.at[safe_idx, 0], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    air_j = load_fn(flags_ref.at[safe_idx, 1], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    on_lad = load_fn(flags_ref.at[safe_idx, 2], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    live_m = in_bounds & (load_fn(flags_ref.at[safe_idx, 3], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
    init_og = load_fn(flags_ref.at[safe_idx, 4], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    init_air = load_fn(flags_ref.at[safe_idx, 5], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    low_stop = load_fn(flags_ref.at[safe_idx, 6], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)

    dsx = load_fn(dir_ref.at[safe_idx, 0], mask=live_m, other=zero)
    dsy = load_fn(dir_ref.at[safe_idx, 1], mask=live_m, other=zero)
    wish_s = load_fn(wish_ref.at[safe_idx], mask=live_m, other=zero)
    cap_s = load_fn(cap_ref.at[safe_idx], mask=live_m, other=zero)
    lad_v = load_fn(ladder_v_ref.at[safe_idx], mask=live_m, other=zero)
    bh = load_fn(bh_ref.at[safe_idx], mask=live_m, other=jnp.float32(STANCE_HEIGHTS[0]))
    ox = load_fn(orig_ref.at[b_idx, 0], mask=live_m, other=zero)
    oy = load_fn(orig_ref.at[b_idx, 1], mask=live_m, other=zero)

    wish_norm = jnp.sqrt(dsx * dsx + dsy * dsy)
    safe_wn = jnp.maximum(wish_norm, eps)
    udx = jnp.where(wish_norm > eps, dsx / safe_wn, zero)
    udy = jnp.where(wish_norm > eps, dsy / safe_wn, zero)
    return (
        px,
        py,
        pz,
        vx,
        vy,
        vz_v,
        fall_z,
        og,
        air_j,
        on_lad,
        live_m,
        init_og,
        init_air,
        low_stop,
        udx,
        udy,
        wish_s,
        cap_s,
        lad_v,
        bh,
        ox,
        oy,
    )


def _make_integrate_substeps_kernel(
    *,
    total_agents: int,
    num_agents: int,
    substeps: int,
    h: float,
    cfg: _HullCfg,
    obs: _DynamicObstacles,
    load_fn: Any,
    store_fn: Any,
) -> Any:
    """Build the fused multi-substep movement integration Triton kernel."""

    def kernel(  # noqa: PLR0917
        hg_ref: Any,
        hf_ref: Any,
        orig_ref: Any,
        door_b_ref: Any,
        door_blk_ref: Any,
        brk_b_ref: Any,
        brk_int_ref: Any,
        lane_flags_ref: Any,
        pos_ref: Any,
        vel_xy_ref: Any,
        vz_ref: Any,
        fall_z_ref: Any,
        dir_ref: Any,
        wish_ref: Any,
        cap_ref: Any,
        ladder_v_ref: Any,
        bh_ref: Any,
        flags_ref: Any,
        out_px_ref: Any,
        out_py_ref: Any,
        out_pz_ref: Any,
        out_vx_ref: Any,
        out_vy_ref: Any,
        out_vz_ref: Any,
        out_og_ref: Any,
        out_air_ref: Any,
        out_fall_z_ref: Any,
        out_dmg_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(num_agents)

        zero, h_f = jnp.float32(0.0), jnp.float32(h)
        in_refs = (
            pos_ref,
            vel_xy_ref,
            vz_ref,
            fall_z_ref,
            dir_ref,
            wish_ref,
            cap_ref,
            ladder_v_ref,
            bh_ref,
            flags_ref,
            orig_ref,
        )
        (
            px,
            py,
            pz,
            vx,
            vy,
            vz_v,
            fall_z,
            og,
            air_j,
            on_lad,
            live_m,
            init_og,
            init_air,
            low_stop,
            udx,
            udy,
            wish_s,
            cap_s,
            lad_v,
            bh,
            ox,
            oy,
        ) = _triton_load_substep_inputs(in_refs, safe_idx=safe_idx, b_idx=b_idx, in_bounds=in_bounds, load_fn=load_fn)
        total_dmg = jnp.full((PALLAS_BLOCK_SIZE,), zero, dtype=jnp.float32)

        hull_refs = (hg_ref, hf_ref)
        obs_refs = (door_b_ref, door_blk_ref, brk_b_ref, brk_int_ref, lane_flags_ref)
        for _ in range(substeps):
            vx, vy = _triton_velocity_substep(
                vx,
                vy,
                udx=udx,
                udy=udy,
                wish_s=wish_s,
                cap_s=cap_s,
                og=og,
                live_m=live_m,
                low_stop=low_stop,
                h_f=h_f,
            )
            new_x, new_y, floor_z = _triton_wall_slide_step(
                hull_refs,
                obs_refs,
                px=px,
                py=py,
                dx=vx * h_f,
                dy=vy * h_f,
                cur_z=pz,
                on_ground=og,
                ox=ox,
                oy=oy,
                b_idx=b_idx,
                body_h=bh,
                active_mask=live_m,
                cfg=cfg,
                obs=obs,
                load_fn=load_fn,
            )
            vx = jnp.where(live_m, (new_x - px) / h_f, zero)
            vy = jnp.where(live_m, (new_y - py) / h_f, zero)
            px = jnp.where(live_m, new_x, px)
            py = jnp.where(live_m, new_y, py)
            pz, vz_v, og, air_j, fall_z, step_dmg = _triton_vertical_substep(
                hull_refs,
                new_x=px,
                new_y=py,
                pz=pz,
                vz_v=vz_v,
                floor_z=floor_z,
                og=og,
                air_j=air_j,
                fall_z=fall_z,
                on_lad=on_lad,
                lad_v=lad_v,
                live_m=live_m,
                init_og=init_og,
                init_air=init_air,
                ox=ox,
                oy=oy,
                b_idx=b_idx,
                bh=bh,
                h_f=h_f,
                cfg=cfg,
                load_fn=load_fn,
            )
            total_dmg = total_dmg + step_dmg

        store_fn(out_px_ref.at[idx], px)
        store_fn(out_py_ref.at[idx], py)
        store_fn(out_pz_ref.at[idx], pz)
        store_fn(out_vx_ref.at[idx], vx)
        store_fn(out_vy_ref.at[idx], vy)
        store_fn(out_vz_ref.at[idx], vz_v)
        store_fn(out_og_ref.at[idx], og.astype(jnp.uint8))
        store_fn(out_air_ref.at[idx], air_j.astype(jnp.uint8))
        store_fn(out_fall_z_ref.at[idx], fall_z)
        store_fn(out_dmg_ref.at[idx], total_dmg)

    return kernel


def integrate_substeps_pallas(
    pos: jax.Array,
    vel_xy: jax.Array,
    vz: jax.Array,
    on_ground: jax.Array,
    airborne_jump: jax.Array,
    *,
    fall_start_z: jax.Array,
    dir_scaled: jax.Array,
    wish_speed: jax.Array,
    speed_cap: jax.Array,
    ladder_climb_speed: jax.Array,
    on_ladder: jax.Array,
    live: jax.Array,
    tables: SimStaticTables,
    origin: jax.Array,
    cell_size: float,
    body_radius: float,
    substeps: int,
    h: float,
    init_on_ground: jax.Array,
    init_airborne_jump: jax.Array,
    world: WorldDynamicState | None = None,
    body_height: jax.Array | None = None,
    stop_speed: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run all movement substeps in ONE fused Pallas-Triton kernel launch."""
    assert tables.hull_grid is not None
    assert tables.hull_free is not None
    batch_size, num_agents = int(pos.shape[0]), int(pos.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return (
            pos.astype(jnp.float32),
            vel_xy.astype(jnp.float32),
            vz.astype(jnp.float32),
            on_ground.astype(jnp.bool_),
            airborne_jump.astype(jnp.bool_),
            fall_start_z.astype(jnp.float32),
            jnp.zeros_like(vz, dtype=jnp.float32),
        )

    g2d, f2d, cfg = _flatten_hull_pair(tables.hull_grid, tables.hull_free, cell_size=cell_size, body_radius=body_radius)
    obs = _prepare_dynamic_obstacles(tables, world, batch_size)
    num_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_total = num_blocks * PALLAS_BLOCK_SIZE
    body_h_arr = (
        jnp.full((total_agents,), float(STANCE_HEIGHTS[0]), dtype=jnp.float32)
        if body_height is None
        else body_height.astype(jnp.float32).reshape(total_agents)
    )
    low_stop_u8 = (
        jnp.zeros((total_agents,), dtype=jnp.uint8)
        if stop_speed is None
        else (stop_speed.astype(jnp.float32).reshape(total_agents) < jnp.float32(weightmotion.STOP_SPEED - 0.5)).astype(
            jnp.uint8
        )
    )
    flags_u8 = jnp.stack(
        [
            on_ground.astype(jnp.uint8).reshape(total_agents),
            airborne_jump.astype(jnp.uint8).reshape(total_agents),
            on_ladder.astype(jnp.uint8).reshape(total_agents),
            live.astype(jnp.uint8).reshape(total_agents),
            init_on_ground.astype(jnp.uint8).reshape(total_agents),
            init_airborne_jump.astype(jnp.uint8).reshape(total_agents),
            low_stop_u8,
        ],
        axis=-1,
    )
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_integrate_substeps_kernel(
        total_agents=total_agents,
        num_agents=num_agents,
        substeps=substeps,
        h=h,
        cfg=cfg,
        obs=obs,
        load_fn=triton_mod.load,
        store_fn=triton_mod.store,
    )
    f32_spec = jax.ShapeDtypeStruct((padded_total,), jnp.float32)
    u8_spec = jax.ShapeDtypeStruct((padded_total,), jnp.uint8)
    out_px, out_py, out_pz, out_vx, out_vy, out_vz, out_og, out_air, out_fz, out_dmg = pl.pallas_call(
        kernel,
        out_shape=(f32_spec, f32_spec, f32_spec, f32_spec, f32_spec, f32_spec, u8_spec, u8_spec, f32_spec, f32_spec),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="movement_integrate_substeps_pallas",
    )(
        g2d,
        f2d,
        origin.astype(jnp.float32),
        obs.door_bounds,
        obs.door_blocking,
        obs.brk_bounds,
        obs.brk_intact,
        obs.lane_obs_flags,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        vel_xy.astype(jnp.float32).reshape(total_agents, 2),
        vz.astype(jnp.float32).reshape(total_agents),
        fall_start_z.astype(jnp.float32).reshape(total_agents),
        dir_scaled.astype(jnp.float32).reshape(total_agents, 2),
        wish_speed.astype(jnp.float32).reshape(total_agents),
        speed_cap.astype(jnp.float32).reshape(total_agents),
        ladder_climb_speed.astype(jnp.float32).reshape(total_agents),
        body_h_arr,
        flags_u8,
    )
    out_pos = jnp.stack([out_px[:total_agents], out_py[:total_agents], out_pz[:total_agents]], axis=-1).reshape(
        batch_size, num_agents, 3
    )
    out_vel_xy = jnp.stack([out_vx[:total_agents], out_vy[:total_agents]], axis=-1).reshape(batch_size, num_agents, 2)
    return (
        out_pos,
        out_vel_xy,
        out_vz[:total_agents].reshape(batch_size, num_agents),
        (out_og[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
        (out_air[:total_agents] != jnp.uint8(0)).reshape(batch_size, num_agents),
        out_fz[:total_agents].reshape(batch_size, num_agents),
        out_dmg[:total_agents].reshape(batch_size, num_agents),
    )


def _triton_eval_area_candidate(
    centers_ref: Any,
    cand: jax.Array,
    *,
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    b_idx: jax.Array,
    n_areas: jax.Array,
    active: jax.Array,
    best_d2: jax.Array,
    best_a: jax.Array,
    has_any: jax.Array,
    area_cap: int,
    batched_centers: bool,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate one nav area candidate index against the running nearest area in registers."""
    zero = jnp.float32(0.0)
    c_valid = active & (cand >= jnp.int32(0)) & (cand < n_areas)
    safe_c = jnp.clip(cand, jnp.int32(0), jnp.int32(area_cap - 1))
    c_row = b_idx * jnp.int32(area_cap) + safe_c if batched_centers else safe_c
    cx = load_fn(centers_ref.at[c_row, 0], mask=c_valid, other=zero)
    cy = load_fn(centers_ref.at[c_row, 1], mask=c_valid, other=zero)
    cz = load_fn(centers_ref.at[c_row, 2], mask=c_valid, other=zero)
    dx, dy, dz = px - cx, py - cy, pz - cz
    d2 = dx * dx + dy * dy + dz * dz
    better = c_valid & ((~has_any) | (d2 < best_d2))
    return jnp.where(better, d2, best_d2), jnp.where(better, cand, best_a), has_any | c_valid


def _make_area_index_kernel(
    *,
    total_agents: int,
    num_agents: int,
    grid_size: int,
    k_slots: int,
    area_cap: int,
    batched_grid: bool,
    batched_centers: bool,
    load_fn: Any,
    store_fn: Any,
) -> Any:
    """Build the fused ``area_grid`` K-slot nearest-area Triton kernel."""

    def kernel(  # noqa: PLR0917
        grid_ref: Any,
        meta_ref: Any,
        centers_ref: Any,
        num_areas_ref: Any,
        pos_ref: Any,
        cur_area_ref: Any,
        live_ref: Any,
        out_area_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = idx < jnp.int32(total_agents)
        safe_idx = jnp.minimum(idx, jnp.int32(total_agents - 1))
        b_idx = safe_idx // jnp.int32(num_agents)

        zero = jnp.float32(0.0)
        cur_a = load_fn(cur_area_ref.at[safe_idx], mask=in_bounds, other=jnp.int32(NO_INDEX))
        active = in_bounds & (load_fn(live_ref.at[safe_idx], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))

        px = load_fn(pos_ref.at[safe_idx, 0], mask=active, other=zero)
        py = load_fn(pos_ref.at[safe_idx, 1], mask=active, other=zero)
        pz = load_fn(pos_ref.at[safe_idx, 2], mask=active, other=zero)
        min_x = load_fn(meta_ref.at[b_idx, 0], mask=active, other=zero)
        min_y = load_fn(meta_ref.at[b_idx, 1], mask=active, other=zero)
        inv_cell = load_fn(meta_ref.at[b_idx, 2], mask=active, other=zero)
        n_areas = load_fn(num_areas_ref.at[b_idx], mask=active, other=jnp.int32(0))

        ix = jnp.clip(jnp.floor((px - min_x) * inv_cell).astype(jnp.int32), jnp.int32(0), jnp.int32(grid_size - 1))
        iy = jnp.clip(jnp.floor((py - min_y) * inv_cell).astype(jnp.int32), jnp.int32(0), jnp.int32(grid_size - 1))
        cell_row = (
            (b_idx * jnp.int32(grid_size) + ix) * jnp.int32(grid_size) + iy
            if batched_grid
            else ix * jnp.int32(grid_size) + iy
        )

        init_carry = (
            jnp.full((PALLAS_BLOCK_SIZE,), jnp.float32(jnp.inf), dtype=jnp.float32),
            cur_a,
            jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )

        def slot_body(
            k_i: jax.Array,
            carry: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            best_d2, best_a, has_any = carry
            cand = load_fn(grid_ref.at[cell_row, k_i], mask=active, other=jnp.int32(NO_INDEX))
            return _triton_eval_area_candidate(
                centers_ref,
                cand,
                px=px,
                py=py,
                pz=pz,
                b_idx=b_idx,
                n_areas=n_areas,
                active=active,
                best_d2=best_d2,
                best_a=best_a,
                has_any=has_any,
                area_cap=area_cap,
                batched_centers=batched_centers,
                load_fn=load_fn,
            )

        best_d2, best_a, has_any = jax.lax.fori_loop(jnp.int32(0), jnp.int32(k_slots), slot_body, init_carry)
        _, final_a, final_has = _triton_eval_area_candidate(
            centers_ref,
            cur_a,
            px=px,
            py=py,
            pz=pz,
            b_idx=b_idx,
            n_areas=n_areas,
            active=active,
            best_d2=best_d2,
            best_a=best_a,
            has_any=has_any,
            area_cap=area_cap,
            batched_centers=batched_centers,
            load_fn=load_fn,
        )
        store_fn(out_area_ref.at[idx], jnp.where(active & final_has, final_a, cur_a))

    return kernel


@dataclass(frozen=True, slots=True)
class _AreaGridFlat:
    grid_2d: jax.Array
    meta_2d: jax.Array
    centers_2d: jax.Array
    num_areas_1d: jax.Array
    grid_size: int
    k_slots: int
    area_cap: int
    batched_grid: bool
    batched_centers: bool


def _flatten_area_grid_tables(tables: SimStaticTables, batch_size: int) -> _AreaGridFlat:
    """Flatten ``area_grid``, ``area_grid_meta``, ``area_centers``, and ``num_areas`` for Pallas."""
    assert tables.area_grid is not None
    assert tables.area_grid_meta is not None
    area_grid = tables.area_grid.astype(jnp.int32)
    area_meta = tables.area_grid_meta.astype(jnp.float32)
    centers = tables.area_centers.astype(jnp.float32)
    area_cap = int(centers.shape[-2])
    batched_grid = area_grid.ndim == 4
    batched_centers = centers.ndim == 3

    if batched_grid:
        grid_size, k_slots = int(area_grid.shape[1]), int(area_grid.shape[3])
        grid_2d = area_grid.reshape(batch_size * grid_size * grid_size, k_slots)
        meta_2d = area_meta.reshape(batch_size, 3)
    else:
        grid_size, k_slots = int(area_grid.shape[0]), int(area_grid.shape[2])
        grid_2d = area_grid.reshape(grid_size * grid_size, k_slots)
        meta_2d = jnp.broadcast_to(area_meta[None, :3], (batch_size, 3))

    centers_2d = centers.reshape(batch_size * area_cap, 3) if batched_centers else centers
    num_areas_arr = tables.num_areas.astype(jnp.int32)
    num_areas_1d = (
        jnp.broadcast_to(num_areas_arr[None], (batch_size,))
        if num_areas_arr.ndim == 0
        else num_areas_arr.reshape(batch_size)
    )
    return _AreaGridFlat(
        grid_2d=grid_2d,
        meta_2d=meta_2d,
        centers_2d=centers_2d,
        num_areas_1d=num_areas_1d,
        grid_size=grid_size,
        k_slots=k_slots,
        area_cap=area_cap,
        batched_grid=batched_grid,
        batched_centers=batched_centers,
    )


def update_area_indices_pallas(
    pos: jax.Array,
    current_area: jax.Array,
    live: jax.Array,
    tables: SimStaticTables,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Assign nearest valid nav area via fused ``area_grid`` K-slot register loop."""
    batch_size, num_agents = int(pos.shape[0]), int(pos.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        return current_area.astype(jnp.int32)

    ag = _flatten_area_grid_tables(tables, batch_size)
    num_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_total = num_blocks * PALLAS_BLOCK_SIZE
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_area_index_kernel(
        total_agents=total_agents,
        num_agents=num_agents,
        grid_size=ag.grid_size,
        k_slots=ag.k_slots,
        area_cap=ag.area_cap,
        batched_grid=ag.batched_grid,
        batched_centers=ag.batched_centers,
        load_fn=triton_mod.load,
        store_fn=triton_mod.store,
    )
    out_pad = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((padded_total,), jnp.int32),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret),
        name="movement_update_area_indices_pallas",
    )(
        ag.grid_2d,
        ag.meta_2d,
        ag.centers_2d,
        ag.num_areas_1d,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        current_area.astype(jnp.int32).reshape(total_agents),
        live.astype(jnp.uint8).reshape(total_agents),
    )
    return out_pad[:total_agents].reshape(batch_size, num_agents)


def _triton_pairwise_separation(
    px: jax.Array,
    py: jax.Array,
    pz: jax.Array,
    *,
    team: jax.Array,
    sep_live: jax.Array,
    teammate_push: jax.Array,
    a_idx: jax.Array,
    dt: float,
    body_radius: float,
    z_band: float,
) -> tuple[jax.Array, jax.Array]:
    """Compute exact pairwise keepapart + enemy hard overlap deltas in registers over ``[A_PAD, A_PAD]``."""
    zero = jnp.float32(0.0)
    not_self = a_idx[:, None] != a_idx[None, :]
    same_z = jnp.abs(pz[:, None] - pz[None, :]) <= jnp.float32(z_band)
    pair_ok = sep_live[:, None] & sep_live[None, :] & not_self & same_z
    enemy_pair = team[:, None] != team[None, :]
    same_team_push = (~enemy_pair) & teammate_push[:, None]

    dx_mat = px[:, None] - px[None, :]
    dy_mat = py[:, None] - py[None, :]
    dist_sq = dx_mat * dx_mat + dy_mat * dy_mat
    dist = jnp.sqrt(jnp.maximum(dist_sq, jnp.float32(1e-8)))

    tie_dir_x = jnp.where(a_idx[:, None] < a_idx[None, :], jnp.float32(-1.0), jnp.float32(1.0))
    far_enough = dist > jnp.float32(1e-4)
    dir_x = jnp.where(far_enough, dx_mat / dist, tie_dir_x)
    dir_y = jnp.where(far_enough, dy_mat / dist, zero)

    reach_f = jnp.float32(KEEPAPART_REACH)
    soft_w = jnp.where(pair_ok & same_team_push & (dist < reach_f), jnp.float32(1.0) - dist / reach_f, zero)
    soft_sum_x = jnp.sum(dir_x * soft_w, axis=1)
    soft_sum_y = jnp.sum(dir_y * soft_w, axis=1)
    soft_len = jnp.sqrt(soft_sum_x * soft_sum_x + soft_sum_y * soft_sum_y)
    safe_soft_len = jnp.maximum(soft_len, jnp.float32(1e-6))
    has_soft = soft_len > jnp.float32(1e-6)
    push_mag = jnp.float32(KEEPAPART_PUSH * dt)
    soft_push_x = jnp.where(has_soft, soft_sum_x / safe_soft_len, zero) * push_mag
    soft_push_y = jnp.where(has_soft, soft_sum_y / safe_soft_len, zero) * push_mag

    min_sep = jnp.float32(2.0 * body_radius)
    overlap = jnp.where(pair_ok & enemy_pair & (dist < min_sep), min_sep - dist, zero)
    half_overlap = jnp.float32(0.5) * overlap
    hard_push_x = jnp.sum(dir_x * half_overlap, axis=1)
    hard_push_y = jnp.sum(dir_y * half_overlap, axis=1)
    return soft_push_x + hard_push_x, soft_push_y + hard_push_y


def _make_separation_slide_and_area_kernel(
    *,
    num_agents: int,
    a_pad: int,
    dt: float,
    z_band: float,
    cfg: _HullCfg,
    obs: _DynamicObstacles,
    ag: _AreaGridFlat,
    load_fn: Any,
    store_fn: Any,
) -> Any:
    """Build per-lane fused pairwise separation + gated wall-slide + area-grid Triton kernel."""

    def kernel(  # noqa: PLR0917
        hg_ref: Any,
        hf_ref: Any,
        orig_ref: Any,
        door_b_ref: Any,
        door_blk_ref: Any,
        brk_b_ref: Any,
        brk_int_ref: Any,
        lane_flags_ref: Any,
        grid_ref: Any,
        meta_ref: Any,
        centers_ref: Any,
        num_areas_ref: Any,
        pos_ref: Any,
        team_ref: Any,
        cur_area_ref: Any,
        bh_ref: Any,
        flags_ref: Any,
        out_x_ref: Any,
        out_y_ref: Any,
        out_z_ref: Any,
        out_area_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        a_idx = jnp.arange(0, a_pad, dtype=jnp.int32)
        in_bounds = a_idx < jnp.int32(num_agents)
        safe_a = jnp.minimum(a_idx, jnp.int32(num_agents - 1))
        b_idx = jnp.full((a_pad,), pid, dtype=jnp.int32)
        flat_idx = b_idx * jnp.int32(num_agents) + safe_a

        zero = jnp.float32(0.0)
        px = load_fn(pos_ref.at[flat_idx, 0], mask=in_bounds, other=zero)
        py = load_fn(pos_ref.at[flat_idx, 1], mask=in_bounds, other=zero)
        pz = load_fn(pos_ref.at[flat_idx, 2], mask=in_bounds, other=zero)
        team = load_fn(team_ref.at[flat_idx], mask=in_bounds, other=jnp.int8(0)).astype(jnp.int32)
        cur_a = load_fn(cur_area_ref.at[flat_idx], mask=in_bounds, other=jnp.int32(NO_INDEX))
        bh = load_fn(bh_ref.at[flat_idx], mask=in_bounds, other=jnp.float32(STANCE_HEIGHTS[0]))
        flags = load_fn(flags_ref.at[flat_idx], mask=in_bounds, other=jnp.uint8(0)).astype(jnp.int32)
        sep_live = in_bounds & ((flags & jnp.int32(1)) != jnp.int32(0))
        live = in_bounds & ((flags & jnp.int32(2)) != jnp.int32(0))
        og = in_bounds & ((flags & jnp.int32(4)) != jnp.int32(0))
        z_unsnapped = in_bounds & ((flags & jnp.int32(8)) != jnp.int32(0))
        act_mask = in_bounds & ((flags & jnp.int32(16)) != jnp.int32(0))
        teammate_push = in_bounds & ((flags & jnp.int32(32)) != jnp.int32(0))

        sep_dx, sep_dy = _triton_pairwise_separation(
            px,
            py,
            pz,
            team=team,
            sep_live=sep_live,
            teammate_push=teammate_push,
            a_idx=a_idx,
            dt=dt,
            body_radius=cfg.body_radius,
            z_band=z_band,
        )
        has_sep = sep_live & ((sep_dx != zero) | (sep_dy != zero) | z_unsnapped)

        def _do_slide() -> tuple[jax.Array, jax.Array, jax.Array]:
            ox = load_fn(orig_ref.at[b_idx, 0], mask=has_sep, other=zero)
            oy = load_fn(orig_ref.at[b_idx, 1], mask=has_sep, other=zero)
            return _triton_wall_slide_step(
                (hg_ref, hf_ref),
                (door_b_ref, door_blk_ref, brk_b_ref, brk_int_ref, lane_flags_ref),
                px=px,
                py=py,
                dx=sep_dx,
                dy=sep_dy,
                cur_z=pz,
                on_ground=og,
                ox=ox,
                oy=oy,
                b_idx=b_idx,
                body_h=bh,
                active_mask=has_sep,
                cfg=cfg,
                obs=obs,
                load_fn=load_fn,
            )

        slide_x, slide_y, slide_z = jax.lax.cond(_any_lane_triton(has_sep), _do_slide, lambda: (px, py, pz))
        out_x = jnp.where(has_sep, slide_x, px)
        out_y = jnp.where(has_sep, slide_y, py)
        out_z = jnp.where(has_sep & og, slide_z, pz)

        min_x = load_fn(meta_ref.at[b_idx, 0], mask=live, other=zero)
        min_y = load_fn(meta_ref.at[b_idx, 1], mask=live, other=zero)
        inv_cell = load_fn(meta_ref.at[b_idx, 2], mask=live, other=zero)
        n_areas = load_fn(num_areas_ref.at[b_idx], mask=live, other=jnp.int32(0))
        ix = jnp.clip(
            jnp.floor((out_x - min_x) * inv_cell).astype(jnp.int32), jnp.int32(0), jnp.int32(ag.grid_size - 1)
        )
        iy = jnp.clip(
            jnp.floor((out_y - min_y) * inv_cell).astype(jnp.int32), jnp.int32(0), jnp.int32(ag.grid_size - 1)
        )
        cell_row = (
            (b_idx * jnp.int32(ag.grid_size) + ix) * jnp.int32(ag.grid_size) + iy
            if ag.batched_grid
            else ix * jnp.int32(ag.grid_size) + iy
        )
        init_carry = (
            jnp.full((a_pad,), jnp.float32(jnp.inf), dtype=jnp.float32),
            cur_a,
            jnp.zeros((a_pad,), dtype=jnp.bool_),
        )

        def slot_body(
            k_i: jax.Array,
            carry: tuple[jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            best_d2, best_a, has_any = carry
            cand = load_fn(grid_ref.at[cell_row, k_i], mask=live, other=jnp.int32(NO_INDEX))
            return _triton_eval_area_candidate(
                centers_ref,
                cand,
                px=out_x,
                py=out_y,
                pz=out_z,
                b_idx=b_idx,
                n_areas=n_areas,
                active=live,
                best_d2=best_d2,
                best_a=best_a,
                has_any=has_any,
                area_cap=ag.area_cap,
                batched_centers=ag.batched_centers,
                load_fn=load_fn,
            )

        best_d2, best_a, has_any = jax.lax.fori_loop(jnp.int32(0), jnp.int32(ag.k_slots), slot_body, init_carry)
        _, final_a, final_has = _triton_eval_area_candidate(
            centers_ref,
            cur_a,
            px=out_x,
            py=out_y,
            pz=out_z,
            b_idx=b_idx,
            n_areas=n_areas,
            active=live,
            best_d2=best_d2,
            best_a=best_a,
            has_any=has_any,
            area_cap=ag.area_cap,
            batched_centers=ag.batched_centers,
            load_fn=load_fn,
        )
        area_out = jnp.where(act_mask, jnp.where(live & final_has, final_a, cur_a), jnp.int32(NO_INDEX))

        out_idx = pid * jnp.int32(a_pad) + a_idx
        store_fn(out_x_ref.at[out_idx], out_x)
        store_fn(out_y_ref.at[out_idx], out_y)
        store_fn(out_z_ref.at[out_idx], out_z)
        store_fn(out_area_ref.at[out_idx], area_out)

    return kernel


def separation_slide_and_area_pallas(
    pos: jax.Array,
    team: jax.Array,
    current_area: jax.Array,
    tables: SimStaticTables,
    *,
    on_ground: jax.Array,
    live: jax.Array,
    sep_live: jax.Array,
    active_mask: jax.Array,
    dt: float,
    origin_xy: jax.Array,
    cell_size: float,
    body_radius: float,
    z_band: float,
    world: WorldDynamicState | None = None,
    body_height: jax.Array | None = None,
    z_unsnapped: jax.Array | None = None,
    teammate_push_mask: jax.Array | None = None,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Fuse pairwise separation, zero-delta-gated wall-slide, and ``area_grid`` update in one kernel."""
    assert tables.hull_grid is not None
    assert tables.hull_free is not None
    batch_size, num_agents = int(pos.shape[0]), int(pos.shape[1])
    total_agents = batch_size * num_agents
    if total_agents == 0:
        out_area = jnp.where(active_mask, current_area.astype(jnp.int32), jnp.int32(NO_INDEX))
        return pos.astype(jnp.float32), out_area

    g2d, f2d, cfg = _flatten_hull_pair(tables.hull_grid, tables.hull_free, cell_size=cell_size, body_radius=body_radius)
    obs = _prepare_dynamic_obstacles(tables, world, batch_size)
    ag = _flatten_area_grid_tables(tables, batch_size)
    a_pad = max(16, 1 << (num_agents - 1).bit_length())
    body_h_arr = (
        jnp.full((total_agents,), float(STANCE_HEIGHTS[0]), dtype=jnp.float32)
        if body_height is None
        else body_height.astype(jnp.float32).reshape(total_agents)
    )
    z_unsnap_u8 = (
        jnp.zeros((total_agents,), dtype=jnp.uint8)
        if z_unsnapped is None
        else jnp.where(z_unsnapped.reshape(total_agents), jnp.uint8(8), jnp.uint8(0))
    )
    push_u8 = (
        jnp.full((total_agents,), jnp.uint8(32), dtype=jnp.uint8)
        if teammate_push_mask is None
        else jnp.where(
            jnp.broadcast_to(jnp.asarray(teammate_push_mask, dtype=jnp.bool_), (batch_size, num_agents)).reshape(
                total_agents
            ),
            jnp.uint8(32),
            jnp.uint8(0),
        )
    )
    flags_u8 = (
        sep_live.astype(jnp.uint8).reshape(total_agents)
        | jnp.where(live.reshape(total_agents), jnp.uint8(2), jnp.uint8(0))
        | jnp.where(on_ground.reshape(total_agents), jnp.uint8(4), jnp.uint8(0))
        | z_unsnap_u8
        | jnp.where(active_mask.reshape(total_agents), jnp.uint8(16), jnp.uint8(0))
        | push_u8
    ).astype(jnp.uint8)

    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    kernel = _make_separation_slide_and_area_kernel(
        num_agents=num_agents,
        a_pad=a_pad,
        dt=dt,
        z_band=z_band,
        cfg=cfg,
        obs=obs,
        ag=ag,
        load_fn=triton_mod.load,
        store_fn=triton_mod.store,
    )
    f32_spec = jax.ShapeDtypeStruct((batch_size * a_pad,), jnp.float32)
    i32_spec = jax.ShapeDtypeStruct((batch_size * a_pad,), jnp.int32)
    out_x, out_y, out_z, out_area = pl.pallas_call(
        kernel,
        out_shape=(f32_spec, f32_spec, f32_spec, i32_spec),
        grid=(batch_size,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=1),
        name="movement_separation_slide_and_area_pallas",
    )(
        g2d,
        f2d,
        origin_xy.astype(jnp.float32),
        obs.door_bounds,
        obs.door_blocking,
        obs.brk_bounds,
        obs.brk_intact,
        obs.lane_obs_flags,
        ag.grid_2d,
        ag.meta_2d,
        ag.centers_2d,
        ag.num_areas_1d,
        pos.astype(jnp.float32).reshape(total_agents, 3),
        team.astype(jnp.int8).reshape(total_agents),
        current_area.astype(jnp.int32).reshape(total_agents),
        body_h_arr,
        flags_u8,
    )
    px_out = out_x.reshape(batch_size, a_pad)[:, :num_agents]
    py_out = out_y.reshape(batch_size, a_pad)[:, :num_agents]
    pz_out = out_z.reshape(batch_size, a_pad)[:, :num_agents]
    area_out = out_area.reshape(batch_size, a_pad)[:, :num_agents]
    return jnp.stack([px_out, py_out, pz_out], axis=-1), area_out


__all__ = [
    "PALLAS_BLOCK_SIZE",
    "integrate_substeps_pallas",
    "lean_wall_blocked_pallas",
    "sample_headroom_pallas",
    "separation_slide_and_area_pallas",
    "supports_pallas_area_grid",
    "supports_pallas_multifloor",
    "update_area_indices_pallas",
    "wall_slide_step_pallas",
]
