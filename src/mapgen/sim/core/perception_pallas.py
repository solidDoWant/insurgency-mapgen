"""Fused Pallas-Triton GPU kernels for ``mapgen.sim.core.sight.step_perception`` with CPU interpret support.

Accelerates the dominant memory-bound pairwise visibility, obscurant, dynamic-solid,
lighting/glare, and held-look stages inside ``step_perception``:

- ``perception_pairwise_pallas``: fuses area-sight lookup, distance/night-range gating,
  FOV cone gating, smoke sphere blocking, fire cylinder blocking, dynamic closed-door
  and intact-crate AABB blocking, optional area-only darkness miss, and held-look
  updates into a single kernel launch over flattened ``P = B * A * A`` pairs without
  materializing ``[B, A, A, K]``, ``[B, A, A, D]``, or ``[B, A, A, K_b]`` tensors in HBM.
  Uses per-lane activity flags and block-level ``jax.lax.cond`` early-outs to skip
  smoke, fire, door, and crate loops entirely when inactive or when no pair in the
  block requires dynamic-solid checks.
- ``perception_lighting_held_look_pallas``: when ``gear`` is present and low-light or
  glare is enabled, fuses flashlight cone/splash illumination, weaponlight reveal,
  glare blinding, darkness miss, held-look updates, and ``pre_bvh_sight`` assembly in
  registers without materializing ``[B, A, A, A]`` or ``[B, A, A, A, 2]`` tensors in HBM,
  with block-level early-out when no agent in the block's lanes has a flashlight active.

All kernels process ``PALLAS_BLOCK_SIZE = 64`` elements per Triton program with masked
boundary loads and padded coalesced stores so arbitrary ``(B, A)`` shapes work cleanly
on GPU and in CPU ``interpret=True`` mode.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl

from mapgen.sim.core.doors import (
    active_breakable_blocks,
    active_door_blocks,
    resolve_breakable_tables,
    resolve_door_tables,
)
from mapgen.sim.core.movement_pallas import PALLAS_BLOCK_SIZE, _any_lane_triton, _compiler_params
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    WEAPON_SLOT_KNIFE,
    AgentState,
    GearToggleState,
    PerceptionState,
    SimConfig,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.firesight import FLAME_HEIGHT
from mapgen.sim.sight import LOOK_TICKS
from mapgen.sim.weaponlights import (
    BODY_HALF_WIDTH,
    CONE_FADE,
    CONE_FULL,
    CONE_HALF_ANGLE,
    CONE_REACH,
    OTHERS_RADIUS,
    OTHERS_REACH,
    SHOWS_HALF_ANGLE,
)

# Per-agent flag bits for perception_pairwise_pallas.
_AF_LIVE: Final[int] = 1
_AF_FLASH_OK: Final[int] = 2
_AF_FINITE_VIEW: Final[int] = 4
_AF_VALID_AREA: Final[int] = 8
_AF_VIEWER_AIDED: Final[int] = 16
_AF_TARGET_LIGHT: Final[int] = 32

# Per-lane activity flag bits for block-level early-outs.
_LF_HAS_SMOKE: Final[int] = 1
_LF_HAS_FIRE: Final[int] = 2
_LF_HAS_DOOR: Final[int] = 4
_LF_HAS_CRATE: Final[int] = 8
_LF_HAS_LIGHT: Final[int] = 16

# Per-agent gear/lighting flag bits for perception_lighting_held_look_pallas.
_GF_LIGHT_ON: Final[int] = 1
_GF_LASER_ON: Final[int] = 2
_GF_NVG_ON: Final[int] = 4
_GF_MUZZLE_FLASH: Final[int] = 8
_GF_FINITE_VIEW: Final[int] = 16

_PARALLEL_EPS: Final[float] = 1e-6
_FLASHLIGHT_SHOWS_HALF_ANGLE: Final[float] = float(SHOWS_HALF_ANGLE[1])
_LASER_SHOWS_HALF_ANGLE: Final[float] = float(SHOWS_HALF_ANGLE[2])


@dataclass(frozen=True, slots=True)
class _PairwiseCfg:
    total_pairs: int
    num_agents: int
    area_cap: int
    sight_mode: int  # 0=None, 1=2D[N,N], 2=3D[B,N,N], 3=4D[N,N,G,G], 4=5D[B,N,N,G,G]
    coarse_grid: int
    num_smoke: int
    num_fire: int
    num_doors: int
    doors_batched: bool
    num_crates: int
    crates_batched: bool
    is_night_map: bool
    has_night_gear: bool
    emit_base_los: bool
    no_light_glare_miss: bool
    sight_range_sq: float
    dark_range: float
    full_range: float
    cos_half_sq: float
    fire_radius_sq: float


@dataclass(frozen=True, slots=True)
class _LightingCfg:
    total_pairs: int
    num_agents: int
    enable_low_light: bool
    enable_glare: bool
    add_bearer_light: bool
    full_light: float
    dark_scale: float
    bearer_light_share: float
    glare_scale: float
    glare_inv_range: float
    glare_beam_power: float
    cos_glare_view: float
    inv_hide_cone: float
    cos_cone_half: float
    inv_cone_fade_span: float
    cos_light_shows: float
    cos_laser_shows: float


def resolve_perception_use_pallas(
    *,
    use_pallas: bool | None = None,
    pallas_interpret: bool = False,
) -> bool:
    """Resolve Pallas dispatch for ``step_perception``."""
    if pallas_interpret:
        return True
    if use_pallas is False:
        return False
    if use_pallas is True:
        return True
    return (not bool(jax.config.jax_disable_jit)) and pallas_triton_available()


def _prepare_sight_table(
    agents: AgentState,
    tables: SimStaticTables,
) -> tuple[int, int, int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Flatten ``tables.sight_table`` and precompute per-agent area and coarse-grid indices."""
    batch, num_agents = int(agents.pos.shape[0]), int(agents.pos.shape[1])
    total_agents = batch * num_agents
    area_cap = max(int(tables.area_centers.shape[-2]), 1)
    area_idx = agents.area_idx.astype(jnp.int32)
    valid_area = (area_idx >= jnp.int32(0)) & (area_idx < jnp.int32(area_cap))
    safe_area = jnp.clip(area_idx, jnp.int32(0), jnp.int32(area_cap - 1))

    table = tables.sight_table
    if table is None:
        dummy_u8 = jnp.ones((1,), dtype=jnp.uint8)
        dummy_i32 = jnp.zeros((total_agents,), dtype=jnp.int32)
        return (
            0,
            area_cap,
            1,
            dummy_u8,
            safe_area.reshape(total_agents),
            valid_area.reshape(total_agents),
            dummy_i32,
            dummy_i32,
        )

    if table.ndim in (2, 3):
        mode = 1 if table.ndim == 2 else 2
        coarse_grid = 1
        table_flat = table.astype(jnp.uint8).reshape(-1)
        coarse_ix = jnp.zeros((total_agents,), dtype=jnp.int32)
        coarse_iy = jnp.zeros((total_agents,), dtype=jnp.int32)
    else:
        mode = 3 if table.ndim == 4 else 4
        coarse_grid = int(table.shape[-1])
        last = coarse_grid - 1
        table_flat = table.astype(jnp.uint8).reshape(-1)
        if tables.area_rects.ndim == 2:
            rect = tables.area_rects[safe_area]
        else:
            b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
            rect = tables.area_rects[b_idx, safe_area]
        x0, y0, x1, y1 = rect[..., 0], rect[..., 1], rect[..., 2], rect[..., 3]
        ix = jnp.clip(
            jnp.round((agents.pos[..., 0] - x0) / jnp.maximum(x1 - x0, jnp.float32(1e-3)) * jnp.float32(last)),
            jnp.float32(0.0),
            jnp.float32(last),
        ).astype(jnp.int32)
        iy = jnp.clip(
            jnp.round((agents.pos[..., 1] - y0) / jnp.maximum(y1 - y0, jnp.float32(1e-3)) * jnp.float32(last)),
            jnp.float32(0.0),
            jnp.float32(last),
        ).astype(jnp.int32)
        coarse_ix = ix.reshape(total_agents)
        coarse_iy = iy.reshape(total_agents)

    return (
        mode,
        area_cap,
        coarse_grid,
        table_flat,
        safe_area.reshape(total_agents),
        valid_area.reshape(total_agents),
        coarse_ix,
        coarse_iy,
    )


def _prepare_area_light_ba(
    agents: AgentState,
    tables: SimStaticTables,
    full_light: float,
) -> jax.Array:
    """Gather per-agent ``float32[B, A]`` area light levels, defaulting to ``full_light``."""
    batch, num_agents = int(agents.pos.shape[0]), int(agents.pos.shape[1])
    full_l = jnp.float32(max(full_light, 1e-6))
    if tables.area_light is None:
        return jnp.full((batch, num_agents), full_l, dtype=jnp.float32)
    al_cap = int(tables.area_light.shape[-1])
    al_valid = (agents.area_idx >= 0) & (agents.area_idx < al_cap)
    al_safe = jnp.clip(agents.area_idx.astype(jnp.int32), 0, max(al_cap - 1, 0))
    if tables.area_light.ndim == 1:
        al_g = tables.area_light[al_safe].astype(jnp.float32)
    else:
        al_g = tables.area_light[jnp.arange(batch, dtype=jnp.int32)[:, None], al_safe].astype(jnp.float32)
    return jnp.where(al_valid, al_g, full_l).astype(jnp.float32)


def _prepare_obscurant_buffers(
    world: WorldDynamicState,
    smoke_radii: jax.Array,
    batch: int,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array, int, jax.Array, jax.Array, jax.Array]:
    """Flatten smoke and fire arrays and compute per-lane activity flags."""
    num_smoke = int(world.smoke_pos.shape[1])
    if num_smoke > 0:
        smoke_act = world.smoke_active.astype(jnp.bool_) & (world.smoke_ttl > 0)
        smoke_pos_flat = world.smoke_pos.astype(jnp.float32).reshape(batch * num_smoke, 3)
        smoke_r2_flat = (smoke_radii * smoke_radii).astype(jnp.float32).reshape(batch * num_smoke)
        smoke_act_u8 = smoke_act.astype(jnp.uint8).reshape(batch * num_smoke)
        lane_has_smoke = jnp.any(smoke_act, axis=-1)
    else:
        smoke_pos_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        smoke_r2_flat = jnp.zeros((1,), dtype=jnp.float32)
        smoke_act_u8 = jnp.zeros((1,), dtype=jnp.uint8)
        lane_has_smoke = jnp.zeros((batch,), dtype=jnp.bool_)

    num_fire = int(world.fire_pos.shape[1])
    if num_fire > 0:
        fire_act = world.fire_active.astype(jnp.bool_) & (world.fire_ttl > 0)
        fire_pos_flat = world.fire_pos.astype(jnp.float32).reshape(batch * num_fire, 3)
        fire_act_u8 = fire_act.astype(jnp.uint8).reshape(batch * num_fire)
        lane_has_fire = jnp.any(fire_act, axis=-1)
    else:
        fire_pos_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        fire_act_u8 = jnp.zeros((1,), dtype=jnp.uint8)
        lane_has_fire = jnp.zeros((batch,), dtype=jnp.bool_)

    return (
        num_smoke,
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        lane_has_smoke,
        num_fire,
        fire_pos_flat,
        fire_act_u8,
        lane_has_fire,
    )


def _triton_segment_hits_aabb_vec(
    origin: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    lo: tuple[jax.Array, jax.Array, jax.Array],
    hi: tuple[jax.Array, jax.Array, jax.Array],
) -> jax.Array:
    """Slab-method segment ``[origin, origin + delta]`` vs AABB intersection."""
    ox, oy, oz = origin
    dx, dy, dz = delta
    lox, loy, loz = lo
    hix, hiy, hiz = hi
    eps = jnp.float32(_PARALLEL_EPS)
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    pos_inf = jnp.float32(jnp.inf)
    neg_inf = jnp.float32(-jnp.inf)

    has_x = jnp.abs(dx) > eps
    safe_dx = jnp.where(has_x, dx, one)
    t0x = (lox - ox) / safe_dx
    t1x = (hix - ox) / safe_dx
    in_x = (ox >= lox) & (ox <= hix)
    tmin_x = jnp.where(has_x, jnp.minimum(t0x, t1x), jnp.where(in_x, zero, pos_inf))
    tmax_x = jnp.where(has_x, jnp.maximum(t0x, t1x), jnp.where(in_x, one, neg_inf))

    has_y = jnp.abs(dy) > eps
    safe_dy = jnp.where(has_y, dy, one)
    t0y = (loy - oy) / safe_dy
    t1y = (hiy - oy) / safe_dy
    in_y = (oy >= loy) & (oy <= hiy)
    tmin_y = jnp.where(has_y, jnp.minimum(t0y, t1y), jnp.where(in_y, zero, pos_inf))
    tmax_y = jnp.where(has_y, jnp.maximum(t0y, t1y), jnp.where(in_y, one, neg_inf))

    has_z = jnp.abs(dz) > eps
    safe_dz = jnp.where(has_z, dz, one)
    t0z = (loz - oz) / safe_dz
    t1z = (hiz - oz) / safe_dz
    in_z = (oz >= loz) & (oz <= hiz)
    tmin_z = jnp.where(has_z, jnp.minimum(t0z, t1z), jnp.where(in_z, zero, pos_inf))
    tmax_z = jnp.where(has_z, jnp.maximum(t0z, t1z), jnp.where(in_z, one, neg_inf))

    t_enter = jnp.maximum(zero, jnp.maximum(jnp.maximum(tmin_x, tmin_y), tmin_z))
    t_exit = jnp.minimum(one, jnp.minimum(jnp.minimum(tmax_x, tmax_y), tmax_z))
    return t_enter <= t_exit


def _triton_smoke_loop(
    smoke_pos_ref: Any,
    smoke_r2_ref: Any,
    smoke_act_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    seg_len_sq: jax.Array,
    b_idx: jax.Array,
    check_mask: jax.Array,
    num_smoke: int,
    load_fn: Any,
) -> jax.Array:
    """Test ``PALLAS_BLOCK_SIZE`` eye-to-eye segments against all active smoke spheres in registers."""
    ex_i, ey_i, ez_i = eye_i
    dx, dy, dz = delta
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    two = jnp.float32(2.0)
    base_s = b_idx * jnp.int32(num_smoke)
    init_blk = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    def body(k: jax.Array, blocked: jax.Array) -> jax.Array:
        need = check_mask & (~blocked)
        s_idx = base_s + k
        act_u8 = load_fn(smoke_act_ref.at[s_idx], mask=need, other=jnp.uint8(0))
        chk = need & (act_u8 != jnp.uint8(0))

        def _eval_smoke() -> jax.Array:
            sx = load_fn(smoke_pos_ref.at[s_idx, 0], mask=chk, other=zero)
            sy = load_fn(smoke_pos_ref.at[s_idx, 1], mask=chk, other=zero)
            sz = load_fn(smoke_pos_ref.at[s_idx, 2], mask=chk, other=zero)
            r2 = load_fn(smoke_r2_ref.at[s_idx], mask=chk, other=zero)
            tcx, tcy, tcz = sx - ex_i, sy - ey_i, sz - ez_i
            tc_sq = tcx * tcx + tcy * tcy + tcz * tcz
            along = dx * tcx + dy * tcy + dz * tcz
            t = jnp.clip(along / seg_len_sq, zero, one)
            cloud_d2 = tc_sq - t * (two * along - t * seg_len_sq)
            return blocked | (chk & (cloud_d2 <= r2))

        return jax.lax.cond(_any_lane_triton(chk), _eval_smoke, lambda: blocked)

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_smoke), body, init_blk)


def _triton_fire_loop(
    fire_pos_ref: Any,
    fire_act_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    eye_j: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    check_mask: jax.Array,
    num_fire: int,
    fire_radius_sq: float,
    load_fn: Any,
) -> jax.Array:
    """Test ``PALLAS_BLOCK_SIZE`` eye-to-eye segments against all active fire cylinders in registers."""
    ex_i, ey_i, ez_i = eye_i
    ex_j, ey_j, _ = eye_j
    dx, dy, dz = delta
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    r_sq = jnp.float32(fire_radius_sq)
    flame_h = jnp.float32(FLAME_HEIGHT)
    dd = jnp.maximum(dx * dx + dy * dy, jnp.float32(1e-6))
    base_f = b_idx * jnp.int32(num_fire)
    init_blk = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    def body(k: jax.Array, blocked: jax.Array) -> jax.Array:
        need = check_mask & (~blocked)
        f_idx = base_f + k
        act_u8 = load_fn(fire_act_ref.at[f_idx], mask=need, other=jnp.uint8(0))
        chk = need & (act_u8 != jnp.uint8(0))

        def _eval_fire() -> jax.Array:
            fx = load_fn(fire_pos_ref.at[f_idx, 0], mask=chk, other=zero)
            fy = load_fn(fire_pos_ref.at[f_idx, 1], mask=chk, other=zero)
            fz = load_fn(fire_pos_ref.at[f_idx, 2], mask=chk, other=zero)
            fax, fay = ex_i - fx, ey_i - fy
            ff_a = fax * fax + fay * fay
            fbx, fby = ex_j - fx, ey_j - fy
            ff_b = fbx * fbx + fby * fby
            half = (fax * dx + fay * dy) / dd
            gap = half * half - (ff_a - r_sq) / dd
            root = jnp.sqrt(jnp.maximum(gap, zero))
            neg_half = zero - half
            low = jnp.clip(neg_half - root, zero, one)
            high = jnp.clip(neg_half + root, zero, one)
            crosses = (gap > zero) & (low < high)
            z_low, z_high = ez_i + low * dz, ez_i + high * dz
            in_z = (jnp.maximum(z_low, z_high) >= fz) & (jnp.minimum(z_low, z_high) <= fz + flame_h)
            hit = chk & crosses & in_z & (~(ff_a < r_sq)) & (~(ff_b < r_sq))
            return blocked | hit

        return jax.lax.cond(_any_lane_triton(chk), _eval_fire, lambda: blocked)

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_fire), body, init_blk)


def _triton_aabb_loop(
    bounds_ref: Any,
    blocking_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    check_mask: jax.Array,
    num_boxes: int,
    batched_bounds: bool,
    load_fn: Any,
) -> jax.Array:
    """Test ``PALLAS_BLOCK_SIZE`` segments against active opaque AABBs (doors or crates) in registers."""
    zero = jnp.float32(0.0)
    base_b = b_idx * jnp.int32(num_boxes)
    init_blk = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)

    def body(k: jax.Array, blocked: jax.Array) -> jax.Array:
        need = check_mask & (~blocked)
        flag_idx = base_b + k
        blk_u8 = load_fn(blocking_ref.at[flag_idx], mask=need, other=jnp.uint8(0))
        chk = need & (blk_u8 != jnp.uint8(0))

        def _eval_box() -> jax.Array:
            ref_idx = flag_idx if batched_bounds else jnp.full((PALLAS_BLOCK_SIZE,), k, dtype=jnp.int32)
            lox = load_fn(bounds_ref.at[ref_idx, 0], mask=chk, other=zero)
            loy = load_fn(bounds_ref.at[ref_idx, 1], mask=chk, other=zero)
            loz = load_fn(bounds_ref.at[ref_idx, 2], mask=chk, other=zero)
            hix = load_fn(bounds_ref.at[ref_idx, 3], mask=chk, other=zero)
            hiy = load_fn(bounds_ref.at[ref_idx, 4], mask=chk, other=zero)
            hiz = load_fn(bounds_ref.at[ref_idx, 5], mask=chk, other=zero)
            hit = chk & _triton_segment_hits_aabb_vec(eye_i, delta, (lox, loy, loz), (hix, hiy, hiz))
            return blocked | hit

        return jax.lax.cond(_any_lane_triton(chk), _eval_box, lambda: blocked)

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_boxes), body, init_blk)


def _triton_lookup_area_vis(
    sight_ref: Any,
    safe_area_ref: Any,
    coarse_ix_ref: Any,
    coarse_iy_ref: Any,
    *,
    b_idx: jax.Array,
    i_flat: jax.Array,
    j_flat: jax.Array,
    flags_i: jax.Array,
    flags_j: jax.Array,
    pair_live: jax.Array,
    cfg: _PairwiseCfg,
    load_fn: Any,
) -> jax.Array:
    """Gather ``area_vis`` for ``PALLAS_BLOCK_SIZE`` pairs, skipping loads for dead/self pairs."""
    if cfg.sight_mode == 0:
        return jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    valid_i = (flags_i & jnp.uint8(_AF_VALID_AREA)) != jnp.uint8(0)
    valid_j = (flags_j & jnp.uint8(_AF_VALID_AREA)) != jnp.uint8(0)
    need_vis = pair_live & valid_i & valid_j
    ai = load_fn(safe_area_ref.at[i_flat], mask=need_vis, other=jnp.int32(0))
    aj = load_fn(safe_area_ref.at[j_flat], mask=need_vis, other=jnp.int32(0))
    n_areas = jnp.int32(cfg.area_cap)
    if cfg.sight_mode == 1:
        t_idx = ai * n_areas + aj
    elif cfg.sight_mode == 2:
        t_idx = (b_idx * n_areas + ai) * n_areas + aj
    else:
        g = jnp.int32(cfg.coarse_grid)
        ix = load_fn(coarse_ix_ref.at[j_flat], mask=need_vis, other=jnp.int32(0))
        iy = load_fn(coarse_iy_ref.at[j_flat], mask=need_vis, other=jnp.int32(0))
        if cfg.sight_mode == 3:
            t_idx = ((ai * n_areas + aj) * g + ix) * g + iy
        else:
            t_idx = (((b_idx * n_areas + ai) * n_areas + aj) * g + ix) * g + iy
    vis_u8 = load_fn(sight_ref.at[t_idx], mask=need_vis, other=jnp.uint8(0))
    return need_vis & (vis_u8 != jnp.uint8(0))


def _triton_range_fov_gate(
    look_ref: Any,
    fwd_xy_ref: Any,
    *,
    delta: tuple[jax.Array, jax.Array, jax.Array],
    dist_sq: jax.Array,
    i_flat: jax.Array,
    j_flat: jax.Array,
    flags_i: jax.Array,
    flags_j: jax.Array,
    pair_live: jax.Array,
    area_vis: jax.Array,
    cfg: _PairwiseCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Compute ``(in_range, in_fov)`` for ``PALLAS_BLOCK_SIZE`` pairs in registers."""
    dx, dy, dz = delta
    zero = jnp.float32(0.0)
    if cfg.is_night_map:
        if cfg.has_night_gear:
            v_aided = (flags_i & jnp.uint8(_AF_VIEWER_AIDED)) != jnp.uint8(0)
            t_light = (flags_j & jnp.uint8(_AF_TARGET_LIGHT)) != jnp.uint8(0)
            need_fwd = pair_live & area_vis & t_light & (~v_aided)
            fwd_x = load_fn(fwd_xy_ref.at[j_flat, 0], mask=need_fwd, other=zero)
            fwd_y = load_fn(fwd_xy_ref.at[j_flat, 1], mask=need_fwd, other=zero)
            facing_v = (fwd_x * (zero - dx) + fwd_y * (zero - dy)) > zero
            pair_r = jnp.where(
                v_aided | (t_light & facing_v),
                jnp.float32(cfg.full_range),
                jnp.float32(cfg.dark_range),
            )
            in_range = dist_sq <= (pair_r * pair_r)
        else:
            dark_r = jnp.float32(cfg.dark_range)
            in_range = dist_sq <= (dark_r * dark_r)
    else:
        in_range = dist_sq <= jnp.float32(cfg.sight_range_sq)

    finite_view_i = (flags_i & jnp.uint8(_AF_FINITE_VIEW)) != jnp.uint8(0)
    need_fov = pair_live & area_vis & in_range & finite_view_i
    lx = load_fn(look_ref.at[i_flat, 0], mask=need_fov, other=zero)
    ly = load_fn(look_ref.at[i_flat, 1], mask=need_fov, other=zero)
    lz = load_fn(look_ref.at[i_flat, 2], mask=need_fov, other=zero)
    ahead = dx * lx + dy * ly + dz * lz
    in_fov = ((ahead >= zero) & (ahead * ahead >= dist_sq * jnp.float32(cfg.cos_half_sq))) | (~finite_view_i)
    return in_range, in_fov


def _triton_obscurants_and_solids(
    refs: tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any],
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    eye_j: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    dist_sq: jax.Array,
    b_idx: jax.Array,
    in_bounds: jax.Array,
    lflags: jax.Array,
    pre_obs_gate: jax.Array,
    pair_live_vis: jax.Array,
    cfg: _PairwiseCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate smoke, fire, door, and crate occlusion with block-level early-outs."""
    (
        smoke_pos_ref,
        smoke_r2_ref,
        smoke_act_ref,
        fire_pos_ref,
        fire_act_ref,
        door_bounds_ref,
        door_blk_ref,
        crate_bounds_ref,
        crate_blk_ref,
    ) = refs
    b_zero = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    has_smoke = in_bounds & ((lflags & jnp.uint8(_LF_HAS_SMOKE)) != jnp.uint8(0))
    has_fire = in_bounds & ((lflags & jnp.uint8(_LF_HAS_FIRE)) != jnp.uint8(0))

    if cfg.num_smoke > 0:
        seg_len_sq = jnp.maximum(dist_sq, jnp.float32(1e-6))
        smoke_blocked = jax.lax.cond(
            _any_lane_triton(has_smoke),
            lambda: _triton_smoke_loop(
                smoke_pos_ref,
                smoke_r2_ref,
                smoke_act_ref,
                eye_i=eye_i,
                delta=delta,
                seg_len_sq=seg_len_sq,
                b_idx=b_idx,
                check_mask=has_smoke,
                num_smoke=cfg.num_smoke,
                load_fn=load_fn,
            ),
            lambda: b_zero,
        )
    else:
        smoke_blocked = b_zero

    if cfg.num_fire > 0:
        fire_blocked = jax.lax.cond(
            _any_lane_triton(has_fire),
            lambda: _triton_fire_loop(
                fire_pos_ref,
                fire_act_ref,
                eye_i=eye_i,
                eye_j=eye_j,
                delta=delta,
                b_idx=b_idx,
                check_mask=has_fire,
                num_fire=cfg.num_fire,
                fire_radius_sq=cfg.fire_radius_sq,
                load_fn=load_fn,
            ),
            lambda: b_zero,
        )
    else:
        fire_blocked = b_zero

    obscured = smoke_blocked | fire_blocked
    fast_gate = pre_obs_gate & (~obscured)
    if cfg.emit_base_los:
        has_light = in_bounds & ((lflags & jnp.uint8(_LF_HAS_LIGHT)) != jnp.uint8(0))
        need_solid = fast_gate | (pair_live_vis & has_light)
    else:
        need_solid = fast_gate

    solid_blocked = b_zero
    if cfg.num_doors > 0:
        chk_door = need_solid & ((lflags & jnp.uint8(_LF_HAS_DOOR)) != jnp.uint8(0))
        door_blk = jax.lax.cond(
            _any_lane_triton(chk_door),
            lambda: _triton_aabb_loop(
                door_bounds_ref,
                door_blk_ref,
                eye_i=eye_i,
                delta=delta,
                b_idx=b_idx,
                check_mask=chk_door,
                num_boxes=cfg.num_doors,
                batched_bounds=cfg.doors_batched,
                load_fn=load_fn,
            ),
            lambda: b_zero,
        )
        solid_blocked = solid_blocked | door_blk

    if cfg.num_crates > 0:
        chk_crate = need_solid & (~solid_blocked) & ((lflags & jnp.uint8(_LF_HAS_CRATE)) != jnp.uint8(0))
        crate_blk = jax.lax.cond(
            _any_lane_triton(chk_crate),
            lambda: _triton_aabb_loop(
                crate_bounds_ref,
                crate_blk_ref,
                eye_i=eye_i,
                delta=delta,
                b_idx=b_idx,
                check_mask=chk_crate,
                num_boxes=cfg.num_crates,
                batched_bounds=cfg.crates_batched,
                load_fn=load_fn,
            ),
            lambda: b_zero,
        )
        solid_blocked = solid_blocked | crate_blk

    return obscured, solid_blocked


def _triton_held_look_update(
    held_ok_ref: Any,
    held_ttl_ref: Any,
    look_roll_ref: Any,
    *,
    safe_p: jax.Array,
    in_bounds: jax.Array,
    obscured: jax.Array,
    seen_prob: jax.Array,
    no_light_glare_miss: bool,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Update ``(next_held_ok, next_held_ttl_i32)`` matching ``_update_held_look``."""
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    prev_ttl = load_fn(held_ttl_ref.at[safe_p], mask=in_bounds, other=jnp.int16(0)).astype(jnp.int32)
    prev_ok = load_fn(held_ok_ref.at[safe_p], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
    dec_ttl = prev_ttl - jnp.int32(1)
    redraw = dec_ttl <= jnp.int32(0)

    if no_light_glare_miss:
        has_miss = obscured
        fresh_ok = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
    else:
        has_miss = obscured | (seen_prob < one)
        chance = jnp.where(obscured, zero, seen_prob)
        need_roll = in_bounds & has_miss & redraw & (~obscured)
        roll = load_fn(look_roll_ref.at[safe_p], mask=need_roll, other=one)
        fresh_ok = (~obscured) & (roll < chance)

    next_held_ok = jnp.where(has_miss, jnp.where(redraw, fresh_ok, prev_ok), jnp.bool_(True))
    next_held_ttl = jnp.where(has_miss, jnp.where(redraw, jnp.int32(LOOK_TICKS), dec_ttl), jnp.int32(0))
    return next_held_ok, next_held_ttl


def _make_pairwise_kernel(cfg: _PairwiseCfg) -> Any:
    """Build fused Pallas-Triton kernel for pairwise visibility, obscurants, dynamic solids, and held look."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        eyes_ref: Any,
        look_ref: Any,
        fwd_xy_ref: Any,
        agent_flags_ref: Any,
        lane_flags_ref: Any,
        sight_ref: Any,
        safe_area_ref: Any,
        coarse_ix_ref: Any,
        coarse_iy_ref: Any,
        smoke_pos_ref: Any,
        smoke_r2_ref: Any,
        smoke_act_ref: Any,
        fire_pos_ref: Any,
        fire_act_ref: Any,
        door_bounds_ref: Any,
        door_blk_ref: Any,
        crate_bounds_ref: Any,
        crate_blk_ref: Any,
        dark_target_ref: Any,
        held_ok_ref: Any,
        held_ttl_ref: Any,
        look_roll_ref: Any,
        out_primary_ref: Any,
        out_aux_a_ref: Any,
        out_aux_b_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        p_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = p_idx < jnp.int32(cfg.total_pairs)
        safe_p = jnp.minimum(p_idx, jnp.int32(cfg.total_pairs - 1))

        num_a, aa = jnp.int32(cfg.num_agents), jnp.int32(cfg.num_agents * cfg.num_agents)
        b_idx = safe_p // aa
        rem = safe_p - b_idx * aa
        i_idx = rem // num_a
        j_idx = rem - i_idx * num_a
        i_flat, j_flat = b_idx * num_a + i_idx, b_idx * num_a + j_idx

        zero, one = jnp.float32(0.0), jnp.float32(1.0)
        flags_i = load_fn(agent_flags_ref.at[i_flat], mask=in_bounds, other=jnp.uint8(0))
        flags_j = load_fn(agent_flags_ref.at[j_flat], mask=in_bounds, other=jnp.uint8(0))
        lflags = load_fn(lane_flags_ref.at[b_idx], mask=in_bounds, other=jnp.uint8(0))

        pair_live = (
            in_bounds
            & ((flags_i & jnp.uint8(_AF_LIVE)) != jnp.uint8(0))
            & ((flags_j & jnp.uint8(_AF_LIVE)) != jnp.uint8(0))
            & (i_idx != j_idx)
        )
        flash_ok_i = (flags_i & jnp.uint8(_AF_FLASH_OK)) != jnp.uint8(0)
        need_eyes = pair_live | (in_bounds & ((lflags & jnp.uint8(_LF_HAS_SMOKE | _LF_HAS_FIRE)) != jnp.uint8(0)))

        ex_i = load_fn(eyes_ref.at[i_flat, 0], mask=need_eyes, other=zero)
        ey_i = load_fn(eyes_ref.at[i_flat, 1], mask=need_eyes, other=zero)
        ez_i = load_fn(eyes_ref.at[i_flat, 2], mask=need_eyes, other=zero)
        ex_j = load_fn(eyes_ref.at[j_flat, 0], mask=need_eyes, other=zero)
        ey_j = load_fn(eyes_ref.at[j_flat, 1], mask=need_eyes, other=zero)
        ez_j = load_fn(eyes_ref.at[j_flat, 2], mask=need_eyes, other=zero)
        dx, dy, dz = ex_j - ex_i, ey_j - ey_i, ez_j - ez_i
        dist_sq = dx * dx + dy * dy + dz * dz

        area_vis = _triton_lookup_area_vis(
            sight_ref,
            safe_area_ref,
            coarse_ix_ref,
            coarse_iy_ref,
            b_idx=b_idx,
            i_flat=i_flat,
            j_flat=j_flat,
            flags_i=flags_i,
            flags_j=flags_j,
            pair_live=pair_live,
            cfg=cfg,
            load_fn=load_fn,
        )
        in_range, in_fov = _triton_range_fov_gate(
            look_ref,
            fwd_xy_ref,
            delta=(dx, dy, dz),
            dist_sq=dist_sq,
            i_flat=i_flat,
            j_flat=j_flat,
            flags_i=flags_i,
            flags_j=flags_j,
            pair_live=pair_live,
            area_vis=area_vis,
            cfg=cfg,
            load_fn=load_fn,
        )
        pair_live_vis = pair_live & area_vis
        pre_obs_gate = pair_live_vis & in_range & in_fov & flash_ok_i

        obscured, solid_blocked = _triton_obscurants_and_solids(
            (
                smoke_pos_ref,
                smoke_r2_ref,
                smoke_act_ref,
                fire_pos_ref,
                fire_act_ref,
                door_bounds_ref,
                door_blk_ref,
                crate_bounds_ref,
                crate_blk_ref,
            ),
            eye_i=(ex_i, ey_i, ez_i),
            eye_j=(ex_j, ey_j, ez_j),
            delta=(dx, dy, dz),
            dist_sq=dist_sq,
            b_idx=b_idx,
            in_bounds=in_bounds,
            lflags=lflags,
            pre_obs_gate=pre_obs_gate,
            pair_live_vis=pair_live_vis,
            cfg=cfg,
            load_fn=load_fn,
        )
        gate_mask = pre_obs_gate & (~obscured) & (~solid_blocked)

        if cfg.emit_base_los:
            base_los = pair_live_vis & (~solid_blocked)
            store_fn(out_primary_ref.at[p_idx], gate_mask.astype(jnp.uint8))
            store_fn(out_aux_a_ref.at[p_idx], obscured.astype(jnp.uint8))
            store_fn(out_aux_b_ref.at[p_idx], base_los.astype(jnp.uint8))
            return

        seen_prob = (
            jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
            if cfg.no_light_glare_miss
            else one - load_fn(dark_target_ref.at[j_flat], mask=in_bounds, other=zero)
        )
        next_held_ok, next_held_ttl = _triton_held_look_update(
            held_ok_ref,
            held_ttl_ref,
            look_roll_ref,
            safe_p=safe_p,
            in_bounds=in_bounds,
            obscured=obscured,
            seen_prob=seen_prob,
            no_light_glare_miss=cfg.no_light_glare_miss,
            load_fn=load_fn,
        )
        store_fn(out_primary_ref.at[p_idx], (gate_mask & next_held_ok).astype(jnp.uint8))
        store_fn(out_aux_a_ref.at[p_idx], next_held_ok.astype(jnp.uint8))
        store_fn(out_aux_b_ref.at[p_idx], next_held_ttl.astype(jnp.int16))

    return kernel


def _make_splash_center_kernel(total_agents: int, num_agents: int) -> Any:
    """Build Pallas-Triton kernel computing per-agent flashlight ``splash_center[B * A, 3]``."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        eyes_ref: Any,
        beam_ref: Any,
        gear_flags_ref: Any,
        base_los_ref: Any,
        out_cx_ref: Any,
        out_cy_ref: Any,
        out_cz_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        u_flat = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = u_flat < jnp.int32(total_agents)
        safe_u = jnp.minimum(u_flat, jnp.int32(total_agents - 1))
        gflags = load_fn(gear_flags_ref.at[safe_u], mask=in_bounds, other=jnp.uint8(0))
        lit = in_bounds & ((gflags & jnp.uint8(_GF_LIGHT_ON)) != jnp.uint8(0))

        zero = jnp.float32(0.0)
        z_vec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)

        def _compute_splash() -> tuple[jax.Array, jax.Array, jax.Array]:
            num_a = jnp.int32(num_agents)
            b_idx = safe_u // num_a
            u_idx = safe_u - b_idx * num_a
            base_b = b_idx * num_a
            pair_row = safe_u * num_a

            ux = load_fn(eyes_ref.at[safe_u, 0], mask=lit, other=zero)
            uy = load_fn(eyes_ref.at[safe_u, 1], mask=lit, other=zero)
            uz = load_fn(eyes_ref.at[safe_u, 2], mask=lit, other=zero)
            bx = load_fn(beam_ref.at[safe_u, 0], mask=lit, other=zero)
            by = load_fn(beam_ref.at[safe_u, 1], mask=lit, other=zero)
            bz = load_fn(beam_ref.at[safe_u, 2], mask=lit, other=zero)

            reach = jnp.float32(OTHERS_REACH)
            body_hw = jnp.float32(BODY_HALF_WIDTH)
            eps = jnp.float32(1e-6)
            init_end = jnp.full((PALLAS_BLOCK_SIZE,), reach, dtype=jnp.float32)

            def body(t: jax.Array, best_end: jax.Array) -> jax.Array:
                los_u8 = load_fn(base_los_ref.at[pair_row + t], mask=lit, other=jnp.uint8(0))
                falls = lit & (los_u8 != jnp.uint8(0)) & (t != u_idx)
                t_flat = base_b + t
                tx = load_fn(eyes_ref.at[t_flat, 0], mask=falls, other=zero)
                ty = load_fn(eyes_ref.at[t_flat, 1], mask=falls, other=zero)
                tz = load_fn(eyes_ref.at[t_flat, 2], mask=falls, other=zero)
                lx, ly, lz = tx - ux, ty - uy, tz - uz
                away = jnp.maximum(jnp.sqrt(lx * lx + ly * ly + lz * lz), eps)
                ahead = lx * bx + ly * by + lz * bz
                beside = jnp.sqrt(jnp.maximum(away * away - ahead * ahead, zero))
                meets = falls & (beside <= body_hw) & (ahead > zero)
                return jnp.minimum(best_end, jnp.where(meets, ahead, reach))

            end = jnp.minimum(jax.lax.fori_loop(jnp.int32(0), num_a, body, init_end), reach)
            return ux + end * bx, uy + end * by, uz + end * bz

        cx, cy, cz = jax.lax.cond(_any_lane_triton(lit), _compute_splash, lambda: (z_vec, z_vec, z_vec))
        store_fn(out_cx_ref.at[u_flat], cx)
        store_fn(out_cy_ref.at[u_flat], cy)
        store_fn(out_cz_ref.at[u_flat], cz)

    return kernel


def _triton_beam_light_vec(
    refs: tuple[Any, Any, Any, Any, Any, Any],
    *,
    eye_j: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    away: jax.Array,
    i_idx: jax.Array,
    j_idx: jax.Array,
    i_flat: jax.Array,
    base_b: jax.Array,
    safe_p: jax.Array,
    gflags_i: jax.Array,
    has_light: jax.Array,
    cfg: _LightingCfg,
    load_fn: Any,
) -> jax.Array:
    """Compute ``flashlight_beam_light`` in registers for ``PALLAS_BLOCK_SIZE`` pairs."""
    beam_ref, gear_flags_ref, base_los_ref, splash_x_ref, splash_y_ref, splash_z_ref = refs
    ex_j, ey_j, ez_j = eye_j
    dx, dy, dz = delta
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    num_a = jnp.int32(cfg.num_agents)

    lit_i = has_light & ((gflags_i & jnp.uint8(_GF_LIGHT_ON)) != jnp.uint8(0)) & (i_idx != j_idx)
    los_ij = load_fn(base_los_ref.at[safe_p], mask=lit_i, other=jnp.uint8(0)) != jnp.uint8(0)
    falls_own = lit_i & los_ij
    bix = load_fn(beam_ref.at[i_flat, 0], mask=falls_own, other=zero)
    biy = load_fn(beam_ref.at[i_flat, 1], mask=falls_own, other=zero)
    biz = load_fn(beam_ref.at[i_flat, 2], mask=falls_own, other=zero)
    ahead = dx * bix + dy * biy + dz * biz
    fade = jnp.clip((jnp.float32(CONE_REACH) - away) * jnp.float32(cfg.inv_cone_fade_span), zero, one)
    cone = (
        jnp.minimum(jnp.float32(CONE_FULL) / away, one)
        * fade
        * (ahead >= jnp.float32(cfg.cos_cone_half) * away).astype(jnp.float32)
    )
    own = jnp.where(falls_own, cone, zero)

    inv_rad = jnp.float32(1.0 / OTHERS_RADIUS)
    init_other = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)

    def body(u: jax.Array, best_other: jax.Array) -> jax.Array:
        u_flat = base_b + u
        u_flags = load_fn(gear_flags_ref.at[u_flat], mask=has_light, other=jnp.uint8(0))
        u_lit = has_light & (u != i_idx) & (u != j_idx) & ((u_flags & jnp.uint8(_GF_LIGHT_ON)) != jnp.uint8(0))
        los_uj = load_fn(base_los_ref.at[u_flat * num_a + j_idx], mask=u_lit, other=jnp.uint8(0)) != jnp.uint8(0)
        falls_u = u_lit & los_uj

        def _eval_ball() -> jax.Array:
            sx = load_fn(splash_x_ref.at[u_flat], mask=falls_u, other=zero)
            sy = load_fn(splash_y_ref.at[u_flat], mask=falls_u, other=zero)
            sz = load_fn(splash_z_ref.at[u_flat], mask=falls_u, other=zero)
            ox, oy, oz = ex_j - sx, ey_j - sy, ez_j - sz
            ball = jnp.clip(one - jnp.sqrt(ox * ox + oy * oy + oz * oz) * inv_rad, zero, one)
            return jnp.maximum(best_other, jnp.where(falls_u, ball, zero))

        return jax.lax.cond(_any_lane_triton(falls_u), _eval_ball, lambda: best_other)

    others = jax.lax.fori_loop(jnp.int32(0), num_a, body, init_other)
    return jnp.maximum(own, others)


def _triton_glare_miss_vec(
    refs: tuple[Any, Any, Any, Any, Any],
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    delta_xy: tuple[jax.Array, jax.Array],
    i_idx: jax.Array,
    j_idx: jax.Array,
    i_flat: jax.Array,
    base_b: jax.Array,
    gflags_i: jax.Array,
    has_light: jax.Array,
    cfg: _LightingCfg,
    load_fn: Any,
) -> jax.Array:
    """Compute ``glare_miss_chance`` in registers for ``PALLAS_BLOCK_SIZE`` pairs."""
    eyes_ref, beam_ref, yaw_cs_ref, gear_flags_ref, base_los_ref = refs
    ex_i, ey_i, ez_i = eye_i
    dx, dy = delta_xy
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    neg_one = jnp.float32(-1.0)
    eps = jnp.float32(1e-6)
    rad_to_deg = jnp.float32(180.0 / np.pi)
    num_a = jnp.int32(cfg.num_agents)
    pair_row_i = i_flat * num_a

    finite_view_i = (gflags_i & jnp.uint8(_GF_FINITE_VIEW)) != jnp.uint8(0)
    cos_yi = load_fn(yaw_cs_ref.at[i_flat, 0], mask=has_light, other=one)
    sin_yi = load_fn(yaw_cs_ref.at[i_flat, 1], mask=has_light, other=zero)
    t_norm = jnp.sqrt(dx * dx + dy * dy)
    init_prod = jnp.ones((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)

    def body(l_idx: jax.Array, prod: jax.Array) -> jax.Array:
        l_flat = base_b + l_idx
        l_flags = load_fn(gear_flags_ref.at[l_flat], mask=has_light, other=jnp.uint8(0))
        l_lit = has_light & (l_idx != i_idx) & (l_idx != j_idx) & ((l_flags & jnp.uint8(_GF_LIGHT_ON)) != jnp.uint8(0))
        los_il = load_fn(base_los_ref.at[pair_row_i + l_idx], mask=l_lit, other=jnp.uint8(0)) != jnp.uint8(0)
        shines = l_lit & los_il

        def _eval_glare() -> jax.Array:
            lx = load_fn(eyes_ref.at[l_flat, 0], mask=shines, other=zero)
            ly = load_fn(eyes_ref.at[l_flat, 1], mask=shines, other=zero)
            lz = load_fn(eyes_ref.at[l_flat, 2], mask=shines, other=zero)
            blx = load_fn(beam_ref.at[l_flat, 0], mask=shines, other=zero)
            bly = load_fn(beam_ref.at[l_flat, 1], mask=shines, other=zero)
            blz = load_fn(beam_ref.at[l_flat, 2], mask=shines, other=zero)

            tlx, tly, tlz = lx - ex_i, ly - ey_i, lz - ez_i
            dist = jnp.sqrt(tlx * tlx + tly * tly + tlz * tlz)
            safe_dist = jnp.maximum(dist, eps)
            ux, uy, uz = tlx / safe_dist, tly / safe_dist, tlz / safe_dist

            facing = ux * cos_yi + uy * sin_yi
            looking = (facing >= jnp.float32(cfg.cos_glare_view)) | (~finite_view_i)
            aimed = jnp.clip(zero - (ux * blx + uy * bly + uz * blz), zero, one)
            if cfg.glare_beam_power == 4.0:
                a2 = aimed * aimed
                shape = a2 * a2
            else:
                shape = jnp.power(aimed, jnp.float32(cfg.glare_beam_power))
            scaled_d = dist * jnp.float32(cfg.glare_inv_range)
            near = one / (one + scaled_d * scaled_d)
            blind = jnp.clip(
                jnp.float32(cfg.glare_scale) * looking.astype(jnp.float32) * shape * near,
                zero,
                one,
            )

            s_norm = jnp.sqrt(tlx * tlx + tly * tly)
            cos_ang = (dx * tlx + dy * tly) / jnp.maximum(t_norm * s_norm, eps)
            off_deg = jnp.arccos(jnp.clip(cos_ang, neg_one, one)) * rad_to_deg
            near_light = jnp.clip(one - off_deg * jnp.float32(cfg.inv_hide_cone), zero, one)
            hide = jnp.where(shines, blind * near_light, zero)
            return prod * (one - hide)

        return jax.lax.cond(_any_lane_triton(shines), _eval_glare, lambda: prod)

    final_prod = jax.lax.fori_loop(jnp.int32(0), num_a, body, init_prod)
    return one - final_prod


def _triton_dark_and_glare_miss(
    refs: tuple[Any, Any, Any, Any, Any, Any, Any, Any, Any],
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    eye_j: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    i_idx: jax.Array,
    j_idx: jax.Array,
    i_flat: jax.Array,
    j_flat: jax.Array,
    base_b: jax.Array,
    safe_p: jax.Array,
    in_bounds: jax.Array,
    gflags_i: jax.Array,
    gflags_j: jax.Array,
    has_light: jax.Array,
    cfg: _LightingCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Compute ``(dark_miss, glare_miss)`` in registers for ``PALLAS_BLOCK_SIZE`` pairs."""
    (
        eyes_ref,
        beam_ref,
        yaw_cs_ref,
        area_light_ref,
        gear_flags_ref,
        base_los_ref,
        splash_x_ref,
        splash_y_ref,
        splash_z_ref,
    ) = refs
    dx, dy, dz = delta
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    z_vec = jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.float32)
    away = jnp.maximum(jnp.sqrt(dx * dx + dy * dy + dz * dz), jnp.float32(1e-6))

    if cfg.enable_low_light:
        light_j = (gflags_j & jnp.uint8(_GF_LIGHT_ON)) != jnp.uint8(0)
        laser_j = (gflags_j & jnp.uint8(_GF_LASER_ON)) != jnp.uint8(0)
        need_shows = in_bounds & (i_idx != j_idx) & (light_j | laser_j)

        def _eval_shows() -> jax.Array:
            bjx = load_fn(beam_ref.at[j_flat, 0], mask=need_shows, other=zero)
            bjy = load_fn(beam_ref.at[j_flat, 1], mask=need_shows, other=zero)
            bjz = load_fn(beam_ref.at[j_flat, 2], mask=need_shows, other=zero)
            aimed = ((zero - dx) * bjx + (zero - dy) * bjy + (zero - dz) * bjz) / away
            return need_shows & (
                (light_j & (aimed >= jnp.float32(cfg.cos_light_shows)))
                | (laser_j & (aimed >= jnp.float32(cfg.cos_laser_shows)))
            )

        shows = jax.lax.cond(
            _any_lane_triton(need_shows),
            _eval_shows,
            lambda: jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        beam_light = jax.lax.cond(
            _any_lane_triton(has_light),
            lambda: _triton_beam_light_vec(
                (beam_ref, gear_flags_ref, base_los_ref, splash_x_ref, splash_y_ref, splash_z_ref),
                eye_j=eye_j,
                delta=delta,
                away=away,
                i_idx=i_idx,
                j_idx=j_idx,
                i_flat=i_flat,
                base_b=base_b,
                safe_p=safe_p,
                gflags_i=gflags_i,
                has_light=has_light,
                cfg=cfg,
                load_fn=load_fn,
            ),
            lambda: z_vec,
        )
        full_l = jnp.float32(cfg.full_light)
        area_l = load_fn(area_light_ref.at[j_flat], mask=in_bounds, other=full_l)
        level = area_l + full_l * beam_light
        if cfg.add_bearer_light:
            level = level + jnp.where(light_j, jnp.float32(cfg.bearer_light_share) * full_l, zero)
        raw_share = jnp.clip(one - level / full_l, zero, one)
        muzzle_j = (gflags_j & jnp.uint8(_GF_MUZZLE_FLASH)) != jnp.uint8(0)
        nvg_i = (gflags_i & jnp.uint8(_GF_NVG_ON)) != jnp.uint8(0)
        share = jnp.where(shows | muzzle_j | nvg_i, zero, raw_share)
        dark_miss = jnp.clip(jnp.float32(cfg.dark_scale) * share, zero, one)
    else:
        dark_miss = z_vec

    if cfg.enable_glare:
        glare_miss = jax.lax.cond(
            _any_lane_triton(has_light),
            lambda: _triton_glare_miss_vec(
                (eyes_ref, beam_ref, yaw_cs_ref, gear_flags_ref, base_los_ref),
                eye_i=eye_i,
                delta_xy=(dx, dy),
                i_idx=i_idx,
                j_idx=j_idx,
                i_flat=i_flat,
                base_b=base_b,
                gflags_i=gflags_i,
                has_light=has_light,
                cfg=cfg,
                load_fn=load_fn,
            ),
            lambda: z_vec,
        )
    else:
        glare_miss = z_vec

    return dark_miss, glare_miss


def _make_lighting_held_look_kernel(cfg: _LightingCfg) -> Any:
    """Build fused Pallas-Triton kernel for darkness, flashlight beam/reveal, glare, and held look."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        eyes_ref: Any,
        beam_ref: Any,
        yaw_cs_ref: Any,
        area_light_ref: Any,
        gear_flags_ref: Any,
        lane_flags_ref: Any,
        gate_mask_ref: Any,
        obscured_ref: Any,
        base_los_ref: Any,
        splash_x_ref: Any,
        splash_y_ref: Any,
        splash_z_ref: Any,
        held_ok_ref: Any,
        held_ttl_ref: Any,
        look_roll_ref: Any,
        out_pre_bvh_ref: Any,
        out_held_ok_ref: Any,
        out_held_ttl_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        p_idx = pid * jnp.int32(PALLAS_BLOCK_SIZE) + jnp.arange(0, PALLAS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = p_idx < jnp.int32(cfg.total_pairs)
        safe_p = jnp.minimum(p_idx, jnp.int32(cfg.total_pairs - 1))

        num_a = jnp.int32(cfg.num_agents)
        aa = jnp.int32(cfg.num_agents * cfg.num_agents)
        b_idx = safe_p // aa
        rem = safe_p - b_idx * aa
        i_idx = rem // num_a
        j_idx = rem - i_idx * num_a
        base_b = b_idx * num_a
        i_flat = base_b + i_idx
        j_flat = base_b + j_idx

        zero = jnp.float32(0.0)
        one = jnp.float32(1.0)
        lflags = load_fn(lane_flags_ref.at[b_idx], mask=in_bounds, other=jnp.uint8(0))
        has_light = in_bounds & ((lflags & jnp.uint8(_LF_HAS_LIGHT)) != jnp.uint8(0))
        gflags_i = load_fn(gear_flags_ref.at[i_flat], mask=in_bounds, other=jnp.uint8(0))
        gflags_j = load_fn(gear_flags_ref.at[j_flat], mask=in_bounds, other=jnp.uint8(0))

        need_shows = (
            in_bounds & (i_idx != j_idx) & ((gflags_j & jnp.uint8(_GF_LIGHT_ON | _GF_LASER_ON)) != jnp.uint8(0))
        )
        need_eyes = has_light | (
            need_shows if cfg.enable_low_light else jnp.zeros((PALLAS_BLOCK_SIZE,), dtype=jnp.bool_)
        )
        ex_i = load_fn(eyes_ref.at[i_flat, 0], mask=need_eyes, other=zero)
        ey_i = load_fn(eyes_ref.at[i_flat, 1], mask=need_eyes, other=zero)
        ez_i = load_fn(eyes_ref.at[i_flat, 2], mask=need_eyes, other=zero)
        ex_j = load_fn(eyes_ref.at[j_flat, 0], mask=need_eyes, other=zero)
        ey_j = load_fn(eyes_ref.at[j_flat, 1], mask=need_eyes, other=zero)
        ez_j = load_fn(eyes_ref.at[j_flat, 2], mask=need_eyes, other=zero)

        dark_miss, glare_miss = _triton_dark_and_glare_miss(
            (
                eyes_ref,
                beam_ref,
                yaw_cs_ref,
                area_light_ref,
                gear_flags_ref,
                base_los_ref,
                splash_x_ref,
                splash_y_ref,
                splash_z_ref,
            ),
            eye_i=(ex_i, ey_i, ez_i),
            eye_j=(ex_j, ey_j, ez_j),
            delta=(ex_j - ex_i, ey_j - ey_i, ez_j - ez_i),
            i_idx=i_idx,
            j_idx=j_idx,
            i_flat=i_flat,
            j_flat=j_flat,
            base_b=base_b,
            safe_p=safe_p,
            in_bounds=in_bounds,
            gflags_i=gflags_i,
            gflags_j=gflags_j,
            has_light=has_light,
            cfg=cfg,
            load_fn=load_fn,
        )

        obscured = load_fn(obscured_ref.at[safe_p], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
        gate_mask = load_fn(gate_mask_ref.at[safe_p], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0)
        seen_prob = (one - dark_miss) * (one - glare_miss)
        next_held_ok, next_held_ttl = _triton_held_look_update(
            held_ok_ref,
            held_ttl_ref,
            look_roll_ref,
            safe_p=safe_p,
            in_bounds=in_bounds,
            obscured=obscured,
            seen_prob=seen_prob,
            no_light_glare_miss=False,
            load_fn=load_fn,
        )
        store_fn(out_pre_bvh_ref.at[p_idx], (gate_mask & next_held_ok).astype(jnp.uint8))
        store_fn(out_held_ok_ref.at[p_idx], next_held_ok.astype(jnp.uint8))
        store_fn(out_held_ttl_ref.at[p_idx], next_held_ttl.astype(jnp.int16))

    return kernel


def _prepare_dynamic_solid_buffers(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch: int,
) -> tuple[int, bool, jax.Array, jax.Array, jax.Array, int, bool, jax.Array, jax.Array, jax.Array]:
    """Prepare flat door and opaque-crate AABB buffers and per-lane activity flags."""
    dummy_bounds = jnp.zeros((1, 6), dtype=jnp.float32)
    dummy_u8 = jnp.zeros((1,), dtype=jnp.uint8)
    zeros_b = jnp.zeros((batch,), dtype=jnp.bool_)

    if tables.door_bounds is not None:
        door_bounds_b, door_blocking_b = active_door_blocks(world, tables, batch)
        num_doors = int(door_bounds_b.shape[1])
        doors_batched = tables.door_bounds.ndim == 3
        if doors_batched:
            door_bounds_flat = door_bounds_b.astype(jnp.float32).reshape(batch * num_doors, 6)
        else:
            raw_b, _ = resolve_door_tables(tables, 1)
            door_bounds_flat = raw_b[0].astype(jnp.float32)
        door_blk_u8 = door_blocking_b.astype(jnp.uint8).reshape(batch * num_doors)
        lane_has_door = jnp.any(door_blocking_b, axis=-1)
    else:
        num_doors, doors_batched = 0, False
        door_bounds_flat, door_blk_u8, lane_has_door = dummy_bounds, dummy_u8, zeros_b

    if tables.breakable_bounds is not None:
        brk_bounds_b, brk_kind_b, brk_intact_b = active_breakable_blocks(world, tables, batch)
        opaque_intact_b = brk_intact_b & (brk_kind_b == jnp.int8(BREAKABLE_CRATE))
        num_crates = int(brk_bounds_b.shape[1])
        crates_batched = tables.breakable_bounds.ndim == 3
        if crates_batched:
            crate_bounds_flat = brk_bounds_b.astype(jnp.float32).reshape(batch * num_crates, 6)
        else:
            raw_b, _, _ = resolve_breakable_tables(tables, 1)
            crate_bounds_flat = raw_b[0].astype(jnp.float32)
        crate_blk_u8 = opaque_intact_b.astype(jnp.uint8).reshape(batch * num_crates)
        lane_has_crate = jnp.any(opaque_intact_b, axis=-1)
    else:
        num_crates, crates_batched = 0, False
        crate_bounds_flat, crate_blk_u8, lane_has_crate = dummy_bounds, dummy_u8, zeros_b

    return (
        num_doors,
        doors_batched,
        door_bounds_flat,
        door_blk_u8,
        lane_has_door,
        num_crates,
        crates_batched,
        crate_bounds_flat,
        crate_blk_u8,
        lane_has_crate,
    )


def _run_gear_lighting_pass(  # noqa: PLR0917
    eyes_flat: jax.Array,
    yaw_rad: jax.Array,
    finite_view: jax.Array,
    live: jax.Array,
    agents: AgentState,
    tables: SimStaticTables,
    config: SimConfig,
    gear: GearToggleState,
    lane_flags: jax.Array,
    gate_mask_u8: jax.Array,
    obscured_u8: jax.Array,
    base_los_u8: jax.Array,
    held_ok_u8: jax.Array,
    held_ttl_i16: jax.Array,
    look_roll_flat: jax.Array,
    *,
    num_blocks: int,
    padded_pairs: int,
    full_light: float,
    dark_miss_max: float,
    low_light_strength: float,
    glare_scale: float,
    glare_range: float,
    glare_beam_power: float,
    glare_view_cone: float,
    glare_hide_cone: float,
    glare_flashlight_light: float,
    cparams: Any,
    interpret: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run Mode B splash-center + fused lighting/glare/held-look Pallas kernels."""
    batch, num_agents = int(agents.pos.shape[0]), int(agents.pos.shape[1])
    total_agents = batch * num_agents
    total_pairs = batch * num_agents * num_agents

    light_on = live & gear.light_on.astype(jnp.bool_)
    laser_on = live & gear.laser_on.astype(jnp.bool_)
    nvg_on = live & gear.nvg_on.astype(jnp.bool_)
    muzzle_flash = (
        live
        & (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0))
        & (~agents.weapon.suppressed_weapon.astype(jnp.bool_))
        & (agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE))
    )
    gear_flags = (
        light_on.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_GF_LIGHT_ON)
        + laser_on.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_GF_LASER_ON)
        + nvg_on.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_GF_NVG_ON)
        + muzzle_flash.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_GF_MUZZLE_FLASH)
        + finite_view.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_GF_FINITE_VIEW)
    )

    safe_pitch = jnp.where(jnp.isfinite(agents.pitch), agents.pitch, jnp.float32(0.0)).astype(jnp.float32)
    b_p = jnp.radians(safe_pitch)
    b_cos_p = jnp.cos(b_p)
    beam_xyz = jnp.stack([b_cos_p * jnp.cos(yaw_rad), b_cos_p * jnp.sin(yaw_rad), jnp.sin(b_p)], axis=-1).reshape(
        total_agents, 3
    )
    yaw_cs = jnp.stack([jnp.cos(yaw_rad), jnp.sin(yaw_rad)], axis=-1).reshape(total_agents, 2)

    if config.enable_low_light:
        area_light_flat = _prepare_area_light_ba(agents, tables, full_light).reshape(total_agents)
        agent_blocks = (total_agents + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
        padded_agents = agent_blocks * PALLAS_BLOCK_SIZE
        sx_pad, sy_pad, sz_pad = pl.pallas_call(
            _make_splash_center_kernel(total_agents, num_agents),
            out_shape=(
                jax.ShapeDtypeStruct((padded_agents,), jnp.float32),
                jax.ShapeDtypeStruct((padded_agents,), jnp.float32),
                jax.ShapeDtypeStruct((padded_agents,), jnp.float32),
            ),
            grid=(agent_blocks,),
            interpret=interpret,
            compiler_params=cparams,
            name="perception_splash_center_pallas",
        )(eyes_flat, beam_xyz, gear_flags, base_los_u8)
        splash_x, splash_y, splash_z = sx_pad[:total_agents], sy_pad[:total_agents], sz_pad[:total_agents]
    else:
        dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
        area_light_flat, splash_x, splash_y, splash_z = dummy_f32, dummy_f32, dummy_f32, dummy_f32

    light_cfg = _LightingCfg(
        total_pairs=total_pairs,
        num_agents=num_agents,
        enable_low_light=bool(config.enable_low_light),
        enable_glare=bool(config.enable_glare),
        add_bearer_light=bool(config.enable_glare),
        full_light=float(max(full_light, 1e-6)),
        dark_scale=float(max(0.0, low_light_strength) * max(0.0, min(1.0, dark_miss_max))),
        bearer_light_share=float(glare_flashlight_light),
        glare_scale=float(glare_scale),
        glare_inv_range=float(1.0 / max(glare_range, 1e-6)),
        glare_beam_power=float(glare_beam_power),
        cos_glare_view=float(np.cos(np.radians(glare_view_cone * 0.5))),
        inv_hide_cone=float(1.0 / max(glare_hide_cone, 1e-6)),
        cos_cone_half=float(np.cos(np.radians(CONE_HALF_ANGLE))),
        inv_cone_fade_span=float(1.0 / (CONE_REACH * (1.0 - CONE_FADE))),
        cos_light_shows=float(
            0.0 if _FLASHLIGHT_SHOWS_HALF_ANGLE == 90.0 else np.cos(np.radians(_FLASHLIGHT_SHOWS_HALF_ANGLE))
        ),
        cos_laser_shows=float(np.cos(np.radians(_LASER_SHOWS_HALF_ANGLE))),
    )

    pre_bvh_pad, next_ok_pad, next_ttl_pad = pl.pallas_call(
        _make_lighting_held_look_kernel(light_cfg),
        out_shape=(
            jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
            jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
            jax.ShapeDtypeStruct((padded_pairs,), jnp.int16),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=cparams,
        name="perception_lighting_held_look_pallas",
    )(
        eyes_flat,
        beam_xyz,
        yaw_cs,
        area_light_flat,
        gear_flags,
        lane_flags,
        gate_mask_u8,
        obscured_u8,
        base_los_u8,
        splash_x,
        splash_y,
        splash_z,
        held_ok_u8,
        held_ttl_i16,
        look_roll_flat,
    )
    pre_bvh = (pre_bvh_pad[:total_pairs] != jnp.uint8(0)).reshape(batch, num_agents, num_agents)
    next_held_ok = (next_ok_pad[:total_pairs] != jnp.uint8(0)).reshape(batch, num_agents, num_agents)
    next_held_ttl = next_ttl_pad[:total_pairs].astype(jnp.int16).reshape(batch, num_agents, num_agents)
    return pre_bvh, next_held_ok, next_held_ttl


def _prepare_dark_target_flat(
    live: jax.Array,
    agents: AgentState,
    tables: SimStaticTables,
    *,
    has_gear_lighting: bool,
    no_light_glare_miss: bool,
    full_light: float,
    low_light_strength: float,
    dark_miss_max: float,
    total_agents: int,
) -> jax.Array:
    """Compute per-target area darkness miss ``float32[B * A]`` for Mode A low-light runs."""
    if has_gear_lighting or no_light_glare_miss:
        return jnp.zeros((1,), dtype=jnp.float32)
    full_l = jnp.float32(max(full_light, 1e-6))
    area_l_ba = _prepare_area_light_ba(agents, tables, full_light)
    muzzle_flash = (
        live
        & (agents.weapon.fire_cooldown.astype(jnp.float32) > jnp.float32(0.0))
        & (~agents.weapon.suppressed_weapon.astype(jnp.bool_))
        & (agents.weapon.slot != jnp.int8(WEAPON_SLOT_KNIFE))
    )
    raw_share = jnp.clip(jnp.float32(1.0) - area_l_ba / full_l, jnp.float32(0.0), jnp.float32(1.0))
    scale = jnp.float32(max(0.0, low_light_strength) * max(0.0, min(1.0, dark_miss_max)))
    return jnp.clip(
        scale * jnp.where(muzzle_flash, jnp.float32(0.0), raw_share), jnp.float32(0.0), jnp.float32(1.0)
    ).reshape(total_agents)


def perception_pre_bvh_pallas(  # noqa: PLR0917
    key_look: jax.Array,
    eyes: jax.Array,
    live: jax.Array,
    flash_ok_a: jax.Array,
    agents: AgentState,
    perception: PerceptionState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    config: SimConfig,
    *,
    sight_range: float,
    fov_deg: float,
    smoke_radii: jax.Array,
    fire_radius: float,
    gear: GearToggleState | None,
    full_light: float,
    dark_miss_max: float,
    low_light_strength: float,
    glare_scale: float,
    glare_range: float,
    glare_beam_power: float,
    glare_view_cone: float,
    glare_hide_cone: float,
    glare_flashlight_light: float,
    night_dark_range_scale: float,
    night_light_spot_scale: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Compute ``(pre_bvh_sight, next_held_ok, next_held_ttl)`` via fused Pallas-Triton kernel(s)."""
    batch, num_agents = int(agents.pos.shape[0]), int(agents.pos.shape[1])
    total_agents = batch * num_agents
    total_pairs = batch * num_agents * num_agents
    if total_pairs == 0:
        return (
            jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_),
            jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_),
            jnp.zeros((batch, num_agents, num_agents), dtype=jnp.int16),
        )

    num_blocks = (total_pairs + PALLAS_BLOCK_SIZE - 1) // PALLAS_BLOCK_SIZE
    padded_pairs = num_blocks * PALLAS_BLOCK_SIZE
    cparams = _compiler_params(interpret=interpret, num_warps=2)

    finite_view = jnp.isfinite(agents.yaw)
    safe_yaw = jnp.where(finite_view, agents.yaw, jnp.float32(0.0)).astype(jnp.float32)
    yaw_rad = jnp.radians(safe_yaw)
    pitch_rad = jnp.radians(agents.pitch.astype(jnp.float32))
    cos_p = jnp.cos(pitch_rad)
    look_xyz = jnp.stack([cos_p * jnp.cos(yaw_rad), cos_p * jnp.sin(yaw_rad), jnp.sin(pitch_rad)], axis=-1).reshape(
        total_agents, 3
    )

    sight_mode, area_cap, coarse_grid, sight_flat, safe_area, valid_area, coarse_ix, coarse_iy = _prepare_sight_table(
        agents, tables
    )
    agent_flags = (
        live.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_AF_LIVE)
        + flash_ok_a.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_AF_FLASH_OK)
        + finite_view.astype(jnp.uint8).reshape(total_agents) * jnp.uint8(_AF_FINITE_VIEW)
        + valid_area.astype(jnp.uint8) * jnp.uint8(_AF_VALID_AREA)
    )
    if config.is_night_map and gear is not None:
        v_aided = (
            (gear.light_on.astype(jnp.bool_) | gear.nvg_on.astype(jnp.bool_)).astype(jnp.uint8).reshape(total_agents)
        )
        t_light = gear.light_on.astype(jnp.uint8).reshape(total_agents)
        agent_flags = agent_flags + v_aided * jnp.uint8(_AF_VIEWER_AIDED) + t_light * jnp.uint8(_AF_TARGET_LIGHT)
        fwd_rad = jnp.deg2rad(agents.yaw.astype(jnp.float32))
        fwd_xy = jnp.stack([jnp.cos(fwd_rad), jnp.sin(fwd_rad)], axis=-1).reshape(total_agents, 2)
    else:
        fwd_xy = jnp.zeros((1, 2), dtype=jnp.float32)

    (
        num_smoke,
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        lane_has_smoke,
        num_fire,
        fire_pos_flat,
        fire_act_u8,
        lane_has_fire,
    ) = _prepare_obscurant_buffers(world, smoke_radii, batch)
    (
        num_doors,
        doors_batched,
        door_bounds_flat,
        door_blk_u8,
        lane_has_door,
        num_crates,
        crates_batched,
        crate_bounds_flat,
        crate_blk_u8,
        lane_has_crate,
    ) = _prepare_dynamic_solid_buffers(world, tables, batch)

    has_gear_lighting = (gear is not None) and (config.enable_low_light or config.enable_glare)
    if gear is None:
        no_light_glare_miss = (not config.enable_low_light) or (tables.area_light is None and full_light >= 1e-6)
        lane_has_light = jnp.zeros((batch,), dtype=jnp.bool_)
    else:
        no_light_glare_miss = (not config.enable_low_light) and (not config.enable_glare)
        lane_has_light = jnp.any(live & gear.light_on.astype(jnp.bool_), axis=-1)

    lane_flags = (
        lane_has_smoke.astype(jnp.uint8) * jnp.uint8(_LF_HAS_SMOKE)
        + lane_has_fire.astype(jnp.uint8) * jnp.uint8(_LF_HAS_FIRE)
        + lane_has_door.astype(jnp.uint8) * jnp.uint8(_LF_HAS_DOOR)
        + lane_has_crate.astype(jnp.uint8) * jnp.uint8(_LF_HAS_CRATE)
        + lane_has_light.astype(jnp.uint8) * jnp.uint8(_LF_HAS_LIGHT)
    )

    dark_target_flat = _prepare_dark_target_flat(
        live,
        agents,
        tables,
        has_gear_lighting=has_gear_lighting,
        no_light_glare_miss=no_light_glare_miss,
        full_light=full_light,
        low_light_strength=low_light_strength,
        dark_miss_max=dark_miss_max,
        total_agents=total_agents,
    )

    look_roll_flat = (
        jnp.zeros((1,), dtype=jnp.float32)
        if no_light_glare_miss
        else jax.random.uniform(key_look, (batch, num_agents, num_agents), dtype=jnp.float32).reshape(total_pairs)
    )
    held_ok_u8 = perception.held_look_ok.astype(jnp.uint8).reshape(total_pairs)
    held_ttl_i16 = perception.held_look_ttl.astype(jnp.int16).reshape(total_pairs)
    eyes_flat = eyes.astype(jnp.float32).reshape(total_agents, 3)

    pw_cfg = _PairwiseCfg(
        total_pairs=total_pairs,
        num_agents=num_agents,
        area_cap=area_cap,
        sight_mode=sight_mode,
        coarse_grid=coarse_grid,
        num_smoke=num_smoke,
        num_fire=num_fire,
        num_doors=num_doors,
        doors_batched=doors_batched,
        num_crates=num_crates,
        crates_batched=crates_batched,
        is_night_map=bool(config.is_night_map),
        has_night_gear=gear is not None,
        emit_base_los=has_gear_lighting,
        no_light_glare_miss=no_light_glare_miss,
        sight_range_sq=float(sight_range * sight_range),
        dark_range=float(sight_range * night_dark_range_scale),
        full_range=float(sight_range * night_light_spot_scale),
        cos_half_sq=float(np.cos(np.radians(fov_deg) * 0.5) ** 2),
        fire_radius_sq=float(fire_radius * fire_radius),
    )

    out_aux_b_dtype = jnp.uint8 if has_gear_lighting else jnp.int16
    out_primary_pad, out_aux_a_pad, out_aux_b_pad = pl.pallas_call(
        _make_pairwise_kernel(pw_cfg),
        out_shape=(
            jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
            jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
            jax.ShapeDtypeStruct((padded_pairs,), out_aux_b_dtype),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=cparams,
        name="perception_pairwise_pallas",
    )(
        eyes_flat,
        look_xyz,
        fwd_xy,
        agent_flags,
        lane_flags,
        sight_flat,
        safe_area,
        coarse_ix,
        coarse_iy,
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        door_bounds_flat,
        door_blk_u8,
        crate_bounds_flat,
        crate_blk_u8,
        dark_target_flat,
        held_ok_u8,
        held_ttl_i16,
        look_roll_flat,
    )

    if not has_gear_lighting:
        pre_bvh = (out_primary_pad[:total_pairs] != jnp.uint8(0)).reshape(batch, num_agents, num_agents)
        next_held_ok = (out_aux_a_pad[:total_pairs] != jnp.uint8(0)).reshape(batch, num_agents, num_agents)
        next_held_ttl = out_aux_b_pad[:total_pairs].astype(jnp.int16).reshape(batch, num_agents, num_agents)
        return pre_bvh, next_held_ok, next_held_ttl

    assert gear is not None
    return _run_gear_lighting_pass(
        eyes_flat,
        yaw_rad,
        finite_view,
        live,
        agents,
        tables,
        config,
        gear,
        lane_flags,
        out_primary_pad[:total_pairs],
        out_aux_a_pad[:total_pairs],
        out_aux_b_pad[:total_pairs],
        held_ok_u8,
        held_ttl_i16,
        look_roll_flat,
        num_blocks=num_blocks,
        padded_pairs=padded_pairs,
        full_light=full_light,
        dark_miss_max=dark_miss_max,
        low_light_strength=low_light_strength,
        glare_scale=glare_scale,
        glare_range=glare_range,
        glare_beam_power=glare_beam_power,
        glare_view_cone=glare_view_cone,
        glare_hide_cone=glare_hide_cone,
        glare_flashlight_light=glare_flashlight_light,
        cparams=cparams,
        interpret=interpret,
    )


__all__ = [
    "perception_pre_bvh_pallas",
    "resolve_perception_use_pallas",
]
