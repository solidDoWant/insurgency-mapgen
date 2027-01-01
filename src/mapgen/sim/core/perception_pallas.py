"""Ultra-lean Pallas-Triton GPU kernels for ``mapgen.sim.core.sight.step_perception``.

Targets the two genuinely memory- and work-bound pairwise stages inside ``step_perception``
while keeping lightweight coalesced ``[B, A, A]`` elementwise ops in XLA:

- ``obscurants_blocks_pairs_pallas``: fuses smoke-sphere and fire-cylinder segment blocking
  over the symmetric upper triangle + diagonal (``A * (A + 1) / 2`` pairs, ``BLOCK = 128``,
  ``num_warps = 4``) with a single block-level early-out when no smoke/fire is active in the
  block's lanes and zero inner conditionals inside the cloud loops. Eliminates both
  ``[B, A, A, K]`` ``einsum`` launches and HBM intermediates.
- ``dynamic_solid_blocks_pairs_pallas``: fuses closed-door and intact opaque-crate segment
  vs. AABB slab tests over the symmetric upper triangle (``A * (A - 1) / 2`` pairs,
  ``BLOCK = 32``, ``num_warps = 1``) gated by ``need_solid`` (skipping ~95% of pairs already
  culled by ``pair_live & area_vis & in_range & in_fov & (~obscured) & flash_ok``). Precomputes
  reciprocal segment directions once per active ray, uses a single warp-level early-out per
  block, and has zero inner conditionals inside the box loops.

Both kernels support CPU ``interpret=True`` parity testing and preserve exact symmetry.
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
from mapgen.sim.core.movement_pallas import _any_lane_triton, _compiler_params
from mapgen.sim.core.rays_pallas import pallas_triton_available
from mapgen.sim.core.state import BREAKABLE_CRATE, SimStaticTables, WorldDynamicState
from mapgen.sim.firesight import FLAME_HEIGHT

_OBS_BLOCK_SIZE: Final[int] = 128
_SOLID_BLOCK_SIZE: Final[int] = 32
_PARALLEL_EPS: Final[float] = 1e-6

_LF_HAS_SMOKE: Final[int] = 1
_LF_HAS_FIRE: Final[int] = 2
_LF_HAS_DOOR: Final[int] = 4
_LF_HAS_CRATE: Final[int] = 8


@dataclass(frozen=True, slots=True)
class _ObsCfg:
    total_pairs: int
    num_agents: int
    num_tri: int
    num_smoke: int
    num_fire: int
    fire_radius_sq: float


@dataclass(frozen=True, slots=True)
class _SolidCfg:
    total_pairs: int
    num_agents: int
    num_tri: int
    num_doors: int
    doors_batched: bool
    num_crates: int
    crates_batched: bool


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


def _triu_sym_indices(num_agents: int, *, include_diag: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(tri_i, tri_j, sym_map[A, A])`` for upper-triangle pairs.

    When ``include_diag=False``, ``sym_map`` reserves index ``0`` for the diagonal ``i == j``
    and maps off-diagonal ``(i, j)`` to ``1 .. num_tri``.
    """
    k = 0 if include_diag else 1
    tri_i, tri_j = np.triu_indices(num_agents, k=k)
    sym_map = np.zeros((num_agents, num_agents), dtype=np.int32)
    offset = 0 if include_diag else 1
    for idx, (i, j) in enumerate(zip(tri_i.tolist(), tri_j.tolist(), strict=True)):
        sym_map[i, j] = idx + offset
        sym_map[j, i] = idx + offset
    return tri_i.astype(np.int32), tri_j.astype(np.int32), sym_map


def _triton_smoke_pass(
    smoke_pos_ref: Any,
    smoke_r2_ref: Any,
    smoke_act_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    has_smoke: jax.Array,
    num_smoke: int,
    load_fn: Any,
) -> jax.Array:
    """Branchless smoke-sphere segment loop in registers (zero inner conds)."""
    ex_i, ey_i, ez_i = eye_i
    dx, dy, dz = delta
    zero, one, two = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(2.0)
    seg_len_sq = jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(1e-6))
    base_s = b_idx * jnp.int32(num_smoke)
    b_zero = jnp.zeros((_OBS_BLOCK_SIZE,), dtype=jnp.bool_)

    def body(k: jax.Array, blocked: jax.Array) -> jax.Array:
        s_idx = base_s + k
        act = (
            has_smoke
            & (~blocked)
            & (load_fn(smoke_act_ref.at[s_idx], mask=has_smoke, other=jnp.uint8(0)) != jnp.uint8(0))
        )
        sx = load_fn(smoke_pos_ref.at[s_idx, 0], mask=act, other=zero)
        sy = load_fn(smoke_pos_ref.at[s_idx, 1], mask=act, other=zero)
        sz = load_fn(smoke_pos_ref.at[s_idx, 2], mask=act, other=zero)
        r2 = load_fn(smoke_r2_ref.at[s_idx], mask=act, other=zero)
        tcx, tcy, tcz = sx - ex_i, sy - ey_i, sz - ez_i
        tc_sq = tcx * tcx + tcy * tcy + tcz * tcz
        along = dx * tcx + dy * tcy + dz * tcz
        t = jnp.clip(along / seg_len_sq, zero, one)
        cloud_d2 = tc_sq - t * (two * along - t * seg_len_sq)
        return blocked | (act & (cloud_d2 <= r2))

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_smoke), body, b_zero)


def _triton_fire_pass(
    fire_pos_ref: Any,
    fire_act_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    eye_j: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    need_fire: jax.Array,
    num_fire: int,
    fire_radius_sq: float,
    load_fn: Any,
) -> jax.Array:
    """Branchless fire-cylinder segment loop in registers (zero inner conds)."""
    ex_i, ey_i, ez_i = eye_i
    ex_j, ey_j, _ = eye_j
    dx, dy, dz = delta
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    dd = jnp.maximum(dx * dx + dy * dy, jnp.float32(1e-6))
    r_sq = jnp.float32(fire_radius_sq)
    flame_h = jnp.float32(FLAME_HEIGHT)
    base_f = b_idx * jnp.int32(num_fire)
    b_zero = jnp.zeros((_OBS_BLOCK_SIZE,), dtype=jnp.bool_)

    def body(k: jax.Array, blocked: jax.Array) -> jax.Array:
        f_idx = base_f + k
        act = (
            need_fire
            & (~blocked)
            & (load_fn(fire_act_ref.at[f_idx], mask=need_fire, other=jnp.uint8(0)) != jnp.uint8(0))
        )
        fx = load_fn(fire_pos_ref.at[f_idx, 0], mask=act, other=zero)
        fy = load_fn(fire_pos_ref.at[f_idx, 1], mask=act, other=zero)
        fz = load_fn(fire_pos_ref.at[f_idx, 2], mask=act, other=zero)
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
        return blocked | (act & crosses & in_z & (~(ff_a < r_sq)) & (~(ff_b < r_sq)))

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_fire), body, b_zero)


def _make_obscurants_kernel(cfg: _ObsCfg) -> Any:
    """Build lean Pallas-Triton kernel for symmetric smoke + fire segment blocking."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        eyes_ref: Any,
        tri_i_ref: Any,
        tri_j_ref: Any,
        lane_flags_ref: Any,
        smoke_pos_ref: Any,
        smoke_r2_ref: Any,
        smoke_act_ref: Any,
        fire_pos_ref: Any,
        fire_act_ref: Any,
        out_obs_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        p_idx = pid * jnp.int32(_OBS_BLOCK_SIZE) + jnp.arange(0, _OBS_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = p_idx < jnp.int32(cfg.total_pairs)
        safe_p = jnp.minimum(p_idx, jnp.int32(cfg.total_pairs - 1))

        num_t = jnp.int32(cfg.num_tri)
        b_idx = safe_p // num_t
        t_idx = safe_p - b_idx * num_t

        lflags = load_fn(lane_flags_ref.at[b_idx], mask=in_bounds, other=jnp.uint8(0))
        has_smoke = in_bounds & ((lflags & jnp.uint8(_LF_HAS_SMOKE)) != jnp.uint8(0))
        has_fire = in_bounds & ((lflags & jnp.uint8(_LF_HAS_FIRE)) != jnp.uint8(0))
        any_obs = has_smoke | has_fire

        def _eval_block() -> jax.Array:
            zero = jnp.float32(0.0)
            b_zero = jnp.zeros((_OBS_BLOCK_SIZE,), dtype=jnp.bool_)
            ai = load_fn(tri_i_ref.at[t_idx], mask=any_obs, other=jnp.int32(0))
            aj = load_fn(tri_j_ref.at[t_idx], mask=any_obs, other=jnp.int32(0))
            base_b = b_idx * jnp.int32(cfg.num_agents)
            i_flat, j_flat = base_b + ai, base_b + aj

            ex_i = load_fn(eyes_ref.at[i_flat, 0], mask=any_obs, other=zero)
            ey_i = load_fn(eyes_ref.at[i_flat, 1], mask=any_obs, other=zero)
            ez_i = load_fn(eyes_ref.at[i_flat, 2], mask=any_obs, other=zero)
            ex_j = load_fn(eyes_ref.at[j_flat, 0], mask=any_obs, other=zero)
            ey_j = load_fn(eyes_ref.at[j_flat, 1], mask=any_obs, other=zero)
            ez_j = load_fn(eyes_ref.at[j_flat, 2], mask=any_obs, other=zero)
            delta = (ex_j - ex_i, ey_j - ey_i, ez_j - ez_i)

            smoke_blk = (
                jax.lax.cond(
                    _any_lane_triton(has_smoke),
                    lambda: _triton_smoke_pass(
                        smoke_pos_ref,
                        smoke_r2_ref,
                        smoke_act_ref,
                        eye_i=(ex_i, ey_i, ez_i),
                        delta=delta,
                        b_idx=b_idx,
                        has_smoke=has_smoke,
                        num_smoke=cfg.num_smoke,
                        load_fn=load_fn,
                    ),
                    lambda: b_zero,
                )
                if cfg.num_smoke > 0
                else b_zero
            )
            need_fire = has_fire & (~smoke_blk)
            fire_blk = (
                jax.lax.cond(
                    _any_lane_triton(need_fire),
                    lambda: _triton_fire_pass(
                        fire_pos_ref,
                        fire_act_ref,
                        eye_i=(ex_i, ey_i, ez_i),
                        eye_j=(ex_j, ey_j, ez_j),
                        delta=delta,
                        b_idx=b_idx,
                        need_fire=need_fire,
                        num_fire=cfg.num_fire,
                        fire_radius_sq=cfg.fire_radius_sq,
                        load_fn=load_fn,
                    ),
                    lambda: b_zero,
                )
                if cfg.num_fire > 0
                else b_zero
            )
            return smoke_blk | fire_blk

        obs = jax.lax.cond(
            _any_lane_triton(any_obs),
            _eval_block,
            lambda: jnp.zeros((_OBS_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        store_fn(out_obs_ref.at[p_idx], obs.astype(jnp.uint8))

    return kernel


def _triton_slab_loop_preinv(
    bounds_ref: Any,
    blk_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    inv_d: tuple[jax.Array, jax.Array, jax.Array],
    has_d: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    check_mask: jax.Array,
    num_boxes: int,
    batched_bounds: bool,
    load_fn: Any,
) -> jax.Array:
    """Branchless slab AABB loop using precomputed reciprocal ray directions (zero inner conds)."""
    ox, oy, oz = eye_i
    idx, idy, idz = inv_d
    hx, hy, hz = has_d
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    pos_inf = jnp.float32(jnp.inf)
    neg_inf = jnp.float32(-jnp.inf)
    base_b = b_idx * jnp.int32(num_boxes)
    init_blk = jnp.zeros((_SOLID_BLOCK_SIZE,), dtype=jnp.bool_)

    def body(k: jax.Array, blocked: jax.Array) -> jax.Array:
        need = check_mask & (~blocked)
        flag_idx = base_b + k
        chk = need & (load_fn(blk_ref.at[flag_idx], mask=need, other=jnp.uint8(0)) != jnp.uint8(0))
        ref_idx = flag_idx if batched_bounds else jnp.full((_SOLID_BLOCK_SIZE,), k, dtype=jnp.int32)
        lox = load_fn(bounds_ref.at[ref_idx, 0], mask=chk, other=zero)
        loy = load_fn(bounds_ref.at[ref_idx, 1], mask=chk, other=zero)
        loz = load_fn(bounds_ref.at[ref_idx, 2], mask=chk, other=zero)
        hix = load_fn(bounds_ref.at[ref_idx, 3], mask=chk, other=zero)
        hiy = load_fn(bounds_ref.at[ref_idx, 4], mask=chk, other=zero)
        hiz = load_fn(bounds_ref.at[ref_idx, 5], mask=chk, other=zero)

        t0x, t1x = (lox - ox) * idx, (hix - ox) * idx
        in_x = (ox >= lox) & (ox <= hix)
        tmin_x = jnp.where(hx, jnp.minimum(t0x, t1x), jnp.where(in_x, zero, pos_inf))
        tmax_x = jnp.where(hx, jnp.maximum(t0x, t1x), jnp.where(in_x, one, neg_inf))

        t0y, t1y = (loy - oy) * idy, (hiy - oy) * idy
        in_y = (oy >= loy) & (oy <= hiy)
        tmin_y = jnp.where(hy, jnp.minimum(t0y, t1y), jnp.where(in_y, zero, pos_inf))
        tmax_y = jnp.where(hy, jnp.maximum(t0y, t1y), jnp.where(in_y, one, neg_inf))

        t0z, t1z = (loz - oz) * idz, (hiz - oz) * idz
        in_z = (oz >= loz) & (oz <= hiz)
        tmin_z = jnp.where(hz, jnp.minimum(t0z, t1z), jnp.where(in_z, zero, pos_inf))
        tmax_z = jnp.where(hz, jnp.maximum(t0z, t1z), jnp.where(in_z, one, neg_inf))

        t_enter = jnp.maximum(zero, jnp.maximum(jnp.maximum(tmin_x, tmin_y), tmin_z))
        t_exit = jnp.minimum(one, jnp.minimum(jnp.minimum(tmax_x, tmax_y), tmax_z))
        return blocked | (chk & (t_enter <= t_exit))

    return jax.lax.fori_loop(jnp.int32(0), jnp.int32(num_boxes), body, init_blk)


def _make_dynamic_solid_kernel(cfg: _SolidCfg) -> Any:
    """Build single-warp Pallas-Triton kernel for gated door + crate segment-AABB blocking."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        eyes_ref: Any,
        tri_i_ref: Any,
        tri_j_ref: Any,
        need_ref: Any,
        lane_flags_ref: Any,
        door_bounds_ref: Any,
        door_blk_ref: Any,
        crate_bounds_ref: Any,
        crate_blk_ref: Any,
        out_blk_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        p_idx = pid * jnp.int32(_SOLID_BLOCK_SIZE) + jnp.arange(0, _SOLID_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = p_idx < jnp.int32(cfg.total_pairs)
        safe_p = jnp.minimum(p_idx, jnp.int32(cfg.total_pairs - 1))

        num_t = jnp.int32(cfg.num_tri)
        b_idx = safe_p // num_t
        t_idx = safe_p - b_idx * num_t

        need_pair = in_bounds & (load_fn(need_ref.at[safe_p], mask=in_bounds, other=jnp.uint8(0)) != jnp.uint8(0))
        lflags = load_fn(lane_flags_ref.at[b_idx], mask=need_pair, other=jnp.uint8(0))
        chk_door = need_pair & ((lflags & jnp.uint8(_LF_HAS_DOOR)) != jnp.uint8(0))
        chk_crate = need_pair & ((lflags & jnp.uint8(_LF_HAS_CRATE)) != jnp.uint8(0))
        chk_any = chk_door | chk_crate

        def _eval_warp() -> jax.Array:
            zero = jnp.float32(0.0)
            one = jnp.float32(1.0)
            eps = jnp.float32(_PARALLEL_EPS)
            b_zero = jnp.zeros((_SOLID_BLOCK_SIZE,), dtype=jnp.bool_)

            ai = load_fn(tri_i_ref.at[t_idx], mask=chk_any, other=jnp.int32(0))
            aj = load_fn(tri_j_ref.at[t_idx], mask=chk_any, other=jnp.int32(0))
            base_b = b_idx * jnp.int32(cfg.num_agents)
            i_flat, j_flat = base_b + ai, base_b + aj

            ox = load_fn(eyes_ref.at[i_flat, 0], mask=chk_any, other=zero)
            oy = load_fn(eyes_ref.at[i_flat, 1], mask=chk_any, other=zero)
            oz = load_fn(eyes_ref.at[i_flat, 2], mask=chk_any, other=zero)
            dx = load_fn(eyes_ref.at[j_flat, 0], mask=chk_any, other=zero) - ox
            dy = load_fn(eyes_ref.at[j_flat, 1], mask=chk_any, other=zero) - oy
            dz = load_fn(eyes_ref.at[j_flat, 2], mask=chk_any, other=zero) - oz

            hx, hy, hz = jnp.abs(dx) > eps, jnp.abs(dy) > eps, jnp.abs(dz) > eps
            idx = one / jnp.where(hx, dx, one)
            idy = one / jnp.where(hy, dy, one)
            idz = one / jnp.where(hz, dz, one)

            solid = b_zero
            if cfg.num_doors > 0:
                solid = solid | _triton_slab_loop_preinv(
                    door_bounds_ref,
                    door_blk_ref,
                    eye_i=(ox, oy, oz),
                    inv_d=(idx, idy, idz),
                    has_d=(hx, hy, hz),
                    b_idx=b_idx,
                    check_mask=chk_door,
                    num_boxes=cfg.num_doors,
                    batched_bounds=cfg.doors_batched,
                    load_fn=load_fn,
                )
            if cfg.num_crates > 0:
                solid = solid | _triton_slab_loop_preinv(
                    crate_bounds_ref,
                    crate_blk_ref,
                    eye_i=(ox, oy, oz),
                    inv_d=(idx, idy, idz),
                    has_d=(hx, hy, hz),
                    b_idx=b_idx,
                    check_mask=chk_crate & (~solid),
                    num_boxes=cfg.num_crates,
                    batched_bounds=cfg.crates_batched,
                    load_fn=load_fn,
                )
            return solid

        out_blk = jax.lax.cond(
            _any_lane_triton(chk_any),
            _eval_warp,
            lambda: jnp.zeros((_SOLID_BLOCK_SIZE,), dtype=jnp.bool_),
        )
        store_fn(out_blk_ref.at[p_idx], out_blk.astype(jnp.uint8))

    return kernel


def obscurants_blocks_pairs_pallas(
    eyes: jax.Array,
    world: WorldDynamicState,
    smoke_radii: jax.Array,
    fire_radius: float,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Return ``bool[B, A, A]`` symmetric smoke-or-fire obscuration mask via Pallas-Triton."""
    batch, num_agents = int(eyes.shape[0]), int(eyes.shape[1])
    num_smoke = int(world.smoke_pos.shape[1])
    num_fire = int(world.fire_pos.shape[1])
    if batch == 0 or num_agents == 0 or (num_smoke == 0 and num_fire == 0):
        return jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)

    tri_i_np, tri_j_np, sym_map_np = _triu_sym_indices(num_agents, include_diag=True)
    num_tri = int(tri_i_np.shape[0])
    total_pairs = batch * num_tri
    num_blocks = (total_pairs + _OBS_BLOCK_SIZE - 1) // _OBS_BLOCK_SIZE
    padded_pairs = num_blocks * _OBS_BLOCK_SIZE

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

    if num_fire > 0:
        fire_act = world.fire_active.astype(jnp.bool_) & (world.fire_ttl > 0)
        fire_pos_flat = world.fire_pos.astype(jnp.float32).reshape(batch * num_fire, 3)
        fire_act_u8 = fire_act.astype(jnp.uint8).reshape(batch * num_fire)
        lane_has_fire = jnp.any(fire_act, axis=-1)
    else:
        fire_pos_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        fire_act_u8 = jnp.zeros((1,), dtype=jnp.uint8)
        lane_has_fire = jnp.zeros((batch,), dtype=jnp.bool_)

    lane_flags = lane_has_smoke.astype(jnp.uint8) * jnp.uint8(_LF_HAS_SMOKE) + lane_has_fire.astype(
        jnp.uint8
    ) * jnp.uint8(_LF_HAS_FIRE)

    cfg = _ObsCfg(
        total_pairs=total_pairs,
        num_agents=num_agents,
        num_tri=num_tri,
        num_smoke=num_smoke,
        num_fire=num_fire,
        fire_radius_sq=float(fire_radius * fire_radius),
    )
    out_pad = pl.pallas_call(
        _make_obscurants_kernel(cfg),
        out_shape=jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=4),
        name="perception_obscurants_pallas",
    )(
        eyes.astype(jnp.float32).reshape(batch * num_agents, 3),
        jnp.asarray(tri_i_np, dtype=jnp.int32),
        jnp.asarray(tri_j_np, dtype=jnp.int32),
        lane_flags,
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
    )
    obs_tri = (out_pad[:total_pairs] != jnp.uint8(0)).reshape(batch, num_tri)
    return obs_tri[:, jnp.asarray(sym_map_np, dtype=jnp.int32)]


def dynamic_solid_blocks_pairs_pallas(
    eyes: jax.Array,
    world: WorldDynamicState,
    tables: SimStaticTables,
    need_solid: jax.Array,
    *,
    interpret: bool = False,
) -> jax.Array:
    """Return ``bool[B, A, A]`` symmetric closed-door / intact-crate mask via Pallas-Triton."""
    batch, num_agents = int(eyes.shape[0]), int(eyes.shape[1])
    if batch == 0 or num_agents <= 1 or (tables.door_bounds is None and tables.breakable_bounds is None):
        return jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)

    tri_i_np, tri_j_np, sym_map_np = _triu_sym_indices(num_agents, include_diag=False)
    num_tri = int(tri_i_np.shape[0])
    total_pairs = batch * num_tri
    num_blocks = (total_pairs + _SOLID_BLOCK_SIZE - 1) // _SOLID_BLOCK_SIZE
    padded_pairs = num_blocks * _SOLID_BLOCK_SIZE

    tri_i_j = jnp.asarray(tri_i_np, dtype=jnp.int32)
    tri_j_j = jnp.asarray(tri_j_np, dtype=jnp.int32)
    need_tri = (
        (need_solid[:, tri_i_j, tri_j_j] | need_solid[:, tri_j_j, tri_i_j]).astype(jnp.uint8).reshape(total_pairs)
    )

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

    lane_flags = lane_has_door.astype(jnp.uint8) * jnp.uint8(_LF_HAS_DOOR) + lane_has_crate.astype(
        jnp.uint8
    ) * jnp.uint8(_LF_HAS_CRATE)

    cfg = _SolidCfg(
        total_pairs=total_pairs,
        num_agents=num_agents,
        num_tri=num_tri,
        num_doors=num_doors,
        doors_batched=doors_batched,
        num_crates=num_crates,
        crates_batched=crates_batched,
    )
    out_pad = pl.pallas_call(
        _make_dynamic_solid_kernel(cfg),
        out_shape=jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=1),
        name="perception_dynamic_solid_pallas",
    )(
        eyes.astype(jnp.float32).reshape(batch * num_agents, 3),
        tri_i_j,
        tri_j_j,
        need_tri,
        lane_flags,
        door_bounds_flat,
        door_blk_u8,
        crate_bounds_flat,
        crate_blk_u8,
    )
    solid_tri = (out_pad[:total_pairs] != jnp.uint8(0)).reshape(batch, num_tri)
    solid_with_zero = jnp.concatenate([jnp.zeros((batch, 1), dtype=jnp.bool_), solid_tri], axis=1)
    return solid_with_zero[:, jnp.asarray(sym_map_np, dtype=jnp.int32)]


__all__ = [
    "dynamic_solid_blocks_pairs_pallas",
    "obscurants_blocks_pairs_pallas",
    "resolve_perception_use_pallas",
]
