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
from typing import Any, Final, NamedTuple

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
from mapgen.sim.core.state import (
    BREAKABLE_CRATE,
    AgentState,
    GearToggleState,
    SimStaticTables,
    WorldDynamicState,
)
from mapgen.sim.firesight import FLAME_HEIGHT

_OBS_BLOCK_SIZE: Final[int] = 128
_SOLID_BLOCK_SIZE: Final[int] = 32
_PRE_BVH_BLOCK_SIZE: Final[int] = 32
_PARALLEL_EPS: Final[float] = 1e-6

_LF_HAS_SMOKE: Final[int] = 1
_LF_HAS_FIRE: Final[int] = 2
_LF_HAS_DOOR: Final[int] = 4
_LF_HAS_CRATE: Final[int] = 8
_LF_HAS_LIGHT: Final[int] = 16

_AF_LIVE: Final[int] = 1
_AF_FLASH_OK: Final[int] = 2
_AF_FINITE_YAW: Final[int] = 4
_AF_NIGHT_AIDED: Final[int] = 8
_AF_LIGHT_ON: Final[int] = 16

_OUT_OBSCURED: Final[int] = 1
_OUT_PRE_GATE_IJ: Final[int] = 2
_OUT_PRE_GATE_JI: Final[int] = 4
_OUT_BASE_LOS_IJ: Final[int] = 8
_OUT_BASE_LOS_JI: Final[int] = 16


class PreBVHPairMasks(NamedTuple):
    """Fused pre-BVH pairwise perception masks emitted by ``perception_pre_bvh_pairs_pallas``."""

    obscured: jax.Array  # bool[B, A, A] (symmetric, including diagonal smoke check)
    pre_gate: jax.Array  # bool[B, A, A] (pair_live & area_vis & in_range & in_fov & ~obscured & ~solid & flash_ok)
    base_los: jax.Array | None  # bool[B, A, A] (pair_live & area_vis & ~solid) when need_base_los else None


@dataclass(frozen=True, slots=True)
class _PreBVHCfg:
    total_pairs: int
    num_agents: int
    num_tri: int
    area_cap: int
    sight_ndim: int
    sight_grid: int
    range_sq: float
    full_range_sq: float
    is_night_with_gear: bool
    cos_half_sq: float
    need_base_los: bool
    num_smoke: int
    num_fire: int
    fire_radius_sq: float
    num_doors: int
    doors_batched: bool
    num_crates: int
    crates_batched: bool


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


def _triu_pre_bvh_maps(num_agents: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(tri_i, tri_j, sym_map_diag[A, A], asym_map[A, A])`` for strictly upper-triangle pairs."""
    tri_i, tri_j = np.triu_indices(num_agents, k=1)
    num_tri = int(tri_i.shape[0])
    sym_map_diag = np.zeros((num_agents, num_agents), dtype=np.int32)
    asym_map = np.zeros((num_agents, num_agents), dtype=np.int32)
    for i in range(num_agents):
        sym_map_diag[i, i] = i
    for idx, (i, j) in enumerate(zip(tri_i.tolist(), tri_j.tolist(), strict=True)):
        sym_map_diag[i, j] = num_agents + idx
        sym_map_diag[j, i] = num_agents + idx
        asym_map[i, j] = 1 + idx
        asym_map[j, i] = 1 + num_tri + idx
    return tri_i.astype(np.int32), tri_j.astype(np.int32), sym_map_diag, asym_map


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
    block_size: int = _OBS_BLOCK_SIZE,
) -> jax.Array:
    """Branchless smoke-sphere segment loop in registers (zero inner conds)."""
    ex_i, ey_i, ez_i = eye_i
    dx, dy, dz = delta
    zero, one, two = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(2.0)
    seg_len_sq = jnp.maximum(dx * dx + dy * dy + dz * dz, jnp.float32(1e-6))
    base_s = b_idx * jnp.int32(num_smoke)
    b_zero = jnp.zeros((block_size,), dtype=jnp.bool_)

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
    block_size: int = _OBS_BLOCK_SIZE,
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
    b_zero = jnp.zeros((block_size,), dtype=jnp.bool_)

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


def _triton_sight_table_lookup(
    sight_table_ref: Any,
    area_idx_ref: Any,
    grid_ix_ref: Any,
    grid_iy_ref: Any,
    *,
    i_flat: jax.Array,
    j_flat: jax.Array,
    b_idx: jax.Array,
    need_ij: jax.Array,
    need_ji: jax.Array,
    cfg: _PreBVHCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Masked directional ``sight_table`` lookup for both ``(i -> j)`` and ``(j -> i)``."""
    if cfg.sight_ndim == 0:
        return need_ij, need_ji
    need_any = need_ij | need_ji
    ai_area = load_fn(area_idx_ref.at[i_flat], mask=need_any, other=jnp.int32(-1))
    aj_area = load_fn(area_idx_ref.at[j_flat], mask=need_any, other=jnp.int32(-1))
    ac = jnp.int32(cfg.area_cap)
    valid = (ai_area >= jnp.int32(0)) & (ai_area < ac) & (aj_area >= jnp.int32(0)) & (aj_area < ac)
    max_a = jnp.int32(max(cfg.area_cap - 1, 0))
    si = jnp.clip(ai_area, jnp.int32(0), max_a)
    sj = jnp.clip(aj_area, jnp.int32(0), max_a)

    if cfg.sight_ndim in (3, 5):
        base_ij = (b_idx * ac + si) * ac + sj
        base_ji = (b_idx * ac + sj) * ac + si
    else:
        base_ij = si * ac + sj
        base_ji = sj * ac + si

    m_ij, m_ji = need_ij & valid, need_ji & valid
    if cfg.sight_ndim in (4, 5):
        g = jnp.int32(cfg.sight_grid)
        ix_j = load_fn(grid_ix_ref.at[j_flat], mask=m_ij, other=jnp.int32(0))
        iy_j = load_fn(grid_iy_ref.at[j_flat], mask=m_ij, other=jnp.int32(0))
        ix_i = load_fn(grid_ix_ref.at[i_flat], mask=m_ji, other=jnp.int32(0))
        iy_i = load_fn(grid_iy_ref.at[i_flat], mask=m_ji, other=jnp.int32(0))
        idx_ij = (base_ij * g + ix_j) * g + iy_j
        idx_ji = (base_ji * g + ix_i) * g + iy_i
    else:
        idx_ij, idx_ji = base_ij, base_ji

    vis_ij = m_ij & (load_fn(sight_table_ref.at[idx_ij], mask=m_ij, other=jnp.uint8(0)) != jnp.uint8(0))
    vis_ji = m_ji & (load_fn(sight_table_ref.at[idx_ji], mask=m_ji, other=jnp.uint8(0)) != jnp.uint8(0))
    return vis_ij, vis_ji


def _triton_pre_bvh_range_fov(
    look_ref: Any,
    fwd_xy_ref: Any,
    *,
    delta: tuple[jax.Array, jax.Array, jax.Array],
    dist_sq: jax.Array,
    i_flat: jax.Array,
    j_flat: jax.Array,
    pair_live: jax.Array,
    af_i: jax.Array,
    af_j: jax.Array,
    cfg: _PreBVHCfg,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Evaluate directional ``(cand_ij, cand_ji)`` = ``pair_live & in_range & in_fov & flash_ok``."""
    dx, dy, dz = delta
    zero = jnp.float32(0.0)
    flash_i = (af_i & jnp.uint8(_AF_FLASH_OK)) != jnp.uint8(0)
    flash_j = (af_j & jnp.uint8(_AF_FLASH_OK)) != jnp.uint8(0)
    fin_i = (af_i & jnp.uint8(_AF_FINITE_YAW)) != jnp.uint8(0)
    fin_j = (af_j & jnp.uint8(_AF_FINITE_YAW)) != jnp.uint8(0)

    if cfg.is_night_with_gear:
        dark_r2 = jnp.float32(cfg.range_sq)
        full_r2 = jnp.float32(cfg.full_range_sq)
        aided_i = (af_i & jnp.uint8(_AF_NIGHT_AIDED)) != jnp.uint8(0)
        aided_j = (af_j & jnp.uint8(_AF_NIGHT_AIDED)) != jnp.uint8(0)
        light_i = (af_i & jnp.uint8(_AF_LIGHT_ON)) != jnp.uint8(0)
        light_j = (af_j & jnp.uint8(_AF_LIGHT_ON)) != jnp.uint8(0)
        fx_i = load_fn(fwd_xy_ref.at[i_flat, 0], mask=pair_live & light_i, other=zero)
        fy_i = load_fn(fwd_xy_ref.at[i_flat, 1], mask=pair_live & light_i, other=zero)
        fx_j = load_fn(fwd_xy_ref.at[j_flat, 0], mask=pair_live & light_j, other=zero)
        fy_j = load_fn(fwd_xy_ref.at[j_flat, 1], mask=pair_live & light_j, other=zero)
        lit_ij = light_j & ((fx_j * (-dx) + fy_j * (-dy)) > zero)
        lit_ji = light_i & ((fx_i * dx + fy_i * dy) > zero)
        in_r_ij = pair_live & (dist_sq <= jnp.where(aided_i | lit_ij, full_r2, dark_r2))
        in_r_ji = pair_live & (dist_sq <= jnp.where(aided_j | lit_ji, full_r2, dark_r2))
    else:
        in_r = pair_live & (dist_sq <= jnp.float32(cfg.range_sq))
        in_r_ij, in_r_ji = in_r, in_r

    need_fov_i = in_r_ij & flash_i & fin_i
    need_fov_j = in_r_ji & flash_j & fin_j
    lxi = load_fn(look_ref.at[i_flat, 0], mask=need_fov_i, other=zero)
    lyi = load_fn(look_ref.at[i_flat, 1], mask=need_fov_i, other=zero)
    lzi = load_fn(look_ref.at[i_flat, 2], mask=need_fov_i, other=zero)
    lxj = load_fn(look_ref.at[j_flat, 0], mask=need_fov_j, other=zero)
    lyj = load_fn(look_ref.at[j_flat, 1], mask=need_fov_j, other=zero)
    lzj = load_fn(look_ref.at[j_flat, 2], mask=need_fov_j, other=zero)

    cos_h2 = jnp.float32(cfg.cos_half_sq)
    ahead_ij = dx * lxi + dy * lyi + dz * lzi
    ahead_ji = (-dx) * lxj + (-dy) * lyj + (-dz) * lzj
    fov_ij = ((ahead_ij >= zero) & (ahead_ij * ahead_ij >= dist_sq * cos_h2)) | (~fin_i)
    fov_ji = ((ahead_ji >= zero) & (ahead_ji * ahead_ji >= dist_sq * cos_h2)) | (~fin_j)
    return in_r_ij & flash_i & fov_ij, in_r_ji & flash_j & fov_ji


def _triton_pre_bvh_solids(
    door_bounds_ref: Any,
    door_blk_ref: Any,
    crate_bounds_ref: Any,
    crate_blk_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    chk_door: jax.Array,
    chk_crate: jax.Array,
    cfg: _PreBVHCfg,
    load_fn: Any,
) -> jax.Array:
    """Pre-inverted door + crate slab loops inside the fused pre-BVH warp."""
    dx, dy, dz = delta
    one = jnp.float32(1.0)
    eps = jnp.float32(_PARALLEL_EPS)
    hx, hy, hz = jnp.abs(dx) > eps, jnp.abs(dy) > eps, jnp.abs(dz) > eps
    inv_d = (
        one / jnp.where(hx, dx, one),
        one / jnp.where(hy, dy, one),
        one / jnp.where(hz, dz, one),
    )
    solid = jnp.zeros((_PRE_BVH_BLOCK_SIZE,), dtype=jnp.bool_)
    if cfg.num_doors > 0:
        solid = solid | _triton_slab_loop_preinv(
            door_bounds_ref,
            door_blk_ref,
            eye_i=eye_i,
            inv_d=inv_d,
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
            eye_i=eye_i,
            inv_d=inv_d,
            has_d=(hx, hy, hz),
            b_idx=b_idx,
            check_mask=chk_crate & (~solid),
            num_boxes=cfg.num_crates,
            batched_bounds=cfg.crates_batched,
            load_fn=load_fn,
        )
    return solid


def _triton_pre_bvh_obscurants(
    smoke_pos_ref: Any,
    smoke_r2_ref: Any,
    smoke_act_ref: Any,
    fire_pos_ref: Any,
    fire_act_ref: Any,
    *,
    eye_i: tuple[jax.Array, jax.Array, jax.Array],
    eye_j: tuple[jax.Array, jax.Array, jax.Array],
    delta: tuple[jax.Array, jax.Array, jax.Array],
    b_idx: jax.Array,
    has_smoke: jax.Array,
    has_fire: jax.Array,
    cfg: _PreBVHCfg,
    load_fn: Any,
) -> jax.Array:
    """Warp-gated smoke + fire segment blocking inside the fused pre-BVH kernel."""
    b_zero = jnp.zeros((_PRE_BVH_BLOCK_SIZE,), dtype=jnp.bool_)
    smoke_blk = (
        jax.lax.cond(
            _any_lane_triton(has_smoke),
            lambda: _triton_smoke_pass(
                smoke_pos_ref,
                smoke_r2_ref,
                smoke_act_ref,
                eye_i=eye_i,
                delta=delta,
                b_idx=b_idx,
                has_smoke=has_smoke,
                num_smoke=cfg.num_smoke,
                load_fn=load_fn,
                block_size=_PRE_BVH_BLOCK_SIZE,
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
                eye_i=eye_i,
                eye_j=eye_j,
                delta=delta,
                b_idx=b_idx,
                need_fire=need_fire,
                num_fire=cfg.num_fire,
                fire_radius_sq=cfg.fire_radius_sq,
                load_fn=load_fn,
                block_size=_PRE_BVH_BLOCK_SIZE,
            ),
            lambda: b_zero,
        )
        if cfg.num_fire > 0
        else b_zero
    )
    return smoke_blk | fire_blk


def _triton_load_pair_eyes(
    eyes_ref: Any,
    i_flat: jax.Array,
    j_flat: jax.Array,
    mask: jax.Array,
    load_fn: Any,
) -> tuple[
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    tuple[jax.Array, jax.Array, jax.Array],
    jax.Array,
]:
    """Load masked eye endpoints ``(eye_i, eye_j, delta, dist_sq)`` into registers."""
    zero = jnp.float32(0.0)
    ex_i = load_fn(eyes_ref.at[i_flat, 0], mask=mask, other=zero)
    ey_i = load_fn(eyes_ref.at[i_flat, 1], mask=mask, other=zero)
    ez_i = load_fn(eyes_ref.at[i_flat, 2], mask=mask, other=zero)
    ex_j = load_fn(eyes_ref.at[j_flat, 0], mask=mask, other=zero)
    ey_j = load_fn(eyes_ref.at[j_flat, 1], mask=mask, other=zero)
    ez_j = load_fn(eyes_ref.at[j_flat, 2], mask=mask, other=zero)
    dx, dy, dz = ex_j - ex_i, ey_j - ey_i, ez_j - ez_i
    return (ex_i, ey_i, ez_i), (ex_j, ey_j, ez_j), (dx, dy, dz), dx * dx + dy * dy + dz * dz


def _make_pre_bvh_kernel(cfg: _PreBVHCfg) -> Any:
    """Build single-warp Pallas-Triton kernel fusing pairwise gating, obscurants, and dynamic solids."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        eyes_ref: Any,
        look_ref: Any,
        fwd_xy_ref: Any,
        area_idx_ref: Any,
        grid_ix_ref: Any,
        grid_iy_ref: Any,
        agent_flags_ref: Any,
        tri_i_ref: Any,
        tri_j_ref: Any,
        lane_flags_ref: Any,
        sight_table_ref: Any,
        smoke_pos_ref: Any,
        smoke_r2_ref: Any,
        smoke_act_ref: Any,
        fire_pos_ref: Any,
        fire_act_ref: Any,
        door_bounds_ref: Any,
        door_blk_ref: Any,
        crate_bounds_ref: Any,
        crate_blk_ref: Any,
        out_packed_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        p_idx = pid * jnp.int32(_PRE_BVH_BLOCK_SIZE) + jnp.arange(0, _PRE_BVH_BLOCK_SIZE, dtype=jnp.int32)
        in_bounds = p_idx < jnp.int32(cfg.total_pairs)
        safe_p = jnp.minimum(p_idx, jnp.int32(cfg.total_pairs - 1))

        num_t = jnp.int32(cfg.num_tri)
        b_idx = safe_p // num_t
        t_idx = safe_p - b_idx * num_t

        ai = load_fn(tri_i_ref.at[t_idx], mask=in_bounds, other=jnp.int32(0))
        aj = load_fn(tri_j_ref.at[t_idx], mask=in_bounds, other=jnp.int32(0))
        base_b = b_idx * jnp.int32(cfg.num_agents)
        i_flat, j_flat = base_b + ai, base_b + aj

        af_i = load_fn(agent_flags_ref.at[i_flat], mask=in_bounds, other=jnp.uint8(0))
        af_j = load_fn(agent_flags_ref.at[j_flat], mask=in_bounds, other=jnp.uint8(0))
        lflags = load_fn(lane_flags_ref.at[b_idx], mask=in_bounds, other=jnp.uint8(0))

        pair_live = in_bounds & (((af_i & af_j) & jnp.uint8(_AF_LIVE)) != jnp.uint8(0))
        has_smoke = in_bounds & ((lflags & jnp.uint8(_LF_HAS_SMOKE)) != jnp.uint8(0))
        has_fire = in_bounds & ((lflags & jnp.uint8(_LF_HAS_FIRE)) != jnp.uint8(0))
        need_eyes = pair_live | has_smoke | has_fire

        def _eval_warp() -> jax.Array:
            b_zero = jnp.zeros((_PRE_BVH_BLOCK_SIZE,), dtype=jnp.bool_)
            eye_i, eye_j, delta, dist_sq = _triton_load_pair_eyes(eyes_ref, i_flat, j_flat, need_eyes, load_fn)

            cand_ij, cand_ji = _triton_pre_bvh_range_fov(
                look_ref,
                fwd_xy_ref,
                delta=delta,
                dist_sq=dist_sq,
                i_flat=i_flat,
                j_flat=j_flat,
                pair_live=pair_live,
                af_i=af_i,
                af_j=af_j,
                cfg=cfg,
                load_fn=load_fn,
            )
            vis_ij, vis_ji = _triton_sight_table_lookup(
                sight_table_ref,
                area_idx_ref,
                grid_ix_ref,
                grid_iy_ref,
                i_flat=i_flat,
                j_flat=j_flat,
                b_idx=b_idx,
                need_ij=pair_live if cfg.need_base_los else cand_ij,
                need_ji=pair_live if cfg.need_base_los else cand_ji,
                cfg=cfg,
                load_fn=load_fn,
            )

            obscured = _triton_pre_bvh_obscurants(
                smoke_pos_ref,
                smoke_r2_ref,
                smoke_act_ref,
                fire_pos_ref,
                fire_act_ref,
                eye_i=eye_i,
                eye_j=eye_j,
                delta=delta,
                b_idx=b_idx,
                has_smoke=has_smoke,
                has_fire=has_fire,
                cfg=cfg,
                load_fn=load_fn,
            )
            not_obs = ~obscured
            fast_ij = cand_ij & vis_ij & not_obs
            fast_ji = cand_ji & vis_ji & not_obs

            if cfg.num_doors > 0 or cfg.num_crates > 0:
                need_solid = fast_ij | fast_ji
                if cfg.need_base_los:
                    has_light = (lflags & jnp.uint8(_LF_HAS_LIGHT)) != jnp.uint8(0)
                    need_solid = need_solid | (pair_live & (vis_ij | vis_ji) & has_light)
                chk_door = need_solid & ((lflags & jnp.uint8(_LF_HAS_DOOR)) != jnp.uint8(0))
                chk_crate = need_solid & ((lflags & jnp.uint8(_LF_HAS_CRATE)) != jnp.uint8(0))
                solid = jax.lax.cond(
                    _any_lane_triton(chk_door | chk_crate),
                    lambda: _triton_pre_bvh_solids(
                        door_bounds_ref,
                        door_blk_ref,
                        crate_bounds_ref,
                        crate_blk_ref,
                        eye_i=eye_i,
                        delta=delta,
                        b_idx=b_idx,
                        chk_door=chk_door,
                        chk_crate=chk_crate,
                        cfg=cfg,
                        load_fn=load_fn,
                    ),
                    lambda: b_zero,
                )
            else:
                solid = b_zero

            not_solid = ~solid
            out = (
                obscured.astype(jnp.uint8) * jnp.uint8(_OUT_OBSCURED)
                + (fast_ij & not_solid).astype(jnp.uint8) * jnp.uint8(_OUT_PRE_GATE_IJ)
                + (fast_ji & not_solid).astype(jnp.uint8) * jnp.uint8(_OUT_PRE_GATE_JI)
            )
            if cfg.need_base_los:
                out = (
                    out
                    + (pair_live & vis_ij & not_solid).astype(jnp.uint8) * jnp.uint8(_OUT_BASE_LOS_IJ)
                    + (pair_live & vis_ji & not_solid).astype(jnp.uint8) * jnp.uint8(_OUT_BASE_LOS_JI)
                )
            return out

        packed = jax.lax.cond(
            _any_lane_triton(need_eyes),
            _eval_warp,
            lambda: jnp.zeros((_PRE_BVH_BLOCK_SIZE,), dtype=jnp.uint8),
        )
        store_fn(out_packed_ref.at[p_idx], packed)

    return kernel


def _prepare_sight_table_inputs(
    agents: AgentState,
    tables: SimStaticTables,
) -> tuple[jax.Array, jax.Array, jax.Array, int, int, int]:
    """Flatten ``tables.sight_table`` to ``uint8`` and precompute per-agent coarse grid indices."""
    batch, num_agents = int(agents.pos.shape[0]), int(agents.pos.shape[1])
    table = tables.sight_table
    area_cap = int(tables.area_centers.shape[-2])
    dummy_i32 = jnp.zeros((1,), dtype=jnp.int32)
    if table is None:
        return jnp.zeros((1,), dtype=jnp.uint8), dummy_i32, dummy_i32, 0, 1, area_cap

    sight_ndim = int(table.ndim)
    sight_grid = int(table.shape[-1]) if sight_ndim in (4, 5) else 1
    sight_flat = table.astype(jnp.uint8).reshape(-1)
    if sight_ndim in (4, 5):
        safe_idx = jnp.clip(agents.area_idx.astype(jnp.int32), 0, max(area_cap - 1, 0))
        if tables.area_rects.ndim == 2:
            rect = tables.area_rects[safe_idx]
        else:
            b_idx = jnp.arange(batch, dtype=jnp.int32)[:, None]
            rect = tables.area_rects[b_idx, safe_idx]
        x0, y0, x1, y1 = rect[..., 0], rect[..., 1], rect[..., 2], rect[..., 3]
        last = jnp.float32(sight_grid - 1)
        pos = agents.pos.astype(jnp.float32)
        grid_ix = (
            jnp.clip(
                jnp.round((pos[..., 0] - x0) / jnp.maximum(x1 - x0, jnp.float32(1e-3)) * last),
                jnp.float32(0.0),
                last,
            )
            .astype(jnp.int32)
            .reshape(batch * num_agents)
        )
        grid_iy = (
            jnp.clip(
                jnp.round((pos[..., 1] - y0) / jnp.maximum(y1 - y0, jnp.float32(1e-3)) * last),
                jnp.float32(0.0),
                last,
            )
            .astype(jnp.int32)
            .reshape(batch * num_agents)
        )
    else:
        grid_ix, grid_iy = dummy_i32, dummy_i32
    return sight_flat, grid_ix, grid_iy, sight_ndim, sight_grid, area_cap


def _prepare_obscurant_inputs(
    eyes: jax.Array,
    world: WorldDynamicState,
    smoke_radii: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Flatten smoke/fire buffers, compute per-lane active flags, and evaluate diagonal smoke."""
    batch, num_agents = int(eyes.shape[0]), int(eyes.shape[1])
    num_smoke = int(world.smoke_pos.shape[1])
    num_fire = int(world.fire_pos.shape[1])

    if num_smoke > 0:
        smoke_act = world.smoke_active.astype(jnp.bool_) & (world.smoke_ttl > 0)
        smoke_pos_flat = world.smoke_pos.astype(jnp.float32).reshape(batch * num_smoke, 3)
        smoke_r2 = (smoke_radii * smoke_radii).astype(jnp.float32)
        smoke_r2_flat = smoke_r2.reshape(batch * num_smoke)
        smoke_act_u8 = smoke_act.astype(jnp.uint8).reshape(batch * num_smoke)
        lane_has_smoke = jnp.any(smoke_act, axis=-1)
        # Diagonal i == i smoke check: agent standing inside an active smoke sphere ([B, A, K]).
        d_diag = world.smoke_pos[:, None, :, :].astype(jnp.float32) - eyes[:, :, None, :]
        d_diag_sq = jnp.sum(d_diag * d_diag, axis=-1)
        obs_diag = jnp.any((d_diag_sq <= smoke_r2[:, None, :]) & smoke_act[:, None, :], axis=-1)
    else:
        smoke_pos_flat = jnp.zeros((1, 3), dtype=jnp.float32)
        smoke_r2_flat = jnp.zeros((1,), dtype=jnp.float32)
        smoke_act_u8 = jnp.zeros((1,), dtype=jnp.uint8)
        lane_has_smoke = jnp.zeros((batch,), dtype=jnp.bool_)
        obs_diag = jnp.zeros((batch, num_agents), dtype=jnp.bool_)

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
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        obs_diag,
        lane_has_smoke,
        lane_has_fire,
    )


def _prepare_solid_inputs(
    world: WorldDynamicState,
    tables: SimStaticTables,
    batch: int,
) -> tuple[jax.Array, jax.Array, int, bool, jax.Array, jax.Array, jax.Array, int, bool, jax.Array]:
    """Flatten door and opaque-crate AABB tables and compute per-lane active flags."""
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
        door_bounds_flat,
        door_blk_u8,
        num_doors,
        doors_batched,
        lane_has_door,
        crate_bounds_flat,
        crate_blk_u8,
        num_crates,
        crates_batched,
        lane_has_crate,
    )


def perception_pre_bvh_pairs_pallas(
    eyes: jax.Array,
    agents: AgentState,
    world: WorldDynamicState,
    tables: SimStaticTables,
    *,
    live: jax.Array,
    flash_ok: jax.Array,
    smoke_radii: jax.Array,
    sight_range: float,
    fov_deg: float,
    fire_radius: float,
    is_night_map: bool,
    night_dark_scale: float,
    night_full_scale: float,
    gear: GearToggleState | None,
    need_base_los: bool,
    interpret: bool = False,
) -> PreBVHPairMasks:
    """Fuse pairwise range, FOV, sight_table, smoke, fire, and dynamic solids into one Pallas kernel."""
    batch, num_agents = int(eyes.shape[0]), int(eyes.shape[1])
    (
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        obs_diag,
        lane_has_smoke,
        lane_has_fire,
    ) = _prepare_obscurant_inputs(eyes, world, smoke_radii)

    if batch == 0 or num_agents <= 1:
        empty = jnp.zeros((batch, num_agents, num_agents), dtype=jnp.bool_)
        obs_out = obs_diag[:, :, None] if num_agents == 1 else empty
        return PreBVHPairMasks(obscured=obs_out, pre_gate=empty, base_los=empty if need_base_los else None)

    tri_i_np, tri_j_np, sym_map_diag_np, asym_map_np = _triu_pre_bvh_maps(num_agents)
    num_tri = int(tri_i_np.shape[0])
    total_pairs = batch * num_tri
    num_blocks = (total_pairs + _PRE_BVH_BLOCK_SIZE - 1) // _PRE_BVH_BLOCK_SIZE
    padded_pairs = num_blocks * _PRE_BVH_BLOCK_SIZE

    is_night_with_gear = bool(is_night_map and gear is not None)
    yaw_f = agents.yaw.astype(jnp.float32)
    pitch_f = agents.pitch.astype(jnp.float32)
    yaw_rad, pitch_rad = jnp.radians(yaw_f), jnp.radians(pitch_f)
    cos_y, sin_y, cos_p = jnp.cos(yaw_rad), jnp.sin(yaw_rad), jnp.cos(pitch_rad)
    look_flat = jnp.stack([cos_p * cos_y, cos_p * sin_y, jnp.sin(pitch_rad)], axis=-1).reshape(batch * num_agents, 3)
    fwd_xy_flat = (
        jnp.stack([cos_y, sin_y], axis=-1).reshape(batch * num_agents, 2)
        if is_night_with_gear
        else jnp.zeros((1, 2), dtype=jnp.float32)
    )

    flash_2d = flash_ok.astype(jnp.bool_).reshape(batch, num_agents)
    agent_flags = (
        live.astype(jnp.uint8) * jnp.uint8(_AF_LIVE)
        + flash_2d.astype(jnp.uint8) * jnp.uint8(_AF_FLASH_OK)
        + jnp.isfinite(yaw_f).astype(jnp.uint8) * jnp.uint8(_AF_FINITE_YAW)
    )
    if is_night_map and gear is not None:
        light_b = gear.light_on.astype(jnp.bool_)
        aided_b = light_b | gear.nvg_on.astype(jnp.bool_)
        agent_flags = (
            agent_flags
            + aided_b.astype(jnp.uint8) * jnp.uint8(_AF_NIGHT_AIDED)
            + light_b.astype(jnp.uint8) * jnp.uint8(_AF_LIGHT_ON)
        )
    agent_flags_flat = agent_flags.reshape(batch * num_agents)

    sight_flat, grid_ix, grid_iy, sight_ndim, sight_grid, area_cap = _prepare_sight_table_inputs(agents, tables)
    (
        door_bounds_flat,
        door_blk_u8,
        num_doors,
        doors_batched,
        lane_has_door,
        crate_bounds_flat,
        crate_blk_u8,
        num_crates,
        crates_batched,
        lane_has_crate,
    ) = _prepare_solid_inputs(world, tables, batch)

    lane_flags = (
        lane_has_smoke.astype(jnp.uint8) * jnp.uint8(_LF_HAS_SMOKE)
        + lane_has_fire.astype(jnp.uint8) * jnp.uint8(_LF_HAS_FIRE)
        + lane_has_door.astype(jnp.uint8) * jnp.uint8(_LF_HAS_DOOR)
        + lane_has_crate.astype(jnp.uint8) * jnp.uint8(_LF_HAS_CRATE)
    )
    if need_base_los and gear is not None:
        lane_has_light = jnp.any(live & gear.light_on.astype(jnp.bool_), axis=-1)
        lane_flags = lane_flags + lane_has_light.astype(jnp.uint8) * jnp.uint8(_LF_HAS_LIGHT)

    eff_range = sight_range * night_dark_scale if is_night_map else sight_range
    full_range = sight_range * night_full_scale if is_night_map else sight_range
    cfg = _PreBVHCfg(
        total_pairs=total_pairs,
        num_agents=num_agents,
        num_tri=num_tri,
        area_cap=area_cap,
        sight_ndim=sight_ndim,
        sight_grid=sight_grid,
        range_sq=float(eff_range * eff_range),
        full_range_sq=float(full_range * full_range),
        is_night_with_gear=is_night_with_gear,
        cos_half_sq=float(np.cos(np.radians(fov_deg) * 0.5) ** 2),
        need_base_los=need_base_los,
        num_smoke=int(world.smoke_pos.shape[1]),
        num_fire=int(world.fire_pos.shape[1]),
        fire_radius_sq=float(fire_radius * fire_radius),
        num_doors=num_doors,
        doors_batched=doors_batched,
        num_crates=num_crates,
        crates_batched=crates_batched,
    )
    out_pad = pl.pallas_call(
        _make_pre_bvh_kernel(cfg),
        out_shape=jax.ShapeDtypeStruct((padded_pairs,), jnp.uint8),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=_compiler_params(interpret=interpret, num_warps=1),
        name="perception_pre_bvh_pairs_pallas",
    )(
        eyes.astype(jnp.float32).reshape(batch * num_agents, 3),
        look_flat,
        fwd_xy_flat,
        agents.area_idx.astype(jnp.int32).reshape(batch * num_agents),
        grid_ix,
        grid_iy,
        agent_flags_flat,
        jnp.asarray(tri_i_np, dtype=jnp.int32),
        jnp.asarray(tri_j_np, dtype=jnp.int32),
        lane_flags,
        sight_flat,
        smoke_pos_flat,
        smoke_r2_flat,
        smoke_act_u8,
        fire_pos_flat,
        fire_act_u8,
        door_bounds_flat,
        door_blk_u8,
        crate_bounds_flat,
        crate_blk_u8,
    )
    packed = out_pad[:total_pairs].reshape(batch, num_tri)
    obs_tri = (packed & jnp.uint8(_OUT_OBSCURED)) != jnp.uint8(0)
    obscured = jnp.concatenate([obs_diag, obs_tri], axis=1)[:, jnp.asarray(sym_map_diag_np, dtype=jnp.int32)]

    zeros_b1 = jnp.zeros((batch, 1), dtype=jnp.bool_)
    asym_map_j = jnp.asarray(asym_map_np, dtype=jnp.int32)
    pre_ij = (packed & jnp.uint8(_OUT_PRE_GATE_IJ)) != jnp.uint8(0)
    pre_ji = (packed & jnp.uint8(_OUT_PRE_GATE_JI)) != jnp.uint8(0)
    pre_gate = jnp.concatenate([zeros_b1, pre_ij, pre_ji], axis=1)[:, asym_map_j]

    if need_base_los:
        los_ij = (packed & jnp.uint8(_OUT_BASE_LOS_IJ)) != jnp.uint8(0)
        los_ji = (packed & jnp.uint8(_OUT_BASE_LOS_JI)) != jnp.uint8(0)
        base_los: jax.Array | None = jnp.concatenate([zeros_b1, los_ij, los_ji], axis=1)[:, asym_map_j]
    else:
        base_los = None
    return PreBVHPairMasks(obscured=obscured, pre_gate=pre_gate, base_los=base_los)


__all__ = [
    "PreBVHPairMasks",
    "dynamic_solid_blocks_pairs_pallas",
    "obscurants_blocks_pairs_pallas",
    "perception_pre_bvh_pairs_pallas",
    "resolve_perception_use_pallas",
]
