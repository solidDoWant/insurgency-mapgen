"""GPU-accelerated 5-shift convex-solid evaluation for `mapgen.geometry._openings_fast`.

Evaluates candidate `(solid, cell)` pairs across the unshifted and 4 diagonal crack shifts on fixed
power-of-4 JAX shape ladders in strictly 32-bit/8-bit device arithmetic (zero `enable_x64`), with
exact float64 host recentering around each cell center and exact float64 re-check of borderline
points (`|margin| <= 1e-4`) for bit-for-bit 0-diff parity with CPU `_eval_cvx_chunk_5shifts`.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Final

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK

if TYPE_CHECKING:
    from mapgen.geometry._openings_fast import SolidIndex, _CvxBucket
    from mapgen.geometry.collision import Spans

_OPENING_CELL: Final[int] = 8
_DIAG_D: Final[float] = float(np.sqrt(0.5))
_DIAG_SHIFTS_F64: Final[NDArray[np.float64]] = np.array(
    [
        [_DIAG_D, _DIAG_D],
        [-_DIAG_D, -_DIAG_D],
        [_DIAG_D, -_DIAG_D],
        [-_DIAG_D, _DIAG_D],
    ],
    dtype=np.float64,
)
_SIDE_F32: Final[NDArray[np.float32]] = np.arange(_OPENING_CELL, dtype=np.float32) - np.float32(3.5)
_REL_XY_F32: Final[NDArray[np.float32]] = np.stack(np.meshgrid(_SIDE_F32, _SIDE_F32, indexing="ij"), axis=-1).reshape(
    64, 2
)
_OFFSETS_F64: Final[NDArray[np.float64]] = (
    np.stack(
        np.meshgrid(
            np.arange(_OPENING_CELL, dtype=np.float64), np.arange(_OPENING_CELL, dtype=np.float64), indexing="ij"
        ),
        axis=-1,
    ).reshape(64, 2)
    + 0.5
)

# Minimum number of (solid, cell) pairs before dispatching to GPU (64 pairs = 4,096 candidate points).
GPU_CVX_MIN_PAIRS: Final[int] = 64
# Fixed power-of-4 pair-count ladder (zero XLA retracing across map chunks).
_CVX_PAIR_LADDER: Final[tuple[int, ...]] = (256, 1024, 4096, 16384)
# Maximum pairs per single GPU launch to bound peak VRAM (~50 MB at 16384 * 64 * 24 * 4B).
_MAX_GPU_CVX_PAIRS: Final[int] = 16384
# Fixed pair-count ladder for sloped solids (returns 5-shift float32 bot/top; ~10 MB D2H at 4096 pairs).
_SLOPED_PAIR_LADDER: Final[tuple[int, ...]] = (256, 1024, 4096)
_MAX_GPU_SLOPED_PAIRS: Final[int] = 4096
# Supported padded plane counts matching `_BUCKET_LIMITS = (12, 24)`.
_PV_LADDER: Final[tuple[int, ...]] = (0, 12, 24)
# Conservative float32 margin around 0 for XY plane/AABB tests; |margin| <= eps is re-evaluated in exact float64.
_BORDERLINE_EPS: Final[float] = 1e-4
# Quantization step of `Openings` (`collision.OPENING_STEP = 1/32`).
_OPENING_STEP: Final[float] = 1.0 / 32.0
_INV_OPENING_STEP: Final[float] = 32.0
# Conservative float32 Z margin around `top == bot`, flat-face clamping, and `OPENING_STEP` quantization boundaries.
# With recentered |u_z0|, |d_z0| <= 1024 and |slope| <= 128, worst-case f32 error is < 1.9e-4 (< 0.4 * 5e-4).
_Z_BORDERLINE_EPS: Final[float] = 5e-4
_MAX_SAFE_SLOPE: Final[float] = 128.0
_MAX_SAFE_Z0: Final[float] = 1024.0
# Large finite sentinel replacing +inf for padded planes so float32 arithmetic never produces NaN.
_PAD_PLANE_D: Final[float] = 1e30


def _select_pair_cap(count: int, *, interpret: bool, sloped: bool = False) -> int:
    if interpret and count <= 64:
        return 64
    ladder = _SLOPED_PAIR_LADDER if sloped else _CVX_PAIR_LADDER
    max_cap = _MAX_GPU_SLOPED_PAIRS if sloped else _MAX_GPU_CVX_PAIRS
    for cap in ladder:
        if count <= cap:
            return cap
    return max_cap


def _select_pv_cap(pv: int) -> int | None:
    for cap in _PV_LADDER:
        if pv <= cap:
            return cap
    return None


@functools.partial(jax.jit, static_argnames=("pv_cap", "is_prism"))
def _eval_cvx_5shifts_kernel(  # noqa: PLR0917
    rem_lx: jax.Array,
    rem_hx: jax.Array,
    rem_ly: jax.Array,
    rem_hy: jax.Array,
    v_nx: jax.Array,
    v_ny: jax.Array,
    v_rem_d: jax.Array,
    *,
    pv_cap: int,
    is_prism: bool,
) -> jax.Array:
    """Evaluate 5 shifts for `(M, 64)` recentered points; returns `uint8[M, 64]` (bits 0..4=hits, bit 5=borderline)."""
    dx = jnp.asarray(_REL_XY_F32[:, 0], dtype=jnp.float32)  # (64,)
    dy = jnp.asarray(_REL_XY_F32[:, 1], dtype=jnp.float32)  # (64,)
    eps = jnp.float32(_BORDERLINE_EPS)
    diag = jnp.float32(_DIAG_D)

    dot = (
        dx[None, :, None] * v_nx[:, None, :] + dy[None, :, None] * v_ny[:, None, :]
        if pv_cap > 0
        else jnp.zeros((1, 1, 1), dtype=jnp.float32)
    )

    shifts = (
        (jnp.float32(0.0), jnp.float32(0.0)),
        (diag, diag),
        (-diag, -diag),
        (diag, -diag),
        (-diag, diag),
    )

    mask = jnp.zeros((rem_lx.shape[0], 64), dtype=jnp.uint8)
    border = jnp.zeros((rem_lx.shape[0], 64), dtype=jnp.bool_)
    ok0 = jnp.zeros((rem_lx.shape[0], 64), dtype=jnp.bool_)

    for s_i, (sx, sy) in enumerate(shifts):
        ex = dx[None, :] - sx
        ey = dy[None, :] - sy
        m_aabb = jnp.minimum(
            jnp.minimum(ex - rem_lx[:, None], rem_hx[:, None] - ex),
            jnp.minimum(ey - rem_ly[:, None], rem_hy[:, None] - ey),
        )
        if pv_cap > 0:
            sd = v_rem_d + (v_nx * sx + v_ny * sy) if s_i > 0 else v_rem_d
            m_all = jnp.minimum(m_aabb, jnp.min(sd[:, None, :] - dot, axis=2))
        else:
            m_all = m_aabb
        ok_s = m_all >= jnp.float32(0.0)
        border = border | (jnp.abs(m_all) <= eps)
        if s_i == 0:
            ok0 = ok_s
            emit_s = ok_s
        else:
            emit_s = ok_s & (~ok0) if is_prism else ok_s
        mask = mask | jnp.where(emit_s, jnp.uint8(1 << s_i), jnp.uint8(0))

    return mask | jnp.where(border, jnp.uint8(32), jnp.uint8(0))


def _sloped_z_bound_shift(
    z0: jax.Array,
    sx_p: jax.Array,
    sy_p: jax.Array,
    *,
    dot: jax.Array,
    eff_rel: jax.Array,
    pair_unsafe: jax.Array,
    shift: tuple[jax.Array, jax.Array],
    s_i: int,
    p_cap: int,
    is_upper: bool,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate upper (`is_upper=True`) or lower (`is_upper=False`) sloped-plane Z bound and borderline mask."""
    m_size = eff_rel.shape[0]
    if p_cap == 0:
        rel = jnp.broadcast_to(eff_rel[:, None], (m_size, 64))
        border = jnp.zeros((m_size, 64), dtype=jnp.bool_)
        out = jnp.full((m_size, 64), jnp.float32(jnp.inf if is_upper else -jnp.inf), dtype=jnp.float32)
        return rel, border, out
    eps_z = jnp.float32(_Z_BORDERLINE_EPS)
    inv_step = jnp.float32(_INV_OPENING_STEP)
    step = jnp.float32(_OPENING_STEP)
    z0_s = z0 - (sx_p * shift[0] + sy_p * shift[1]) if s_i > 0 else z0
    if is_upper:
        cand = jnp.min(z0_s[:, None, :] + dot, axis=2)
        clamped = cand > eff_rel[:, None] + eps_z
        rel = jnp.minimum(eff_rel[:, None], cand)
        out = jnp.where(clamped, jnp.float32(jnp.inf), rel)
    else:
        cand = jnp.max(z0_s[:, None, :] + dot, axis=2)
        clamped = cand < eff_rel[:, None] - eps_z
        rel = jnp.maximum(eff_rel[:, None], cand)
        out = jnp.where(clamped, jnp.float32(-jnp.inf), rel)
    q_dist = jnp.abs(rel - jnp.round(rel * inv_step) * step)
    border = (~clamped) & ((jnp.abs(cand - eff_rel[:, None]) <= eps_z) | (q_dist <= eps_z) | pair_unsafe[:, None])
    return rel, border, out


@functools.partial(jax.jit, static_argnames=("pv_cap", "pu_cap", "pd_cap"))
def _eval_cvx_sloped_5shifts_kernel(  # noqa: PLR0917
    rem_lx: jax.Array,
    rem_hx: jax.Array,
    rem_ly: jax.Array,
    rem_hy: jax.Array,
    v_nx: jax.Array,
    v_ny: jax.Array,
    v_rem_d: jax.Array,
    eff_lo_rel: jax.Array,
    eff_hi_rel: jax.Array,
    u_sx: jax.Array,
    u_sy: jax.Array,
    u_z0: jax.Array,
    d_sx: jax.Array,
    d_sy: jax.Array,
    d_z0: jax.Array,
    pair_unsafe: jax.Array,
    *,
    pv_cap: int,
    pu_cap: int,
    pd_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate 5 shifts for sloped convex solids on GPU.

    Returns ``(hit_mask, recheck_mask, bot_rel, top_rel)``:
    - ``hit_mask``: ``uint8[M, 64]`` with bit ``s`` set for non-borderline hits in shift ``s``.
    - ``recheck_mask``: ``uint8[M, 64]`` with bit ``s`` set for points needing exact float64 XY+Z re-check.
    - ``bot_rel``, ``top_rel``: ``float32[5, M, 64]`` relative to pair ``mz`` (``-inf``/``+inf`` when strictly
      clamped to exact ``eff_lo_z``/``eff_hi_z``).
    """
    dx = jnp.asarray(_REL_XY_F32[:, 0], dtype=jnp.float32)  # (64,)
    dy = jnp.asarray(_REL_XY_F32[:, 1], dtype=jnp.float32)  # (64,)
    eps_xy = jnp.float32(_BORDERLINE_EPS)
    eps_z = jnp.float32(_Z_BORDERLINE_EPS)
    diag = jnp.float32(_DIAG_D)
    m_size = rem_lx.shape[0]
    zero_3d = jnp.zeros((1, 1, 1), dtype=jnp.float32)

    v_dot = dx[None, :, None] * v_nx[:, None, :] + dy[None, :, None] * v_ny[:, None, :] if pv_cap > 0 else zero_3d
    u_dot = dx[None, :, None] * u_sx[:, None, :] + dy[None, :, None] * u_sy[:, None, :] if pu_cap > 0 else zero_3d
    d_dot = dx[None, :, None] * d_sx[:, None, :] + dy[None, :, None] * d_sy[:, None, :] if pd_cap > 0 else zero_3d

    shifts = (
        (jnp.float32(0.0), jnp.float32(0.0)),
        (diag, diag),
        (-diag, -diag),
        (diag, -diag),
        (-diag, diag),
    )

    hit_mask = jnp.zeros((m_size, 64), dtype=jnp.uint8)
    recheck_mask = jnp.zeros((m_size, 64), dtype=jnp.uint8)
    bot_list: list[jax.Array] = []
    top_list: list[jax.Array] = []

    for s_i, (sx, sy) in enumerate(shifts):
        ex = dx[None, :] - sx
        ey = dy[None, :] - sy
        m_aabb = jnp.minimum(
            jnp.minimum(ex - rem_lx[:, None], rem_hx[:, None] - ex),
            jnp.minimum(ey - rem_ly[:, None], rem_hy[:, None] - ey),
        )
        if pv_cap > 0:
            sd = v_rem_d + (v_nx * sx + v_ny * sy) if s_i > 0 else v_rem_d
            m_all = jnp.minimum(m_aabb, jnp.min(sd[:, None, :] - v_dot, axis=2))
        else:
            m_all = m_aabb
        ok_s = m_all >= jnp.float32(0.0)
        xy_border = jnp.abs(m_all) <= eps_xy

        top_rel, top_border, top_out = _sloped_z_bound_shift(
            u_z0,
            u_sx,
            u_sy,
            dot=u_dot,
            eff_rel=eff_hi_rel,
            pair_unsafe=pair_unsafe,
            shift=(sx, sy),
            s_i=s_i,
            p_cap=pu_cap,
            is_upper=True,
        )
        bot_rel, bot_border, bot_out = _sloped_z_bound_shift(
            d_z0,
            d_sx,
            d_sy,
            dot=d_dot,
            eff_rel=eff_lo_rel,
            pair_unsafe=pair_unsafe,
            shift=(sx, sy),
            s_i=s_i,
            p_cap=pd_cap,
            is_upper=False,
        )

        z_pos = top_rel > bot_rel
        z_thin_border = jnp.abs(top_rel - bot_rel) <= eps_z
        recheck_s = xy_border | (ok_s & (z_thin_border | (z_pos & (top_border | bot_border))))
        emit_s = ok_s & z_pos & (~recheck_s)

        bit = jnp.uint8(1 << s_i)
        hit_mask = hit_mask | jnp.where(emit_s, bit, jnp.uint8(0))
        recheck_mask = recheck_mask | jnp.where(recheck_s, bit, jnp.uint8(0))
        bot_list.append(bot_out)
        top_list.append(top_out)

    return hit_mask, recheck_mask, jnp.stack(bot_list, axis=0), jnp.stack(top_list, axis=0)


def _recheck_borderline_f64(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps: NDArray[np.intp],
    pc: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    mask: NDArray[np.uint8],
    is_prism: bool,
) -> None:
    """Re-evaluate borderline `(pair, offset)` points in exact float64 and patch `mask` in place."""
    b_p, b_o = np.nonzero((mask & np.uint8(32)) != 0)
    if not len(b_p):
        return
    sid = ps[b_p]
    cid = idx.bucket_pos[sid]
    xy = cells[pc[b_p]].astype(np.float64) * _OPENING_CELL + _OFFSETS_F64[b_o]
    x, y = xy[:, 0], xy[:, 1]
    lx, hx = idx.lo_x[sid], idx.hi_x[sid]
    ly, hy = idx.lo_y[sid], idx.hi_y[sid]
    v_dot = (x[:, None] * bucket.v_nx[cid] + y[:, None] * bucket.v_ny[cid]) if bucket.pv else None

    new_bits = np.zeros(len(b_p), dtype=np.uint8)
    ok0 = (x >= lx) & (x <= hx) & (y >= ly) & (y <= hy)
    if v_dot is not None:
        ok0 &= (v_dot <= bucket.v_d[cid]).all(axis=1)
    new_bits |= np.where(ok0, np.uint8(1), np.uint8(0))

    for s_i in range(1, 5):
        ex = x - float(_DIAG_SHIFTS_F64[s_i - 1, 0])
        ey = y - float(_DIAG_SHIFTS_F64[s_i - 1, 1])
        ok_s = (ex >= lx) & (ex <= hx) & (ey >= ly) & (ey <= hy)
        if v_dot is not None:
            ok_s &= (v_dot <= bucket.v_d_shifts[s_i][cid]).all(axis=1)
        emit_s = ok_s & (~ok0) if is_prism else ok_s
        new_bits |= np.where(emit_s, np.uint8(1 << s_i), np.uint8(0))

    mask[b_p, b_o] = new_bits


def _emit_sloped_z_f64(
    s_i: int,
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps: NDArray[np.intp],
    pc: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    p_idx: NDArray[np.intp],
    o_idx: NDArray[np.intp],
) -> Spans | None:
    """Compute exact float64 Z bounds for surviving sloped-solid `(pair, offset)` hits in shift `s_i`."""
    sid = ps[p_idx]
    cid = idx.bucket_pos[sid]
    col = pc[p_idx] * 64 + o_idx.astype(np.int64)
    xy = cells[pc[p_idx]].astype(np.float64) * _OPENING_CELL + _OFFSETS_F64[o_idx]
    x, y = xy[:, 0], xy[:, 1]
    top = idx.eff_hi_z[sid].copy()
    bot = idx.eff_lo_z[sid].copy()
    if bucket.pu:
        u_dot = x[:, None] * bucket.u_nx[cid] + y[:, None] * bucket.u_ny[cid]
        ct = (bucket.u_d_shifts[s_i][cid] - u_dot) / bucket.u_nz[cid]
        np.minimum(top, ct.min(axis=1), out=top)
    if bucket.pd:
        d_dot = x[:, None] * bucket.d_nx[cid] + y[:, None] * bucket.d_ny[cid]
        cb = (bucket.d_d_shifts[s_i][cid] - d_dot) / bucket.d_nz[cid]
        np.maximum(bot, cb.max(axis=1), out=bot)
    full = top > bot
    return (col[full], bot[full], top[full]) if np.any(full) else None


def _pack_cvx_chunk_host(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    *,
    mx_c: NDArray[np.float64],
    my_c: NDArray[np.float64],
    c_dot_c: NDArray[np.float64] | None,
    m_cap: int,
    pv_cap: int,
) -> tuple[NDArray[np.float32], ...]:
    """Recenter AABBs and vertical planes in exact float64 and pad to `(m_cap, pv_cap)` float32 host arrays."""
    m = len(ps_c)
    pad_m = m_cap - m
    rem_lx = (idx.lo_x[ps_c] - mx_c).astype(np.float32)
    rem_hx = (idx.hi_x[ps_c] - mx_c).astype(np.float32)
    rem_ly = (idx.lo_y[ps_c] - my_c).astype(np.float32)
    rem_hy = (idx.hi_y[ps_c] - my_c).astype(np.float32)
    if pad_m:
        rem_lx = np.pad(rem_lx, (0, pad_m), constant_values=np.float32(100.0))
        rem_hx = np.pad(rem_hx, (0, pad_m), constant_values=np.float32(-100.0))
        rem_ly = np.pad(rem_ly, (0, pad_m), constant_values=np.float32(100.0))
        rem_hy = np.pad(rem_hy, (0, pad_m), constant_values=np.float32(-100.0))
    if pv_cap == 0:
        empty_p = np.zeros((m_cap, 0), dtype=np.float32)
        return rem_lx, rem_hx, rem_ly, rem_hy, empty_p, empty_p, empty_p
    cid_c = idx.bucket_pos[ps_c]
    v_nx = np.zeros((m_cap, pv_cap), dtype=np.float32)
    v_ny = np.zeros((m_cap, pv_cap), dtype=np.float32)
    v_rem_d = np.full((m_cap, pv_cap), np.float32(_PAD_PLANE_D), dtype=np.float32)
    if bucket.pv > 0:
        v_nx[:m, : bucket.pv] = bucket.v_nx[cid_c].astype(np.float32)
        v_ny[:m, : bucket.pv] = bucket.v_ny[cid_c].astype(np.float32)
        cd = (
            c_dot_c
            if c_dot_c is not None
            else (mx_c[:, None] * bucket.v_nx[cid_c] + my_c[:, None] * bucket.v_ny[cid_c])
        )
        raw_rem_d = bucket.v_d[cid_c] - cd
        v_rem_d[:m, : bucket.pv] = np.where(np.isfinite(raw_rem_d), raw_rem_d, _PAD_PLANE_D).astype(np.float32)
    return rem_lx, rem_hx, rem_ly, rem_hy, v_nx, v_ny, v_rem_d


def _recheck_sloped_shift_f64(
    s_i: int,
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps: NDArray[np.intp],
    pc: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    p_idx: NDArray[np.intp],
    o_idx: NDArray[np.intp],
) -> tuple[NDArray[np.intp], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]] | None:
    """Exact float64 XY + Z evaluation for borderline sloped `(pair, offset)` points in shift `s_i`."""
    sid = ps[p_idx]
    cid = idx.bucket_pos[sid]
    xy = cells[pc[p_idx]].astype(np.float64) * _OPENING_CELL + _OFFSETS_F64[o_idx]
    x, y = xy[:, 0], xy[:, 1]
    if s_i == 0:
        ok = (x >= idx.lo_x[sid]) & (x <= idx.hi_x[sid]) & (y >= idx.lo_y[sid]) & (y <= idx.hi_y[sid])
    else:
        ex = x - float(_DIAG_SHIFTS_F64[s_i - 1, 0])
        ey = y - float(_DIAG_SHIFTS_F64[s_i - 1, 1])
        ok = (ex >= idx.lo_x[sid]) & (ex <= idx.hi_x[sid]) & (ey >= idx.lo_y[sid]) & (ey <= idx.hi_y[sid])
    if not np.any(ok):
        return None
    if bucket.pv:
        v_dot = x[ok, None] * bucket.v_nx[cid[ok]] + y[ok, None] * bucket.v_ny[cid[ok]]
        v_ok = (v_dot <= bucket.v_d_shifts[s_i][cid[ok]]).all(axis=1)
        if not np.any(v_ok):
            return None
        ok_idx = np.flatnonzero(ok)[v_ok]
    else:
        ok_idx = np.flatnonzero(ok)
    p_ok, o_ok = p_idx[ok_idx], o_idx[ok_idx]
    sid_ok, cid_ok = sid[ok_idx], cid[ok_idx]
    x_ok, y_ok = x[ok_idx], y[ok_idx]
    top = idx.eff_hi_z[sid_ok].copy()
    bot = idx.eff_lo_z[sid_ok].copy()
    if bucket.pu:
        u_dot = x_ok[:, None] * bucket.u_nx[cid_ok] + y_ok[:, None] * bucket.u_ny[cid_ok]
        ct = (bucket.u_d_shifts[s_i][cid_ok] - u_dot) / bucket.u_nz[cid_ok]
        np.minimum(top, ct.min(axis=1), out=top)
    if bucket.pd:
        d_dot = x_ok[:, None] * bucket.d_nx[cid_ok] + y_ok[:, None] * bucket.d_ny[cid_ok]
        cb = (bucket.d_d_shifts[s_i][cid_ok] - d_dot) / bucket.d_nz[cid_ok]
        np.maximum(bot, cb.max(axis=1), out=bot)
    full = top > bot
    if not np.any(full):
        return None
    col = pc[p_ok[full]] * 64 + o_ok[full].astype(np.int64)
    return p_ok[full], col, bot[full], top[full]


def _pack_sloped_planes_host(
    nx: NDArray[np.float64],
    ny: NDArray[np.float64],
    d: NDArray[np.float64],
    nz: NDArray[np.float64],
    *,
    mx_c: NDArray[np.float64],
    my_c: NDArray[np.float64],
    mz_c: NDArray[np.float64],
    m_cap: int,
    p_cap: int,
    pad_z0: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32], NDArray[np.float32], NDArray[np.bool_]]:
    """Recenter sloped `u` or `d` planes in exact float64 and pack into `(m_cap, p_cap)` float32 arrays."""
    m = len(mx_c)
    if p_cap == 0:
        empty = np.zeros((m_cap, 0), dtype=np.float32)
        return empty, empty, empty, np.zeros(m, dtype=np.bool_)
    sx_out = np.zeros((m_cap, p_cap), dtype=np.float32)
    sy_out = np.zeros((m_cap, p_cap), dtype=np.float32)
    z0_out = np.full((m_cap, p_cap), np.float32(pad_z0), dtype=np.float32)
    unsafe = np.zeros(m, dtype=np.bool_)
    p_actual = d.shape[1]
    if p_actual > 0:
        finite = np.isfinite(d)
        sx_f64 = np.where(finite, -nx / nz, 0.0)
        sy_f64 = np.where(finite, -ny / nz, 0.0)
        raw_z0 = (d - (mx_c[:, None] * nx + my_c[:, None] * ny) - mz_c[:, None] * nz) / nz
        z0_f64 = np.where(finite, raw_z0, pad_z0)
        unsafe = np.any(
            finite
            & (
                (np.abs(sx_f64) > _MAX_SAFE_SLOPE)
                | (np.abs(sy_f64) > _MAX_SAFE_SLOPE)
                | (np.abs(z0_f64) > _MAX_SAFE_Z0)
            ),
            axis=1,
        )
        sx_out[:m, :p_actual] = sx_f64.astype(np.float32)
        sy_out[:m, :p_actual] = sy_f64.astype(np.float32)
        z0_out[:m, :p_actual] = z0_f64.astype(np.float32)
    return sx_out, sy_out, z0_out, unsafe


def _pack_sloped_chunk_host(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    *,
    mx_c: NDArray[np.float64],
    my_c: NDArray[np.float64],
    c_dot_c: NDArray[np.float64] | None,
    m_cap: int,
    pv_cap: int,
    pu_cap: int,
    pd_cap: int,
) -> tuple[NDArray[np.float64], tuple[NDArray[np.float32] | NDArray[np.bool_], ...]]:
    """Recenter XY and Z planes in float64 and pack padded host arrays for `_eval_cvx_sloped_5shifts_kernel`."""
    base = _pack_cvx_chunk_host(idx, bucket, ps_c, mx_c=mx_c, my_c=my_c, c_dot_c=c_dot_c, m_cap=m_cap, pv_cap=pv_cap)
    m = len(ps_c)
    cid_c = idx.bucket_pos[ps_c]
    lo_z = idx.eff_lo_z[ps_c]
    hi_z = idx.eff_hi_z[ps_c]
    mz_c = np.round(0.5 * (lo_z + hi_z) * _INV_OPENING_STEP) * _OPENING_STEP
    eff_lo_rel = np.zeros(m_cap, dtype=np.float32)
    eff_hi_rel = np.zeros(m_cap, dtype=np.float32)
    eff_lo_rel[:m] = (lo_z - mz_c).astype(np.float32)
    eff_hi_rel[:m] = (hi_z - mz_c).astype(np.float32)

    u_sx, u_sy, u_z0, u_unsafe = _pack_sloped_planes_host(
        bucket.u_nx[cid_c],
        bucket.u_ny[cid_c],
        bucket.u_d[cid_c],
        bucket.u_nz[cid_c],
        mx_c=mx_c,
        my_c=my_c,
        mz_c=mz_c,
        m_cap=m_cap,
        p_cap=pu_cap,
        pad_z0=_PAD_PLANE_D,
    )
    d_sx, d_sy, d_z0, d_unsafe = _pack_sloped_planes_host(
        bucket.d_nx[cid_c],
        bucket.d_ny[cid_c],
        bucket.d_d[cid_c],
        bucket.d_nz[cid_c],
        mx_c=mx_c,
        my_c=my_c,
        mz_c=mz_c,
        m_cap=m_cap,
        p_cap=pd_cap,
        pad_z0=-_PAD_PLANE_D,
    )
    pair_unsafe = np.zeros(m_cap, dtype=np.bool_)
    pair_unsafe[:m] = u_unsafe | d_unsafe | (np.abs(lo_z - mz_c) > _MAX_SAFE_Z0) | (np.abs(hi_z - mz_c) > _MAX_SAFE_Z0)
    return mz_c, (*base, eff_lo_rel, eff_hi_rel, u_sx, u_sy, u_z0, d_sx, d_sy, d_z0, pair_unsafe)


def _emit_span_for_owners(
    s_i: int,
    p_idx: NDArray[np.intp],
    col: NDArray[np.int64],
    bot: NDArray[np.float64],
    top: NDArray[np.float64],
    *,
    out: list[list[Spans]] | None,
    part_owner: NDArray[np.intp] | None,
    cell_offsets: NDArray[np.int64] | None,
    per_part_out: list[list[list[Spans]]] | None,
) -> None:
    """Append `(col, bot, top)` either to single-part `out[s_i]` or split across `per_part_out[owner][s_i]`."""
    if not len(col):
        return
    if part_owner is None or cell_offsets is None or per_part_out is None:
        assert out is not None
        out[s_i].append((col, bot, top))
        return
    owners = part_owner[p_idx]
    local_col = col - cell_offsets[owners] * 64
    if len(owners) == 1 or bool(np.all(owners == owners[0])):
        per_part_out[int(owners[0])][s_i].append((local_col, bot, top))
        return
    order = np.argsort(owners, kind="stable")
    o_s = owners[order]
    c_s, b_s, t_s = local_col[order], bot[order], top[order]
    splits = np.flatnonzero(o_s[1:] != o_s[:-1]) + 1
    starts = np.concatenate([[0], splits])
    ends = np.concatenate([splits, [len(o_s)]])
    for st, en in zip(starts.tolist(), ends.tolist(), strict=True):
        per_part_out[int(o_s[st])][s_i].append((c_s[st:en], b_s[st:en], t_s[st:en]))


def _eval_sloped_gpu_chunks(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps: NDArray[np.intp],
    pc: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    mx: NDArray[np.float64],
    my: NDArray[np.float64],
    c_dot: NDArray[np.float64] | None,
    pv_cap: int,
    pu_cap: int,
    pd_cap: int,
    out: list[list[Spans]] | None,
    part_owner: NDArray[np.intp] | None,
    cell_offsets: NDArray[np.int64] | None,
    per_part_out: list[list[list[Spans]]] | None,
    interpret: bool,
) -> None:
    """Evaluate sloped convex pairs on GPU with recentered float32 Z clipping and exact float64 borderline re-check."""
    n = len(ps)
    for start in range(0, n, _MAX_GPU_SLOPED_PAIRS):
        end = min(start + _MAX_GPU_SLOPED_PAIRS, n)
        m = end - start
        ps_c, pc_c = ps[start:end], pc[start:end]
        owner_c = None if part_owner is None else part_owner[start:end]
        m_cap = _select_pair_cap(m, interpret=interpret, sloped=True)
        mz_c, host_in = _pack_sloped_chunk_host(
            idx,
            bucket,
            ps_c,
            mx_c=mx[start:end],
            my_c=my[start:end],
            c_dot_c=None if c_dot is None else c_dot[start:end],
            m_cap=m_cap,
            pv_cap=pv_cap,
            pu_cap=pu_cap,
            pd_cap=pd_cap,
        )
        with JAX_DEVICE_LOCK:
            dev_in = jax.device_put(host_in)
            hit_d, recheck_d, bot_d, top_d = _eval_cvx_sloped_5shifts_kernel(
                *dev_in, pv_cap=pv_cap, pu_cap=pu_cap, pd_cap=pd_cap
            )
            hit_raw, recheck_raw, bot_raw, top_raw = jax.device_get((hit_d, recheck_d, bot_d, top_d))
        hit_mask = np.asarray(hit_raw)[:m]
        recheck_mask = np.asarray(recheck_raw)[:m]
        bot_rel = np.asarray(bot_raw)[:, :m, :]
        top_rel = np.asarray(top_raw)[:, :m, :]

        p_hit, o_hit = np.nonzero(hit_mask)
        h_bits = hit_mask[p_hit, o_hit] if len(p_hit) else np.zeros(0, dtype=np.uint8)
        p_rec, o_rec = np.nonzero(recheck_mask)
        r_bits = recheck_mask[p_rec, o_rec] if len(p_rec) else np.zeros(0, dtype=np.uint8)

        for s_i in range(5):
            bit = np.uint8(1 << s_i)
            if len(p_hit):
                sel = (h_bits & bit) != 0
                if np.any(sel):
                    p_idx, o_idx = p_hit[sel], o_hit[sel]
                    sid = ps_c[p_idx]
                    col = pc_c[p_idx] * 64 + o_idx.astype(np.int64)
                    b_v = bot_rel[s_i, p_idx, o_idx].astype(np.float64)
                    t_v = top_rel[s_i, p_idx, o_idx].astype(np.float64)
                    bot = np.where(np.isinf(b_v), idx.eff_lo_z[sid], mz_c[p_idx] + b_v)
                    top = np.where(np.isinf(t_v), idx.eff_hi_z[sid], mz_c[p_idx] + t_v)
                    _emit_span_for_owners(
                        s_i,
                        p_idx,
                        col,
                        bot,
                        top,
                        out=out,
                        part_owner=owner_c,
                        cell_offsets=cell_offsets,
                        per_part_out=per_part_out,
                    )
            if len(p_rec):
                sel_r = (r_bits & bit) != 0
                if np.any(sel_r):
                    rechecked = _recheck_sloped_shift_f64(
                        s_i, idx, bucket, ps_c, pc_c, cells=cells, p_idx=p_rec[sel_r], o_idx=o_rec[sel_r]
                    )
                    if rechecked is not None:
                        _emit_span_for_owners(
                            s_i,
                            *rechecked,
                            out=out,
                            part_owner=owner_c,
                            cell_offsets=cell_offsets,
                            per_part_out=per_part_out,
                        )


def _emit_mask_5shifts(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    pc_c: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    mask: NDArray[np.uint8],
    is_prism: bool,
    out: list[list[Spans]] | None,
    owner_c: NDArray[np.intp] | None,
    cell_offsets: NDArray[np.int64] | None,
    per_part_out: list[list[list[Spans]]] | None,
) -> None:
    """Emit spans from a 5-shift `mask` (prism fast path or >24-plane sloped fallback)."""
    p_any, o_any = np.nonzero(mask & np.uint8(31))
    if not len(p_any):
        return
    m_bits = mask[p_any, o_any]
    for s_i in range(5):
        sel = (m_bits & np.uint8(1 << s_i)) != 0
        if not np.any(sel):
            continue
        p_idx, o_idx = p_any[sel], o_any[sel]
        if is_prism:
            sid = ps_c[p_idx]
            col = pc_c[p_idx] * 64 + o_idx.astype(np.int64)
            _emit_span_for_owners(
                s_i,
                p_idx,
                col,
                idx.eff_lo_z[sid],
                idx.eff_hi_z[sid],
                out=out,
                part_owner=owner_c,
                cell_offsets=cell_offsets,
                per_part_out=per_part_out,
            )
        elif owner_c is None or cell_offsets is None or per_part_out is None:
            span = _emit_sloped_z_f64(s_i, idx, bucket, ps_c, pc_c, cells=cells, p_idx=p_idx, o_idx=o_idx)
            if span is not None:
                assert out is not None
                out[s_i].append(span)
        else:
            rechecked = _recheck_sloped_shift_f64(s_i, idx, bucket, ps_c, pc_c, cells=cells, p_idx=p_idx, o_idx=o_idx)
            if rechecked is not None:
                _emit_span_for_owners(
                    s_i,
                    *rechecked,
                    out=out,
                    part_owner=owner_c,
                    cell_offsets=cell_offsets,
                    per_part_out=per_part_out,
                )


def eval_cvx_pairs_5shifts_gpu(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps: NDArray[np.intp],
    pc: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    mx: NDArray[np.float64],
    my: NDArray[np.float64],
    c_dot: NDArray[np.float64] | None,
    out: list[list[Spans]] | None = None,
    part_owner: NDArray[np.intp] | None = None,
    cell_offsets: NDArray[np.int64] | None = None,
    per_part_out: list[list[list[Spans]]] | None = None,
    interpret: bool = False,
) -> bool:
    """Evaluate 5-shift convex pairs on GPU with exact float64 borderline re-check; returns False if unsupported."""
    pv_cap = _select_pv_cap(bucket.pv)
    if pv_cap is None:
        return False
    n = len(ps)
    if n == 0:
        return True
    is_prism = bucket.pu == 0 and bucket.pd == 0
    if not is_prism:
        pu_cap, pd_cap = _select_pv_cap(bucket.pu), _select_pv_cap(bucket.pd)
        if pu_cap is not None and pd_cap is not None:
            _eval_sloped_gpu_chunks(
                idx,
                bucket,
                ps,
                pc,
                cells=cells,
                mx=mx,
                my=my,
                c_dot=c_dot,
                pv_cap=pv_cap,
                pu_cap=pu_cap,
                pd_cap=pd_cap,
                out=out,
                part_owner=part_owner,
                cell_offsets=cell_offsets,
                per_part_out=per_part_out,
                interpret=interpret,
            )
            return True

    for start in range(0, n, _MAX_GPU_CVX_PAIRS):
        end = min(start + _MAX_GPU_CVX_PAIRS, n)
        m = end - start
        ps_c, pc_c = ps[start:end], pc[start:end]
        owner_c = None if part_owner is None else part_owner[start:end]
        m_cap = _select_pair_cap(m, interpret=interpret)
        host_in = _pack_cvx_chunk_host(
            idx,
            bucket,
            ps_c,
            mx_c=mx[start:end],
            my_c=my[start:end],
            c_dot_c=None if c_dot is None else c_dot[start:end],
            m_cap=m_cap,
            pv_cap=pv_cap,
        )
        with JAX_DEVICE_LOCK:
            dev_in = jax.device_put(host_in)
            mask_d = _eval_cvx_5shifts_kernel(*dev_in, pv_cap=pv_cap, is_prism=is_prism)
            mask = np.asarray(jax.device_get(mask_d))[:m].copy()
        _recheck_borderline_f64(idx, bucket, ps_c, pc_c, cells=cells, mask=mask, is_prism=is_prism)
        _emit_mask_5shifts(
            idx,
            bucket,
            ps_c,
            pc_c,
            cells=cells,
            mask=mask,
            is_prism=is_prism,
            out=out,
            owner_c=owner_c,
            cell_offsets=cell_offsets,
            per_part_out=per_part_out,
        )
    return True
