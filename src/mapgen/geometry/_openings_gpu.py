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
# Supported padded vertical-plane counts matching `_BUCKET_LIMITS = (12, 24)`.
_PV_LADDER: Final[tuple[int, ...]] = (0, 12, 24)
# Conservative float32 margin around 0; any point with |margin| <= eps is re-evaluated in exact float64 on host.
_BORDERLINE_EPS: Final[float] = 1e-4
# Large finite sentinel replacing +inf for padded vertical planes so float32 subtraction never produces NaN.
_PAD_PLANE_D: Final[float] = 1e30


def _select_pair_cap(count: int, *, interpret: bool) -> int:
    if interpret and count <= 64:
        return 64
    for cap in _CVX_PAIR_LADDER:
        if count <= cap:
            return cap
    return _MAX_GPU_CVX_PAIRS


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
    out: list[list[Spans]],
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

    for start in range(0, n, _MAX_GPU_CVX_PAIRS):
        end = min(start + _MAX_GPU_CVX_PAIRS, n)
        m = end - start
        ps_c, pc_c = ps[start:end], pc[start:end]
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

        p_any, o_any = np.nonzero(mask & np.uint8(31))
        if not len(p_any):
            continue
        m_bits = mask[p_any, o_any]
        for s_i in range(5):
            sel = (m_bits & np.uint8(1 << s_i)) != 0
            if not np.any(sel):
                continue
            p_idx, o_idx = p_any[sel], o_any[sel]
            if is_prism:
                sid = ps_c[p_idx]
                col = pc_c[p_idx] * 64 + o_idx.astype(np.int64)
                out[s_i].append((col, idx.eff_lo_z[sid], idx.eff_hi_z[sid]))
            else:
                span = _emit_sloped_z_f64(s_i, idx, bucket, ps_c, pc_c, cells=cells, p_idx=p_idx, o_idx=o_idx)
                if span is not None:
                    out[s_i].append(span)
    return True
