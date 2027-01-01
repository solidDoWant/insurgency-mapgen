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
# Maximum pairs per single GPU launch to bound peak VRAM (~50 MB at 16384 * 64 * 24 * 4B or 4096 * 64 * 48 * 4B).
_MAX_GPU_CVX_PAIRS: Final[int] = 16384
_MAX_GPU_CVX_PAIRS_48: Final[int] = 4096
_MAX_GPU_SLOPED_PAIRS: Final[int] = 4096
# Supported padded vertical-plane counts matching `_BUCKET_LIMITS = (12, 24)` plus complex prop hulls (<= 48).
_PV_LADDER: Final[tuple[int, ...]] = (0, 12, 24, 48)
# Supported padded plane counts for full 3D sloped-solid GPU filtering (v, u, d planes).
_SLOPED_P_LADDER: Final[tuple[int, ...]] = (12, 24)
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


def _select_sloped_p_cap(max_p: int) -> int | None:
    for cap in _SLOPED_P_LADDER:
        if max_p <= cap:
            return cap
    return None


@functools.partial(jax.jit, static_argnames=("p_cap",))
def _eval_sloped_5shifts_kernel(  # noqa: PLR0917
    rem_lx: jax.Array,
    rem_hx: jax.Array,
    rem_ly: jax.Array,
    rem_hy: jax.Array,
    rem_lz: jax.Array,
    rem_hz: jax.Array,
    z_scale: jax.Array,
    v_nx: jax.Array,
    v_ny: jax.Array,
    v_rem_d: jax.Array,
    u_sx: jax.Array,
    u_sy: jax.Array,
    u_z0: jax.Array,
    d_sx: jax.Array,
    d_sy: jax.Array,
    d_z0: jax.Array,
    *,
    p_cap: int,
) -> jax.Array:
    """Evaluate 5 shifts for `(M, 64)` recentered sloped solids (2D + 3D `top > bot`), returning `uint8[M, 64]`."""
    dx = jnp.asarray(_REL_XY_F32[:, 0], dtype=jnp.float32)  # (64,)
    dy = jnp.asarray(_REL_XY_F32[:, 1], dtype=jnp.float32)  # (64,)
    eps = jnp.float32(_BORDERLINE_EPS)
    diag = jnp.float32(_DIAG_D)

    v_dot = dx[None, :, None] * v_nx[:, None, :] + dy[None, :, None] * v_ny[:, None, :]
    u_dot = dx[None, :, None] * u_sx[:, None, :] + dy[None, :, None] * u_sy[:, None, :]
    d_dot = dx[None, :, None] * d_sx[:, None, :] + dy[None, :, None] * d_sy[:, None, :]

    shifts = (
        (jnp.float32(0.0), jnp.float32(0.0)),
        (diag, diag),
        (-diag, -diag),
        (diag, -diag),
        (-diag, diag),
    )

    mask = jnp.zeros((rem_lx.shape[0], 64), dtype=jnp.uint8)
    border = jnp.zeros((rem_lx.shape[0], 64), dtype=jnp.bool_)
    z_pad_eps = z_scale[:, None] * jnp.float32(8.0)

    for s_i, (sx, sy) in enumerate(shifts):
        ex = dx[None, :] - sx
        ey = dy[None, :] - sy
        m_aabb = jnp.minimum(
            jnp.minimum(ex - rem_lx[:, None], rem_hx[:, None] - ex),
            jnp.minimum(ey - rem_ly[:, None], rem_hy[:, None] - ey),
        )
        sd_v = v_rem_d + (v_nx * sx + v_ny * sy) if s_i > 0 else v_rem_d
        m_2d = jnp.minimum(m_aabb, jnp.min(sd_v[:, None, :] - v_dot, axis=2))
        ok_2d = m_2d >= jnp.float32(0.0)
        b_2d = jnp.abs(m_2d) <= eps

        sd_u = u_z0 + (u_sx * sx + u_sy * sy) if s_i > 0 else u_z0
        top_s = jnp.minimum(rem_hz[:, None], jnp.min(sd_u[:, None, :] - u_dot, axis=2))
        sd_d = d_z0 + (d_sx * sx + d_sy * sy) if s_i > 0 else d_z0
        bot_s = jnp.maximum(rem_lz[:, None], jnp.max(sd_d[:, None, :] - d_dot, axis=2))
        z_margin = top_s - bot_s
        z_eps = jnp.maximum(jnp.float32(1e-3), jnp.float32(1e-4) * (jnp.abs(top_s) + jnp.abs(bot_s) + z_pad_eps))
        ok_z = z_margin > jnp.float32(0.0)
        b_z = (~jnp.isfinite(z_margin)) | (jnp.abs(z_margin) <= z_eps)

        emit_s = ok_2d & ok_z
        border = border | b_2d | (ok_2d & b_z)
        mask = mask | jnp.where(emit_s, jnp.uint8(1 << s_i), jnp.uint8(0))

    return mask | jnp.where(border, jnp.uint8(32), jnp.uint8(0))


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


def _emit_sloped_z_5shifts_f64(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps: NDArray[np.intp],
    pc: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    p_any: NDArray[np.intp],
    o_any: NDArray[np.intp],
    m_bits: NDArray[np.uint8],
    out: list[list[Spans]],
) -> None:
    """Compute exact float64 Z bounds across all 5 shifts for surviving sloped-solid hits, sharing `u_dot`/`d_dot`."""
    sid = ps[p_any]
    cid = idx.bucket_pos[sid]
    col = pc[p_any] * 64 + o_any.astype(np.int64)
    xy = cells[pc[p_any]].astype(np.float64) * _OPENING_CELL + _OFFSETS_F64[o_any]
    x, y = xy[:, 0], xy[:, 1]
    eff_lo = idx.eff_lo_z[sid]
    eff_hi = idx.eff_hi_z[sid]
    u_dot = (x[:, None] * bucket.u_nx[cid] + y[:, None] * bucket.u_ny[cid]) if bucket.pu else None
    u_nz = bucket.u_nz[cid] if bucket.pu else None
    d_dot = (x[:, None] * bucket.d_nx[cid] + y[:, None] * bucket.d_ny[cid]) if bucket.pd else None
    d_nz = bucket.d_nz[cid] if bucket.pd else None

    for s_i in range(5):
        sel = (m_bits & np.uint8(1 << s_i)) != 0
        if not np.any(sel):
            continue
        all_sel = bool(np.all(sel))
        cid_s = cid if all_sel else cid[sel]
        top = eff_hi.copy() if all_sel else eff_hi[sel].copy()
        bot = eff_lo.copy() if all_sel else eff_lo[sel].copy()
        if u_dot is not None and u_nz is not None:
            ud_s = u_dot if all_sel else u_dot[sel]
            unz_s = u_nz if all_sel else u_nz[sel]
            ct = (bucket.u_d_shifts[s_i][cid_s] - ud_s) / unz_s
            np.minimum(top, ct.min(axis=1), out=top)
        if d_dot is not None and d_nz is not None:
            dd_s = d_dot if all_sel else d_dot[sel]
            dnz_s = d_nz if all_sel else d_nz[sel]
            cb = (bucket.d_d_shifts[s_i][cid_s] - dd_s) / dnz_s
            np.maximum(bot, cb.max(axis=1), out=bot)
        full = top > bot
        if np.any(full):
            col_s = col if all_sel else col[sel]
            out[s_i].append((col_s[full], bot[full], top[full]))


def _pack_cvx_chunk_host(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    *,
    mx_c: NDArray[np.float64],
    my_c: NDArray[np.float64],
    c_dot_c: NDArray[np.float64] | None,
    v_nx_c: NDArray[np.float64] | None,
    v_ny_c: NDArray[np.float64] | None,
    v_rem_d_c: NDArray[np.float64] | None,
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
    v_nx = np.zeros((m_cap, pv_cap), dtype=np.float32)
    v_ny = np.zeros((m_cap, pv_cap), dtype=np.float32)
    v_rem_d = np.full((m_cap, pv_cap), np.float32(_PAD_PLANE_D), dtype=np.float32)
    if bucket.pv > 0:
        cid_c = idx.bucket_pos[ps_c] if (v_nx_c is None or v_ny_c is None or v_rem_d_c is None) else None
        nx_src = bucket.v_nx[cid_c] if v_nx_c is None else v_nx_c
        ny_src = bucket.v_ny[cid_c] if v_ny_c is None else v_ny_c
        v_nx[:m, : bucket.pv] = nx_src.astype(np.float32)
        v_ny[:m, : bucket.pv] = ny_src.astype(np.float32)
        if v_rem_d_c is not None:
            raw_rem_d = v_rem_d_c
        else:
            cd = c_dot_c if c_dot_c is not None else (mx_c[:, None] * nx_src + my_c[:, None] * ny_src)
            raw_rem_d = bucket.v_d[cid_c] - cd
        v_rem_d[:m, : bucket.pv] = np.where(np.isfinite(raw_rem_d), raw_rem_d, _PAD_PLANE_D).astype(np.float32)
    return rem_lx, rem_hx, rem_ly, rem_hy, v_nx, v_ny, v_rem_d


def _pack_sloped_chunk_host(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    *,
    mx_c: NDArray[np.float64],
    my_c: NDArray[np.float64],
    c_dot_c: NDArray[np.float64] | None,
    v_nx_c: NDArray[np.float64] | None,
    v_ny_c: NDArray[np.float64] | None,
    v_rem_d_c: NDArray[np.float64] | None,
    m_cap: int,
    p_cap: int,
) -> tuple[NDArray[np.float32], ...]:
    """Recenter 2D AABBs, vertical planes, and sloped `u`/`d` planes in exact float64 into float32 host arrays."""
    rem_lx, rem_hx, rem_ly, rem_hy, v_nx, v_ny, v_rem_d = _pack_cvx_chunk_host(
        idx,
        bucket,
        ps_c,
        mx_c=mx_c,
        my_c=my_c,
        c_dot_c=c_dot_c,
        v_nx_c=v_nx_c,
        v_ny_c=v_ny_c,
        v_rem_d_c=v_rem_d_c,
        m_cap=m_cap,
        pv_cap=p_cap,
    )
    m = len(ps_c)
    cid_c = idx.bucket_pos[ps_c]
    lo_z = idx.eff_lo_z[ps_c]
    hi_z = idx.eff_hi_z[ps_c]
    z_mid = 0.5 * (lo_z + hi_z)

    rem_lz = np.zeros(m_cap, dtype=np.float32)
    rem_hz = np.zeros(m_cap, dtype=np.float32)
    rem_lz[:m] = (lo_z - z_mid).astype(np.float32)
    rem_hz[:m] = (hi_z - z_mid).astype(np.float32)
    z_scale = np.ones(m_cap, dtype=np.float32)

    u_sx = np.zeros((m_cap, p_cap), dtype=np.float32)
    u_sy = np.zeros((m_cap, p_cap), dtype=np.float32)
    u_z0 = np.full((m_cap, p_cap), np.float32(_PAD_PLANE_D), dtype=np.float32)
    if bucket.pu > 0:
        unx = bucket.u_nx[cid_c]
        uny = bucket.u_ny[cid_c]
        unz = bucket.u_nz[cid_c]
        ud = bucket.u_d[cid_c]
        usx = unx / unz
        usy = uny / unz
        raw_uz0 = (ud - (mx_c[:, None] * unx + my_c[:, None] * uny)) / unz - z_mid[:, None]
        fin = np.isfinite(ud)
        u_sx[:m, : bucket.pu] = np.where(fin, usx, 0.0).astype(np.float32)
        u_sy[:m, : bucket.pu] = np.where(fin, usy, 0.0).astype(np.float32)
        u_z0[:m, : bucket.pu] = np.where(fin, raw_uz0, _PAD_PLANE_D).astype(np.float32)
        u_sc = np.where(fin, np.abs(usx) + np.abs(usy), 0.0).max(axis=1)
        z_scale[:m] = np.maximum(z_scale[:m], u_sc.astype(np.float32))

    d_sx = np.zeros((m_cap, p_cap), dtype=np.float32)
    d_sy = np.zeros((m_cap, p_cap), dtype=np.float32)
    d_z0 = np.full((m_cap, p_cap), np.float32(-_PAD_PLANE_D), dtype=np.float32)
    if bucket.pd > 0:
        dnx = bucket.d_nx[cid_c]
        dny = bucket.d_ny[cid_c]
        dnz = bucket.d_nz[cid_c]
        dd = bucket.d_d[cid_c]
        dsx = dnx / dnz
        dsy = dny / dnz
        raw_dz0 = (dd - (mx_c[:, None] * dnx + my_c[:, None] * dny)) / dnz - z_mid[:, None]
        fin = np.isfinite(dd)
        d_sx[:m, : bucket.pd] = np.where(fin, dsx, 0.0).astype(np.float32)
        d_sy[:m, : bucket.pd] = np.where(fin, dsy, 0.0).astype(np.float32)
        d_z0[:m, : bucket.pd] = np.where(fin, raw_dz0, -_PAD_PLANE_D).astype(np.float32)
        d_sc = np.where(fin, np.abs(dsx) + np.abs(dsy), 0.0).max(axis=1)
        z_scale[:m] = np.maximum(z_scale[:m], d_sc.astype(np.float32))

    return (
        rem_lx,
        rem_hx,
        rem_ly,
        rem_hy,
        rem_lz,
        rem_hz,
        z_scale,
        v_nx,
        v_ny,
        v_rem_d,
        u_sx,
        u_sy,
        u_z0,
        d_sx,
        d_sy,
        d_z0,
    )


def _emit_prism_5shifts(
    idx: SolidIndex,
    ps_c: NDArray[np.intp],
    pc_c: NDArray[np.int64],
    *,
    p_any: NDArray[np.intp],
    o_any: NDArray[np.intp],
    m_bits: NDArray[np.uint8],
    out: list[list[Spans]],
) -> None:
    """Emit vertical-prism spans across all 5 shifts from surviving `(pair, offset)` hits."""
    sid_all = ps_c[p_any]
    col_all = pc_c[p_any] * 64 + o_any.astype(np.int64)
    lo_all = idx.eff_lo_z[sid_all]
    hi_all = idx.eff_hi_z[sid_all]
    for s_i in range(5):
        sel = (m_bits & np.uint8(1 << s_i)) != 0
        if np.any(sel):
            out[s_i].append((col_all[sel], lo_all[sel], hi_all[sel]))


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
    v_nx_c: NDArray[np.float64] | None = None,
    v_ny_c: NDArray[np.float64] | None = None,
    v_rem_d_c: NDArray[np.float64] | None = None,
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
    sloped_p_cap = None if is_prism else _select_sloped_p_cap(max(bucket.pv, bucket.pu, bucket.pd))
    max_pairs = (
        _MAX_GPU_SLOPED_PAIRS
        if sloped_p_cap is not None
        else (_MAX_GPU_CVX_PAIRS_48 if pv_cap > 24 else _MAX_GPU_CVX_PAIRS)
    )

    for start in range(0, n, max_pairs):
        end = min(start + max_pairs, n)
        m = end - start
        ps_c, pc_c = ps[start:end], pc[start:end]
        m_cap = _select_pair_cap(m, interpret=interpret)
        pack_kwargs = {
            "mx_c": mx[start:end],
            "my_c": my[start:end],
            "c_dot_c": None if c_dot is None else c_dot[start:end],
            "v_nx_c": None if v_nx_c is None else v_nx_c[start:end],
            "v_ny_c": None if v_ny_c is None else v_ny_c[start:end],
            "v_rem_d_c": None if v_rem_d_c is None else v_rem_d_c[start:end],
            "m_cap": m_cap,
        }
        if sloped_p_cap is not None:
            host_in = _pack_sloped_chunk_host(idx, bucket, ps_c, p_cap=sloped_p_cap, **pack_kwargs)
            with JAX_DEVICE_LOCK:
                mask_d = _eval_sloped_5shifts_kernel(*jax.device_put(host_in), p_cap=sloped_p_cap)
                mask = np.asarray(jax.device_get(mask_d))[:m]
        else:
            host_in = _pack_cvx_chunk_host(idx, bucket, ps_c, pv_cap=pv_cap, **pack_kwargs)
            with JAX_DEVICE_LOCK:
                mask_d = _eval_cvx_5shifts_kernel(*jax.device_put(host_in), pv_cap=pv_cap, is_prism=is_prism)
                mask = np.asarray(jax.device_get(mask_d))[:m]

        if np.any(mask & np.uint8(32)):
            mask = mask.copy()
            _recheck_borderline_f64(idx, bucket, ps_c, pc_c, cells=cells, mask=mask, is_prism=is_prism)

        p_any, o_any = np.nonzero(mask & np.uint8(31))
        if not len(p_any):
            continue
        m_bits = mask[p_any, o_any]
        if is_prism:
            _emit_prism_5shifts(idx, ps_c, pc_c, p_any=p_any, o_any=o_any, m_bits=m_bits, out=out)
        else:
            _emit_sloped_z_5shifts_f64(
                idx, bucket, ps_c, pc_c, cells=cells, p_any=p_any, o_any=o_any, m_bits=m_bits, out=out
            )
    return True
