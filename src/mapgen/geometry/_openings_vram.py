"""End-to-end VRAM-resident `openings_among` pipeline via JAX.

Keeps the entire per-part opening-interval pipeline — box & convex 5-shift evaluation, axis border
evaluation, axis & diagonal crack intersections, segmented `_merge_spans`, `_shared_spans`, and
`_empty_rows` gap complement with 64-bit column bitmasks — resident on device in fixed power-of-4
buffers with zero intermediate `Spans` host/device round-trips.

Design highlights for low cold-compile and high RTX 4090 throughput:
- Strictly 32-bit/8-bit device arithmetic (zero runtime `enable_x64`); 64-bit column masks are
  accumulated as `(uint32, uint32)` halves and combined into `uint64` once on host.
- Pair-chunk kernels (`boxes`, `cvx`, `borders`) perform zero sorting: they compact surviving hits
  directly into VRAM accumulators via `cumsum` + scatter, and spans are merged once via single-key
  `uint32` radix sort (`jnp.argsort`) with `jax.lax.cond` exact tie-break fallback.
- Minimal fixed compilation surface: 3 coupled `(cell_cap, span_cap, row_cap, pair_chunk)` rungs,
  2 convex plane layouts (`(24, 0)` prisms and `(24, 24)` sloped solids), dynamic border metadata,
  and 4 small reusable span-algebra JIT kernels.
- Any cell touching a borderline float32 plane/Z boundary (plus its 4-connected axis neighbors) is
  re-evaluated in exact float64 on host via `opening_rows_indexed` for bit-exact 0-diff parity.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

from mapgen.geometry._openings_fast import (
    _B_COL_AX,
    _B_COL_AY,
    _B_COL_BX,
    _B_COL_BY,
    _DIAG_D,
    _OPENING_CELL,
    SolidIndex,
    _build_grid_index,
    _collect_rect_pairs,
    _CvxBucket,
    _GridIndex,
    opening_rows_indexed,
)
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK

# Sentinel column id strictly larger than any valid column index (`< 2048 * 64 = 131072`).
_SENTINEL_COL: Final[int] = (1 << 30) - 1
_RADIX_SENTINEL_COL: Final[int] = 131072
_RADIX_SENTINEL_CELL: Final[int] = 2048
# Large finite sentinel replacing +inf for padded plane distances.
_PAD_PLANE_D: Final[float] = 1e30
# Conservative float32 margins for borderline detection (cells re-checked in exact float64).
_BORDERLINE_EPS: Final[float] = 2e-5
_Z_BORDERLINE_EPS: Final[float] = 5e-5
_SHALLOW_NZ_EPS: Final[float] = 0.01

# Coupled `(cell_cap, span_cap, row_cap, pair_chunk)` ladder (3 rungs total).
_PART_LADDER: Final[tuple[tuple[int, int, int, int], ...]] = (
    (64, 16384, 8192, 256),
    (512, 131072, 65536, 2048),
    (2048, 524288, 262144, 4096),
)
# Fixed padded plane-count cap for all GPU convex buckets (at most 2 layouts: prism `(24,0)` and sloped `(24,24)`).
_GPU_PLANE_CAP: Final[int] = 24

_SIDE_I32: Final[NDArray[np.int32]] = np.arange(_OPENING_CELL, dtype=np.int32)
_OFF_X_I32: Final[NDArray[np.int32]] = np.repeat(_SIDE_I32, _OPENING_CELL)
_OFF_Y_I32: Final[NDArray[np.int32]] = np.tile(_SIDE_I32, _OPENING_CELL)
_OFF_IDX_I32: Final[NDArray[np.int32]] = np.arange(64, dtype=np.int32)
_SIDE_F32: Final[NDArray[np.float32]] = np.arange(_OPENING_CELL, dtype=np.float32) - np.float32(3.5)
_REL_X_F32: Final[NDArray[np.float32]] = np.repeat(_SIDE_F32, _OPENING_CELL)
_REL_Y_F32: Final[NDArray[np.float32]] = np.tile(_SIDE_F32, _OPENING_CELL)

# Per-border geometry: `(shift_x, shift_y, eval_dx_i32, eval_dy_i32, rel_dx_f32, rel_dy_f32, inner_cols)`.
_BORDER_META: Final[
    tuple[
        tuple[
            float,
            float,
            NDArray[np.int32],
            NDArray[np.int32],
            NDArray[np.float32],
            NDArray[np.float32],
            NDArray[np.int32],
        ],
        ...,
    ]
] = (
    (
        1.0,
        0.0,
        np.full(8, -1, dtype=np.int32),
        _SIDE_I32,
        np.full(8, -4.5, dtype=np.float32),
        _SIDE_F32,
        _B_COL_AX.astype(np.int32),
    ),
    (
        -1.0,
        0.0,
        np.full(8, 8, dtype=np.int32),
        _SIDE_I32,
        np.full(8, 4.5, dtype=np.float32),
        _SIDE_F32,
        _B_COL_BX.astype(np.int32),
    ),
    (
        0.0,
        1.0,
        _SIDE_I32,
        np.full(8, -1, dtype=np.int32),
        _SIDE_F32,
        np.full(8, -4.5, dtype=np.float32),
        _B_COL_AY.astype(np.int32),
    ),
    (
        0.0,
        -1.0,
        _SIDE_I32,
        np.full(8, 8, dtype=np.int32),
        _SIDE_F32,
        np.full(8, 4.5, dtype=np.float32),
        _B_COL_BY.astype(np.int32),
    ),
)

_SIM_DEVICE_ENV: Final[str] = "MAPGEN_SIM_DEVICE"

type GpuSpans = tuple[jax.Array, jax.Array, jax.Array]
type GpuRawBuf = tuple[jax.Array, jax.Array, jax.Array, jax.Array]


def vram_openings_available() -> bool:
    """Return True when the end-to-end VRAM `openings_among` pipeline should run on GPU."""
    if os.environ.get(_SIM_DEVICE_ENV, "").strip().lower() == "cpu":
        return False
    if bool(jax.config.jax_disable_jit):
        return False
    try:
        return jax.devices()[0].platform != "cpu"
    except RuntimeError:
        return False


def _select_part_ladder(n_cells: int) -> tuple[int, int, int, int]:
    for entry in _PART_LADDER:
        if n_cells <= entry[0]:
            return entry
    return _PART_LADDER[-1]


def _split_f64(arr: NDArray[np.float64]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Split finite float64 array into double-float `(hi, lo)` float32 pair (~48-bit precision)."""
    safe = np.where(np.isfinite(arr), arr, _PAD_PLANE_D)
    hi = safe.astype(np.float32)
    lo = (safe - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


def _is_z_borderline_f64(z: NDArray[np.float64]) -> NDArray[np.bool_]:
    """True when `z` is inexact in float32 and close enough to a `1/32` grid point to risk rounding drift."""
    inexact = z != z.astype(np.float32).astype(np.float64)
    near_step = np.abs(z * 32.0 - np.round(z * 32.0)) <= _BORDERLINE_EPS
    return np.asarray(inexact & near_step, dtype=np.bool_)


@dataclass(frozen=True)
class _GpuBoxTable:
    """Device-resident SoA table of axis-aligned box solids (plus 1 dummy padding entry at the end)."""

    count: int
    solid_to_box: NDArray[np.int32]
    gx0: jax.Array
    gx1: jax.Array
    gy0: jax.Array
    gy1: jax.Array
    px0: jax.Array
    px1: jax.Array
    nx0: jax.Array
    nx1: jax.Array
    py0: jax.Array
    py1: jax.Array
    ny0: jax.Array
    ny1: jax.Array
    lo_z: jax.Array
    hi_z: jax.Array
    z_inexact: jax.Array


@dataclass(frozen=True)
class _GpuCvxBucket:
    """Device-resident SoA plane table for one plane-count bucket of convex solids (plus 1 dummy row)."""

    is_sloped: bool
    lx_hi: jax.Array
    lx_lo: jax.Array
    hx_hi: jax.Array
    hx_lo: jax.Array
    ly_hi: jax.Array
    ly_lo: jax.Array
    hy_hi: jax.Array
    hy_lo: jax.Array
    lo_z: jax.Array
    hi_z: jax.Array
    z_inexact: jax.Array
    v_nx_hi: jax.Array
    v_nx_lo: jax.Array
    v_ny_hi: jax.Array
    v_ny_lo: jax.Array
    v_d_hi: jax.Array
    v_d_lo: jax.Array
    u_nx_hi: jax.Array
    u_nx_lo: jax.Array
    u_ny_hi: jax.Array
    u_ny_lo: jax.Array
    u_d_hi: jax.Array
    u_d_lo: jax.Array
    u_nz: jax.Array
    d_nx_hi: jax.Array
    d_nx_lo: jax.Array
    d_ny_hi: jax.Array
    d_ny_lo: jax.Array
    d_d_hi: jax.Array
    d_d_lo: jax.Array
    d_nz: jax.Array


class GpuSolidIndex:
    """Device-resident upload of a `SolidIndex` (boxes + plane-bucketed convex solids) kept in VRAM."""

    def __init__(self, idx: SolidIndex) -> None:
        self.cpu_idx = idx
        self.boxes = _upload_boxes(idx)
        self.buckets: tuple[_GpuCvxBucket | None, ...] = tuple(
            _upload_cvx_bucket(idx, bi, bucket) if bucket is not None else None for bi, bucket in enumerate(idx.buckets)
        )


def _upload_boxes(idx: SolidIndex) -> _GpuBoxTable:
    box_sids = np.flatnonzero(idx.is_box)
    n = len(box_sids)
    solid_to_box = np.full(idx.count, -1, dtype=np.int32)
    solid_to_box[box_sids] = np.arange(n, dtype=np.int32)

    def _pad_i32(vals: NDArray[np.int32], fill: int) -> NDArray[np.int32]:
        out = np.empty(n + 1, dtype=np.int32)
        if n:
            out[:n] = vals
        out[n] = fill
        return out

    lx = idx.lo_x[box_sids] if n else np.zeros(0, np.float64)
    hx = idx.hi_x[box_sids] if n else np.zeros(0, np.float64)
    ly = idx.lo_y[box_sids] if n else np.zeros(0, np.float64)
    hy = idx.hi_y[box_sids] if n else np.zeros(0, np.float64)

    gx0 = _pad_i32(np.ceil(lx - 0.5).astype(np.int32), 1)
    gx1 = _pad_i32(np.floor(hx - 0.5).astype(np.int32), -1)
    gy0 = _pad_i32(np.ceil(ly - 0.5).astype(np.int32), 1)
    gy1 = _pad_i32(np.floor(hy - 0.5).astype(np.int32), -1)
    px0 = _pad_i32(np.ceil(lx + (_DIAG_D - 0.5)).astype(np.int32), 1)
    px1 = _pad_i32(np.floor(hx + (_DIAG_D - 0.5)).astype(np.int32), -1)
    nx0 = _pad_i32(np.ceil(lx - (_DIAG_D + 0.5)).astype(np.int32), 1)
    nx1 = _pad_i32(np.floor(hx - (_DIAG_D + 0.5)).astype(np.int32), -1)
    py0 = _pad_i32(np.ceil(ly + (_DIAG_D - 0.5)).astype(np.int32), 1)
    py1 = _pad_i32(np.floor(hy + (_DIAG_D - 0.5)).astype(np.int32), -1)
    ny0 = _pad_i32(np.ceil(ly - (_DIAG_D + 0.5)).astype(np.int32), 1)
    ny1 = _pad_i32(np.floor(hy - (_DIAG_D + 0.5)).astype(np.int32), -1)

    lo_z = np.zeros(n + 1, dtype=np.float32)
    hi_z = np.zeros(n + 1, dtype=np.float32)
    z_inexact = np.zeros(n + 1, dtype=np.bool_)
    if n:
        lo_z[:n] = idx.lo_z[box_sids].astype(np.float32)
        hi_z[:n] = idx.hi_z[box_sids].astype(np.float32)
        z_inexact[:n] = _is_z_borderline_f64(idx.lo_z[box_sids]) | _is_z_borderline_f64(idx.hi_z[box_sids])

    with JAX_DEVICE_LOCK:
        dev = jax.device_put((gx0, gx1, gy0, gy1, px0, px1, nx0, nx1, py0, py1, ny0, ny1, lo_z, hi_z, z_inexact))
    return _GpuBoxTable(n, solid_to_box, *dev)


def _upload_cvx_bucket(idx: SolidIndex, bi: int, bucket: _CvxBucket) -> _GpuCvxBucket | None:
    if bucket.pv > _GPU_PLANE_CAP or bucket.pu > _GPU_PLANE_CAP or bucket.pd > _GPU_PLANE_CAP:
        return None
    is_sloped = bucket.pu > 0 or bucket.pd > 0
    ps_cap = _GPU_PLANE_CAP if is_sloped else 0
    sids = np.flatnonzero(idx.bucket_id == bi)
    m = len(sids)
    sids = sids[np.argsort(idx.bucket_pos[sids])]

    def _pad1_f64(vals: NDArray[np.float64], fill: float) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        arr = np.empty(m + 1, dtype=np.float64)
        arr[:m] = vals
        arr[m] = fill
        return _split_f64(arr)

    lx_hi, lx_lo = _pad1_f64(idx.lo_x[sids], 1e9)
    hx_hi, hx_lo = _pad1_f64(idx.hi_x[sids], -1e9)
    ly_hi, ly_lo = _pad1_f64(idx.lo_y[sids], 1e9)
    hy_hi, hy_lo = _pad1_f64(idx.hi_y[sids], -1e9)

    lo_z = np.zeros(m + 1, dtype=np.float32)
    hi_z = np.zeros(m + 1, dtype=np.float32)
    z_inexact = np.zeros(m + 1, dtype=np.bool_)
    lo_z[:m] = idx.eff_lo_z[sids].astype(np.float32)
    hi_z[:m] = idx.eff_hi_z[sids].astype(np.float32)
    z_inexact[:m] = _is_z_borderline_f64(idx.eff_lo_z[sids]) | _is_z_borderline_f64(idx.eff_hi_z[sids])

    def _pad2_f64(
        vals: NDArray[np.float64], cols: int, cap: int, fill: float
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        if cap == 0:
            z = np.zeros((m + 1, 0), dtype=np.float32)
            return z, z
        arr = np.full((m + 1, cap), fill, dtype=np.float64)
        if cols > 0:
            arr[:m, :cols] = vals
        return _split_f64(arr)

    v_nx_hi, v_nx_lo = _pad2_f64(bucket.v_nx, bucket.pv, _GPU_PLANE_CAP, 0.0)
    v_ny_hi, v_ny_lo = _pad2_f64(bucket.v_ny, bucket.pv, _GPU_PLANE_CAP, 0.0)
    v_d_hi, v_d_lo = _pad2_f64(bucket.v_d, bucket.pv, _GPU_PLANE_CAP, _PAD_PLANE_D)

    u_nx_hi, u_nx_lo = _pad2_f64(bucket.u_nx, bucket.pu, ps_cap, 0.0)
    u_ny_hi, u_ny_lo = _pad2_f64(bucket.u_ny, bucket.pu, ps_cap, 0.0)
    u_d_hi, u_d_lo = _pad2_f64(bucket.u_d, bucket.pu, ps_cap, _PAD_PLANE_D)
    u_nz = np.ones((m + 1, ps_cap), dtype=np.float32)
    if bucket.pu > 0:
        u_nz[:m, : bucket.pu] = bucket.u_nz.astype(np.float32)

    d_nx_hi, d_nx_lo = _pad2_f64(bucket.d_nx, bucket.pd, ps_cap, 0.0)
    d_ny_hi, d_ny_lo = _pad2_f64(bucket.d_ny, bucket.pd, ps_cap, 0.0)
    d_d_hi, d_d_lo = _pad2_f64(bucket.d_d, bucket.pd, ps_cap, _PAD_PLANE_D)
    d_nz = np.full((m + 1, ps_cap), -1.0, dtype=np.float32)
    if bucket.pd > 0:
        d_nz[:m, : bucket.pd] = bucket.d_nz.astype(np.float32)

    with JAX_DEVICE_LOCK:
        dev = jax.device_put(
            (
                lx_hi,
                lx_lo,
                hx_hi,
                hx_lo,
                ly_hi,
                ly_lo,
                hy_hi,
                hy_lo,
                lo_z,
                hi_z,
                z_inexact,
                v_nx_hi,
                v_nx_lo,
                v_ny_hi,
                v_ny_lo,
                v_d_hi,
                v_d_lo,
                u_nx_hi,
                u_nx_lo,
                u_ny_hi,
                u_ny_lo,
                u_d_hi,
                u_d_lo,
                u_nz,
                d_nx_hi,
                d_nx_lo,
                d_ny_hi,
                d_ny_lo,
                d_d_hi,
                d_d_lo,
                d_nz,
            )
        )
    return _GpuCvxBucket(is_sloped, *dev)


# ---------------------------------------------------------------------------
# Pure-JAX 32-bit double-float & span-algebra primitives
# ---------------------------------------------------------------------------


def _two_sum_f32(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Knuth error-free sum `a + b = s + e` in float32."""
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod_f32(a: jax.Array, b: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Veltkamp/Dekker error-free product `a * b = p + e` in float32."""
    p = a * b
    c = jnp.float32(4097.0)
    ca = c * a
    ah = ca - (ca - a)
    al = a - ah
    cb = c * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _recenter_plane_d(
    mx: jax.Array,
    my: jax.Array,
    *,
    nx_hi: jax.Array,
    nx_lo: jax.Array,
    ny_hi: jax.Array,
    ny_lo: jax.Array,
    d_hi: jax.Array,
    d_lo: jax.Array,
) -> jax.Array:
    """Compute `d - (mx * nx + my * ny)` with ~48-bit precision using double-float arithmetic."""
    px_hi, px_lo = _two_prod_f32(mx, nx_hi)
    px_lo = px_lo + mx * nx_lo
    py_hi, py_lo = _two_prod_f32(my, ny_hi)
    py_lo = py_lo + my * ny_lo
    dot_hi, dot_lo = _two_sum_f32(px_hi, py_hi)
    dot_lo = dot_lo + px_lo + py_lo
    rem_hi, rem_lo = _two_sum_f32(d_hi, -dot_hi)
    return rem_hi + (rem_lo + d_lo - dot_lo)


def _recenter_scalar(val_hi: jax.Array, val_lo: jax.Array, origin: jax.Array) -> jax.Array:
    """Compute `val - origin` with ~48-bit precision where `origin` is exact float32."""
    s, e = _two_sum_f32(val_hi, -origin)
    return s + (e + val_lo)


def _f32_order_bits_jax(x: jax.Array) -> jax.Array:
    """Order-preserving unsigned 32-bit sort key for IEEE-754 float32 (canonicalizing `-0.0` to `+0.0`)."""
    xc = jnp.where(x == jnp.float32(0.0), jnp.float32(0.0), x)
    bits = jax.lax.bitcast_convert_type(xc, jnp.uint32)
    sign = bits >> jnp.uint32(31)
    return jnp.where(sign != jnp.uint32(0), ~bits, bits ^ jnp.uint32(0x80000000))


def _empty_gpu_spans(span_cap: int) -> GpuSpans:
    return (
        jnp.full((span_cap,), _SENTINEL_COL, dtype=jnp.int32),
        jnp.zeros((span_cap,), dtype=jnp.float32),
        jnp.zeros((span_cap,), dtype=jnp.float32),
    )


def _empty_raw_buf(cap: int) -> GpuRawBuf:
    c, lo, hi = _empty_gpu_spans(cap)
    return c, lo, hi, jnp.int32(0)


def _append_compact(
    buf: GpuRawBuf,
    c_new: jax.Array,
    lo_new: jax.Array,
    hi_new: jax.Array,
    valid: jax.Array,
) -> tuple[GpuRawBuf, jax.Array]:
    """Append valid hits to a VRAM raw span buffer via `cumsum` + scatter (zero sorting)."""
    b_col, b_lo, b_hi, count = buf
    cap = int(b_col.shape[0])
    local_dst = jnp.cumsum(valid, dtype=jnp.int32) - jnp.int32(1)
    n_add = local_dst[-1] + jnp.int32(1)
    new_count = count + n_add
    overflow = new_count > jnp.int32(cap)
    dst = jnp.where(valid, count + local_dst, jnp.int32(cap))
    b_col = b_col.at[dst].set(c_new, mode="drop")
    b_lo = b_lo.at[dst].set(lo_new, mode="drop")
    b_hi = b_hi.at[dst].set(hi_new, mode="drop")
    return (b_col, b_lo, b_hi, new_count), overflow


def _seg_max_combine(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
    col_a, hi_a = a
    col_b, hi_b = b
    return col_b, jnp.where(col_a == col_b, jnp.maximum(hi_a, hi_b), hi_b)


def _seg_or_combine(
    a: tuple[jax.Array, jax.Array, jax.Array], b: tuple[jax.Array, jax.Array, jax.Array]
) -> tuple[jax.Array, jax.Array, jax.Array]:
    ga, la, ha = a
    gb, lb, hb = b
    same = ga == gb
    return gb, jnp.where(same, la | lb, lb), jnp.where(same, ha | hb, hb)


def _sort_col_lo_radix(col: jax.Array, lo: jax.Array, hi: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Single-key `uint32` CUB radix sort on `(col, lo)` with `jax.lax.cond` exact tie-break fallback."""
    lo_ord = _f32_order_bits_jax(lo)
    col_u = jnp.where(col < jnp.int32(_SENTINEL_COL), col, jnp.int32(_RADIX_SENTINEL_COL)).astype(jnp.uint32)
    key32 = (col_u << jnp.uint32(14)) | (lo_ord >> jnp.uint32(18))
    order = jnp.argsort(key32)
    col_s, lo_s, hi_s = col[order], lo[order], hi[order]
    key_s = key32[order]
    misordered = jnp.any((key_s[1:] == key_s[:-1]) & (col_s[1:] < jnp.int32(_SENTINEL_COL)) & (lo_s[1:] < lo_s[:-1]))

    def _exact_sort(args: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        c, lo_a, hi_a = args
        o = jnp.lexsort((_f32_order_bits_jax(lo_a), c))
        return c[o], lo_a[o], hi_a[o]

    return jax.lax.cond(misordered, _exact_sort, lambda x: x, (col_s, lo_s, hi_s))


def _sort_cell_lohi_radix(
    cell: jax.Array, inner: jax.Array, lo: jax.Array, hi: jax.Array
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Single-key `uint32` CUB radix sort on `(cell, lo, hi)` with `jax.lax.cond` exact tie-break fallback."""
    lo_ord = _f32_order_bits_jax(lo)
    hi_ord = _f32_order_bits_jax(hi)
    cell_u = jnp.where(cell < jnp.int32(_SENTINEL_COL), cell, jnp.int32(_RADIX_SENTINEL_CELL)).astype(jnp.uint32)
    key32 = (cell_u << jnp.uint32(20)) | ((lo_ord >> jnp.uint32(22)) << jnp.uint32(10)) | (hi_ord >> jnp.uint32(22))
    order = jnp.argsort(key32)
    c_s, in_s, lo_s, hi_s = cell[order], inner[order], lo[order], hi[order]
    same_c = (c_s[1:] == c_s[:-1]) & (c_s[1:] < jnp.int32(_SENTINEL_COL))
    misordered = jnp.any(same_c & ((lo_s[1:] < lo_s[:-1]) | ((lo_s[1:] == lo_s[:-1]) & (hi_s[1:] < hi_s[:-1]))))

    def _exact_sort(
        args: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        c, inn, lo_a, hi_a = args
        o = jnp.lexsort((_f32_order_bits_jax(hi_a), _f32_order_bits_jax(lo_a), c))
        return c[o], inn[o], lo_a[o], hi_a[o]

    return jax.lax.cond(misordered, _exact_sort, lambda x: x, (c_s, in_s, lo_s, hi_s))


def _merge_spans_into(
    col: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    *,
    out_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, jax.Array, jax.Array]:
    """Sort and merge overlapping/touching spans on device into a fixed `out_cap` `GpuSpans` buffer."""
    col_s, lo_s, hi_s = _sort_col_lo_radix(col, lo, hi)

    valid = col_s < jnp.int32(_SENTINEL_COL)
    _, running_hi = jax.lax.associative_scan(_seg_max_combine, (col_s, hi_s))

    same_prev = jnp.concatenate([jnp.array([False]), col_s[1:] == col_s[:-1]])
    prev_hi = jnp.concatenate([jnp.array([-jnp.inf], dtype=jnp.float32), running_hi[:-1]])
    is_start = valid & ((~same_prev) | (lo_s > prev_hi))

    next_break = jnp.concatenate([is_start[1:] | (~valid[1:]), jnp.array([True])])
    is_end = valid & next_break

    z_border = valid & same_prev & (lo_s != prev_hi) & (jnp.abs(lo_s - prev_hi) <= jnp.float32(_BORDERLINE_EPS))
    b_cells = jnp.zeros((cell_cap,), dtype=jnp.bool_)
    b_cells = b_cells.at[jnp.where(z_border, col_s >> jnp.int32(6), jnp.int32(cell_cap))].set(True, mode="drop")

    dst_start = jnp.cumsum(is_start, dtype=jnp.int32) - jnp.int32(1)
    dst_end = jnp.cumsum(is_end, dtype=jnp.int32) - jnp.int32(1)
    n_merged = dst_start[-1] + jnp.int32(1)
    overflow = n_merged > jnp.int32(out_cap)

    idx_s = jnp.where(is_start, dst_start, jnp.int32(out_cap))
    idx_e = jnp.where(is_end, dst_end, jnp.int32(out_cap))
    out_col = jnp.full((out_cap,), _SENTINEL_COL, dtype=jnp.int32).at[idx_s].set(col_s, mode="drop")
    out_lo = jnp.zeros((out_cap,), dtype=jnp.float32).at[idx_s].set(lo_s, mode="drop")
    out_hi = jnp.zeros((out_cap,), dtype=jnp.float32).at[idx_e].set(running_hi, mode="drop")
    return (out_col, out_lo, out_hi), overflow, b_cells


def _merge_two_spans(
    a: GpuSpans,
    b: GpuSpans,
    *,
    out_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, jax.Array, jax.Array]:
    return _merge_spans_into(
        jnp.concatenate([a[0], b[0]]),
        jnp.concatenate([a[1], b[1]]),
        jnp.concatenate([a[2], b[2]]),
        out_cap=out_cap,
        cell_cap=cell_cap,
    )


def _compact_spans_into(
    col: jax.Array,
    lo: jax.Array,
    hi: jax.Array,
    *,
    out_cap: int,
) -> tuple[GpuSpans, jax.Array]:
    """Compact valid (`col < _SENTINEL_COL`) spans into a dense prefix of length `out_cap`."""
    valid = col < jnp.int32(_SENTINEL_COL)
    dst = jnp.cumsum(valid, dtype=jnp.int32) - jnp.int32(1)
    n_valid = dst[-1] + jnp.int32(1)
    overflow = n_valid > jnp.int32(out_cap)
    idx = jnp.where(valid, dst, jnp.int32(out_cap))
    out_col = jnp.full((out_cap,), _SENTINEL_COL, dtype=jnp.int32).at[idx].set(col, mode="drop")
    out_lo = jnp.zeros((out_cap,), dtype=jnp.float32).at[idx].set(lo, mode="drop")
    out_hi = jnp.zeros((out_cap,), dtype=jnp.float32).at[idx].set(hi, mode="drop")
    return (out_col, out_lo, out_hi), overflow


def _search_last_le_or_lt(
    b_col: jax.Array,
    b_lo: jax.Array,
    q_col: jax.Array,
    q_lo: jax.Array,
    *,
    inclusive: bool,
) -> jax.Array:
    """Return index of last element in sorted `(b_col, b_lo)` with `(b_col, b_lo) <= (or <) (q_col, q_lo)`, or -1."""
    n = int(b_col.shape[0])
    lo = jnp.zeros(q_col.shape, dtype=jnp.int32)
    hi = jnp.full(q_col.shape, n, dtype=jnp.int32)
    steps = n.bit_length()

    def _body(_: int, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        l_idx, h_idx = state
        mid = (l_idx + h_idx) >> jnp.int32(1)
        mc = b_col[mid]
        ml = b_lo[mid]
        cond_lo = (ml <= q_lo) if inclusive else (ml < q_lo)
        pred = (mc < q_col) | ((mc == q_col) & cond_lo)
        return jnp.where(pred, mid + jnp.int32(1), l_idx), jnp.where(pred, h_idx, mid)

    lo, _ = jax.lax.fori_loop(0, steps, _body, (lo, hi))
    return lo - jnp.int32(1)


def _drop_covered_gpu(spans: GpuSpans, cover: GpuSpans) -> GpuSpans:
    """Mark spans wholly contained in a merged, sorted `cover` interval as `_SENTINEL_COL`."""
    col, lo, hi = spans
    c_col, c_lo, c_hi = cover
    k = _search_last_le_or_lt(c_col, c_lo, col, lo, inclusive=True)
    k_safe = jnp.maximum(k, jnp.int32(0))
    covered = (
        (k >= jnp.int32(0))
        & (col < jnp.int32(_SENTINEL_COL))
        & (c_col[k_safe] == col)
        & (c_lo[k_safe] <= lo)
        & (c_hi[k_safe] >= hi)
    )
    return jnp.where(covered, jnp.int32(_SENTINEL_COL), col), lo, hi


def _shared_spans_gpu(
    a: GpuSpans,
    b: GpuSpans,
    *,
    out_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, jax.Array, jax.Array]:
    """Exact intersection of two merged, sorted, disjoint `GpuSpans` in O((S_a + S_b) log S)."""
    a_col, a_lo, a_hi = a
    b_col, b_lo, b_hi = b

    kb = _search_last_le_or_lt(b_col, b_lo, a_col, a_lo, inclusive=True)
    kb_s = jnp.maximum(kb, jnp.int32(0))
    top_a = jnp.minimum(a_hi, b_hi[kb_s])
    same_a = (kb >= jnp.int32(0)) & (a_col < jnp.int32(_SENTINEL_COL)) & (b_col[kb_s] == a_col)
    ok_a = same_a & (top_a > a_lo)
    zb_a = same_a & (top_a != a_lo) & (jnp.abs(top_a - a_lo) <= jnp.float32(_BORDERLINE_EPS))

    ka = _search_last_le_or_lt(a_col, a_lo, b_col, b_lo, inclusive=False)
    ka_s = jnp.maximum(ka, jnp.int32(0))
    top_b = jnp.minimum(b_hi, a_hi[ka_s])
    same_b = (ka >= jnp.int32(0)) & (b_col < jnp.int32(_SENTINEL_COL)) & (a_col[ka_s] == b_col)
    ok_b = same_b & (top_b > b_lo)
    zb_b = same_b & (top_b != b_lo) & (jnp.abs(top_b - b_lo) <= jnp.float32(_BORDERLINE_EPS))

    b_cells = jnp.zeros((cell_cap,), dtype=jnp.bool_)
    b_cells = b_cells.at[jnp.where(zb_a, a_col >> jnp.int32(6), jnp.int32(cell_cap))].set(True, mode="drop")
    b_cells = b_cells.at[jnp.where(zb_b, b_col >> jnp.int32(6), jnp.int32(cell_cap))].set(True, mode="drop")

    c_col = jnp.concatenate(
        [
            jnp.where(ok_a, a_col, jnp.int32(_SENTINEL_COL)),
            jnp.where(ok_b, b_col, jnp.int32(_SENTINEL_COL)),
        ]
    )
    compacted, overflow = _compact_spans_into(
        c_col, jnp.concatenate([a_lo, b_lo]), jnp.concatenate([top_a, top_b]), out_cap=out_cap
    )
    return compacted, overflow, b_cells


def _remap_spans_gpu(spans: GpuSpans, nbr_cells: jax.Array, *, axis: jax.Array, pos: bool) -> GpuSpans:
    """Remap column indices of `spans` to their +1/-1 axis neighbor column (or `_SENTINEL_COL` if outside)."""
    col, lo, hi = spans
    valid = col < jnp.int32(_SENTINEL_COL)
    cell = jnp.where(valid, col >> jnp.int32(6), jnp.int32(0))
    inner = col & jnp.int32(63)
    a = inner >> jnp.int32(3)
    b = inner & jnp.int32(7)
    nbr = nbr_cells[cell]
    if pos:
        dst_x = jnp.where(
            a < jnp.int32(7),
            col + jnp.int32(8),
            jnp.where(nbr >= jnp.int32(0), (nbr << jnp.int32(6)) + b, jnp.int32(_SENTINEL_COL)),
        )
        dst_y = jnp.where(
            b < jnp.int32(7),
            col + jnp.int32(1),
            jnp.where(nbr >= jnp.int32(0), (nbr << jnp.int32(6)) + (a << jnp.int32(3)), jnp.int32(_SENTINEL_COL)),
        )
    else:
        dst_x = jnp.where(
            a > jnp.int32(0),
            col - jnp.int32(8),
            jnp.where(nbr >= jnp.int32(0), (nbr << jnp.int32(6)) + jnp.int32(56) + b, jnp.int32(_SENTINEL_COL)),
        )
        dst_y = jnp.where(
            b > jnp.int32(0),
            col - jnp.int32(1),
            jnp.where(
                nbr >= jnp.int32(0),
                (nbr << jnp.int32(6)) + (a << jnp.int32(3)) + jnp.int32(7),
                jnp.int32(_SENTINEL_COL),
            ),
        )
    dst = jnp.where(axis == jnp.int32(0), dst_x, dst_y)
    return jnp.where(valid, dst, jnp.int32(_SENTINEL_COL)), lo, hi


def _collect_gaps_gpu(spans: GpuSpans, n_cells: jax.Array, *, cell_cap: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Emit raw `(gap_col, raw_lo, raw_hi)` intervals (bottom, middle, top, and bare columns) on device."""
    col, lo, hi = spans
    n_cols_cap = cell_cap * 64
    n_cols_real = n_cells * jnp.int32(64)

    valid = col < jnp.int32(_SENTINEL_COL)
    same_prev = jnp.concatenate([jnp.array([False]), col[1:] == col[:-1]])
    is_start = valid & (~same_prev)
    next_break = jnp.concatenate([is_start[1:] | (~valid[1:]), jnp.array([True])])
    is_end = valid & next_break

    prev_hi = jnp.concatenate([jnp.array([-jnp.inf], dtype=jnp.float32), hi[:-1]])
    g1_lo = jnp.where(is_start, jnp.float32(-jnp.inf), prev_hi)
    g2_col = jnp.where(is_end, col, jnp.int32(_SENTINEL_COL))
    g2_hi = jnp.full_like(hi, jnp.float32(jnp.inf))

    has_span = jnp.zeros((n_cols_cap,), dtype=jnp.bool_)
    has_span = has_span.at[jnp.where(valid, col, jnp.int32(n_cols_cap))].set(True, mode="drop")
    all_cols = jnp.arange(n_cols_cap, dtype=jnp.int32)
    is_bare = (all_cols < n_cols_real) & (~has_span)
    g3_col = jnp.where(is_bare, all_cols, jnp.int32(_SENTINEL_COL))
    g3_lo = jnp.full((n_cols_cap,), jnp.float32(-jnp.inf), dtype=jnp.float32)
    g3_hi = jnp.full((n_cols_cap,), jnp.float32(jnp.inf), dtype=jnp.float32)

    return (
        jnp.concatenate([col, g2_col, g3_col]),
        jnp.concatenate([g1_lo, hi, g3_lo]),
        jnp.concatenate([lo, g2_hi, g3_hi]),
    )


def _empty_rows_gpu(
    spans: GpuSpans,
    n_cells: jax.Array,
    *,
    cell_cap: int,
    row_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute compacted `(cell, low, high, mask_lo, mask_hi, n_rows, overflow, z_border)` from merged `GpuSpans`."""
    gap_col, raw_lo, raw_hi = _collect_gaps_gpu(spans, n_cells, cell_cap=cell_cap)

    gap_lo = jnp.ceil(raw_lo * jnp.float32(32.0)) * jnp.float32(0.03125)
    gap_hi = jnp.floor(raw_hi * jnp.float32(32.0)) * jnp.float32(0.03125)
    gap_lo = jnp.where(gap_lo == jnp.float32(0.0), jnp.float32(0.0), gap_lo)
    gap_hi = jnp.where(gap_hi == jnp.float32(0.0), jnp.float32(0.0), gap_hi)

    raw_diff = raw_hi - raw_lo
    z_border = (
        (gap_col < jnp.int32(_SENTINEL_COL))
        & jnp.isfinite(raw_diff)
        & (raw_diff != jnp.float32(1.0))
        & (jnp.abs(raw_diff - jnp.float32(1.0)) <= jnp.float32(_Z_BORDERLINE_EPS))
    )
    b_cells = jnp.zeros((cell_cap,), dtype=jnp.bool_)
    b_cells = b_cells.at[jnp.where(z_border, gap_col >> jnp.int32(6), jnp.int32(cell_cap))].set(True, mode="drop")

    keep = (gap_col < jnp.int32(_SENTINEL_COL)) & ((gap_hi - gap_lo) >= jnp.float32(1.0))
    cell = jnp.where(keep, gap_col >> jnp.int32(6), jnp.int32(_SENTINEL_COL))
    inner = jnp.where(keep, gap_col & jnp.int32(63), jnp.int32(0))

    cell_s, inner_s, lo_s, hi_s = _sort_cell_lohi_radix(cell, inner, gap_lo, gap_hi)

    valid_s = cell_s < jnp.int32(_SENTINEL_COL)
    same_grp = jnp.concatenate(
        [
            jnp.array([False]),
            (cell_s[1:] == cell_s[:-1]) & (lo_s[1:] == lo_s[:-1]) & (hi_s[1:] == hi_s[:-1]),
        ]
    )
    is_new = (~same_grp) | (~valid_s)
    grp_id = jnp.cumsum(is_new, dtype=jnp.int32)

    u_in = inner_s.astype(jnp.uint32)
    bit_lo = jnp.where(valid_s & (inner_s < jnp.int32(32)), jnp.uint32(1) << u_in, jnp.uint32(0))
    bit_hi = jnp.where(
        valid_s & (inner_s >= jnp.int32(32)),
        jnp.uint32(1) << (u_in - jnp.uint32(32)),
        jnp.uint32(0),
    )
    _, scan_lo, scan_hi = jax.lax.associative_scan(_seg_or_combine, (grp_id, bit_lo, bit_hi))

    next_new = jnp.concatenate([is_new[1:], jnp.array([True])])
    is_grp_end = valid_s & next_new

    dst = jnp.cumsum(is_grp_end, dtype=jnp.int32) - jnp.int32(1)
    n_rows = dst[-1] + jnp.int32(1)
    overflow = n_rows > jnp.int32(row_cap)

    idx = jnp.where(is_grp_end, dst, jnp.int32(row_cap))
    out_cell = jnp.zeros((row_cap,), dtype=jnp.int32).at[idx].set(cell_s, mode="drop")
    out_lo = jnp.zeros((row_cap,), dtype=jnp.float32).at[idx].set(lo_s, mode="drop")
    out_hi = jnp.zeros((row_cap,), dtype=jnp.float32).at[idx].set(hi_s, mode="drop")
    out_mlo = jnp.zeros((row_cap,), dtype=jnp.uint32).at[idx].set(scan_lo, mode="drop")
    out_mhi = jnp.zeros((row_cap,), dtype=jnp.uint32).at[idx].set(scan_hi, mode="drop")
    return out_cell, out_lo, out_hi, out_mlo, out_mhi, n_rows, overflow, b_cells


# ---------------------------------------------------------------------------
# Top-level JIT-compiled VRAM kernels (small, reusable, zero nested jax.jit)
# ---------------------------------------------------------------------------


@functools.partial(jax.jit, static_argnames=("cell_cap",))
def _eval_boxes_5shifts_vram_kernel(  # noqa: PLR0917
    ps: jax.Array,
    pc: jax.Array,
    valid_pair: jax.Array,
    cells_x: jax.Array,
    cells_y: jax.Array,
    gx0: jax.Array,
    gx1: jax.Array,
    gy0: jax.Array,
    gy1: jax.Array,
    px0: jax.Array,
    px1: jax.Array,
    nx0: jax.Array,
    nx1: jax.Array,
    py0: jax.Array,
    py1: jax.Array,
    ny0: jax.Array,
    ny1: jax.Array,
    lo_z: jax.Array,
    hi_z: jax.Array,
    z_inexact: jax.Array,
    buf_s0: GpuRawBuf,
    buf_s1: GpuRawBuf,
    buf_s2: GpuRawBuf,
    buf_s3: GpuRawBuf,
    buf_s4: GpuRawBuf,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    cell_cap: int,
) -> tuple[GpuRawBuf, GpuRawBuf, GpuRawBuf, GpuRawBuf, GpuRawBuf, jax.Array, jax.Array]:
    """Evaluate `(box, cell)` pairs across all 5 shifts and compact hits into VRAM raw buffers (zero sorting)."""
    cx0 = cells_x[pc] << jnp.int32(3)
    cy0 = cells_y[pc] << jnp.int32(3)
    ax = cx0[:, None] + jnp.asarray(_OFF_X_I32)[None, :]
    ay = cy0[:, None] + jnp.asarray(_OFF_Y_I32)[None, :]
    cols = ((pc[:, None] << jnp.int32(6)) + jnp.asarray(_OFF_IDX_I32)[None, :]).reshape(-1)
    lz = jnp.broadcast_to(lo_z[ps, None], ax.shape).reshape(-1)
    hz = jnp.broadcast_to(hi_z[ps, None], ax.shape).reshape(-1)

    vp = valid_pair[:, None]
    ok0 = vp & (ax >= gx0[ps, None]) & (ax <= gx1[ps, None]) & (ay >= gy0[ps, None]) & (ay <= gy1[ps, None])
    not0 = vp & (~ok0)
    ok1 = not0 & (ax >= px0[ps, None]) & (ax <= px1[ps, None]) & (ay >= py0[ps, None]) & (ay <= py1[ps, None])
    ok2 = not0 & (ax >= nx0[ps, None]) & (ax <= nx1[ps, None]) & (ay >= ny0[ps, None]) & (ay <= ny1[ps, None])
    ok3 = not0 & (ax >= px0[ps, None]) & (ax <= px1[ps, None]) & (ay >= ny0[ps, None]) & (ay <= ny1[ps, None])
    ok4 = not0 & (ax >= nx0[ps, None]) & (ax <= nx1[ps, None]) & (ay >= py0[ps, None]) & (ay <= py1[ps, None])

    hit_any = jnp.any(ok0 | ok1 | ok2 | ok3 | ok4, axis=1) & z_inexact[ps]
    borderline = borderline.at[jnp.where(hit_any, pc, jnp.int32(cell_cap))].set(True, mode="drop")

    out_bufs: list[GpuRawBuf] = []
    for buf, ok in zip((buf_s0, buf_s1, buf_s2, buf_s3, buf_s4), (ok0, ok1, ok2, ok3, ok4), strict=True):
        nb, ov = _append_compact(buf, cols, lz, hz, ok.reshape(-1))
        out_bufs.append(nb)
        overflow = overflow | ov
    return out_bufs[0], out_bufs[1], out_bufs[2], out_bufs[3], out_bufs[4], borderline, overflow


def _eval_sloped_z_vram(
    s_i: int,
    *,
    sx: jax.Array,
    sy: jax.Array,
    emit_s: jax.Array,
    base_lo: jax.Array,
    base_hi: jax.Array,
    u_planes: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    d_planes: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    shallow_z: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate sloped top/bottom Z bounds and per-pair Z borderline flags for one shift."""
    unx, uny, unz, u_rem_d, u_dot = u_planes
    dnx, dny, dnz, d_rem_d, d_dot = d_planes
    u_sd = u_rem_d + (unx * sx + uny * sy) if s_i > 0 else u_rem_d
    ct = jnp.min((u_sd[:, None, :] - u_dot) / unz[:, None, :], axis=2)
    top_s = jnp.minimum(base_hi, ct)
    d_sd = d_rem_d + (dnx * sx + dny * sy) if s_i > 0 else d_rem_d
    cb = jnp.max((d_sd[:, None, :] - d_dot) / dnz[:, None, :], axis=2)
    bot_s = jnp.maximum(base_lo, cb)
    full_s = emit_s & (top_s > bot_s)
    z_eps = jnp.float32(_Z_BORDERLINE_EPS)
    z_near_eq = emit_s & (jnp.abs(top_s - bot_s) <= z_eps)
    sloped_top_used = full_s & (ct < base_hi + z_eps)
    sloped_bot_used = full_s & (cb > base_lo - z_eps)
    z_near_step = (
        sloped_top_used & (jnp.abs(top_s * jnp.float32(32.0) - jnp.round(top_s * jnp.float32(32.0))) <= z_eps)
    ) | (sloped_bot_used & (jnp.abs(bot_s * jnp.float32(32.0) - jnp.round(bot_s * jnp.float32(32.0))) <= z_eps))
    z_border = jnp.any(z_near_eq | z_near_step, axis=1) | (jnp.any(emit_s, axis=1) & shallow_z)
    return bot_s, top_s, full_s, z_border


@functools.partial(jax.jit, static_argnames=("is_sloped", "cell_cap"))
def _eval_cvx_5shifts_vram_kernel(  # noqa: PLR0915, PLR0917
    cid: jax.Array,
    pc: jax.Array,
    valid_pair: jax.Array,
    cells_x: jax.Array,
    cells_y: jax.Array,
    lx_hi: jax.Array,
    lx_lo: jax.Array,
    hx_hi: jax.Array,
    hx_lo: jax.Array,
    ly_hi: jax.Array,
    ly_lo: jax.Array,
    hy_hi: jax.Array,
    hy_lo: jax.Array,
    lo_z: jax.Array,
    hi_z: jax.Array,
    z_inexact: jax.Array,
    v_nx_hi: jax.Array,
    v_nx_lo: jax.Array,
    v_ny_hi: jax.Array,
    v_ny_lo: jax.Array,
    v_d_hi: jax.Array,
    v_d_lo: jax.Array,
    u_nx_hi: jax.Array,
    u_nx_lo: jax.Array,
    u_ny_hi: jax.Array,
    u_ny_lo: jax.Array,
    u_d_hi: jax.Array,
    u_d_lo: jax.Array,
    u_nz: jax.Array,
    d_nx_hi: jax.Array,
    d_nx_lo: jax.Array,
    d_ny_hi: jax.Array,
    d_ny_lo: jax.Array,
    d_d_hi: jax.Array,
    d_d_lo: jax.Array,
    d_nz: jax.Array,
    buf_s0: GpuRawBuf,
    buf_s1: GpuRawBuf,
    buf_s2: GpuRawBuf,
    buf_s3: GpuRawBuf,
    buf_s4: GpuRawBuf,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    is_sloped: bool,
    cell_cap: int,
) -> tuple[GpuRawBuf, GpuRawBuf, GpuRawBuf, GpuRawBuf, GpuRawBuf, jax.Array, jax.Array]:
    """Evaluate convex `(bucket_pos, cell)` pairs across all 5 shifts and compact hits (zero sorting)."""
    mx = cells_x[pc].astype(jnp.float32) * jnp.float32(_OPENING_CELL) + jnp.float32(4.0)
    my = cells_y[pc].astype(jnp.float32) * jnp.float32(_OPENING_CELL) + jnp.float32(4.0)
    rem_lx = _recenter_scalar(lx_hi[cid], lx_lo[cid], mx)
    rem_hx = _recenter_scalar(hx_hi[cid], hx_lo[cid], mx)
    rem_ly = _recenter_scalar(ly_hi[cid], ly_lo[cid], my)
    rem_hy = _recenter_scalar(hy_hi[cid], hy_lo[cid], my)

    dx, dy = jnp.asarray(_REL_X_F32), jnp.asarray(_REL_Y_F32)
    eps, diag = jnp.float32(_BORDERLINE_EPS), jnp.float32(_DIAG_D)

    vnx, vny = v_nx_hi[cid], v_ny_hi[cid]
    v_rem_d = _recenter_plane_d(
        mx[:, None],
        my[:, None],
        nx_hi=vnx,
        nx_lo=v_nx_lo[cid],
        ny_hi=vny,
        ny_lo=v_ny_lo[cid],
        d_hi=v_d_hi[cid],
        d_lo=v_d_lo[cid],
    )
    v_dot = dx[None, :, None] * vnx[:, None, :] + dy[None, :, None] * vny[:, None, :]

    if is_sloped:
        unx, uny, unz = u_nx_hi[cid], u_ny_hi[cid], u_nz[cid]
        u_rem_d = _recenter_plane_d(
            mx[:, None],
            my[:, None],
            nx_hi=unx,
            nx_lo=u_nx_lo[cid],
            ny_hi=uny,
            ny_lo=u_ny_lo[cid],
            d_hi=u_d_hi[cid],
            d_lo=u_d_lo[cid],
        )
        u_dot = dx[None, :, None] * unx[:, None, :] + dy[None, :, None] * uny[:, None, :]
        dnx, dny, dnz = d_nx_hi[cid], d_ny_hi[cid], d_nz[cid]
        d_rem_d = _recenter_plane_d(
            mx[:, None],
            my[:, None],
            nx_hi=dnx,
            nx_lo=d_nx_lo[cid],
            ny_hi=dny,
            ny_lo=d_ny_lo[cid],
            d_hi=d_d_hi[cid],
            d_lo=d_d_lo[cid],
        )
        d_dot = dx[None, :, None] * dnx[:, None, :] + dy[None, :, None] * dny[:, None, :]
        shallow_z = jnp.any(jnp.abs(unz) < jnp.float32(_SHALLOW_NZ_EPS), axis=1) | jnp.any(
            jnp.abs(dnz) < jnp.float32(_SHALLOW_NZ_EPS), axis=1
        )
        u_planes = (unx, uny, unz, u_rem_d, u_dot)
        d_planes = (dnx, dny, dnz, d_rem_d, d_dot)
    else:
        z0 = jnp.zeros((1, 0), dtype=jnp.float32)
        u_planes = d_planes = (z0, z0, z0, z0, z0)
        shallow_z = jnp.zeros((cid.shape[0],), dtype=jnp.bool_)

    shifts = (
        (jnp.float32(0.0), jnp.float32(0.0)),
        (diag, diag),
        (-diag, -diag),
        (diag, -diag),
        (-diag, diag),
    )
    cols = ((pc[:, None] << jnp.int32(6)) + jnp.asarray(_OFF_IDX_I32)[None, :]).reshape(-1)
    base_lo = jnp.broadcast_to(lo_z[cid, None], (cid.shape[0], 64))
    base_hi = jnp.broadcast_to(hi_z[cid, None], (cid.shape[0], 64))
    vp = valid_pair[:, None]

    bufs = (buf_s0, buf_s1, buf_s2, buf_s3, buf_s4)
    out_bufs: list[GpuRawBuf] = []
    pair_border = jnp.zeros((cid.shape[0],), dtype=jnp.bool_)
    pair_hit = jnp.zeros((cid.shape[0],), dtype=jnp.bool_)
    ok0 = jnp.zeros((cid.shape[0], 64), dtype=jnp.bool_)

    for s_i, (sx, sy) in enumerate(shifts):
        ex, ey = dx[None, :] - sx, dy[None, :] - sy
        m_aabb = jnp.minimum(
            jnp.minimum(ex - rem_lx[:, None], rem_hx[:, None] - ex),
            jnp.minimum(ey - rem_ly[:, None], rem_hy[:, None] - ey),
        )
        sd = v_rem_d + (vnx * sx + vny * sy) if s_i > 0 else v_rem_d
        m_all = jnp.minimum(m_aabb, jnp.min(sd[:, None, :] - v_dot, axis=2))
        ok_s = vp & (m_all >= jnp.float32(0.0))
        pair_border = pair_border | jnp.any(vp & (jnp.abs(m_all) <= eps), axis=1)
        if s_i == 0:
            ok0, emit_s = ok_s, ok_s
        else:
            emit_s = ok_s if is_sloped else (ok_s & (~ok0))

        if not is_sloped:
            bot_s, top_s, full_s = base_lo, base_hi, emit_s
        else:
            bot_s, top_s, full_s, z_b = _eval_sloped_z_vram(
                s_i,
                sx=sx,
                sy=sy,
                emit_s=emit_s,
                base_lo=base_lo,
                base_hi=base_hi,
                u_planes=u_planes,
                d_planes=d_planes,
                shallow_z=shallow_z,
            )
            pair_border = pair_border | z_b

        pair_hit = pair_hit | jnp.any(full_s, axis=1)
        nb, ov = _append_compact(bufs[s_i], cols, bot_s.reshape(-1), top_s.reshape(-1), full_s.reshape(-1))
        out_bufs.append(nb)
        overflow = overflow | ov

    pair_border = pair_border | (pair_hit & z_inexact[cid])
    borderline = borderline.at[jnp.where(pair_border, pc, jnp.int32(cell_cap))].set(True, mode="drop")
    return out_bufs[0], out_bufs[1], out_bufs[2], out_bufs[3], out_bufs[4], borderline, overflow


@functools.partial(jax.jit, static_argnames=("cell_cap",))
def _eval_border_boxes_vram_kernel(  # noqa: PLR0917
    ps: jax.Array,
    pc: jax.Array,
    valid_pair: jax.Array,
    cells_x: jax.Array,
    cells_y: jax.Array,
    edx: jax.Array,
    edy: jax.Array,
    inner_cols: jax.Array,
    gx0: jax.Array,
    gx1: jax.Array,
    gy0: jax.Array,
    gy1: jax.Array,
    lo_z: jax.Array,
    hi_z: jax.Array,
    z_inexact: jax.Array,
    buf: GpuRawBuf,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    cell_cap: int,
) -> tuple[GpuRawBuf, jax.Array, jax.Array]:
    """Evaluate border-column spans for axis-aligned boxes and compact hits (zero sorting)."""
    ax = (cells_x[pc] << jnp.int32(3))[:, None] + edx[None, :]
    ay = (cells_y[pc] << jnp.int32(3))[:, None] + edy[None, :]
    ok = (
        valid_pair[:, None]
        & (ax >= gx0[ps, None])
        & (ax <= gx1[ps, None])
        & (ay >= gy0[ps, None])
        & (ay <= gy1[ps, None])
    )
    cols = ((pc[:, None] << jnp.int32(6)) + inner_cols[None, :]).reshape(-1)
    lz = jnp.broadcast_to(lo_z[ps, None], ax.shape).reshape(-1)
    hz = jnp.broadcast_to(hi_z[ps, None], ax.shape).reshape(-1)
    hit_any = jnp.any(ok, axis=1) & z_inexact[ps]
    borderline = borderline.at[jnp.where(hit_any, pc, jnp.int32(cell_cap))].set(True, mode="drop")
    nb, ov = _append_compact(buf, cols, lz, hz, ok.reshape(-1))
    return nb, borderline, overflow | ov


@functools.partial(jax.jit, static_argnames=("is_sloped", "cell_cap"))
def _eval_border_cvx_vram_kernel(  # noqa: PLR0917
    cid: jax.Array,
    pc: jax.Array,
    valid_pair: jax.Array,
    cells_x: jax.Array,
    cells_y: jax.Array,
    rdx: jax.Array,
    rdy: jax.Array,
    inner_cols: jax.Array,
    lx_hi: jax.Array,
    lx_lo: jax.Array,
    hx_hi: jax.Array,
    hx_lo: jax.Array,
    ly_hi: jax.Array,
    ly_lo: jax.Array,
    hy_hi: jax.Array,
    hy_lo: jax.Array,
    lo_z: jax.Array,
    hi_z: jax.Array,
    z_inexact: jax.Array,
    v_nx_hi: jax.Array,
    v_nx_lo: jax.Array,
    v_ny_hi: jax.Array,
    v_ny_lo: jax.Array,
    v_d_hi: jax.Array,
    v_d_lo: jax.Array,
    u_nx_hi: jax.Array,
    u_nx_lo: jax.Array,
    u_ny_hi: jax.Array,
    u_ny_lo: jax.Array,
    u_d_hi: jax.Array,
    u_d_lo: jax.Array,
    u_nz: jax.Array,
    d_nx_hi: jax.Array,
    d_nx_lo: jax.Array,
    d_ny_hi: jax.Array,
    d_ny_lo: jax.Array,
    d_d_hi: jax.Array,
    d_d_lo: jax.Array,
    d_nz: jax.Array,
    buf: GpuRawBuf,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    is_sloped: bool,
    cell_cap: int,
) -> tuple[GpuRawBuf, jax.Array, jax.Array]:
    """Evaluate border-column spans for one convex bucket and compact hits (zero sorting)."""
    mx = cells_x[pc].astype(jnp.float32) * jnp.float32(_OPENING_CELL) + jnp.float32(4.0)
    my = cells_y[pc].astype(jnp.float32) * jnp.float32(_OPENING_CELL) + jnp.float32(4.0)
    rem_lx = _recenter_scalar(lx_hi[cid], lx_lo[cid], mx)
    rem_hx = _recenter_scalar(hx_hi[cid], hx_lo[cid], mx)
    rem_ly = _recenter_scalar(ly_hi[cid], ly_lo[cid], my)
    rem_hy = _recenter_scalar(hy_hi[cid], hy_lo[cid], my)

    eps = jnp.float32(_BORDERLINE_EPS)
    vp = valid_pair[:, None]

    m_aabb = jnp.minimum(
        jnp.minimum(rdx[None, :] - rem_lx[:, None], rem_hx[:, None] - rdx[None, :]),
        jnp.minimum(rdy[None, :] - rem_ly[:, None], rem_hy[:, None] - rdy[None, :]),
    )
    vnx, vny = v_nx_hi[cid], v_ny_hi[cid]
    v_rem_d = _recenter_plane_d(
        mx[:, None],
        my[:, None],
        nx_hi=vnx,
        nx_lo=v_nx_lo[cid],
        ny_hi=vny,
        ny_lo=v_ny_lo[cid],
        d_hi=v_d_hi[cid],
        d_lo=v_d_lo[cid],
    )
    v_dot = rdx[None, :, None] * vnx[:, None, :] + rdy[None, :, None] * vny[:, None, :]
    m_all = jnp.minimum(m_aabb, jnp.min(v_rem_d[:, None, :] - v_dot, axis=2))

    ok = vp & (m_all >= jnp.float32(0.0))
    pair_border = jnp.any(vp & (jnp.abs(m_all) <= eps), axis=1)
    base_lo = jnp.broadcast_to(lo_z[cid, None], (cid.shape[0], 8))
    base_hi = jnp.broadcast_to(hi_z[cid, None], (cid.shape[0], 8))

    if not is_sloped:
        bot, top, full = base_lo, base_hi, ok
    else:
        unx, uny, unz = u_nx_hi[cid], u_ny_hi[cid], u_nz[cid]
        u_rem_d = _recenter_plane_d(
            mx[:, None],
            my[:, None],
            nx_hi=unx,
            nx_lo=u_nx_lo[cid],
            ny_hi=uny,
            ny_lo=u_ny_lo[cid],
            d_hi=u_d_hi[cid],
            d_lo=u_d_lo[cid],
        )
        u_dot = rdx[None, :, None] * unx[:, None, :] + rdy[None, :, None] * uny[:, None, :]
        ct = jnp.min((u_rem_d[:, None, :] - u_dot) / unz[:, None, :], axis=2)
        top = jnp.minimum(base_hi, ct)

        dnx, dny, dnz = d_nx_hi[cid], d_ny_hi[cid], d_nz[cid]
        d_rem_d = _recenter_plane_d(
            mx[:, None],
            my[:, None],
            nx_hi=dnx,
            nx_lo=d_nx_lo[cid],
            ny_hi=dny,
            ny_lo=d_ny_lo[cid],
            d_hi=d_d_hi[cid],
            d_lo=d_d_lo[cid],
        )
        d_dot = rdx[None, :, None] * dnx[:, None, :] + rdy[None, :, None] * dny[:, None, :]
        cb = jnp.max((d_rem_d[:, None, :] - d_dot) / dnz[:, None, :], axis=2)
        bot = jnp.maximum(base_lo, cb)
        full = ok & (top > bot)
        z_eps = jnp.float32(_Z_BORDERLINE_EPS)
        shallow_z = jnp.any(jnp.abs(unz) < jnp.float32(_SHALLOW_NZ_EPS), axis=1) | jnp.any(
            jnp.abs(dnz) < jnp.float32(_SHALLOW_NZ_EPS), axis=1
        )
        z_near_eq = ok & (jnp.abs(top - bot) <= z_eps)
        z_near_step = (
            full
            & (ct < base_hi + z_eps)
            & (jnp.abs(top * jnp.float32(32.0) - jnp.round(top * jnp.float32(32.0))) <= z_eps)
        ) | (
            full
            & (cb > base_lo - z_eps)
            & (jnp.abs(bot * jnp.float32(32.0) - jnp.round(bot * jnp.float32(32.0))) <= z_eps)
        )
        pair_border = pair_border | jnp.any(z_near_eq | z_near_step, axis=1) | (jnp.any(ok, axis=1) & shallow_z)

    pair_border = pair_border | (jnp.any(full, axis=1) & z_inexact[cid])
    borderline = borderline.at[jnp.where(pair_border, pc, jnp.int32(cell_cap))].set(True, mode="drop")
    cols = ((pc[:, None] << jnp.int32(6)) + inner_cols[None, :]).reshape(-1)
    nb, ov = _append_compact(buf, cols, bot.reshape(-1), top.reshape(-1), full.reshape(-1))
    return nb, borderline, overflow | ov


@functools.partial(jax.jit, static_argnames=("out_cap", "cell_cap"))
def _merge_spans_jit(
    spans: GpuSpans,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    out_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, jax.Array, jax.Array]:
    merged, ov, zb = _merge_spans_into(*spans, out_cap=out_cap, cell_cap=cell_cap)
    return merged, borderline | zb, overflow | ov


@functools.partial(jax.jit, static_argnames=("out_cap", "cell_cap"))
def _merge_two_spans_jit(
    a: GpuSpans,
    b: GpuSpans,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    out_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, jax.Array, jax.Array]:
    merged, ov, zb = _merge_two_spans(a, b, out_cap=out_cap, cell_cap=cell_cap)
    return merged, borderline | zb, overflow | ov


@functools.partial(jax.jit, static_argnames=("span_cap", "cell_cap"))
def _axis_crack_jit(  # noqa: PLR0917
    base: GpuSpans,
    nbr_pos: jax.Array,
    nbr_neg: jax.Array,
    b_pos: GpuSpans,
    b_neg: GpuSpans,
    axis: jax.Array,
    acc_spans: GpuSpans,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    span_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, jax.Array, jax.Array]:
    """Compute one axis crack direction (X or Y) and merge into `acc_spans` in VRAM."""
    ah, ov1, zb1 = _merge_two_spans(
        _drop_covered_gpu(_remap_spans_gpu(base, nbr_pos, axis=axis, pos=True), base),
        _drop_covered_gpu(b_pos, base),
        out_cap=span_cap,
        cell_cap=cell_cap,
    )
    bh, ov2, zb2 = _merge_two_spans(
        _drop_covered_gpu(_remap_spans_gpu(base, nbr_neg, axis=axis, pos=False), base),
        _drop_covered_gpu(b_neg, base),
        out_cap=span_cap,
        cell_cap=cell_cap,
    )
    sh, ov3, zb3 = _shared_spans_gpu(ah, bh, out_cap=span_cap, cell_cap=cell_cap)
    out, ov4, zb4 = _merge_two_spans(acc_spans, sh, out_cap=span_cap, cell_cap=cell_cap)
    return out, borderline | zb1 | zb2 | zb3 | zb4, overflow | ov1 | ov2 | ov3 | ov4


@functools.partial(jax.jit, static_argnames=("span_cap", "cell_cap"))
def _diag_crack_jit(  # noqa: PLR0917
    a: GpuSpans,
    b: GpuSpans,
    cover: GpuSpans,
    acc_spans: GpuSpans,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    span_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, jax.Array, jax.Array]:
    """Compute one diagonal crack pair from merged `(a, b)` and merge into `acc_spans` in VRAM."""
    ah, ov1 = _compact_spans_into(*_drop_covered_gpu(a, cover), out_cap=span_cap)
    bh, ov2 = _compact_spans_into(*_drop_covered_gpu(b, cover), out_cap=span_cap)
    sh, ov3, zb3 = _shared_spans_gpu(ah, bh, out_cap=span_cap, cell_cap=cell_cap)
    out, ov4, zb4 = _merge_two_spans(acc_spans, sh, out_cap=span_cap, cell_cap=cell_cap)
    return out, borderline | zb3 | zb4, overflow | ov1 | ov2 | ov3 | ov4


@functools.partial(jax.jit, static_argnames=("cell_cap", "row_cap"))
def _empty_rows_jit(
    spans: GpuSpans,
    n_cells: jax.Array,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    cell_cap: int,
    row_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    c, lo, hi, mlo, mhi, n, ov, zb = _empty_rows_gpu(spans, n_cells, cell_cap=cell_cap, row_cap=row_cap)
    return c, lo, hi, mlo, mhi, n, borderline | zb, overflow | ov


# ---------------------------------------------------------------------------
# Host orchestration per spatial cell part (single D2H readback per part)
# ---------------------------------------------------------------------------


def _pad_pair_chunk(
    ps: NDArray[np.int32],
    pc: NDArray[np.int32],
    cap: int,
    dummy_s: int,
) -> tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.bool_]]:
    m = len(ps)
    out_s = np.full(cap, dummy_s, dtype=np.int32)
    out_c = np.zeros(cap, dtype=np.int32)
    valid = np.zeros(cap, dtype=np.bool_)
    if m:
        out_s[:m] = ps
        out_c[:m] = pc
        valid[:m] = True
    return out_s, out_c, valid


def _flush_raw_to_merged(
    buf: GpuRawBuf,
    merged_acc: GpuSpans | None,
    borderline: jax.Array,
    overflow: jax.Array,
    *,
    span_cap: int,
    cell_cap: int,
) -> tuple[GpuSpans, GpuRawBuf, jax.Array, jax.Array]:
    raw_spans: GpuSpans = (buf[0], buf[1], buf[2])
    if merged_acc is None:
        m, borderline, overflow = _merge_spans_jit(raw_spans, borderline, overflow, out_cap=span_cap, cell_cap=cell_cap)
    else:
        m, borderline, overflow = _merge_two_spans_jit(
            merged_acc, raw_spans, borderline, overflow, out_cap=span_cap, cell_cap=cell_cap
        )
    return m, _empty_raw_buf(span_cap), borderline, overflow


def _eval_solid_set_5shifts_vram(  # noqa: PLR0912, PLR0915
    gpu_idx: GpuSolidIndex,
    solid_ids: NDArray[np.intp],
    *,
    base: NDArray[np.int64],
    at: NDArray[np.int64],
    grid_idx: _GridIndex,
    cells_x_d: jax.Array,
    cells_y_d: jax.Array,
    cell_cap: int,
    span_cap: int,
    pair_chunk: int,
    borderline: jax.Array,
    overflow: jax.Array,
) -> tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans, GpuSpans, jax.Array, jax.Array, NDArray[np.bool_]]:
    """Evaluate all 5 shifts for one solid set (view or clips) in VRAM; merge once at the end."""
    host_border = np.zeros(cell_cap, dtype=np.bool_)
    if not len(solid_ids):
        empty = _empty_gpu_spans(span_cap)
        return empty, empty, empty, empty, empty, borderline, overflow, host_border

    bufs = [_empty_raw_buf(span_cap) for _ in range(5)]
    s0_merged: GpuSpans | None = None
    chunks_since_flush = 0
    flush_every = max(span_cap // (pair_chunk * 64), 1)

    idx = gpu_idx.cpu_idx
    bx, by = int(base[0]), int(base[1])
    at_max_x, at_max_y = at.shape[0] - 1, at.shape[1] - 1
    is_b = idx.is_box[solid_ids]

    box_sids = solid_ids[is_b]
    if len(box_sids):
        b_ps, b_pc = _collect_rect_pairs(
            box_sids,
            cx0=np.maximum(np.floor((idx.lo_x[box_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, 0),
            cx1=np.minimum(np.floor((idx.hi_x[box_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
            cy0=np.maximum(np.floor((idx.lo_y[box_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, 0),
            cy1=np.minimum(np.floor((idx.hi_y[box_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, at_max_y),
            at=at,
            grid_idx=grid_idx,
        )
        if len(b_ps):
            boxes = gpu_idx.boxes
            b_pos = boxes.solid_to_box[b_ps]
            b_pc32 = b_pc.astype(np.int32)
            for start in range(0, len(b_pos), pair_chunk):
                if chunks_since_flush >= flush_every:
                    s0_merged, bufs[0], borderline, overflow = _flush_raw_to_merged(
                        bufs[0], s0_merged, borderline, overflow, span_cap=span_cap, cell_cap=cell_cap
                    )
                    chunks_since_flush = 0
                ps_h, pc_h, vp_h = _pad_pair_chunk(
                    b_pos[start : start + pair_chunk], b_pc32[start : start + pair_chunk], pair_chunk, boxes.count
                )
                ps_d, pc_d, vp_d = jax.device_put((ps_h, pc_h, vp_h))
                b0, b1, b2, b3, b4, borderline, overflow = _eval_boxes_5shifts_vram_kernel(
                    ps_d,
                    pc_d,
                    vp_d,
                    cells_x_d,
                    cells_y_d,
                    boxes.gx0,
                    boxes.gx1,
                    boxes.gy0,
                    boxes.gy1,
                    boxes.px0,
                    boxes.px1,
                    boxes.nx0,
                    boxes.nx1,
                    boxes.py0,
                    boxes.py1,
                    boxes.ny0,
                    boxes.ny1,
                    boxes.lo_z,
                    boxes.hi_z,
                    boxes.z_inexact,
                    bufs[0],
                    bufs[1],
                    bufs[2],
                    bufs[3],
                    bufs[4],
                    borderline,
                    overflow,
                    cell_cap=cell_cap,
                )
                bufs = [b0, b1, b2, b3, b4]
                chunks_since_flush += 1

    cvx_sids = solid_ids[~is_b]
    if len(cvx_sids):
        bids = idx.bucket_id[cvx_sids]
        for bi, cpu_bucket in enumerate(idx.buckets):
            if cpu_bucket is None:
                continue
            sub_sids = cvx_sids[bids == bi]
            if not len(sub_sids):
                continue
            c_ps, c_pc = _collect_rect_pairs(
                sub_sids,
                cx0=np.maximum(np.floor((idx.lo_x[sub_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, 0),
                cx1=np.minimum(
                    np.floor((idx.hi_x[sub_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, at_max_x
                ),
                cy0=np.maximum(np.floor((idx.lo_y[sub_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, 0),
                cy1=np.minimum(
                    np.floor((idx.hi_y[sub_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, at_max_y
                ),
                at=at,
                grid_idx=grid_idx,
            )
            if not len(c_ps):
                continue
            gpu_bucket = gpu_idx.buckets[bi]
            if gpu_bucket is None:
                host_border[c_pc] = True
                continue
            cid_all = idx.bucket_pos[c_ps].astype(np.int32)
            c_pc32 = c_pc.astype(np.int32)
            dummy_cid = int(gpu_bucket.lo_z.shape[0]) - 1
            for start in range(0, len(cid_all), pair_chunk):
                if chunks_since_flush >= flush_every:
                    s0_merged, bufs[0], borderline, overflow = _flush_raw_to_merged(
                        bufs[0], s0_merged, borderline, overflow, span_cap=span_cap, cell_cap=cell_cap
                    )
                    chunks_since_flush = 0
                cid_h, pc_h, vp_h = _pad_pair_chunk(
                    cid_all[start : start + pair_chunk], c_pc32[start : start + pair_chunk], pair_chunk, dummy_cid
                )
                cid_d, pc_d, vp_d = jax.device_put((cid_h, pc_h, vp_h))
                b0, b1, b2, b3, b4, borderline, overflow = _eval_cvx_5shifts_vram_kernel(
                    cid_d,
                    pc_d,
                    vp_d,
                    cells_x_d,
                    cells_y_d,
                    gpu_bucket.lx_hi,
                    gpu_bucket.lx_lo,
                    gpu_bucket.hx_hi,
                    gpu_bucket.hx_lo,
                    gpu_bucket.ly_hi,
                    gpu_bucket.ly_lo,
                    gpu_bucket.hy_hi,
                    gpu_bucket.hy_lo,
                    gpu_bucket.lo_z,
                    gpu_bucket.hi_z,
                    gpu_bucket.z_inexact,
                    gpu_bucket.v_nx_hi,
                    gpu_bucket.v_nx_lo,
                    gpu_bucket.v_ny_hi,
                    gpu_bucket.v_ny_lo,
                    gpu_bucket.v_d_hi,
                    gpu_bucket.v_d_lo,
                    gpu_bucket.u_nx_hi,
                    gpu_bucket.u_nx_lo,
                    gpu_bucket.u_ny_hi,
                    gpu_bucket.u_ny_lo,
                    gpu_bucket.u_d_hi,
                    gpu_bucket.u_d_lo,
                    gpu_bucket.u_nz,
                    gpu_bucket.d_nx_hi,
                    gpu_bucket.d_nx_lo,
                    gpu_bucket.d_ny_hi,
                    gpu_bucket.d_ny_lo,
                    gpu_bucket.d_d_hi,
                    gpu_bucket.d_d_lo,
                    gpu_bucket.d_nz,
                    bufs[0],
                    bufs[1],
                    bufs[2],
                    bufs[3],
                    bufs[4],
                    borderline,
                    overflow,
                    is_sloped=gpu_bucket.is_sloped,
                    cell_cap=cell_cap,
                )
                bufs = [b0, b1, b2, b3, b4]
                chunks_since_flush += 1

    # Single final merge per shift (5 radix sorts total instead of 5 per chunk!).
    s0, _, borderline, overflow = _flush_raw_to_merged(
        bufs[0], s0_merged, borderline, overflow, span_cap=span_cap, cell_cap=cell_cap
    )
    diags: list[GpuSpans] = []
    for s_i in range(1, 5):
        m_s, borderline, overflow = _merge_spans_jit(
            (bufs[s_i][0], bufs[s_i][1], bufs[s_i][2]), borderline, overflow, out_cap=span_cap, cell_cap=cell_cap
        )
        diags.append(m_s)
    return s0, diags[0], diags[1], diags[2], diags[3], borderline, overflow, host_border


def _eval_solid_set_borders_vram(  # noqa: PLR0912, PLR0915
    gpu_idx: GpuSolidIndex,
    solid_ids: NDArray[np.intp],
    *,
    base: NDArray[np.int64],
    border_grids: tuple[tuple[NDArray[np.int64], _GridIndex], ...],
    cells_x_d: jax.Array,
    cells_y_d: jax.Array,
    cell_cap: int,
    border_cap: int,
    pair_chunk: int,
    borderline: jax.Array,
    overflow: jax.Array,
) -> tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans, jax.Array, jax.Array, NDArray[np.bool_]]:
    """Evaluate all 4 missing-neighbor border strips for one solid set in VRAM; merge once per border."""
    host_border = np.zeros(cell_cap, dtype=np.bool_)
    if not len(solid_ids):
        empty = _empty_gpu_spans(border_cap)
        return empty, empty, empty, empty, borderline, overflow, host_border

    idx = gpu_idx.cpu_idx
    bx, by = int(base[0]), int(base[1])
    is_b = idx.is_box[solid_ids]
    box_sids = solid_ids[is_b]
    cvx_sids = solid_ids[~is_b]
    out_borders: list[GpuSpans] = []

    for k in range(4):
        sx, sy, edx_h, edy_h, rdx_h, rdy_h, in_cols_h = _BORDER_META[k]
        b_at, b_idx = border_grids[k]
        at_max_x, at_max_y = b_at.shape[0] - 1, b_at.shape[1] - 1
        buf_k = _empty_raw_buf(border_cap)
        touched = False

        if len(box_sids):
            b_ps, b_pc = _collect_rect_pairs(
                box_sids,
                cx0=np.maximum(np.floor((idx.lo_x[box_sids] + sx) / _OPENING_CELL).astype(np.int64) - bx, 0),
                cx1=np.minimum(np.floor((idx.hi_x[box_sids] + sx) / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
                cy0=np.maximum(np.floor((idx.lo_y[box_sids] + sy) / _OPENING_CELL).astype(np.int64) - by, 0),
                cy1=np.minimum(np.floor((idx.hi_y[box_sids] + sy) / _OPENING_CELL).astype(np.int64) - by, at_max_y),
                at=b_at,
                grid_idx=b_idx,
            )
            if len(b_ps):
                touched = True
                edx_d, edy_d, in_cols_d = jax.device_put((edx_h, edy_h, in_cols_h))
                boxes = gpu_idx.boxes
                b_pos = boxes.solid_to_box[b_ps]
                b_pc32 = b_pc.astype(np.int32)
                for start in range(0, len(b_pos), pair_chunk):
                    ps_h, pc_h, vp_h = _pad_pair_chunk(
                        b_pos[start : start + pair_chunk], b_pc32[start : start + pair_chunk], pair_chunk, boxes.count
                    )
                    ps_d, pc_d, vp_d = jax.device_put((ps_h, pc_h, vp_h))
                    buf_k, borderline, overflow = _eval_border_boxes_vram_kernel(
                        ps_d,
                        pc_d,
                        vp_d,
                        cells_x_d,
                        cells_y_d,
                        edx_d,
                        edy_d,
                        in_cols_d,
                        boxes.gx0,
                        boxes.gx1,
                        boxes.gy0,
                        boxes.gy1,
                        boxes.lo_z,
                        boxes.hi_z,
                        boxes.z_inexact,
                        buf_k,
                        borderline,
                        overflow,
                        cell_cap=cell_cap,
                    )

        if len(cvx_sids):
            bids = idx.bucket_id[cvx_sids]
            rdx_d: jax.Array | None = None
            rdy_d: jax.Array | None = None
            in_cols_d2: jax.Array | None = None
            for bi, cpu_bucket in enumerate(idx.buckets):
                if cpu_bucket is None:
                    continue
                sub_sids = cvx_sids[bids == bi]
                if not len(sub_sids):
                    continue
                c_ps, c_pc = _collect_rect_pairs(
                    sub_sids,
                    cx0=np.maximum(np.floor((idx.lo_x[sub_sids] + sx) / _OPENING_CELL).astype(np.int64) - bx, 0),
                    cx1=np.minimum(np.floor((idx.hi_x[sub_sids] + sx) / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
                    cy0=np.maximum(np.floor((idx.lo_y[sub_sids] + sy) / _OPENING_CELL).astype(np.int64) - by, 0),
                    cy1=np.minimum(np.floor((idx.hi_y[sub_sids] + sy) / _OPENING_CELL).astype(np.int64) - by, at_max_y),
                    at=b_at,
                    grid_idx=b_idx,
                )
                if not len(c_ps):
                    continue
                gpu_bucket = gpu_idx.buckets[bi]
                if gpu_bucket is None:
                    host_border[c_pc] = True
                    continue
                touched = True
                if rdx_d is None:
                    rdx_d, rdy_d, in_cols_d2 = jax.device_put((rdx_h, rdy_h, in_cols_h))
                cid_all = idx.bucket_pos[c_ps].astype(np.int32)
                c_pc32 = c_pc.astype(np.int32)
                dummy_cid = int(gpu_bucket.lo_z.shape[0]) - 1
                for start in range(0, len(cid_all), pair_chunk):
                    cid_h, pc_h, vp_h = _pad_pair_chunk(
                        cid_all[start : start + pair_chunk], c_pc32[start : start + pair_chunk], pair_chunk, dummy_cid
                    )
                    cid_d, pc_d, vp_d = jax.device_put((cid_h, pc_h, vp_h))
                    assert rdy_d is not None
                    assert in_cols_d2 is not None
                    buf_k, borderline, overflow = _eval_border_cvx_vram_kernel(
                        cid_d,
                        pc_d,
                        vp_d,
                        cells_x_d,
                        cells_y_d,
                        rdx_d,
                        rdy_d,
                        in_cols_d2,
                        gpu_bucket.lx_hi,
                        gpu_bucket.lx_lo,
                        gpu_bucket.hx_hi,
                        gpu_bucket.hx_lo,
                        gpu_bucket.ly_hi,
                        gpu_bucket.ly_lo,
                        gpu_bucket.hy_hi,
                        gpu_bucket.hy_lo,
                        gpu_bucket.lo_z,
                        gpu_bucket.hi_z,
                        gpu_bucket.z_inexact,
                        gpu_bucket.v_nx_hi,
                        gpu_bucket.v_nx_lo,
                        gpu_bucket.v_ny_hi,
                        gpu_bucket.v_ny_lo,
                        gpu_bucket.v_d_hi,
                        gpu_bucket.v_d_lo,
                        gpu_bucket.u_nx_hi,
                        gpu_bucket.u_nx_lo,
                        gpu_bucket.u_ny_hi,
                        gpu_bucket.u_ny_lo,
                        gpu_bucket.u_d_hi,
                        gpu_bucket.u_d_lo,
                        gpu_bucket.u_nz,
                        gpu_bucket.d_nx_hi,
                        gpu_bucket.d_nx_lo,
                        gpu_bucket.d_ny_hi,
                        gpu_bucket.d_ny_lo,
                        gpu_bucket.d_d_hi,
                        gpu_bucket.d_d_lo,
                        gpu_bucket.d_nz,
                        buf_k,
                        borderline,
                        overflow,
                        is_sloped=gpu_bucket.is_sloped,
                        cell_cap=cell_cap,
                    )

        if touched:
            m_k, borderline, overflow = _merge_spans_jit(
                (buf_k[0], buf_k[1], buf_k[2]), borderline, overflow, out_cap=border_cap, cell_cap=cell_cap
            )
            out_borders.append(m_k)
        else:
            out_borders.append(_empty_gpu_spans(border_cap))

    return out_borders[0], out_borders[1], out_borders[2], out_borders[3], borderline, overflow, host_border


def _dilate_borderline(
    borderline: NDArray[np.bool_],
    nbrs: tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]],
    n_cells: int,
) -> NDArray[np.bool_]:
    """Dilate borderline cell mask by 1 step in X/Y so axis-crack neighbors of borderline cells are also re-checked."""
    out = borderline[:n_cells].copy()
    if not np.any(out):
        return out
    src = np.flatnonzero(out)
    for nbr in nbrs:
        nb = nbr[src]
        valid = nb >= 0
        if np.any(valid):
            out[nb[valid]] = True
    return out


def _splice_exact_rows(
    base_rows: tuple[NDArray[Any], ...],
    exact_rows: tuple[NDArray[Any], ...],
    bad_keys: NDArray[np.int64],
) -> tuple[NDArray[Any], ...]:
    """Replace rows belonging to `bad_keys` in `base_rows` with `exact_rows`, preserving canonical key order."""
    b_keys = base_rows[0]
    keep = ~np.isin(b_keys, bad_keys)
    kept = tuple(col[keep] for col in base_rows)
    if not len(exact_rows[0]):
        return kept
    if not len(kept[0]):
        return exact_rows
    merged = tuple(np.concatenate([k_col, e_col]) for k_col, e_col in zip(kept, exact_rows, strict=True))
    order = np.argsort(merged[0], kind="stable")
    return tuple(col[order] for col in merged)


def _part_neighbors_and_borders(
    part: NDArray[np.int64],
    base: NDArray[np.int64],
    at: NDArray[np.int64],
    cell_cap: int,
) -> tuple[
    tuple[NDArray[np.int32], NDArray[np.int32], NDArray[np.int32], NDArray[np.int32]],
    tuple[tuple[NDArray[np.int64], _GridIndex], ...],
]:
    """Build 4-connected neighbor cell indices and missing-neighbor border grids for `part`."""
    n_cells = len(part)
    bx, by = int(base[0]), int(base[1])
    w, h = at.shape
    cx, cy = part[:, 0] - bx, part[:, 1] - by

    nbr_r = np.full(cell_cap, -1, dtype=np.int32)
    ok = cx + 1 < w
    nbr_r[:n_cells][ok] = at[cx[ok] + 1, cy[ok]].astype(np.int32)
    nbr_l = np.full(cell_cap, -1, dtype=np.int32)
    ok = cx > 0
    nbr_l[:n_cells][ok] = at[cx[ok] - 1, cy[ok]].astype(np.int32)
    nbr_u = np.full(cell_cap, -1, dtype=np.int32)
    ok = cy + 1 < h
    nbr_u[:n_cells][ok] = at[cx[ok], cy[ok] + 1].astype(np.int32)
    nbr_d = np.full(cell_cap, -1, dtype=np.int32)
    ok = cy > 0
    nbr_d[:n_cells][ok] = at[cx[ok], cy[ok] - 1].astype(np.int32)

    def _b_grid(missing: NDArray[np.bool_]) -> tuple[NDArray[np.int64], _GridIndex]:
        b = np.full(at.shape, -1, dtype=np.int64)
        ids = np.flatnonzero(missing)
        if len(ids):
            b[cx[ids], cy[ids]] = ids
        return b, _build_grid_index(b)

    border_grids = (
        _b_grid(nbr_l[:n_cells] < 0),
        _b_grid(nbr_r[:n_cells] < 0),
        _b_grid(nbr_d[:n_cells] < 0),
        _b_grid(nbr_u[:n_cells] < 0),
    )
    return (nbr_r, nbr_l, nbr_u, nbr_d), border_grids


def _unpack_vram_rows(
    part: NDArray[np.int64],
    cell_keys_fn: Any,
    raw: tuple[NDArray[np.int32], NDArray[np.float32], NDArray[np.float32], NDArray[np.uint32], NDArray[np.uint32]],
    *,
    n_val: int,
    clip_flag: bool,
) -> tuple[NDArray[Any], ...]:
    cell_a, lo_a, hi_a, mlo_a, mhi_a = raw
    c_s = np.asarray(cell_a[:n_val], dtype=np.int64)
    mask64 = np.asarray(mlo_a[:n_val], dtype=np.uint64) | (np.asarray(mhi_a[:n_val], dtype=np.uint64) << np.uint64(32))
    return (
        cell_keys_fn(part[c_s]),
        np.asarray(lo_a[:n_val], dtype=np.float32).copy(),
        np.asarray(hi_a[:n_val], dtype=np.float32).copy(),
        mask64,
        np.full(n_val, clip_flag, dtype=np.bool_),
    )


def _run_cracks_and_empty_rows_vram(
    *,
    n_cells: int,
    nbrs_d: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    v_shifts: tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans, GpuSpans],
    v_borders: tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans],
    c_shifts: tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans, GpuSpans] | None,
    c_borders: tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans] | None,
    borderline: jax.Array,
    overflow: jax.Array,
    cell_cap: int,
    span_cap: int,
    border_cap: int,
    row_cap: int,
) -> tuple[jax.Array, ...]:
    """Run axis cracks, diagonal cracks, final merges, and `_empty_rows` in VRAM using small reusable JIT kernels."""
    nbr_r_d, nbr_l_d, nbr_u_d, nbr_d_d = nbrs_d
    v_seen, v_d0, v_d1, v_d2, v_d3 = v_shifts
    v_b0, v_b1, v_b2, v_b3 = v_borders
    view_spans = v_seen

    axis_0, axis_1 = jnp.int32(0), jnp.int32(1)
    view_spans, borderline, overflow = _axis_crack_jit(
        v_seen,
        nbr_r_d,
        nbr_l_d,
        v_b0,
        v_b1,
        axis_0,
        view_spans,
        borderline,
        overflow,
        span_cap=span_cap,
        cell_cap=cell_cap,
    )
    view_spans, borderline, overflow = _axis_crack_jit(
        v_seen,
        nbr_u_d,
        nbr_d_d,
        v_b2,
        v_b3,
        axis_1,
        view_spans,
        borderline,
        overflow,
        span_cap=span_cap,
        cell_cap=cell_cap,
    )
    view_spans, borderline, overflow = _diag_crack_jit(
        v_d0, v_d1, v_seen, view_spans, borderline, overflow, span_cap=span_cap, cell_cap=cell_cap
    )
    view_spans, borderline, overflow = _diag_crack_jit(
        v_d2, v_d3, v_seen, view_spans, borderline, overflow, span_cap=span_cap, cell_cap=cell_cap
    )

    n_cells_d = jnp.int32(n_cells)
    v_cell, v_lo, v_hi, v_mlo, v_mhi, v_n, borderline, overflow = _empty_rows_jit(
        view_spans, n_cells_d, borderline, overflow, cell_cap=cell_cap, row_cap=row_cap
    )

    if c_shifts is not None and c_borders is not None:
        c_seen, c_d0, c_d1, c_d2, c_d3 = c_shifts
        c_b0, c_b1, c_b2, c_b3 = c_borders
        all_unshifted, borderline, overflow = _merge_two_spans_jit(
            v_seen, c_seen, borderline, overflow, out_cap=span_cap, cell_cap=cell_cap
        )
        mover_spans = all_unshifted
        ab_0, borderline, overflow = _merge_two_spans_jit(
            v_b0, c_b0, borderline, overflow, out_cap=border_cap, cell_cap=cell_cap
        )
        ab_1, borderline, overflow = _merge_two_spans_jit(
            v_b1, c_b1, borderline, overflow, out_cap=border_cap, cell_cap=cell_cap
        )
        mover_spans, borderline, overflow = _axis_crack_jit(
            all_unshifted,
            nbr_r_d,
            nbr_l_d,
            ab_0,
            ab_1,
            axis_0,
            mover_spans,
            borderline,
            overflow,
            span_cap=span_cap,
            cell_cap=cell_cap,
        )
        ab_2, borderline, overflow = _merge_two_spans_jit(
            v_b2, c_b2, borderline, overflow, out_cap=border_cap, cell_cap=cell_cap
        )
        ab_3, borderline, overflow = _merge_two_spans_jit(
            v_b3, c_b3, borderline, overflow, out_cap=border_cap, cell_cap=cell_cap
        )
        mover_spans, borderline, overflow = _axis_crack_jit(
            all_unshifted,
            nbr_u_d,
            nbr_d_d,
            ab_2,
            ab_3,
            axis_1,
            mover_spans,
            borderline,
            overflow,
            span_cap=span_cap,
            cell_cap=cell_cap,
        )
        for va, vb, ca, cb in ((v_d0, v_d1, c_d0, c_d1), (v_d2, v_d3, c_d2, c_d3)):
            aa, borderline, overflow = _merge_two_spans_jit(
                va, ca, borderline, overflow, out_cap=span_cap, cell_cap=cell_cap
            )
            bb, borderline, overflow = _merge_two_spans_jit(
                vb, cb, borderline, overflow, out_cap=span_cap, cell_cap=cell_cap
            )
            mover_spans, borderline, overflow = _diag_crack_jit(
                aa, bb, all_unshifted, mover_spans, borderline, overflow, span_cap=span_cap, cell_cap=cell_cap
            )
        m_cell, m_lo, m_hi, m_mlo, m_mhi, m_n, borderline, overflow = _empty_rows_jit(
            mover_spans, n_cells_d, borderline, overflow, cell_cap=cell_cap, row_cap=row_cap
        )
    else:
        m_cell, m_lo, m_hi, m_mlo, m_mhi, m_n = v_cell, v_lo, v_hi, v_mlo, v_mhi, v_n

    return (
        v_cell,
        v_lo,
        v_hi,
        v_mlo,
        v_mhi,
        v_n,
        m_cell,
        m_lo,
        m_hi,
        m_mlo,
        m_mhi,
        m_n,
        borderline,
        overflow,
    )


def opening_rows_vram(
    v_gpu: GpuSolidIndex,
    c_gpu: GpuSolidIndex,
    part: NDArray[np.int64],
    *,
    cell_grid_fn: Any,
    merge_spans_fn: Any,
    shared_spans_fn: Any,
    both_spans_fn: Any,
    empty_rows_fn: Any,
    cell_keys_fn: Any,
) -> dict[bool, tuple[NDArray[Any], ...]]:
    """Compute view (`False`) and mover (`True`) `Openings` rows for one spatial chunk `part` end-to-end in VRAM."""
    n_cells = len(part)
    if n_cells == 0 or n_cells > _PART_LADDER[-1][0]:
        return opening_rows_indexed(
            v_gpu.cpu_idx,
            c_gpu.cpu_idx,
            part,
            cell_grid_fn=cell_grid_fn,
            merge_spans_fn=merge_spans_fn,
            shared_spans_fn=shared_spans_fn,
            both_spans_fn=both_spans_fn,
            empty_rows_fn=empty_rows_fn,
            cell_keys_fn=cell_keys_fn,
        )

    cell_cap, span_cap, row_cap, pair_chunk = _select_part_ladder(n_cells)
    border_cap = span_cap // 4
    base, at = cell_grid_fn(part)
    grid_idx = _build_grid_index(at)
    nbrs, border_grids = _part_neighbors_and_borders(part, base, at, cell_cap)
    nbr_r, nbr_l, nbr_u, nbr_d = nbrs

    lo_x, lo_y = float(part[:, 0].min() - 1) * _OPENING_CELL, float(part[:, 1].min() - 1) * _OPENING_CELL
    hi_x, hi_y = float(part[:, 0].max() + 2) * _OPENING_CELL, float(part[:, 1].max() + 2) * _OPENING_CELL
    v_ids = v_gpu.cpu_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)
    c_ids = c_gpu.cpu_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)
    has_clips = len(c_ids) > 0

    cells_x_h = np.zeros(cell_cap, dtype=np.int32)
    cells_y_h = np.zeros(cell_cap, dtype=np.int32)
    cells_x_h[:n_cells] = part[:, 0].astype(np.int32)
    cells_y_h[:n_cells] = part[:, 1].astype(np.int32)

    with JAX_DEVICE_LOCK:
        cells_x_d, cells_y_d, nbr_r_d, nbr_l_d, nbr_u_d, nbr_d_d = jax.device_put(
            (cells_x_h, cells_y_h, nbr_r, nbr_l, nbr_u, nbr_d)
        )
        borderline = jnp.zeros((cell_cap,), dtype=jnp.bool_)
        overflow = jnp.bool_(False)

        v_s0, v_d0, v_d1, v_d2, v_d3, borderline, overflow, hb1 = _eval_solid_set_5shifts_vram(
            v_gpu,
            v_ids,
            base=base,
            at=at,
            grid_idx=grid_idx,
            cells_x_d=cells_x_d,
            cells_y_d=cells_y_d,
            cell_cap=cell_cap,
            span_cap=span_cap,
            pair_chunk=pair_chunk,
            borderline=borderline,
            overflow=overflow,
        )
        v_b0, v_b1, v_b2, v_b3, borderline, overflow, hb2 = _eval_solid_set_borders_vram(
            v_gpu,
            v_ids,
            base=base,
            border_grids=border_grids,
            cells_x_d=cells_x_d,
            cells_y_d=cells_y_d,
            cell_cap=cell_cap,
            border_cap=border_cap,
            pair_chunk=pair_chunk,
            borderline=borderline,
            overflow=overflow,
        )

        c_shifts: tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans, GpuSpans] | None = None
        c_borders: tuple[GpuSpans, GpuSpans, GpuSpans, GpuSpans] | None = None
        if has_clips:
            c_s0, c_d0, c_d1, c_d2, c_d3, borderline, overflow, hb3 = _eval_solid_set_5shifts_vram(
                c_gpu,
                c_ids,
                base=base,
                at=at,
                grid_idx=grid_idx,
                cells_x_d=cells_x_d,
                cells_y_d=cells_y_d,
                cell_cap=cell_cap,
                span_cap=span_cap,
                pair_chunk=pair_chunk,
                borderline=borderline,
                overflow=overflow,
            )
            c_b0, c_b1, c_b2, c_b3, borderline, overflow, hb4 = _eval_solid_set_borders_vram(
                c_gpu,
                c_ids,
                base=base,
                border_grids=border_grids,
                cells_x_d=cells_x_d,
                cells_y_d=cells_y_d,
                cell_cap=cell_cap,
                border_cap=border_cap,
                pair_chunk=pair_chunk,
                borderline=borderline,
                overflow=overflow,
            )
            c_shifts = (c_s0, c_d0, c_d1, c_d2, c_d3)
            c_borders = (c_b0, c_b1, c_b2, c_b3)
        else:
            hb3 = hb4 = np.zeros(cell_cap, dtype=np.bool_)

        result_d = _run_cracks_and_empty_rows_vram(
            n_cells=n_cells,
            nbrs_d=(nbr_r_d, nbr_l_d, nbr_u_d, nbr_d_d),
            v_shifts=(v_s0, v_d0, v_d1, v_d2, v_d3),
            v_borders=(v_b0, v_b1, v_b2, v_b3),
            c_shifts=c_shifts,
            c_borders=c_borders,
            borderline=borderline,
            overflow=overflow,
            cell_cap=cell_cap,
            span_cap=span_cap,
            border_cap=border_cap,
            row_cap=row_cap,
        )
        # Single D2H readback for the entire part.
        (
            v_cell_h,
            v_lo_h,
            v_hi_h,
            v_mlo_h,
            v_mhi_h,
            v_n_h,
            m_cell_h,
            m_lo_h,
            m_hi_h,
            m_mlo_h,
            m_mhi_h,
            m_n_h,
            borderline_h,
            overflow_h,
        ) = jax.device_get(result_d)

    if bool(overflow_h):
        return opening_rows_indexed(
            v_gpu.cpu_idx,
            c_gpu.cpu_idx,
            part,
            cell_grid_fn=cell_grid_fn,
            merge_spans_fn=merge_spans_fn,
            shared_spans_fn=shared_spans_fn,
            both_spans_fn=both_spans_fn,
            empty_rows_fn=empty_rows_fn,
            cell_keys_fn=cell_keys_fn,
        )

    v_rows = _unpack_vram_rows(
        part, cell_keys_fn, (v_cell_h, v_lo_h, v_hi_h, v_mlo_h, v_mhi_h), n_val=int(v_n_h), clip_flag=False
    )
    if has_clips:
        m_rows = _unpack_vram_rows(
            part, cell_keys_fn, (m_cell_h, m_lo_h, m_hi_h, m_mlo_h, m_mhi_h), n_val=int(m_n_h), clip_flag=True
        )
    else:
        m_rows = (v_rows[0], v_rows[1], v_rows[2], v_rows[3], np.full(len(v_rows[0]), True, dtype=np.bool_))

    any_border = np.asarray(borderline_h, dtype=np.bool_) | hb1 | hb2 | hb3 | hb4
    dilated = _dilate_borderline(any_border, nbrs, n_cells)
    if np.any(dilated):
        bad_part = part[dilated]
        exact = opening_rows_indexed(
            v_gpu.cpu_idx,
            c_gpu.cpu_idx,
            bad_part,
            cell_grid_fn=cell_grid_fn,
            merge_spans_fn=merge_spans_fn,
            shared_spans_fn=shared_spans_fn,
            both_spans_fn=both_spans_fn,
            empty_rows_fn=empty_rows_fn,
            cell_keys_fn=cell_keys_fn,
        )
        bad_keys = cell_keys_fn(bad_part)
        v_rows = _splice_exact_rows(v_rows, exact[False], bad_keys)
        m_rows = _splice_exact_rows(m_rows, exact[True], bad_keys)

    return {False: v_rows, True: m_rows}


def openings_among_vram(
    v_idx: SolidIndex,
    c_idx: SolidIndex,
    parts: Sequence[NDArray[np.int64]],
    *,
    cell_grid_fn: Any,
    merge_spans_fn: Any,
    shared_spans_fn: Any,
    both_spans_fn: Any,
    empty_rows_fn: Any,
    cell_keys_fn: Any,
) -> list[dict[bool, tuple[NDArray[Any], ...]]]:
    """Upload solids once to VRAM and evaluate all spatial cell `parts` end-to-end on GPU."""
    v_gpu = GpuSolidIndex(v_idx)
    c_gpu = GpuSolidIndex(c_idx)
    return [
        opening_rows_vram(
            v_gpu,
            c_gpu,
            part,
            cell_grid_fn=cell_grid_fn,
            merge_spans_fn=merge_spans_fn,
            shared_spans_fn=shared_spans_fn,
            both_spans_fn=both_spans_fn,
            empty_rows_fn=empty_rows_fn,
            cell_keys_fn=cell_keys_fn,
        )
        for part in parts
    ]
