"""Vectorized solid indexing and opening-interval evaluation for ``collision.openings_among``.

Produces bit-for-bit identical ``Openings`` to the scalar per-solid ``solid_spans`` + ``crack_spans`` path while
avoiding per-solid Python loops (eliminating GIL contention across threads), reusing unshifted spans for axis-aligned
crack directions via grid-neighbor remapping, pruning spans already covered by unshifted solids, and bucketing
non-axis-box convex solids by plane count so outlier solids do not inflate padding.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from numpy.typing import NDArray

if TYPE_CHECKING:
    from mapgen.geometry.collision import Solid, Spans

_OPENING_CELL: Final = 8
_PLANE_EPSILON: Final = 0.01
_DIAG_D: Final = float(np.sqrt(0.5))
_DIAG_SHIFTS: Final = np.array(
    [
        [_DIAG_D, _DIAG_D],
        [-_DIAG_D, -_DIAG_D],
        [_DIAG_D, -_DIAG_D],
        [-_DIAG_D, _DIAG_D],
    ],
    dtype=np.float64,
)
_SIDE: Final = np.arange(_OPENING_CELL, dtype=np.int64)
_OFFSETS: Final = np.stack(np.meshgrid(_SIDE, _SIDE, indexing="ij"), axis=-1).reshape(-1, 2).astype(np.float64) + 0.5
_OFF_IDX: Final = np.arange(_OPENING_CELL**2, dtype=np.int64)
_B_OFF_AX: Final[NDArray[np.float64]] = np.column_stack([np.full(_OPENING_CELL, 0.5), _SIDE + 0.5]).astype(np.float64)
_B_COL_AX: Final[NDArray[np.int64]] = _SIDE.copy()
_B_OFF_BX: Final[NDArray[np.float64]] = np.column_stack([np.full(_OPENING_CELL, 7.5), _SIDE + 0.5]).astype(np.float64)
_B_COL_BX: Final[NDArray[np.int64]] = 7 * _OPENING_CELL + _SIDE
_B_OFF_AY: Final[NDArray[np.float64]] = np.column_stack([_SIDE + 0.5, np.full(_OPENING_CELL, 0.5)]).astype(np.float64)
_B_COL_AY: Final[NDArray[np.int64]] = _SIDE * _OPENING_CELL
_B_OFF_BY: Final[NDArray[np.float64]] = np.column_stack([_SIDE + 0.5, np.full(_OPENING_CELL, 7.5)]).astype(np.float64)
_B_COL_BY: Final[NDArray[np.int64]] = _SIDE * _OPENING_CELL + 7

# Plane-count bucket upper bounds (inclusive) for non-axis-box convex solids; larger solids go in the final bucket.
_BUCKET_LIMITS: Final = (12, 24)
# Cell-solid pairs per vectorized chunk (512 * 64 = 32,768 candidate points max) to balance GIL release and cache RAM.
_CVX_PAIR_CHUNK: Final = 512
_BORDER_PAIR_CHUNK: Final = 4096


@dataclass(frozen=True)
class _CvxBucket:
    """Padded plane tables for a plane-count bucket of non-axis-box convex solids."""

    pv: int
    pu: int
    pd: int
    v_nx: NDArray[np.float64]
    v_ny: NDArray[np.float64]
    v_d: NDArray[np.float64]
    v_shift_max: NDArray[np.float64]
    v_cell_rad: NDArray[np.float64]
    v_d_shifts: tuple[NDArray[np.float64], ...]
    u_nx: NDArray[np.float64]
    u_ny: NDArray[np.float64]
    u_d: NDArray[np.float64]
    u_nz: NDArray[np.float64]
    u_d_shifts: tuple[NDArray[np.float64], ...]
    d_nx: NDArray[np.float64]
    d_ny: NDArray[np.float64]
    d_d: NDArray[np.float64]
    d_nz: NDArray[np.float64]
    d_d_shifts: tuple[NDArray[np.float64], ...]


@dataclass(frozen=True)
class _GridIndex:
    """Integral image and row-sorted active cell keys for fast sparse/dense rectangle queries."""

    at: NDArray[np.int64]
    prefix: NDArray[np.int64]
    active_keys: NDArray[np.int64]
    active_cids: NDArray[np.int64]
    min_x: int
    max_x: int
    min_y: int
    max_y: int


def _build_grid_index(at: NDArray[np.int64]) -> _GridIndex:
    active = at >= 0
    w, h = at.shape
    prefix = np.zeros((w + 1, h + 1), dtype=np.int64)
    np.cumsum(active, axis=0, out=prefix[1:, 1:])
    np.cumsum(prefix[1:, 1:], axis=1, out=prefix[1:, 1:])
    ax, ay = np.nonzero(active)
    if len(ax):
        active_keys = (ax.astype(np.int64) << 24) | ay.astype(np.int64)
        active_cids = at[ax, ay]
        min_x, max_x = int(ax[0]), int(ax[-1])
        min_y, max_y = int(ay.min()), int(ay.max())
    else:
        active_keys = np.zeros(0, np.int64)
        active_cids = np.zeros(0, np.int64)
        min_x, max_x, min_y, max_y = 0, -1, 0, -1
    return _GridIndex(at, prefix, active_keys, active_cids, min_x, max_x, min_y, max_y)


@dataclass(frozen=True)
class _PartGrid:
    """Spatial lookup grid and cells for one `openings_among` chunk."""

    cells: NDArray[np.int64]
    base: NDArray[np.int64]
    at: NDArray[np.int64]
    grid_idx: _GridIndex


@dataclass(frozen=True)
class _BorderSpec:
    """Shift and inner-column layout for one axis border of a spatial cell chunk."""

    b_at: NDArray[np.int64]
    b_idx: _GridIndex
    shift: NDArray[np.float64]
    offsets: NDArray[np.float64]
    inner_cols: NDArray[np.int64]


@dataclass(frozen=True)
class _SpanOps:
    """Span helper callbacks injected from `collision` to avoid circular imports."""

    cell_grid: Any
    merge_spans: Any
    shared_spans: Any
    both_spans: Any
    empty_rows: Any
    cell_keys: Any


def _empty_spans() -> Spans:
    return np.zeros(0, np.int64), np.zeros(0), np.zeros(0)


def _concat_spans(parts: list[Spans]) -> Spans:
    if not parts:
        return _empty_spans()
    if len(parts) == 1:
        return parts[0]
    return (
        np.concatenate([p[0] for p in parts]),
        np.concatenate([p[1] for p in parts]),
        np.concatenate([p[2] for p in parts]),
    )


def _build_bucket(
    v_list: list[tuple[NDArray[np.float64], NDArray[np.float64]]],
    u_list: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]],
    d_list: list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]],
) -> _CvxBucket:
    m = len(v_list)
    pv = max((len(d) for _, d in v_list), default=0)
    pu = max((len(d) for _, d, _ in u_list), default=0)
    pd = max((len(d) for _, d, _ in d_list), default=0)
    v_nx = np.zeros((m, pv), np.float64)
    v_ny = np.zeros((m, pv), np.float64)
    v_d = np.full((m, pv), np.inf, np.float64)
    u_nx = np.zeros((m, pu), np.float64)
    u_ny = np.zeros((m, pu), np.float64)
    u_d = np.full((m, pu), np.inf, np.float64)
    u_nz = np.ones((m, pu), np.float64)
    d_nx = np.zeros((m, pd), np.float64)
    d_ny = np.zeros((m, pd), np.float64)
    d_d = np.full((m, pd), np.inf, np.float64)
    d_nz = np.full((m, pd), -1.0, np.float64)
    for ci in range(m):
        vn, vd = v_list[ci]
        if len(vd):
            v_nx[ci, : len(vd)] = vn[:, 0]
            v_ny[ci, : len(vd)] = vn[:, 1]
            v_d[ci, : len(vd)] = vd
        un, ud, unz = u_list[ci]
        if len(ud):
            u_nx[ci, : len(ud)] = un[:, 0]
            u_ny[ci, : len(ud)] = un[:, 1]
            u_d[ci, : len(ud)] = ud
            u_nz[ci, : len(ud)] = unz
        dn, dd, dnz = d_list[ci]
        if len(dd):
            d_nx[ci, : len(dd)] = dn[:, 0]
            d_ny[ci, : len(dd)] = dn[:, 1]
            d_d[ci, : len(dd)] = dd
            d_nz[ci, : len(dd)] = dnz
    v_shift_max = (np.abs(v_nx) + np.abs(v_ny)) * _DIAG_D if pv else np.zeros((m, 0), np.float64)
    # Conservative max |dx*nx + dy*ny| from cell center (4, 4) to any of the 64 offsets in [0.5, 7.5]^2.
    v_cell_rad = (np.abs(v_nx) + np.abs(v_ny)) * (3.5 + 1e-9) if pv else np.zeros((m, 0), np.float64)
    v_d_shifts = (v_d, *(v_d + (v_nx * _DIAG_SHIFTS[s, 0] + v_ny * _DIAG_SHIFTS[s, 1]) for s in range(4)))
    u_d_shifts = (u_d, *(u_d + (u_nx * _DIAG_SHIFTS[s, 0] + u_ny * _DIAG_SHIFTS[s, 1]) for s in range(4)))
    d_d_shifts = (d_d, *(d_d + (d_nx * _DIAG_SHIFTS[s, 0] + d_ny * _DIAG_SHIFTS[s, 1]) for s in range(4)))
    return _CvxBucket(
        pv=pv,
        pu=pu,
        pd=pd,
        v_nx=v_nx,
        v_ny=v_ny,
        v_d=v_d,
        v_shift_max=v_shift_max,
        v_cell_rad=v_cell_rad,
        v_d_shifts=v_d_shifts,
        u_nx=u_nx,
        u_ny=u_ny,
        u_d=u_d,
        u_nz=u_nz,
        u_d_shifts=u_d_shifts,
        d_nx=d_nx,
        d_ny=d_ny,
        d_d=d_d,
        d_nz=d_nz,
        d_d_shifts=d_d_shifts,
    )


def _is_axis_box_fast(
    normals: NDArray[np.float64], dists: NDArray[np.float64], low: NDArray[np.float64], high: NDArray[np.float64]
) -> bool:
    if normals.shape != (6, 3):
        return False
    abs_n = np.abs(normals)
    if int(np.count_nonzero(abs_n > 1e-9)) != 6:
        return False
    axes = np.argmax(abs_n, axis=1)
    vals = normals[np.arange(6), axes]
    expected = np.where(vals > 0, high[axes] * vals, low[axes] * vals)
    return bool(np.all(np.abs(dists - expected) <= 1e-6 * np.abs(vals)))


class SolidIndex:
    """Contiguous AABBs and plane-count-bucketed convex tables for vectorized opening queries."""

    def __init__(self, solids: Sequence[Solid]) -> None:
        n = len(solids)
        self.count = n
        self.lo_x = np.empty(n, np.float64)
        self.lo_y = np.empty(n, np.float64)
        self.hi_x = np.empty(n, np.float64)
        self.hi_y = np.empty(n, np.float64)
        self.lo_z = np.empty(n, np.float64)
        self.hi_z = np.empty(n, np.float64)
        self.eff_lo_z = np.empty(n, np.float64)
        self.eff_hi_z = np.empty(n, np.float64)
        self.is_box = np.zeros(n, np.bool_)
        self.bucket_id = np.full(n, -1, np.int8)
        self.bucket_pos = np.full(n, -1, np.int64)

        n_sub = len(_BUCKET_LIMITS) + 1
        # First `n_sub` buckets hold vertical prisms (`pu == 0, pd == 0`); next `n_sub` hold sloped solids.
        n_buckets = 2 * n_sub
        b_v: list[list[tuple[NDArray[np.float64], NDArray[np.float64]]]] = [[] for _ in range(n_buckets)]
        b_u: list[list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]] = [
            [] for _ in range(n_buckets)
        ]
        b_d: list[list[tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]]] = [
            [] for _ in range(n_buckets)
        ]

        for i, solid in enumerate(solids):
            nrm, dst, lo, hi = solid
            self.lo_x[i], self.lo_y[i], self.lo_z[i] = lo[0], lo[1], lo[2]
            self.hi_x[i], self.hi_y[i], self.hi_z[i] = hi[0], hi[1], hi[2]
            eff_lo, eff_hi = float(lo[2]), float(hi[2])
            box = _is_axis_box_fast(nrm, dst, lo, hi)
            self.is_box[i] = box
            if not box:
                nz = nrm[:, 2]
                vert = np.abs(nz) <= 1e-9
                up = nz > 1e-9
                dn = nz < -1e-9
                flat_xy = (nrm[:, 0] == 0.0) & (nrm[:, 1] == 0.0)
                up_flat = up & flat_xy
                up_sloped = up & ~flat_xy
                dn_flat = dn & flat_xy
                dn_sloped = dn & ~flat_xy
                if np.any(up_flat):
                    eff_hi = min(eff_hi, float(((dst[up_flat] + _PLANE_EPSILON) / nz[up_flat]).min()))
                if np.any(dn_flat):
                    eff_lo = max(eff_lo, float(((dst[dn_flat] + _PLANE_EPSILON) / nz[dn_flat]).max()))
                max_p = max(int(vert.sum()), int(up_sloped.sum()), int(dn_sloped.sum()))
                base_bi = next((k for k, lim in enumerate(_BUCKET_LIMITS) if max_p <= lim), n_sub - 1)
                is_prism = (not np.any(up_sloped)) and (not np.any(dn_sloped))
                bi = base_bi if is_prism else (n_sub + base_bi)
                self.bucket_id[i] = bi
                self.bucket_pos[i] = len(b_v[bi])
                b_v[bi].append((nrm[vert, :2], dst[vert] + _PLANE_EPSILON))
                b_u[bi].append((nrm[up_sloped, :2], dst[up_sloped] + _PLANE_EPSILON, nz[up_sloped]))
                b_d[bi].append((nrm[dn_sloped, :2], dst[dn_sloped] + _PLANE_EPSILON, nz[dn_sloped]))
            self.eff_lo_z[i] = eff_lo
            self.eff_hi_z[i] = eff_hi

        self.buckets: tuple[_CvxBucket | None, ...] = tuple(
            _build_bucket(b_v[bi], b_u[bi], b_d[bi]) if b_v[bi] else None for bi in range(n_buckets)
        )

    def over_bbox(self, lo_x: float, lo_y: float, hi_x: float, hi_y: float) -> NDArray[np.intp]:
        """Indices of solids with positive Z extent overlapping `[lo_x, hi_x] x [lo_y, hi_y]`."""
        if not self.count:
            return np.zeros(0, np.intp)
        return np.flatnonzero(
            (self.hi_x >= lo_x)
            & (self.hi_y >= lo_y)
            & (self.lo_x <= hi_x)
            & (self.lo_y <= hi_y)
            & (self.eff_hi_z > self.eff_lo_z)
        )


def _collect_rect_pairs_sparse(
    sids: NDArray[np.intp],
    *,
    cx0: NDArray[np.int64],
    nx: NDArray[np.int64],
    cy0: NDArray[np.int64],
    cy1: NDArray[np.int64],
    grid_idx: _GridIndex,
) -> tuple[NDArray[np.intp], NDArray[np.int64]]:
    """Row-searchsorted sparse `(solid_id, cell_idx)` collection expanding only active cells."""
    total_rows = int(nx.sum())
    row_s = np.repeat(np.arange(len(sids), dtype=np.intp), nx)
    row_starts = np.empty(len(nx), np.int64)
    row_starts[0] = 0
    if len(nx) > 1:
        np.cumsum(nx[:-1], out=row_starts[1:])
    row_x = cx0[row_s] + (np.arange(total_rows, dtype=np.int64) - np.repeat(row_starts, nx))
    p0 = np.searchsorted(grid_idx.active_keys, (row_x << 24) | cy0[row_s], side="left")
    p1 = np.searchsorted(grid_idx.active_keys, (row_x << 24) | cy1[row_s], side="right")
    cnt = p1 - p0
    pos = cnt > 0
    if not np.any(pos):
        return np.zeros(0, np.intp), np.zeros(0, np.int64)
    row_s, p0, cnt = row_s[pos], p0[pos], cnt[pos]
    rep_r = np.repeat(np.arange(len(cnt), dtype=np.intp), cnt)
    c_starts = np.empty(len(cnt), np.int64)
    c_starts[0] = 0
    if len(cnt) > 1:
        np.cumsum(cnt[:-1], out=c_starts[1:])
    idx_in_active = p0[rep_r] + (np.arange(len(rep_r), dtype=np.int64) - np.repeat(c_starts, cnt))
    return sids[row_s[rep_r]], grid_idx.active_cids[idx_in_active]


def _collect_rect_pairs(
    sids: NDArray[np.intp],
    *,
    cx0: NDArray[np.int64],
    cx1: NDArray[np.int64],
    cy0: NDArray[np.int64],
    cy1: NDArray[np.int64],
    at: NDArray[np.int64],
    grid_idx: _GridIndex | None = None,
) -> tuple[NDArray[np.intp], NDArray[np.int64]]:
    """Vectorized collection of `(solid_id, cell_idx)` pairs overlapping active cells in `at`."""
    empty = (np.zeros(0, np.intp), np.zeros(0, np.int64))
    if grid_idx is not None:
        if not len(grid_idx.active_keys):
            return empty
        cx0 = np.maximum(cx0, grid_idx.min_x)
        cx1 = np.minimum(cx1, grid_idx.max_x)
        cy0 = np.maximum(cy0, grid_idx.min_y)
        cy1 = np.minimum(cy1, grid_idx.max_y)
    valid = (cx0 <= cx1) & (cy0 <= cy1)
    if not np.any(valid):
        return empty
    sids, cx0, cx1, cy0, cy1 = sids[valid], cx0[valid], cx1[valid], cy0[valid], cy1[valid]
    total_hits = -1
    if grid_idx is not None:
        p = grid_idx.prefix
        hits = p[cx1 + 1, cy1 + 1] - p[cx0, cy1 + 1] - p[cx1 + 1, cy0] + p[cx0, cy0]
        has_hit = hits > 0
        if not np.any(has_hit):
            return empty
        if not np.all(has_hit):
            sids, cx0, cx1, cy0, cy1, hits = (
                sids[has_hit],
                cx0[has_hit],
                cx1[has_hit],
                cy0[has_hit],
                cy1[has_hit],
                hits[has_hit],
            )
        total_hits = int(hits.sum())
    nx, ny = cx1 - cx0 + 1, cy1 - cy0 + 1
    area = nx * ny
    total = int(area.sum())
    if total == 0:
        return empty
    if grid_idx is not None and total > 2 * total_hits and at.shape[1] < (1 << 24):
        return _collect_rect_pairs_sparse(sids, cx0=cx0, nx=nx, cy0=cy0, cy1=cy1, grid_idx=grid_idx)
    rep_i = np.repeat(np.arange(len(sids), dtype=np.intp), area)
    starts = np.empty(len(area), np.int64)
    starts[0] = 0
    if len(area) > 1:
        np.cumsum(area[:-1], out=starts[1:])
    local = np.arange(total, dtype=np.int64) - np.repeat(starts, area)
    dx, dy = np.divmod(local, ny[rep_i])
    cell_id = at[cx0[rep_i] + dx, cy0[rep_i] + dy]
    hit = cell_id >= 0
    return sids[rep_i[hit]], cell_id[hit]


def _cover_meta(cover: Spans, n_cols: int) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Per-column `(start_index, interval_count)` lookup tables for a merged `Spans`."""
    counts = np.bincount(cover[0], minlength=n_cols).astype(np.int64, copy=False)
    starts = np.empty(n_cols, np.int64)
    starts[0] = 0
    if n_cols > 1:
        np.cumsum(counts[:-1], out=starts[1:])
    return starts, counts


def _drop_covered(spans: Spans, cover: Spans, cover_meta: tuple[NDArray[np.int64], NDArray[np.int64]]) -> Spans:
    """Drop spans wholly contained in an existing interval of merged `cover` at the same column.

    Exact under union with `cover`: ``cover | (A & B) == cover | ((A \\ cover) & (B \\ cover))``.
    """
    col, lo, hi = spans
    if not len(col) or not len(cover[0]):
        return spans
    _, c_lo, c_hi = cover
    starts, counts = cover_meta
    cnt = counts[col]
    max_cnt = int(cnt.max())
    if max_cnt == 0:
        return spans
    if max_cnt == 1:
        one = cnt == 1
        s_idx = starts[col[one]]
        covered_one = (lo[one] >= c_lo[s_idx]) & (hi[one] <= c_hi[s_idx])
        if not np.any(covered_one):
            return spans
        keep = np.ones(len(col), np.bool_)
        keep[one] = ~covered_one
        return col[keep], lo[keep], hi[keep]
    keep = np.ones(len(col), np.bool_)
    one = cnt == 1
    if np.any(one):
        s_idx = starts[col[one]]
        keep[one] = ~((lo[one] >= c_lo[s_idx]) & (hi[one] <= c_hi[s_idx]))
    multi = cnt > 1
    if np.any(multi):
        m_pos = np.flatnonzero(multi)
        m_lo, m_hi = lo[m_pos], hi[m_pos]
        m_st = starts[col[m_pos]]
        m_en = m_st + cnt[m_pos]
        covered = np.zeros(len(m_pos), np.bool_)
        active = np.arange(len(m_pos))
        offset = 0
        while len(active):
            idx = m_st[active] + offset
            in_b = idx < m_en[active]
            if not np.any(in_b):
                break
            active, idx = active[in_b], idx[in_b]
            hit = (m_lo[active] >= c_lo[idx]) & (m_hi[active] <= c_hi[idx])
            if np.any(hit):
                covered[active[hit]] = True
                active = active[~hit]
            offset += 1
        keep[m_pos[covered]] = False
    return spans if np.all(keep) else (col[keep], lo[keep], hi[keep])


def _filter_spans_by_mask(spans: Spans, col_mask: NDArray[np.bool_]) -> Spans:
    """Keep only spans whose column is marked True in `col_mask`."""
    if not len(spans[0]):
        return spans
    keep = col_mask[spans[0]]
    if np.all(keep):
        return spans
    if not np.any(keep):
        return _empty_spans()
    return spans[0][keep], spans[1][keep], spans[2][keep]


def _intersect_pair_cols(a: Spans, b: Spans, n_cols: int) -> tuple[Spans, Spans]:
    """Filter `a` and `b` to columns that appear in both, avoiding work on non-overlapping columns."""
    if not len(a[0]) or not len(b[0]):
        return _empty_spans(), _empty_spans()
    has_a = np.zeros(n_cols, np.bool_)
    has_a[a[0]] = True
    both = np.zeros(n_cols, np.bool_)
    both[b[0]] = True
    both &= has_a
    if not np.any(both):
        return _empty_spans(), _empty_spans()
    return _filter_spans_by_mask(a, both), _filter_spans_by_mask(b, both)


def _merge_into_merged(base: Spans, extra: Spans, n_cols: int, merge_spans_fn: Any) -> Spans:
    """Merge `extra` into already-merged, column-sorted `base` without re-sorting untouched columns."""
    if not len(extra[0]):
        return base
    if not len(base[0]):
        return merge_spans_fn(extra)
    touched = np.zeros(n_cols, np.bool_)
    touched[extra[0]] = True
    in_t = touched[base[0]]
    n_touched = int(np.count_nonzero(in_t))
    if n_touched * 3 >= len(base[0]):
        return merge_spans_fn(
            (
                np.concatenate([base[0], extra[0]]),
                np.concatenate([base[1], extra[1]]),
                np.concatenate([base[2], extra[2]]),
            )
        )
    if n_touched:
        merged_t = merge_spans_fn(
            (
                np.concatenate([base[0][in_t], extra[0]]),
                np.concatenate([base[1][in_t], extra[1]]),
                np.concatenate([base[2][in_t], extra[2]]),
            )
        )
        keep_u = ~in_t
        u_col, u_lo, u_hi = base[0][keep_u], base[1][keep_u], base[2][keep_u]
    else:
        merged_t = merge_spans_fn(extra)
        u_col, u_lo, u_hi = base
    t_col, t_lo, t_hi = merged_t
    n_u, n_t = len(u_col), len(t_col)
    if n_u == 0:
        return merged_t
    if n_t == 0:
        return u_col, u_lo, u_hi
    total = n_u + n_t
    pos_t = np.searchsorted(u_col, t_col) + np.arange(n_t, dtype=np.int64)
    is_t = np.zeros(total, np.bool_)
    is_t[pos_t] = True
    is_u = ~is_t
    out_col = np.empty(total, np.int64)
    out_lo = np.empty(total, np.float64)
    out_hi = np.empty(total, np.float64)
    out_col[is_t], out_col[is_u] = t_col, u_col
    out_lo[is_t], out_lo[is_u] = t_lo, u_lo
    out_hi[is_t], out_hi[is_u] = t_hi, u_hi
    return out_col, out_lo, out_hi


def _solid_spans_boxes(
    idx: SolidIndex,
    box_sids: NDArray[np.intp],
    cells: NDArray[np.int64],
    offsets: NDArray[np.float64],
    *,
    base: NDArray[np.int64],
    at: NDArray[np.int64],
) -> list[Spans]:
    """Evaluate unshifted `solid_spans` for axis-aligned box solids at arbitrary `offsets`."""
    k_off = len(offsets)
    if not len(box_sids) or not k_off:
        return []
    bx, by = int(base[0]), int(base[1])
    at_max_x, at_max_y = at.shape[0] - 1, at.shape[1] - 1
    b_ps, b_pc = _collect_rect_pairs(
        box_sids,
        cx0=np.maximum(np.floor(idx.lo_x[box_sids] / _OPENING_CELL).astype(np.int64) - bx, 0),
        cx1=np.minimum(np.floor(idx.hi_x[box_sids] / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
        cy0=np.maximum(np.floor(idx.lo_y[box_sids] / _OPENING_CELL).astype(np.int64) - by, 0),
        cy1=np.minimum(np.floor(idx.hi_y[box_sids] / _OPENING_CELL).astype(np.int64) - by, at_max_y),
        at=at,
    )
    if not len(b_ps):
        return []
    off_idx = np.arange(k_off, dtype=np.int64)
    off_min_x, off_max_x = float(offsets[:, 0].min()), float(offsets[:, 0].max())
    off_min_y, off_max_y = float(offsets[:, 1].min()), float(offsets[:, 1].max())
    c_x = cells[b_pc, 0].astype(np.float64) * _OPENING_CELL
    c_y = cells[b_pc, 1].astype(np.float64) * _OPENING_CELL
    full_cell = (
        (c_x + off_min_x >= idx.lo_x[b_ps])
        & (c_x + off_max_x <= idx.hi_x[b_ps])
        & (c_y + off_min_y >= idx.lo_y[b_ps])
        & (c_y + off_max_y <= idx.hi_y[b_ps])
    )
    parts: list[Spans] = []
    if np.any(full_cell):
        f_ps, f_pc = b_ps[full_cell], b_pc[full_cell]
        parts.append(
            (
                (f_pc[:, None] * k_off + off_idx[None, :]).ravel(),
                np.repeat(idx.lo_z[f_ps], k_off),
                np.repeat(idx.hi_z[f_ps], k_off),
            )
        )
        if np.all(full_cell):
            return parts
        part_m = ~full_cell
        b_ps, b_pc = b_ps[part_m], b_pc[part_m]
    pair_step = max(32768 // max(k_off, 1), 1)
    for start in range(0, len(b_ps), pair_step):
        ps_c, pc_c = b_ps[start : start + pair_step], b_pc[start : start + pair_step]
        sid = np.repeat(ps_c, k_off)
        col = (pc_c[:, None] * k_off + off_idx[None, :]).ravel()
        xy = (cells[pc_c][:, None] * _OPENING_CELL + offsets[None]).reshape(-1, 2)
        keep = (
            (xy[:, 0] >= idx.lo_x[sid])
            & (xy[:, 0] <= idx.hi_x[sid])
            & (xy[:, 1] >= idx.lo_y[sid])
            & (xy[:, 1] <= idx.hi_y[sid])
        )
        if np.any(keep):
            sk = sid[keep]
            parts.append((col[keep], idx.lo_z[sk], idx.hi_z[sk]))
    return parts


def _prefilter_solid_spans_cvx(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    pc_c: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    off_idx: NDArray[np.int64],
    off_bounds: tuple[float, float, float, float, float, float, float, float],
    parts: list[Spans],
) -> tuple[NDArray[np.intp], NDArray[np.int64]]:
    """Reject non-overlapping pairs via `may_hit` and fast-emit prism `full_in` pairs; return remaining pairs."""
    off_min_x, off_max_x, off_min_y, off_max_y, mid_x, mid_y, rad_x, rad_y = off_bounds
    k_off = len(off_idx)
    empty = (np.zeros(0, np.intp), np.zeros(0, np.int64))
    c_x = cells[pc_c, 0].astype(np.float64) * _OPENING_CELL
    c_y = cells[pc_c, 1].astype(np.float64) * _OPENING_CELL
    may_hit = (
        (c_x + off_max_x >= idx.lo_x[ps_c])
        & (c_x + off_min_x <= idx.hi_x[ps_c])
        & (c_y + off_max_y >= idx.lo_y[ps_c])
        & (c_y + off_min_y <= idx.hi_y[ps_c])
    )
    if not np.any(may_hit):
        return empty
    ps_c, pc_c, c_x, c_y = ps_c[may_hit], pc_c[may_hit], c_x[may_hit], c_y[may_hit]

    c_dot: NDArray[np.float64] | None = None
    c_rad: NDArray[np.float64] | None = None
    c_vd: NDArray[np.float64] | None = None
    if bucket.pv:
        cid_c = idx.bucket_pos[ps_c]
        c_dot = (c_x + mid_x)[:, None] * bucket.v_nx[cid_c] + (c_y + mid_y)[:, None] * bucket.v_ny[cid_c]
        c_rad = np.abs(bucket.v_nx[cid_c]) * rad_x + np.abs(bucket.v_ny[cid_c]) * rad_y
        c_vd = bucket.v_d[cid_c]
        v_may = (c_dot <= c_vd + c_rad).all(axis=1)
        if not np.any(v_may):
            return empty
        ps_c, pc_c, c_x, c_y = ps_c[v_may], pc_c[v_may], c_x[v_may], c_y[v_may]
        c_dot, c_rad, c_vd = c_dot[v_may], c_rad[v_may], c_vd[v_may]

    if bucket.pu == 0 and bucket.pd == 0:
        full_in = (
            (c_x + off_min_x >= idx.lo_x[ps_c])
            & (c_x + off_max_x <= idx.hi_x[ps_c])
            & (c_y + off_min_y >= idx.lo_y[ps_c])
            & (c_y + off_max_y <= idx.hi_y[ps_c])
        )
        if c_dot is not None and c_vd is not None and c_rad is not None:
            full_in &= (c_dot <= c_vd - c_rad).all(axis=1)
        if np.any(full_in):
            f_ps, f_pc = ps_c[full_in], pc_c[full_in]
            parts.append(
                (
                    (f_pc[:, None] * k_off + off_idx[None, :]).ravel(),
                    np.repeat(idx.eff_lo_z[f_ps], k_off),
                    np.repeat(idx.eff_hi_z[f_ps], k_off),
                )
            )
            rem_c = ~full_in
            return ps_c[rem_c], pc_c[rem_c]
    return ps_c, pc_c


def _solid_spans_cvx_chunk(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    pc_c: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    offsets: NDArray[np.float64],
    off_idx: NDArray[np.int64],
    off_bounds: tuple[float, float, float, float, float, float, float, float],
    parts: list[Spans],
) -> None:
    """Evaluate one chunk of unshifted convex `(solid_id, cell_idx)` pairs with `may_hit` and prism `full_in`."""
    ps_c, pc_c = _prefilter_solid_spans_cvx(
        idx, bucket, ps_c, pc_c, cells=cells, off_idx=off_idx, off_bounds=off_bounds, parts=parts
    )
    if not len(ps_c):
        return
    k_off = len(offsets)
    sid = np.repeat(ps_c, k_off)
    col = (pc_c[:, None] * k_off + off_idx[None, :]).ravel()
    xy = (cells[pc_c][:, None] * _OPENING_CELL + offsets[None]).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    keep = (x >= idx.lo_x[sid]) & (x <= idx.hi_x[sid]) & (y >= idx.lo_y[sid]) & (y <= idx.hi_y[sid])
    if not np.any(keep):
        return
    sid, col, x, y = sid[keep], col[keep], x[keep], y[keep]
    cid = idx.bucket_pos[sid]
    if bucket.pv:
        ok = (x[:, None] * bucket.v_nx[cid] + y[:, None] * bucket.v_ny[cid] <= bucket.v_d[cid]).all(axis=1)
        if not np.any(ok):
            return
        sid, cid, col, x, y = sid[ok], cid[ok], col[ok], x[ok], y[ok]
    bot, top = idx.eff_lo_z[sid], idx.eff_hi_z[sid]
    if bucket.pu:
        ct = (bucket.u_d[cid] - (x[:, None] * bucket.u_nx[cid] + y[:, None] * bucket.u_ny[cid])) / bucket.u_nz[cid]
        top = np.minimum(top, ct.min(axis=1))
    if bucket.pd:
        cb = (bucket.d_d[cid] - (x[:, None] * bucket.d_nx[cid] + y[:, None] * bucket.d_ny[cid])) / bucket.d_nz[cid]
        bot = np.maximum(bot, cb.max(axis=1))
    full = top > bot
    if np.any(full):
        parts.append((col[full], bot[full], top[full]))


def _solid_spans_cvx(
    idx: SolidIndex,
    cvx_sids: NDArray[np.intp],
    cells: NDArray[np.int64],
    offsets: NDArray[np.float64],
    *,
    base: NDArray[np.int64],
    at: NDArray[np.int64],
) -> list[Spans]:
    """Evaluate unshifted `solid_spans` for convex solids across plane-count buckets at arbitrary `offsets`."""
    k_off = len(offsets)
    if not len(cvx_sids) or not k_off:
        return []
    bx, by = int(base[0]), int(base[1])
    at_max_x, at_max_y = at.shape[0] - 1, at.shape[1] - 1
    off_idx = np.arange(k_off, dtype=np.int64)
    off_min_x, off_max_x = float(offsets[:, 0].min()), float(offsets[:, 0].max())
    off_min_y, off_max_y = float(offsets[:, 1].min()), float(offsets[:, 1].max())
    off_bounds = (
        off_min_x,
        off_max_x,
        off_min_y,
        off_max_y,
        0.5 * (off_min_x + off_max_x),
        0.5 * (off_min_y + off_max_y),
        0.5 * (off_max_x - off_min_x) + 1e-9,
        0.5 * (off_max_y - off_min_y) + 1e-9,
    )
    pair_step = max(32768 // max(k_off, 1), 1)
    bids = idx.bucket_id[cvx_sids]
    parts: list[Spans] = []
    for bi, bucket in enumerate(idx.buckets):
        if bucket is None:
            continue
        sub_sids = cvx_sids[bids == bi]
        if not len(sub_sids):
            continue
        c_ps, c_pc = _collect_rect_pairs(
            sub_sids,
            cx0=np.maximum(np.floor(idx.lo_x[sub_sids] / _OPENING_CELL).astype(np.int64) - bx, 0),
            cx1=np.minimum(np.floor(idx.hi_x[sub_sids] / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
            cy0=np.maximum(np.floor(idx.lo_y[sub_sids] / _OPENING_CELL).astype(np.int64) - by, 0),
            cy1=np.minimum(np.floor(idx.hi_y[sub_sids] / _OPENING_CELL).astype(np.int64) - by, at_max_y),
            at=at,
        )
        for start in range(0, len(c_ps), pair_step):
            _solid_spans_cvx_chunk(
                idx,
                bucket,
                c_ps[start : start + pair_step],
                c_pc[start : start + pair_step],
                cells=cells,
                offsets=offsets,
                off_idx=off_idx,
                off_bounds=off_bounds,
                parts=parts,
            )
    return parts


def solid_spans_indexed(
    idx: SolidIndex,
    cells: NDArray[np.int64],
    offsets: NDArray[np.float64],
) -> Spans:
    """Vectorized `collision.solid_spans` using a prebuilt `SolidIndex` for arbitrary per-cell `offsets`."""
    if not len(cells) or not idx.count:
        return _empty_spans()
    base = cells.min(axis=0)
    span = cells.max(axis=0) - base + 1
    w_grid, h_grid = int(span[0]), int(span[1])
    at = np.full((w_grid, h_grid), -1, np.int64)
    at[cells[:, 0] - base[0], cells[:, 1] - base[1]] = np.arange(len(cells), dtype=np.int64)
    lo_x, lo_y = float(base[0]) * _OPENING_CELL, float(base[1]) * _OPENING_CELL
    hi_x, hi_y = float(base[0] + w_grid) * _OPENING_CELL, float(base[1] + h_grid) * _OPENING_CELL
    sids = idx.over_bbox(lo_x, lo_y, hi_x, hi_y)
    if not len(sids):
        return _empty_spans()
    is_b = idx.is_box[sids]
    parts = _solid_spans_boxes(idx, sids[is_b], cells, offsets, base=base, at=at)
    parts.extend(_solid_spans_cvx(idx, sids[~is_b], cells, offsets, base=base, at=at))
    return _concat_spans(parts)


def _eval_boxes_unshifted(
    idx: SolidIndex,
    box_sids: NDArray[np.intp],
    grid: _PartGrid,
    bounds: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
) -> Spans:
    """Vectorized unshifted spans for axis-aligned boxes."""
    gx0, gx1, gy0, gy1 = bounds
    has_g = (gx0 <= gx1) & (gy0 <= gy1)
    if not np.any(has_g):
        return _empty_spans()
    bx, by = int(grid.base[0]), int(grid.base[1])
    at_max_x, at_max_y = grid.at.shape[0] - 1, grid.at.shape[1] - 1
    ps, pc = _collect_rect_pairs(
        np.flatnonzero(has_g),
        cx0=np.maximum((gx0[has_g] >> 3) - bx, 0),
        cx1=np.minimum((gx1[has_g] >> 3) - bx, at_max_x),
        cy0=np.maximum((gy0[has_g] >> 3) - by, 0),
        cy1=np.minimum((gy1[has_g] >> 3) - by, at_max_y),
        at=grid.at,
        grid_idx=grid.grid_idx,
    )
    if not len(ps):
        return _empty_spans()
    nc = grid.cells[pc]
    c_x, c_y = nc[:, 0] * _OPENING_CELL, nc[:, 1] * _OPENING_CELL
    full_cell = (c_x >= gx0[ps]) & (c_x + 7 <= gx1[ps]) & (c_y >= gy0[ps]) & (c_y + 7 <= gy1[ps])
    parts: list[Spans] = []
    if np.any(full_cell):
        f_ps, f_pc = box_sids[ps[full_cell]], pc[full_cell]
        parts.append(
            (
                (f_pc[:, None] * 64 + _OFF_IDX[None, :]).ravel(),
                np.repeat(idx.lo_z[f_ps], 64),
                np.repeat(idx.hi_z[f_ps], 64),
            )
        )
    part_m = ~full_cell
    if np.any(part_m):
        p_ps, p_pc = ps[part_m], pc[part_m]
        p_sids = box_sids[p_ps]
        ax = grid.cells[p_pc, 0:1] * _OPENING_CELL + _SIDE[None, :]
        ay = grid.cells[p_pc, 1:2] * _OPENING_CELL + _SIDE[None, :]
        mx = (ax >= gx0[p_ps, None]) & (ax <= gx1[p_ps, None])
        my = (ay >= gy0[p_ps, None]) & (ay <= gy1[p_ps, None])
        m2 = (mx[:, :, None] & my[:, None, :]).reshape(-1)
        if np.any(m2):
            parts.append(
                (
                    (p_pc[:, None] * 64 + _OFF_IDX[None, :]).ravel()[m2],
                    np.repeat(idx.lo_z[p_sids], 64)[m2],
                    np.repeat(idx.hi_z[p_sids], 64)[m2],
                )
            )
    return _concat_spans(parts)


def _eval_boxes_one_diag(
    idx: SolidIndex,
    box_sids: NDArray[np.intp],
    grid: _PartGrid,
    bounds: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    *,
    shifted_bounds: tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]],
    pos_xy: tuple[bool, bool],
) -> Spans:
    """Vectorized exterior L-strip spans for one diagonal shift (`|sx| = |sy| < 1`, at most 1 x-line and 1 y-line)."""
    gx0, gx1, gy0, gy1 = bounds
    sgx0, sgx1, sgy0, sgy1 = shifted_bounds
    pos_x, pos_y = pos_xy
    bx, by = int(grid.base[0]), int(grid.base[1])
    at_max_x, at_max_y = grid.at.shape[0] - 1, grid.at.shape[1] - 1
    ok_s = (sgx0 <= sgx1) & (sgy0 <= sgy1)
    if not np.any(ok_s):
        return _empty_spans()
    has_ex_x = ok_s & ((sgx1 > gx1) if pos_x else (sgx0 < gx0))
    ex_x_val = sgx1 if pos_x else sgx0
    has_ex_y = ok_s & ((sgy1 > gy1) if pos_y else (sgy0 < gy0))
    ex_y_val = sgy1 if pos_y else sgy0
    parts: list[Spans] = []

    if np.any(has_ex_x):
        ids_x = np.flatnonzero(has_ex_x)
        cx = (ex_x_val[ids_x] >> 3) - bx
        in_x = (cx >= 0) & (cx <= at_max_x)
        if np.any(in_x):
            ids_x, cx = ids_x[in_x], cx[in_x]
            ps, pc = _collect_rect_pairs(
                ids_x,
                cx0=cx,
                cx1=cx,
                cy0=np.maximum((sgy0[ids_x] >> 3) - by, 0),
                cy1=np.minimum((sgy1[ids_x] >> 3) - by, at_max_y),
                at=grid.at,
                grid_idx=grid.grid_idx,
            )
            if len(ps):
                a = ex_x_val[ps] & 7
                ay = grid.cells[pc, 1:2] * _OPENING_CELL + _SIDE[None, :]
                my = (ay >= sgy0[ps, None]) & (ay <= sgy1[ps, None])
                if np.any(my):
                    p_sids = box_sids[ps]
                    parts.append(
                        (
                            (pc[:, None] * 64 + a[:, None] * 8 + _SIDE[None, :])[my],
                            np.broadcast_to(idx.lo_z[p_sids, None], my.shape)[my],
                            np.broadcast_to(idx.hi_z[p_sids, None], my.shape)[my],
                        )
                    )

    if np.any(has_ex_y):
        ids_y = np.flatnonzero(has_ex_y)
        cy = (ex_y_val[ids_y] >> 3) - by
        in_y = (cy >= 0) & (cy <= at_max_y)
        if np.any(in_y):
            ids_y, cy = ids_y[in_y], cy[in_y]
            rx0 = np.where(has_ex_x[ids_y] & (ex_x_val[ids_y] == sgx0[ids_y]), sgx0[ids_y] + 1, sgx0[ids_y])
            rx1 = np.where(has_ex_x[ids_y] & (ex_x_val[ids_y] == sgx1[ids_y]), sgx1[ids_y] - 1, sgx1[ids_y])
            ok_rx = rx0 <= rx1
            if np.any(ok_rx):
                ids_y, cy, rx0, rx1 = ids_y[ok_rx], cy[ok_rx], rx0[ok_rx], rx1[ok_rx]
                ps, pc = _collect_rect_pairs(
                    np.arange(len(ids_y), dtype=np.intp),
                    cx0=np.maximum((rx0 >> 3) - bx, 0),
                    cx1=np.minimum((rx1 >> 3) - bx, at_max_x),
                    cy0=cy,
                    cy1=cy,
                    at=grid.at,
                    grid_idx=grid.grid_idx,
                )
                if len(ps):
                    orig_i = ids_y[ps]
                    b = ex_y_val[orig_i] & 7
                    ax = grid.cells[pc, 0:1] * _OPENING_CELL + _SIDE[None, :]
                    mx = (ax >= rx0[ps, None]) & (ax <= rx1[ps, None])
                    if np.any(mx):
                        p_sids = box_sids[orig_i]
                        parts.append(
                            (
                                (pc[:, None] * 64 + _SIDE[None, :] * 8 + b[:, None])[mx],
                                np.broadcast_to(idx.lo_z[p_sids, None], mx.shape)[mx],
                                np.broadcast_to(idx.hi_z[p_sids, None], mx.shape)[mx],
                            )
                        )
    return _concat_spans(parts)


def _eval_boxes_vec_5shifts(idx: SolidIndex, box_sids: NDArray[np.intp], grid: _PartGrid) -> tuple[Spans, list[Spans]]:
    """Vectorized unshifted + 4 diagonal-shifted spans (excluding box interior) for axis-aligned boxes."""
    if not len(box_sids):
        return _empty_spans(), [_empty_spans() for _ in range(4)]
    lx, hx = idx.lo_x[box_sids], idx.hi_x[box_sids]
    ly, hy = idx.lo_y[box_sids], idx.hi_y[box_sids]
    bounds = (
        np.ceil(lx - 0.5).astype(np.int64),
        np.floor(hx - 0.5).astype(np.int64),
        np.ceil(ly - 0.5).astype(np.int64),
        np.floor(hy - 0.5).astype(np.int64),
    )
    unshifted = _eval_boxes_unshifted(idx, box_sids, grid, bounds)
    px0, px1 = np.ceil(lx + (_DIAG_D - 0.5)).astype(np.int64), np.floor(hx + (_DIAG_D - 0.5)).astype(np.int64)
    nx0, nx1 = np.ceil(lx - (_DIAG_D + 0.5)).astype(np.int64), np.floor(hx - (_DIAG_D + 0.5)).astype(np.int64)
    py0, py1 = np.ceil(ly + (_DIAG_D - 0.5)).astype(np.int64), np.floor(hy + (_DIAG_D - 0.5)).astype(np.int64)
    ny0, ny1 = np.ceil(ly - (_DIAG_D + 0.5)).astype(np.int64), np.floor(hy - (_DIAG_D + 0.5)).astype(np.int64)
    diags = [
        _eval_boxes_one_diag(idx, box_sids, grid, bounds, shifted_bounds=(px0, px1, py0, py1), pos_xy=(True, True)),
        _eval_boxes_one_diag(idx, box_sids, grid, bounds, shifted_bounds=(nx0, nx1, ny0, ny1), pos_xy=(False, False)),
        _eval_boxes_one_diag(idx, box_sids, grid, bounds, shifted_bounds=(px0, px1, ny0, ny1), pos_xy=(True, False)),
        _eval_boxes_one_diag(idx, box_sids, grid, bounds, shifted_bounds=(nx0, nx1, py0, py1), pos_xy=(False, True)),
    ]
    return unshifted, diags


def _eval_cvx_one_shift(
    s_i: int,
    bucket: _CvxBucket,
    cid: NDArray[np.int64],
    *,
    col: NDArray[np.int64],
    xy: tuple[NDArray[np.float64], NDArray[np.float64]],
    aabb: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    z_bounds: tuple[NDArray[np.float64], NDArray[np.float64]],
    dots: tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, NDArray[np.float64] | None],
    bufs: tuple[NDArray[np.float64] | None, NDArray[np.float64] | None],
    nzs: tuple[NDArray[np.float64] | None, NDArray[np.float64] | None],
) -> Spans | None:
    """Evaluate one shift (`0` = unshifted, `1..4` = diagonal) for a precomputed convex chunk."""
    x, y = xy
    lx, hx, ly, hy = aabb
    if s_i == 0:
        ok = (x >= lx) & (x <= hx) & (y >= ly) & (y <= hy)
    else:
        ex = x - float(_DIAG_SHIFTS[s_i - 1, 0])
        ey = y - float(_DIAG_SHIFTS[s_i - 1, 1])
        ok = (ex >= lx) & (ex <= hx) & (ey >= ly) & (ey <= hy)
    if not np.any(ok):
        return None
    v_dot, u_dot, d_dot = dots
    if v_dot is not None:
        ok &= (v_dot <= bucket.v_d_shifts[s_i][cid]).all(axis=1)
        if not np.any(ok):
            return None
    lz, hz = z_bounds
    u_buf, d_buf = bufs
    unz, dnz = nzs
    if int(ok.sum()) < (len(ok) * 3) // 4:
        ok_idx = np.flatnonzero(ok)
        cid_ok = cid[ok_idx]
        top = hz[ok_idx]
        if u_dot is not None and unz is not None:
            ct = (bucket.u_d_shifts[s_i][cid_ok] - u_dot[ok_idx]) / unz[ok_idx]
            top = np.minimum(top, ct.min(axis=1))
        bot = lz[ok_idx]
        if d_dot is not None and dnz is not None:
            cb = (bucket.d_d_shifts[s_i][cid_ok] - d_dot[ok_idx]) / dnz[ok_idx]
            bot = np.maximum(bot, cb.max(axis=1))
        full = top > bot
        return (col[ok_idx[full]], bot[full], top[full]) if np.any(full) else None
    if u_dot is not None and u_buf is not None and unz is not None:
        np.subtract(bucket.u_d_shifts[s_i][cid], u_dot, out=u_buf)
        np.divide(u_buf, unz, out=u_buf)
        top = np.minimum(hz, u_buf.min(axis=1))
    else:
        top = hz
    if d_dot is not None and d_buf is not None and dnz is not None:
        np.subtract(bucket.d_d_shifts[s_i][cid], d_dot, out=d_buf)
        np.divide(d_buf, dnz, out=d_buf)
        bot = np.maximum(lz, d_buf.max(axis=1))
    else:
        bot = lz
    full = ok & (top > bot)
    return (col[full], bot[full], top[full]) if np.any(full) else None


def _eval_prism_chunk_5shifts(
    bucket: _CvxBucket,
    cid: NDArray[np.int64],
    col: NDArray[np.int64],
    *,
    xy: tuple[NDArray[np.float64], NDArray[np.float64]],
    aabb: tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]],
    z_bounds: tuple[NDArray[np.float64], NDArray[np.float64]],
    v_dot: NDArray[np.float64] | None,
    out: list[list[Spans]],
) -> None:
    """Evaluate a vertical-prism chunk across all 5 shifts, skipping interior `s_i == 0` points on diagonals."""
    x, y = xy
    lx, hx, ly, hy = aabb
    lz, hz = z_bounds
    ok0 = (x >= lx) & (x <= hx) & (y >= ly) & (y <= hy)
    if v_dot is not None:
        ok0 &= (v_dot <= bucket.v_d[cid]).all(axis=1)
    if np.any(ok0):
        out[0].append((col[ok0], lz[ok0], hz[ok0]))
    rem = ~ok0
    if not np.any(rem):
        return
    cid, col = cid[rem], col[rem]
    x, y = x[rem], y[rem]
    lx, hx, ly, hy = lx[rem], hx[rem], ly[rem], hy[rem]
    lz, hz = lz[rem], hz[rem]
    v_rem = v_dot[rem] if v_dot is not None else None
    for s_i in range(1, 5):
        ex = x - float(_DIAG_SHIFTS[s_i - 1, 0])
        ey = y - float(_DIAG_SHIFTS[s_i - 1, 1])
        ok = (ex >= lx) & (ex <= hx) & (ey >= ly) & (ey <= hy)
        if not np.any(ok):
            continue
        if v_rem is not None:
            ok &= (v_rem <= bucket.v_d_shifts[s_i][cid]).all(axis=1)
            if not np.any(ok):
                continue
        out[s_i].append((col[ok], lz[ok], hz[ok]))


def _eval_cvx_chunk_5shifts(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps: NDArray[np.intp],
    pc: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    out: list[list[Spans]],
) -> None:
    """Evaluate one chunk of `(solid_id, cell_idx)` pairs for a convex bucket across all 5 shifts."""
    sid = np.repeat(ps, 64)
    col = (pc[:, None] * 64 + _OFF_IDX[None, :]).ravel()
    xy = (cells[pc][:, None] * _OPENING_CELL + _OFFSETS[None]).reshape(-1, 2)
    x, y = xy[:, 0], xy[:, 1]
    lx, hx, ly, hy = idx.lo_x[sid], idx.hi_x[sid], idx.lo_y[sid], idx.hi_y[sid]
    keep = (x >= lx - _DIAG_D) & (x <= hx + _DIAG_D) & (y >= ly - _DIAG_D) & (y <= hy + _DIAG_D)
    if not np.any(keep):
        return
    sid, col, x, y = sid[keep], col[keep], x[keep], y[keep]
    lx, hx, ly, hy = lx[keep], hx[keep], ly[keep], hy[keep]
    cid = idx.bucket_pos[sid]

    v_dot: NDArray[np.float64] | None = None
    if bucket.pv:
        v_dot = x[:, None] * bucket.v_nx[cid] + y[:, None] * bucket.v_ny[cid]
        v_ok_pad = (v_dot <= bucket.v_d[cid] + bucket.v_shift_max[cid]).all(axis=1)
        if not np.any(v_ok_pad):
            return
        sid, cid, col = sid[v_ok_pad], cid[v_ok_pad], col[v_ok_pad]
        x, y = x[v_ok_pad], y[v_ok_pad]
        lx, hx, ly, hy = lx[v_ok_pad], hx[v_ok_pad], ly[v_ok_pad], hy[v_ok_pad]
        v_dot = v_dot[v_ok_pad]

    lz, hz = idx.eff_lo_z[sid], idx.eff_hi_z[sid]
    if bucket.pu == 0 and bucket.pd == 0:
        _eval_prism_chunk_5shifts(
            bucket, cid, col, xy=(x, y), aabb=(lx, hx, ly, hy), z_bounds=(lz, hz), v_dot=v_dot, out=out
        )
        return

    u_dot = (x[:, None] * bucket.u_nx[cid] + y[:, None] * bucket.u_ny[cid]) if bucket.pu else None
    unz = bucket.u_nz[cid] if bucket.pu else None
    u_buf = np.empty((len(sid), bucket.pu), np.float64) if bucket.pu else None
    d_dot = (x[:, None] * bucket.d_nx[cid] + y[:, None] * bucket.d_ny[cid]) if bucket.pd else None
    dnz = bucket.d_nz[cid] if bucket.pd else None
    d_buf = np.empty((len(sid), bucket.pd), np.float64) if bucket.pd else None

    for s_i in range(5):
        span = _eval_cvx_one_shift(
            s_i,
            bucket,
            cid,
            col=col,
            xy=(x, y),
            aabb=(lx, hx, ly, hy),
            z_bounds=(lz, hz),
            dots=(v_dot, u_dot, d_dot),
            bufs=(u_buf, d_buf),
            nzs=(unz, dnz),
        )
        if span is not None:
            out[s_i].append(span)


def _gpu_openings_enabled() -> bool:
    """Return True when the GPU 5-shift convex evaluator should be used."""
    from mapgen.sim._hullfield_gpu import gpu_hullfield_available  # noqa: PLC0415

    return gpu_hullfield_available()


def _eval_cvx_bucket_chunk_5shifts(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    pc_c: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    use_gpu: bool,
    out: list[list[Spans]],
) -> None:
    """Prefilter one chunk of convex `(solid_id, cell_idx)` pairs and dispatch to GPU or CPU 5-shift eval."""
    mx = cells[pc_c, 0].astype(np.float64) * _OPENING_CELL + 4.0
    my = cells[pc_c, 1].astype(np.float64) * _OPENING_CELL + 4.0
    c_dot: NDArray[np.float64] | None = None
    if bucket.pv:
        cid_c = idx.bucket_pos[ps_c]
        c_dot = mx[:, None] * bucket.v_nx[cid_c] + my[:, None] * bucket.v_ny[cid_c]
        c_rad = bucket.v_cell_rad[cid_c]
        c_vd = bucket.v_d[cid_c]
        may_hit = (c_dot <= c_vd + bucket.v_shift_max[cid_c] + c_rad).all(axis=1)
        if not np.any(may_hit):
            return
        if not np.all(may_hit):
            ps_c, pc_c = ps_c[may_hit], pc_c[may_hit]
            c_dot, c_rad, c_vd = c_dot[may_hit], c_rad[may_hit], c_vd[may_hit]
            mx, my = mx[may_hit], my[may_hit]
        if bucket.pu == 0 and bucket.pd == 0:
            full_in = (
                (mx - 3.5 >= idx.lo_x[ps_c])
                & (mx + 3.5 <= idx.hi_x[ps_c])
                & (my - 3.5 >= idx.lo_y[ps_c])
                & (my + 3.5 <= idx.hi_y[ps_c])
                & (c_dot <= c_vd - c_rad).all(axis=1)
            )
            if np.any(full_in):
                f_ps, f_pc = ps_c[full_in], pc_c[full_in]
                out[0].append(
                    (
                        (f_pc[:, None] * 64 + _OFF_IDX[None, :]).ravel(),
                        np.repeat(idx.eff_lo_z[f_ps], 64),
                        np.repeat(idx.eff_hi_z[f_ps], 64),
                    )
                )
                if np.all(full_in):
                    return
                rem_c = ~full_in
                ps_c, pc_c = ps_c[rem_c], pc_c[rem_c]
                mx, my = mx[rem_c], my[rem_c]
                c_dot = c_dot[rem_c]
    if use_gpu and len(ps_c) >= 64 and bucket.pv <= 24:
        from mapgen.geometry._openings_gpu import eval_cvx_pairs_5shifts_gpu  # noqa: PLC0415

        if eval_cvx_pairs_5shifts_gpu(idx, bucket, ps_c, pc_c, cells=cells, mx=mx, my=my, c_dot=c_dot, out=out):
            return
    for sub in range(0, len(ps_c), _CVX_PAIR_CHUNK):
        _eval_cvx_chunk_5shifts(
            idx, bucket, ps_c[sub : sub + _CVX_PAIR_CHUNK], pc_c[sub : sub + _CVX_PAIR_CHUNK], cells=cells, out=out
        )


def _eval_cvx_batched_5shifts(
    idx: SolidIndex, cvx_sids: NDArray[np.intp], grid: _PartGrid
) -> tuple[Spans, list[Spans]]:
    """Evaluate all plane-count buckets of non-axis-box convex solids across unshifted + 4 diagonal shifts."""
    if not len(cvx_sids):
        return _empty_spans(), [_empty_spans() for _ in range(4)]
    out: list[list[Spans]] = [[] for _ in range(5)]
    bx, by = int(grid.base[0]), int(grid.base[1])
    at_max_x, at_max_y = grid.at.shape[0] - 1, grid.at.shape[1] - 1
    bids = idx.bucket_id[cvx_sids]
    use_gpu = _gpu_openings_enabled()
    chunk_step = 16384 if use_gpu else (_CVX_PAIR_CHUNK * 4)
    for bi, bucket in enumerate(idx.buckets):
        if bucket is None:
            continue
        sub_sids = cvx_sids[bids == bi]
        if not len(sub_sids):
            continue
        all_ps, all_pc = _collect_rect_pairs(
            sub_sids,
            cx0=np.maximum(np.floor((idx.lo_x[sub_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, 0),
            cx1=np.minimum(np.floor((idx.hi_x[sub_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
            cy0=np.maximum(np.floor((idx.lo_y[sub_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, 0),
            cy1=np.minimum(np.floor((idx.hi_y[sub_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, at_max_y),
            at=grid.at,
            grid_idx=grid.grid_idx,
        )
        for start in range(0, len(all_ps), chunk_step):
            _eval_cvx_bucket_chunk_5shifts(
                idx,
                bucket,
                all_ps[start : start + chunk_step],
                all_pc[start : start + chunk_step],
                cells=grid.cells,
                use_gpu=use_gpu,
                out=out,
            )
    res = [_concat_spans(out[i]) for i in range(5)]
    return res[0], res[1:]


def _eval_border_cvx_chunk(
    idx: SolidIndex,
    sid: NDArray[np.intp],
    col: NDArray[np.int64],
    x: NDArray[np.float64],
    y: NDArray[np.float64],
) -> list[Spans]:
    """Evaluate convex solid points in one border chunk across plane-count buckets."""
    parts: list[Spans] = []
    bids = idx.bucket_id[sid]
    for bi, bucket in enumerate(idx.buckets):
        if bucket is None:
            continue
        bm = bids == bi
        if not np.any(bm):
            continue
        cs, cc, cx, cy = sid[bm], col[bm], x[bm], y[bm]
        cid = idx.bucket_pos[cs]
        if bucket.pv:
            ok = (cx[:, None] * bucket.v_nx[cid] + cy[:, None] * bucket.v_ny[cid] <= bucket.v_d[cid]).all(axis=1)
            if not np.any(ok):
                continue
            cs, cid, cc, cx, cy = cs[ok], cid[ok], cc[ok], cx[ok], cy[ok]
        bot, top = idx.eff_lo_z[cs].copy(), idx.eff_hi_z[cs].copy()
        if bucket.pu:
            ct = (bucket.u_d[cid] - (cx[:, None] * bucket.u_nx[cid] + cy[:, None] * bucket.u_ny[cid])) / bucket.u_nz[
                cid
            ]
            np.minimum(top, ct.min(axis=1), out=top)
        if bucket.pd:
            cb = (bucket.d_d[cid] - (cx[:, None] * bucket.d_nx[cid] + cy[:, None] * bucket.d_ny[cid])) / bucket.d_nz[
                cid
            ]
            np.maximum(bot, cb.max(axis=1), out=bot)
        full = top > bot
        if np.any(full):
            parts.append((cc[full], bot[full], top[full]))
    return parts


def _eval_border_vec(
    idx: SolidIndex,
    solid_ids: NDArray[np.intp],
    grid: _PartGrid,
    spec: _BorderSpec,
) -> Spans:
    """Vectorized grid-indexed evaluation of border columns whose axis neighbor is outside `part`."""
    if not len(solid_ids):
        return _empty_spans()
    at_max_x, at_max_y = spec.b_at.shape[0] - 1, spec.b_at.shape[1] - 1
    bx, by = int(grid.base[0]), int(grid.base[1])
    sx, sy = float(spec.shift[0]), float(spec.shift[1])
    eval_off = spec.offsets - spec.shift

    all_ps, all_pc = _collect_rect_pairs(
        solid_ids,
        cx0=np.maximum(np.floor((idx.lo_x[solid_ids] + sx) / _OPENING_CELL).astype(np.int64) - bx, 0),
        cx1=np.minimum(np.floor((idx.hi_x[solid_ids] + sx) / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
        cy0=np.maximum(np.floor((idx.lo_y[solid_ids] + sy) / _OPENING_CELL).astype(np.int64) - by, 0),
        cy1=np.minimum(np.floor((idx.hi_y[solid_ids] + sy) / _OPENING_CELL).astype(np.int64) - by, at_max_y),
        at=spec.b_at,
        grid_idx=spec.b_idx,
    )
    if not len(all_ps):
        return _empty_spans()

    parts: list[Spans] = []
    for start in range(0, len(all_ps), _BORDER_PAIR_CHUNK):
        ps, pc = all_ps[start : start + _BORDER_PAIR_CHUNK], all_pc[start : start + _BORDER_PAIR_CHUNK]
        sid = np.repeat(ps, _OPENING_CELL)
        col = (pc[:, None] * 64 + spec.inner_cols[None, :]).ravel()
        xy = (grid.cells[pc][:, None] * _OPENING_CELL + eval_off[None]).reshape(-1, 2)
        x, y = xy[:, 0], xy[:, 1]
        keep = (x >= idx.lo_x[sid]) & (x <= idx.hi_x[sid]) & (y >= idx.lo_y[sid]) & (y <= idx.hi_y[sid])
        if not np.any(keep):
            continue
        sid, col, x, y = sid[keep], col[keep], x[keep], y[keep]
        is_b = idx.is_box[sid]
        if np.any(is_b):
            bs = sid[is_b]
            parts.append((col[is_b], idx.lo_z[bs], idx.hi_z[bs]))
        cvx_m = ~is_b
        if np.any(cvx_m):
            parts.extend(_eval_border_cvx_chunk(idx, sid[cvx_m], col[cvx_m], x[cvx_m], y[cvx_m]))
    return _concat_spans(parts)


def _eval_all_5shifts(
    idx: SolidIndex,
    solid_ids: NDArray[np.intp],
    grid: _PartGrid,
    both_spans_fn: Any,
) -> tuple[Spans, list[Spans]]:
    is_b = idx.is_box[solid_ids]
    b_un, b_dg = _eval_boxes_vec_5shifts(idx, solid_ids[is_b], grid)
    c_un, c_dg = _eval_cvx_batched_5shifts(idx, solid_ids[~is_b], grid)
    un = both_spans_fn(b_un, c_un) if (len(b_un[0]) and len(c_un[0])) else (b_un if len(b_un[0]) else c_un)
    dg = [
        both_spans_fn(b_dg[i], c_dg[i])
        if (len(b_dg[i][0]) and len(c_dg[i][0]))
        else (b_dg[i] if len(b_dg[i][0]) else c_dg[i])
        for i in range(4)
    ]
    return un, dg


def _axis_neighbor_specs(
    grid: _PartGrid,
) -> tuple[tuple[NDArray[np.int64], NDArray[np.int64], _BorderSpec, _BorderSpec], ...]:
    """Build column-remap tables and missing-neighbor border specs for the X and Y crack axes."""
    n_cells = len(grid.cells)
    n_cols = n_cells * 64
    bx, by = int(grid.base[0]), int(grid.base[1])
    w, h = grid.at.shape
    cx, cy = grid.cells[:, 0] - bx, grid.cells[:, 1] - by

    cell_right = np.full(n_cells, -1, np.int64)
    ok = cx + 1 < w
    cell_right[ok] = grid.at[cx[ok] + 1, cy[ok]]
    cell_left = np.full(n_cells, -1, np.int64)
    ok = cx > 0
    cell_left[ok] = grid.at[cx[ok] - 1, cy[ok]]
    cell_up = np.full(n_cells, -1, np.int64)
    ok = cy + 1 < h
    cell_up[ok] = grid.at[cx[ok], cy[ok] + 1]
    cell_down = np.full(n_cells, -1, np.int64)
    ok = cy > 0
    cell_down[ok] = grid.at[cx[ok], cy[ok] - 1]

    c_i = np.arange(n_cells, dtype=np.int64)
    hr, hl, hu, hd = cell_right >= 0, cell_left >= 0, cell_up >= 0, cell_down >= 0

    to_r = np.full((n_cells, 8, 8), -1, np.int64)
    to_r[:, :7, :] = c_i[:, None, None] * 64 + (np.arange(1, 8)[None, :, None] * 8) + _SIDE[None, None, :]
    to_r[hr, 7, :] = cell_right[hr, None] * 64 + _SIDE[None, :]

    to_l = np.full((n_cells, 8, 8), -1, np.int64)
    to_l[:, 1:, :] = c_i[:, None, None] * 64 + (np.arange(0, 7)[None, :, None] * 8) + _SIDE[None, None, :]
    to_l[hl, 0, :] = cell_left[hl, None] * 64 + 7 * 8 + _SIDE[None, :]

    to_u = np.full((n_cells, 8, 8), -1, np.int64)
    to_u[:, :, :7] = c_i[:, None, None] * 64 + (_SIDE[None, :, None] * 8) + np.arange(1, 8)[None, None, :]
    to_u[hu, :, 7] = cell_up[hu, None] * 64 + _SIDE[None, :] * 8

    to_d = np.full((n_cells, 8, 8), -1, np.int64)
    to_d[:, :, 1:] = c_i[:, None, None] * 64 + (_SIDE[None, :, None] * 8) + np.arange(0, 7)[None, None, :]
    to_d[hd, :, 0] = cell_down[hd, None] * 64 + _SIDE[None, :] * 8 + 7

    def _b_spec(
        missing_mask: NDArray[np.bool_],
        shift: NDArray[np.float64],
        offsets: NDArray[np.float64],
        cols: NDArray[np.int64],
    ) -> _BorderSpec:
        b = np.full(grid.at.shape, -1, np.int64)
        ids = np.flatnonzero(missing_mask)
        if len(ids):
            b[cx[ids], cy[ids]] = ids
        return _BorderSpec(b, _build_grid_index(b), shift, offsets, cols)

    x_vec, y_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    return (
        (
            to_r.reshape(n_cols),
            to_l.reshape(n_cols),
            _b_spec(~hl, x_vec, _B_OFF_AX, _B_COL_AX),
            _b_spec(~hr, -x_vec, _B_OFF_BX, _B_COL_BX),
        ),
        (
            to_u.reshape(n_cols),
            to_d.reshape(n_cols),
            _b_spec(~hd, y_vec, _B_OFF_AY, _B_COL_AY),
            _b_spec(~hu, -y_vec, _B_OFF_BY, _B_COL_BY),
        ),
    )


def _remap_and_prune(
    base_spans: Spans,
    table: NDArray[np.int64],
    border: Spans,
    *,
    cover: Spans,
    meta: tuple[NDArray[np.int64], NDArray[np.int64]],
    ops: _SpanOps,
) -> Spans:
    dst = table[base_spans[0]]
    ok_d = dst >= 0
    remapped = _drop_covered((dst[ok_d], base_spans[1][ok_d], base_spans[2][ok_d]), cover, meta)
    if len(border[0]):
        b_pruned = _drop_covered(border, cover, meta)
        if len(b_pruned[0]):
            b_m = ops.merge_spans(b_pruned)
            return ops.both_spans(remapped, b_m) if len(remapped[0]) else b_m
    return remapped


def _accumulate_axis_cracks(
    v_idx: SolidIndex,
    c_idx: SolidIndex,
    grid: _PartGrid,
    *,
    v_ids: NDArray[np.intp],
    c_ids: NDArray[np.intp],
    seen: Spans,
    seen_meta: tuple[NDArray[np.int64], NDArray[np.int64]],
    all_unshifted: Spans,
    all_meta: tuple[NDArray[np.int64], NDArray[np.int64]],
    has_clip_unshifted: bool,
    seen_parts: list[Spans],
    every_parts: list[Spans],
    ops: _SpanOps,
) -> bool:
    """Append X and Y crack spans to `seen_parts`/`every_parts`; return whether clip cracks differed."""
    has_clips = len(c_ids) > 0
    n_cols = len(grid.cells) * 64
    mover_differs = False
    for to_a, to_b, spec_a, spec_b in _axis_neighbor_specs(grid):
        va_b = _eval_border_vec(v_idx, v_ids, grid, spec_a)
        vb_b = _eval_border_vec(v_idx, v_ids, grid, spec_b)
        ahead_v = _remap_and_prune(seen, to_a, va_b, cover=seen, meta=seen_meta, ops=ops)
        behind_v = _remap_and_prune(seen, to_b, vb_b, cover=seen, meta=seen_meta, ops=ops)
        av_i, bv_i = _intersect_pair_cols(ahead_v, behind_v, n_cols)
        sh_v = ops.shared_spans(av_i, bv_i, other_sorted=False) if len(av_i[0]) else _empty_spans()
        if len(sh_v[0]):
            seen_parts.append(sh_v)
        if has_clips:
            ca_b = _eval_border_vec(c_idx, c_ids, grid, spec_a)
            cb_b = _eval_border_vec(c_idx, c_ids, grid, spec_b)
            if has_clip_unshifted or len(ca_b[0]) or len(cb_b[0]):
                ahead_a = _remap_and_prune(
                    all_unshifted, to_a, ops.both_spans(va_b, ca_b), cover=all_unshifted, meta=all_meta, ops=ops
                )
                behind_a = _remap_and_prune(
                    all_unshifted, to_b, ops.both_spans(vb_b, cb_b), cover=all_unshifted, meta=all_meta, ops=ops
                )
                aa_i, ba_i = _intersect_pair_cols(ahead_a, behind_a, n_cols)
                sh_a = ops.shared_spans(aa_i, ba_i, other_sorted=False) if len(aa_i[0]) else _empty_spans()
                if len(sh_a[0]):
                    every_parts.append(sh_a)
                    mover_differs = True
            elif len(sh_v[0]):
                every_parts.append(sh_v)
    return mover_differs


def _col_mask(spans: Spans, n_cols: int) -> NDArray[np.bool_]:
    mask = np.zeros(n_cols, np.bool_)
    if len(spans[0]):
        mask[spans[0]] = True
    return mask


def _accumulate_diag_pair_with_clips(
    va_raw: Spans,
    vb_raw: Spans,
    ca_raw: Spans,
    cb_raw: Spans,
    *,
    n_cols: int,
    seen: Spans,
    seen_meta: tuple[NDArray[np.int64], NDArray[np.int64]],
    all_unshifted: Spans,
    all_meta: tuple[NDArray[np.int64], NDArray[np.int64]],
    seen_parts: list[Spans],
    every_parts: list[Spans],
    ops: _SpanOps,
) -> bool:
    """Process one diagonal crack direction when clip spans are present."""
    has_va, has_vb = _col_mask(va_raw, n_cols), _col_mask(vb_raw, n_cols)
    both_all = (has_va | _col_mask(ca_raw, n_cols)) & (has_vb | _col_mask(cb_raw, n_cols))
    if not np.any(both_all):
        return False

    ahead_v = ops.merge_spans(_drop_covered(_filter_spans_by_mask(va_raw, both_all), seen, seen_meta))
    behind_v = ops.merge_spans(_drop_covered(_filter_spans_by_mask(vb_raw, both_all), seen, seen_meta))
    both_v = has_va & has_vb
    if np.any(both_v):
        sh_v = ops.shared_spans(
            _filter_spans_by_mask(ahead_v, both_v),
            _filter_spans_by_mask(behind_v, both_v),
            other_sorted=True,
        )
        if len(sh_v[0]):
            seen_parts.append(sh_v)

    ca_p = _drop_covered(_filter_spans_by_mask(ca_raw, both_all), all_unshifted, all_meta)
    cb_p = _drop_covered(_filter_spans_by_mask(cb_raw, both_all), all_unshifted, all_meta)
    va_a = _drop_covered(ahead_v, all_unshifted, all_meta) if all_unshifted is not seen else ahead_v
    vb_a = _drop_covered(behind_v, all_unshifted, all_meta) if all_unshifted is not seen else behind_v
    ahead_a = ops.merge_spans(ops.both_spans(va_a, ca_p)) if len(ca_p[0]) else va_a
    behind_a = ops.merge_spans(ops.both_spans(vb_a, cb_p)) if len(cb_p[0]) else vb_a
    sh_a = ops.shared_spans(ahead_a, behind_a, other_sorted=True)
    if len(sh_a[0]):
        every_parts.append(sh_a)
        return True
    return False


def _accumulate_diag_cracks(
    v_diags: list[Spans],
    c_diags: list[Spans],
    *,
    n_cols: int,
    seen: Spans,
    seen_meta: tuple[NDArray[np.int64], NDArray[np.int64]],
    all_unshifted: Spans,
    all_meta: tuple[NDArray[np.int64], NDArray[np.int64]],
    seen_parts: list[Spans],
    every_parts: list[Spans],
    ops: _SpanOps,
) -> bool:
    """Append diagonal crack spans to `seen_parts`/`every_parts`; return whether clip cracks differed."""
    has_clips = len(c_diags) > 0
    mover_differs = False
    for d_i in range(2):
        va_raw, vb_raw = v_diags[2 * d_i], v_diags[2 * d_i + 1]
        ca_raw = c_diags[2 * d_i] if has_clips else _empty_spans()
        cb_raw = c_diags[2 * d_i + 1] if has_clips else _empty_spans()
        if has_clips and (len(ca_raw[0]) > 0 or len(cb_raw[0]) > 0):
            mover_differs |= _accumulate_diag_pair_with_clips(
                va_raw,
                vb_raw,
                ca_raw,
                cb_raw,
                n_cols=n_cols,
                seen=seen,
                seen_meta=seen_meta,
                all_unshifted=all_unshifted,
                all_meta=all_meta,
                seen_parts=seen_parts,
                every_parts=every_parts,
                ops=ops,
            )
            continue
        va_i, vb_i = _intersect_pair_cols(va_raw, vb_raw, n_cols)
        if not len(va_i[0]):
            continue
        ahead_v = ops.merge_spans(_drop_covered(va_i, seen, seen_meta))
        behind_v = ops.merge_spans(_drop_covered(vb_i, seen, seen_meta))
        sh_v = ops.shared_spans(ahead_v, behind_v, other_sorted=True)
        if len(sh_v[0]):
            seen_parts.append(sh_v)
            if has_clips:
                every_parts.append(sh_v)
    return mover_differs


# Number of spatial cell chunks pooled per GPU convex-evaluation wave (bounds peak RAM while filling 16384-pair waves).
_OPENING_GPU_WAVE_PARTS: Final = 8


@dataclass
class _WavePartState:
    """Intermediate Stage-A state for one spatial cell chunk in `opening_rows_batch_gpu`."""

    grid: _PartGrid
    v_ids: NDArray[np.intp]
    c_ids: NDArray[np.intp]
    b_v: tuple[Spans, list[Spans]]
    b_c: tuple[Spans, list[Spans]] | None
    cvx_v_out: list[list[Spans]]
    cvx_c_out: list[list[Spans]] | None
    pending_v: dict[
        int,
        tuple[
            NDArray[np.intp], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None
        ],
    ]
    pending_c: dict[
        int,
        tuple[
            NDArray[np.intp], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None
        ],
    ]


def _prefilter_cvx_bucket_pairs(
    idx: SolidIndex,
    bucket: _CvxBucket,
    ps_c: NDArray[np.intp],
    pc_c: NDArray[np.int64],
    *,
    cells: NDArray[np.int64],
    out: list[list[Spans]],
) -> (
    tuple[NDArray[np.intp], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None]
    | None
):
    """Run cell-center `may_hit` and prism `full_in` prefilter; return remaining pairs for GPU/CPU eval."""
    mx = cells[pc_c, 0].astype(np.float64) * _OPENING_CELL + 4.0
    my = cells[pc_c, 1].astype(np.float64) * _OPENING_CELL + 4.0
    c_dot: NDArray[np.float64] | None = None
    if bucket.pv:
        cid_c = idx.bucket_pos[ps_c]
        c_dot = mx[:, None] * bucket.v_nx[cid_c] + my[:, None] * bucket.v_ny[cid_c]
        c_rad = bucket.v_cell_rad[cid_c]
        c_vd = bucket.v_d[cid_c]
        may_hit = (c_dot <= c_vd + bucket.v_shift_max[cid_c] + c_rad).all(axis=1)
        if not np.any(may_hit):
            return None
        if not np.all(may_hit):
            ps_c, pc_c = ps_c[may_hit], pc_c[may_hit]
            c_dot, c_rad, c_vd = c_dot[may_hit], c_rad[may_hit], c_vd[may_hit]
            mx, my = mx[may_hit], my[may_hit]
        if bucket.pu == 0 and bucket.pd == 0:
            full_in = (
                (mx - 3.5 >= idx.lo_x[ps_c])
                & (mx + 3.5 <= idx.hi_x[ps_c])
                & (my - 3.5 >= idx.lo_y[ps_c])
                & (my + 3.5 <= idx.hi_y[ps_c])
                & (c_dot <= c_vd - c_rad).all(axis=1)
            )
            if np.any(full_in):
                f_ps, f_pc = ps_c[full_in], pc_c[full_in]
                out[0].append(
                    (
                        (f_pc[:, None] * 64 + _OFF_IDX[None, :]).ravel(),
                        np.repeat(idx.eff_lo_z[f_ps], 64),
                        np.repeat(idx.eff_hi_z[f_ps], 64),
                    )
                )
                if np.all(full_in):
                    return None
                rem_c = ~full_in
                ps_c, pc_c = ps_c[rem_c], pc_c[rem_c]
                mx, my = mx[rem_c], my[rem_c]
                c_dot = c_dot[rem_c]
    return ps_c, pc_c, mx, my, c_dot


def _collect_part_cvx_pending(
    idx: SolidIndex,
    cvx_sids: NDArray[np.intp],
    grid: _PartGrid,
    out: list[list[Spans]],
) -> dict[
    int,
    tuple[NDArray[np.intp], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None],
]:
    """Collect and prefilter convex pairs per bucket for one part; evaluate unsupported `pv > 24` buckets on CPU."""
    pending: dict[
        int,
        tuple[
            NDArray[np.intp], NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64] | None
        ],
    ] = {}
    if not len(cvx_sids):
        return pending
    bx, by = int(grid.base[0]), int(grid.base[1])
    at_max_x, at_max_y = grid.at.shape[0] - 1, grid.at.shape[1] - 1
    bids = idx.bucket_id[cvx_sids]
    for bi, bucket in enumerate(idx.buckets):
        if bucket is None:
            continue
        sub_sids = cvx_sids[bids == bi]
        if not len(sub_sids):
            continue
        all_ps, all_pc = _collect_rect_pairs(
            sub_sids,
            cx0=np.maximum(np.floor((idx.lo_x[sub_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, 0),
            cx1=np.minimum(np.floor((idx.hi_x[sub_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - bx, at_max_x),
            cy0=np.maximum(np.floor((idx.lo_y[sub_sids] - _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, 0),
            cy1=np.minimum(np.floor((idx.hi_y[sub_sids] + _DIAG_D) / _OPENING_CELL).astype(np.int64) - by, at_max_y),
            at=grid.at,
            grid_idx=grid.grid_idx,
        )
        if not len(all_ps):
            continue
        rem = _prefilter_cvx_bucket_pairs(idx, bucket, all_ps, all_pc, cells=grid.cells, out=out)
        if rem is None:
            continue
        if bucket.pv > 24:
            ps_r, pc_r = rem[0], rem[1]
            for sub in range(0, len(ps_r), _CVX_PAIR_CHUNK):
                _eval_cvx_chunk_5shifts(
                    idx,
                    bucket,
                    ps_r[sub : sub + _CVX_PAIR_CHUNK],
                    pc_r[sub : sub + _CVX_PAIR_CHUNK],
                    cells=grid.cells,
                    out=out,
                )
        else:
            pending[bi] = rem
    return pending


def _prepare_wave_part(v_idx: SolidIndex, c_idx: SolidIndex, part: NDArray[np.int64], ops: _SpanOps) -> _WavePartState:
    """Stage A for one part: build spatial grid, evaluate boxes, and prefilter convex pairs."""
    base, at = ops.cell_grid(part)
    grid = _PartGrid(part, base, at, _build_grid_index(at))
    lo_x, lo_y = float(part[:, 0].min() - 1) * _OPENING_CELL, float(part[:, 1].min() - 1) * _OPENING_CELL
    hi_x, hi_y = float(part[:, 0].max() + 2) * _OPENING_CELL, float(part[:, 1].max() + 2) * _OPENING_CELL
    v_ids = v_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)
    c_ids = c_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)

    v_is_b = v_idx.is_box[v_ids]
    b_v = _eval_boxes_vec_5shifts(v_idx, v_ids[v_is_b], grid)
    cvx_v_out: list[list[Spans]] = [[] for _ in range(5)]
    pending_v = _collect_part_cvx_pending(v_idx, v_ids[~v_is_b], grid, cvx_v_out)

    if len(c_ids) > 0:
        c_is_b = c_idx.is_box[c_ids]
        b_c: tuple[Spans, list[Spans]] | None = _eval_boxes_vec_5shifts(c_idx, c_ids[c_is_b], grid)
        cvx_c_out: list[list[Spans]] | None = [[] for _ in range(5)]
        pending_c = _collect_part_cvx_pending(c_idx, c_ids[~c_is_b], grid, cvx_c_out)
    else:
        b_c = None
        cvx_c_out = None
        pending_c = {}

    return _WavePartState(grid, v_ids, c_ids, b_v, b_c, cvx_v_out, cvx_c_out, pending_v, pending_c)


def _dispatch_wave_cvx_gpu(
    idx: SolidIndex,
    wave_states: Sequence[_WavePartState],
    *,
    is_clip: bool,
    wave_cells: NDArray[np.int64],
    cell_offsets: NDArray[np.int64],
) -> None:
    """Stage B (main thread, zero lock contention): pool convex pairs across wave parts into large GPU waves."""
    from mapgen.geometry._openings_gpu import GPU_CVX_MIN_PAIRS, eval_cvx_pairs_5shifts_gpu  # noqa: PLC0415

    per_part_out: list[list[list[Spans]]] = [
        (st.cvx_c_out if st.cvx_c_out is not None else [[] for _ in range(5)]) if is_clip else st.cvx_v_out
        for st in wave_states
    ]
    for bi, bucket in enumerate(idx.buckets):
        if bucket is None:
            continue
        entries: list[
            tuple[
                int,
                NDArray[np.intp],
                NDArray[np.int64],
                NDArray[np.float64],
                NDArray[np.float64],
                NDArray[np.float64] | None,
            ]
        ] = []
        total_pairs = 0
        for p_local, st in enumerate(wave_states):
            pend = st.pending_c if is_clip else st.pending_v
            item = pend.get(bi)
            if item is not None:
                entries.append((p_local, *item))
                total_pairs += len(item[0])
        if total_pairs == 0:
            continue
        if total_pairs < GPU_CVX_MIN_PAIRS:
            for p_local, ps_r, pc_r, _, _, _ in entries:
                for sub in range(0, len(ps_r), _CVX_PAIR_CHUNK):
                    _eval_cvx_chunk_5shifts(
                        idx,
                        bucket,
                        ps_r[sub : sub + _CVX_PAIR_CHUNK],
                        pc_r[sub : sub + _CVX_PAIR_CHUNK],
                        cells=wave_states[p_local].grid.cells,
                        out=per_part_out[p_local],
                    )
            continue
        all_ps = np.concatenate([e[1] for e in entries])
        all_pc = np.concatenate([e[2] + cell_offsets[e[0]] for e in entries])
        all_mx = np.concatenate([e[3] for e in entries])
        all_my = np.concatenate([e[4] for e in entries])
        all_c_dot = np.concatenate([e[5] for e in entries if e[5] is not None], axis=0) if bucket.pv else None
        part_owner = np.concatenate([np.full(len(e[1]), e[0], dtype=np.intp) for e in entries])
        eval_cvx_pairs_5shifts_gpu(
            idx,
            bucket,
            all_ps,
            all_pc,
            cells=wave_cells,
            mx=all_mx,
            my=all_my,
            c_dot=all_c_dot,
            part_owner=part_owner,
            cell_offsets=cell_offsets,
            per_part_out=per_part_out,
        )


def _combine_box_and_cvx(
    box_res: tuple[Spans, list[Spans]], cvx_out: list[list[Spans]], both_spans_fn: Any
) -> tuple[Spans, list[Spans]]:
    b_un, b_dg = box_res
    c_un = _concat_spans(cvx_out[0])
    c_dg = [_concat_spans(cvx_out[i]) for i in range(1, 5)]
    un = both_spans_fn(b_un, c_un) if (len(b_un[0]) and len(c_un[0])) else (b_un if len(b_un[0]) else c_un)
    dg = [
        both_spans_fn(b_dg[i], c_dg[i])
        if (len(b_dg[i][0]) and len(c_dg[i][0]))
        else (b_dg[i] if len(b_dg[i][0]) else c_dg[i])
        for i in range(4)
    ]
    return un, dg


def _finish_opening_rows(
    v_idx: SolidIndex,
    c_idx: SolidIndex,
    grid: _PartGrid,
    *,
    v_ids: NDArray[np.intp],
    c_ids: NDArray[np.intp],
    seen_raw: Spans,
    v_diags: list[Spans],
    clip_raw: Spans,
    c_diags: list[Spans],
    ops: _SpanOps,
) -> dict[bool, tuple[NDArray[Any], ...]]:
    """Stage C: merge 5-shift spans, compute axis/diagonal cracks, and quantize `_empty_rows` for one part."""
    part = grid.cells
    n_cols = len(part) * 64
    seen = ops.merge_spans(seen_raw)
    seen_meta = _cover_meta(seen, n_cols)

    has_clips = len(c_ids) > 0
    if has_clips:
        clip_pruned = _drop_covered(clip_raw, seen, seen_meta)
        if len(clip_pruned[0]):
            all_unshifted = _merge_into_merged(seen, clip_pruned, n_cols, ops.merge_spans)
            all_meta = _cover_meta(all_unshifted, n_cols)
        else:
            all_unshifted, all_meta = seen, seen_meta
    else:
        clip_pruned, all_unshifted, all_meta = _empty_spans(), seen, seen_meta

    seen_parts: list[Spans] = [seen]
    every_parts: list[Spans] = [all_unshifted] if has_clips else []
    has_clip_unshifted = len(clip_pruned[0]) > 0
    mover_differs = has_clip_unshifted
    mover_differs |= _accumulate_axis_cracks(
        v_idx,
        c_idx,
        grid,
        v_ids=v_ids,
        c_ids=c_ids,
        seen=seen,
        seen_meta=seen_meta,
        all_unshifted=all_unshifted,
        all_meta=all_meta,
        has_clip_unshifted=has_clip_unshifted,
        seen_parts=seen_parts,
        every_parts=every_parts,
        ops=ops,
    )
    mover_differs |= _accumulate_diag_cracks(
        v_diags,
        c_diags,
        n_cols=n_cols,
        seen=seen,
        seen_meta=seen_meta,
        all_unshifted=all_unshifted,
        all_meta=all_meta,
        seen_parts=seen_parts,
        every_parts=every_parts,
        ops=ops,
    )

    view_spans = (
        seen
        if len(seen_parts) == 1
        else _merge_into_merged(seen, _concat_spans(seen_parts[1:]), n_cols, ops.merge_spans)
    )
    mover_spans = (
        view_spans
        if (not has_clips or not mover_differs)
        else (
            all_unshifted
            if len(every_parts) == 1
            else _merge_into_merged(all_unshifted, _concat_spans(every_parts[1:]), n_cols, ops.merge_spans)
        )
    )
    rows: dict[bool, tuple[NDArray[Any], ...]] = {}
    for clip, spans in ((False, view_spans), (True, mover_spans)):
        cell, low, high, mask = ops.empty_rows(spans, len(part), merged=True)
        rows[clip] = ops.cell_keys(part[cell]), low, high, mask, np.full(len(cell), clip)
    return rows


def opening_rows_batch_gpu(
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
    max_workers: int = 1,
) -> list[dict[bool, tuple[NDArray[Any], ...]]]:
    """Compute `Openings` rows for `parts` with decoupled main-thread GPU convex waves and CPU thread fan-out."""
    if not parts:
        return []
    ops = _SpanOps(cell_grid_fn, merge_spans_fn, shared_spans_fn, both_spans_fn, empty_rows_fn, cell_keys_fn)
    n_workers = min(max(1, max_workers), len(parts))

    def _finish_state(st: _WavePartState) -> dict[bool, tuple[NDArray[Any], ...]]:
        seen_raw, v_diags = _combine_box_and_cvx(st.b_v, st.cvx_v_out, ops.both_spans)
        if st.b_c is not None and st.cvx_c_out is not None:
            clip_raw, c_diags = _combine_box_and_cvx(st.b_c, st.cvx_c_out, ops.both_spans)
        else:
            clip_raw, c_diags = _empty_spans(), []
        return _finish_opening_rows(
            v_idx,
            c_idx,
            st.grid,
            v_ids=st.v_ids,
            c_ids=st.c_ids,
            seen_raw=seen_raw,
            v_diags=v_diags,
            clip_raw=clip_raw,
            c_diags=c_diags,
            ops=ops,
        )

    out: list[dict[bool, tuple[NDArray[Any], ...]]] = []
    pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
    try:
        for start in range(0, len(parts), _OPENING_GPU_WAVE_PARTS):
            wave = parts[start : start + _OPENING_GPU_WAVE_PARTS]
            if pool is not None and len(wave) > 1:
                states = list(pool.map(lambda p: _prepare_wave_part(v_idx, c_idx, p, ops), wave))
            else:
                states = [_prepare_wave_part(v_idx, c_idx, p, ops) for p in wave]
            wave_cells = np.concatenate([st.grid.cells for st in states], axis=0)
            lengths = np.array([len(st.grid.cells) for st in states], dtype=np.int64)
            cell_offsets = np.empty(len(states), dtype=np.int64)
            cell_offsets[0] = 0
            if len(states) > 1:
                np.cumsum(lengths[:-1], out=cell_offsets[1:])
            _dispatch_wave_cvx_gpu(v_idx, states, is_clip=False, wave_cells=wave_cells, cell_offsets=cell_offsets)
            _dispatch_wave_cvx_gpu(c_idx, states, is_clip=True, wave_cells=wave_cells, cell_offsets=cell_offsets)
            if pool is not None and len(states) > 1:
                out.extend(pool.map(_finish_state, states))
            else:
                out.extend(_finish_state(st) for st in states)
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    return out


def opening_rows_indexed(
    v_idx: SolidIndex,
    c_idx: SolidIndex,
    part: NDArray[np.int64],
    *,
    cell_grid_fn: Any,
    merge_spans_fn: Any,
    shared_spans_fn: Any,
    both_spans_fn: Any,
    empty_rows_fn: Any,
    cell_keys_fn: Any,
) -> dict[bool, tuple[NDArray[Any], ...]]:
    """Compute view (`False`) and mover (`True`) `Openings` rows for one spatial cell chunk `part`."""
    ops = _SpanOps(cell_grid_fn, merge_spans_fn, shared_spans_fn, both_spans_fn, empty_rows_fn, cell_keys_fn)
    base, at = ops.cell_grid(part)
    grid = _PartGrid(part, base, at, _build_grid_index(at))
    lo_x, lo_y = float(part[:, 0].min() - 1) * _OPENING_CELL, float(part[:, 1].min() - 1) * _OPENING_CELL
    hi_x, hi_y = float(part[:, 0].max() + 2) * _OPENING_CELL, float(part[:, 1].max() + 2) * _OPENING_CELL
    v_ids = v_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)
    c_ids = c_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)

    seen_raw, v_diags = _eval_all_5shifts(v_idx, v_ids, grid, ops.both_spans)
    clip_raw, c_diags = (
        _eval_all_5shifts(c_idx, c_ids, grid, ops.both_spans) if len(c_ids) > 0 else (_empty_spans(), [])
    )
    return _finish_opening_rows(
        v_idx,
        c_idx,
        grid,
        v_ids=v_ids,
        c_ids=c_ids,
        seen_raw=seen_raw,
        v_diags=v_diags,
        clip_raw=clip_raw,
        c_diags=c_diags,
        ops=ops,
    )
