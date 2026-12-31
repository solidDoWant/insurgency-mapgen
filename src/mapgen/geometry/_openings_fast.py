"""Vectorized solid indexing and opening-interval evaluation for ``collision.openings_among``.

Produces bit-for-bit identical ``Openings`` to the scalar per-solid ``solid_spans`` + ``crack_spans`` path while
avoiding per-solid Python loops (eliminating GIL contention across threads), reusing unshifted spans for axis-aligned
crack directions via grid-neighbor remapping, pruning spans already covered by unshifted solids, and bucketing
non-axis-box convex solids by plane count so outlier solids do not inflate padding.
"""

from __future__ import annotations

from collections.abc import Sequence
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
class _PartGrid:
    """Spatial lookup grid and cells for one `openings_among` chunk."""

    cells: NDArray[np.int64]
    base: NDArray[np.int64]
    at: NDArray[np.int64]


@dataclass(frozen=True)
class _BorderSpec:
    """Shift and inner-column layout for one axis border of a spatial cell chunk."""

    b_at: NDArray[np.int64]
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
        self.is_box = np.zeros(n, np.bool_)
        self.bucket_id = np.full(n, -1, np.int8)
        self.bucket_pos = np.full(n, -1, np.int64)

        n_buckets = len(_BUCKET_LIMITS) + 1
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
            box = _is_axis_box_fast(nrm, dst, lo, hi)
            self.is_box[i] = box
            if not box:
                nz = nrm[:, 2]
                vert = np.abs(nz) <= 1e-9
                up = nz > 1e-9
                dn = nz < -1e-9
                max_p = max(int(vert.sum()), int(up.sum()), int(dn.sum()))
                bi = next((k for k, lim in enumerate(_BUCKET_LIMITS) if max_p <= lim), n_buckets - 1)
                self.bucket_id[i] = bi
                self.bucket_pos[i] = len(b_v[bi])
                b_v[bi].append((nrm[vert, :2], dst[vert] + _PLANE_EPSILON))
                b_u[bi].append((nrm[up, :2], dst[up] + _PLANE_EPSILON, nz[up]))
                b_d[bi].append((nrm[dn, :2], dst[dn] + _PLANE_EPSILON, nz[dn]))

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
            & (self.hi_z > self.lo_z)
        )


def _collect_rect_pairs(
    sids: NDArray[np.intp],
    *,
    cx0: NDArray[np.int64],
    cx1: NDArray[np.int64],
    cy0: NDArray[np.int64],
    cy1: NDArray[np.int64],
    at: NDArray[np.int64],
) -> tuple[NDArray[np.intp], NDArray[np.int64]]:
    """Vectorized collection of `(solid_id, cell_idx)` pairs overlapping active cells in `at`."""
    valid = (cx0 <= cx1) & (cy0 <= cy1)
    if not np.any(valid):
        return np.zeros(0, np.intp), np.zeros(0, np.int64)
    sids = sids[valid]
    cx0, cx1, cy0, cy1 = cx0[valid], cx1[valid], cy0[valid], cy1[valid]
    nx = cx1 - cx0 + 1
    ny = cy1 - cy0 + 1
    area = nx * ny
    total = int(area.sum())
    if total == 0:
        return np.zeros(0, np.intp), np.zeros(0, np.int64)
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
    shift_xy: tuple[float, float],
) -> Spans:
    """Vectorized exterior L-strip spans for one diagonal shift (`|sx| = |sy| < 1`, at most 1 x-line and 1 y-line)."""
    gx0, gx1, gy0, gy1 = bounds
    sx, sy = shift_xy
    bx, by = int(grid.base[0]), int(grid.base[1])
    at_max_x, at_max_y = grid.at.shape[0] - 1, grid.at.shape[1] - 1
    sgx0 = np.ceil(idx.lo_x[box_sids] + sx - 0.5).astype(np.int64)
    sgx1 = np.floor(idx.hi_x[box_sids] + sx - 0.5).astype(np.int64)
    sgy0 = np.ceil(idx.lo_y[box_sids] + sy - 0.5).astype(np.int64)
    sgy1 = np.floor(idx.hi_y[box_sids] + sy - 0.5).astype(np.int64)
    ok_s = (sgx0 <= sgx1) & (sgy0 <= sgy1)
    if not np.any(ok_s):
        return _empty_spans()
    has_ex_x = ok_s & ((sgx1 > gx1) if sx > 0 else (sgx0 < gx0))
    ex_x_val = sgx1 if sx > 0 else sgx0
    has_ex_y = ok_s & ((sgy1 > gy1) if sy > 0 else (sgy0 < gy0))
    ex_y_val = sgy1 if sy > 0 else sgy0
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
    bounds = (
        np.ceil(idx.lo_x[box_sids] - 0.5).astype(np.int64),
        np.floor(idx.hi_x[box_sids] - 0.5).astype(np.int64),
        np.ceil(idx.lo_y[box_sids] - 0.5).astype(np.int64),
        np.floor(idx.hi_y[box_sids] - 0.5).astype(np.int64),
    )
    unshifted = _eval_boxes_unshifted(idx, box_sids, grid, bounds)
    diags = [
        _eval_boxes_one_diag(idx, box_sids, grid, bounds, (float(_DIAG_SHIFTS[s_i, 0]), float(_DIAG_SHIFTS[s_i, 1])))
        for s_i in range(4)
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
            z_bounds=(idx.lo_z[sid], idx.hi_z[sid]),
            dots=(v_dot, u_dot, d_dot),
            bufs=(u_buf, d_buf),
            nzs=(unz, dnz),
        )
        if span is not None:
            out[s_i].append(span)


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
        )
        for start in range(0, len(all_ps), _CVX_PAIR_CHUNK):
            _eval_cvx_chunk_5shifts(
                idx,
                bucket,
                all_ps[start : start + _CVX_PAIR_CHUNK],
                all_pc[start : start + _CVX_PAIR_CHUNK],
                cells=grid.cells,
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
        bot, top = idx.lo_z[cs].copy(), idx.hi_z[cs].copy()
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

    def _b_at(missing_mask: NDArray[np.bool_]) -> NDArray[np.int64]:
        b = np.full(grid.at.shape, -1, np.int64)
        ids = np.flatnonzero(missing_mask)
        if len(ids):
            b[cx[ids], cy[ids]] = ids
        return b

    x_vec, y_vec = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    return (
        (
            to_r.reshape(n_cols),
            to_l.reshape(n_cols),
            _BorderSpec(_b_at(~hl), x_vec, _B_OFF_AX, _B_COL_AX),
            _BorderSpec(_b_at(~hr), -x_vec, _B_OFF_BX, _B_COL_BX),
        ),
        (
            to_u.reshape(n_cols),
            to_d.reshape(n_cols),
            _BorderSpec(_b_at(~hd), y_vec, _B_OFF_AY, _B_COL_AY),
            _BorderSpec(_b_at(~hu), -y_vec, _B_OFF_BY, _B_COL_BY),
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
    mover_differs = False
    for to_a, to_b, spec_a, spec_b in _axis_neighbor_specs(grid):
        va_b = _eval_border_vec(v_idx, v_ids, grid, spec_a)
        vb_b = _eval_border_vec(v_idx, v_ids, grid, spec_b)
        ahead_v = _remap_and_prune(seen, to_a, va_b, cover=seen, meta=seen_meta, ops=ops)
        behind_v = _remap_and_prune(seen, to_b, vb_b, cover=seen, meta=seen_meta, ops=ops)
        sh_v = ops.shared_spans(ahead_v, behind_v, other_sorted=False)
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
                sh_a = ops.shared_spans(ahead_a, behind_a, other_sorted=False)
                if len(sh_a[0]):
                    every_parts.append(sh_a)
                    mover_differs = True
            elif len(sh_v[0]):
                every_parts.append(sh_v)
    return mover_differs


def _accumulate_diag_cracks(
    v_diags: list[Spans],
    c_diags: list[Spans],
    *,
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
        ahead_v = ops.merge_spans(_drop_covered(v_diags[2 * d_i], seen, seen_meta))
        behind_v = ops.merge_spans(_drop_covered(v_diags[2 * d_i + 1], seen, seen_meta))
        sh_v = ops.shared_spans(ahead_v, behind_v, other_sorted=True)
        if len(sh_v[0]):
            seen_parts.append(sh_v)
        if has_clips:
            ca, cb = c_diags[2 * d_i], c_diags[2 * d_i + 1]
            if len(ca[0]) or len(cb[0]):
                ca_p = _drop_covered(ca, all_unshifted, all_meta)
                cb_p = _drop_covered(cb, all_unshifted, all_meta)
                va_a = _drop_covered(ahead_v, all_unshifted, all_meta) if all_unshifted is not seen else ahead_v
                vb_a = _drop_covered(behind_v, all_unshifted, all_meta) if all_unshifted is not seen else behind_v
                ahead_a = ops.merge_spans(ops.both_spans(va_a, ca_p)) if len(ca_p[0]) else va_a
                behind_a = ops.merge_spans(ops.both_spans(vb_a, cb_p)) if len(cb_p[0]) else vb_a
                sh_a = ops.shared_spans(ahead_a, behind_a, other_sorted=True)
                if len(sh_a[0]):
                    every_parts.append(sh_a)
                    mover_differs = True
            elif len(sh_v[0]):
                every_parts.append(sh_v)
    return mover_differs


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
    grid = _PartGrid(part, base, at)
    n_cols = len(part) * 64
    lo_x, lo_y = float(part[:, 0].min() - 1) * _OPENING_CELL, float(part[:, 1].min() - 1) * _OPENING_CELL
    hi_x, hi_y = float(part[:, 0].max() + 2) * _OPENING_CELL, float(part[:, 1].max() + 2) * _OPENING_CELL
    v_ids = v_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)
    c_ids = c_idx.over_bbox(lo_x, lo_y, hi_x, hi_y)

    seen_raw, v_diags = _eval_all_5shifts(v_idx, v_ids, grid, ops.both_spans)
    seen = ops.merge_spans(seen_raw)
    seen_meta = _cover_meta(seen, n_cols)

    has_clips = len(c_ids) > 0
    if has_clips:
        clip_raw, c_diags = _eval_all_5shifts(c_idx, c_ids, grid, ops.both_spans)
        all_unshifted = ops.merge_spans(ops.both_spans(seen, clip_raw)) if len(clip_raw[0]) else seen
        all_meta = seen_meta if all_unshifted is seen else _cover_meta(all_unshifted, n_cols)
    else:
        clip_raw, c_diags, all_unshifted, all_meta = _empty_spans(), [], seen, seen_meta

    seen_parts: list[Spans] = [seen]
    every_parts: list[Spans] = [all_unshifted] if has_clips else []
    mover_differs = len(clip_raw[0]) > 0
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
        has_clip_unshifted=len(clip_raw[0]) > 0,
        seen_parts=seen_parts,
        every_parts=every_parts,
        ops=ops,
    )
    mover_differs |= _accumulate_diag_cracks(
        v_diags,
        c_diags,
        seen=seen,
        seen_meta=seen_meta,
        all_unshifted=all_unshifted,
        all_meta=all_meta,
        seen_parts=seen_parts,
        every_parts=every_parts,
        ops=ops,
    )

    view_spans = seen if len(seen_parts) == 1 else ops.merge_spans(_concat_spans(seen_parts))
    mover_spans = (
        view_spans
        if (not has_clips or not mover_differs)
        else (all_unshifted if len(every_parts) == 1 else ops.merge_spans(_concat_spans(every_parts)))
    )
    rows: dict[bool, tuple[NDArray[Any], ...]] = {}
    for clip, spans in ((False, view_spans), (True, mover_spans)):
        cell, low, high, mask = ops.empty_rows(spans, len(part), merged=True)
        rows[clip] = ops.cell_keys(part[cell]), low, high, mask, np.full(len(cell), clip)
    return rows
