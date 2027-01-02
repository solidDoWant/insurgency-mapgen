"""Native CUDA C++ (NVRTC + Driver API) acceleration for the `with_openings` pipeline.

Accelerates all three stages of `hullroutes.with_openings` with exact IEEE-754 ``double`` math
(compiled with ``--fmad=false``) for bit-exact parity with the CPU reference implementation:

1. ``opening_cells_with_parts_cuda``: Fused per-column vertical triangle rasterization,
   inside-solid BVH traversal, depth/stretch scanning, solid evaluation, and ``_more_than``.
2. ``openings_among_cuda``: 1-block-per-cell (64 threads) exact ``double`` solid + 4-axis crack
   evaluation, gap quantization, and shared-memory bitmask deduplication.
3. ``unended_columns_cuda``: Fused per-column ``_open_undersides``, ``_left_inside``,
   ``sheet_columns``, ``_to_the_bottom``, and ``_more_than`` reusing GPU buffers from stage 1.
"""

from __future__ import annotations

import itertools
import threading
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

import numpy as np
import numpy.typing as npt

from mapgen.geometry._openings_fast import SolidIndex, opening_rows_indexed
from mapgen.geometry.collision import (
    _CRACK,
    OPENING_CELL,
    CollisionMesh,
    Openings,
    Solid,
    _cell_grid,
    _cell_keys,
    _empty_rows,
    _merge_spans,
    _shared_spans,
    both_spans,
)
from mapgen.sim._cuda_nvrtc import CudaModule, DeviceBuffer, compile_module, cuda_available, cuda_synchronize
from mapgen.sim._cuda_openings_kernels import INSIDE_SOLID_BVH_CUDA, OPENING_FIELDS_CUDA, OPENINGS_AMONG_CUDA

if TYPE_CHECKING:
    from mapgen.sim._hullfield_build import MeshTriangles

_BIN_SIZE: Final[float] = 32.0
_MAX_BINS: Final[int] = 262_144
_CUDA_OPENINGS_MIN_CELLS: Final[int] = 256
_NVRTC_EXACT_OPTS: Final[tuple[str, ...]] = ("--fmad=false",)
_COMPILE_LOCK: Final = threading.Lock()
_MOD_CACHE: dict[str, CudaModule] = {}
_SOLID_SET_CACHE: weakref.WeakKeyDictionary[SolidIndex, _GpuSolidSet] = weakref.WeakKeyDictionary()
_INSIDE_BVH_CACHE: weakref.WeakKeyDictionary[Any, _GpuInsideBvh] = weakref.WeakKeyDictionary()


def _get_module(tag: str, source: str, kernels: Sequence[str], *, exact_fmad: bool = True) -> CudaModule:
    cached = _MOD_CACHE.get(tag)
    if cached is not None:
        return cached
    with _COMPILE_LOCK:
        cached = _MOD_CACHE.get(tag)
        if cached is not None:
            return cached
        opts = _NVRTC_EXACT_OPTS if exact_fmad else ()
        mod = compile_module(source, kernels, options=opts)
        _MOD_CACHE[tag] = mod
        return mod


def _build_bin_grid_2d(
    lo_x: npt.NDArray[np.float64],
    hi_x: npt.NDArray[np.float64],
    lo_y: npt.NDArray[np.float64],
    hi_y: npt.NDArray[np.float64],
    *,
    bin_size: float = _BIN_SIZE,
    pad: float = 0.0,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], float, float, float, int, int]:
    """Build a compact 2D CSR spatial bin grid over XY AABBs."""
    n = len(lo_x)
    if n == 0:
        return np.zeros(1, np.int32), np.zeros(0, np.int32), 0.0, 0.0, 1.0, 0, 0
    lx = lo_x - pad
    hx = hi_x + pad
    ly = lo_y - pad
    hy = hi_y + pad
    gx0 = float(np.floor(lx.min() / bin_size) * bin_size)
    gy0 = float(np.floor(ly.min() / bin_size) * bin_size)
    gx1 = float(np.ceil(hx.max() / bin_size) * bin_size)
    gy1 = float(np.ceil(hy.max() / bin_size) * bin_size)
    bsize = bin_size
    nbx = max(1, int(np.ceil((gx1 - gx0) / bsize)) + 1)
    nby = max(1, int(np.ceil((gy1 - gy0) / bsize)) + 1)
    while nbx * nby > _MAX_BINS:
        bsize *= 2.0
        nbx = max(1, int(np.ceil((gx1 - gx0) / bsize)) + 1)
        nby = max(1, int(np.ceil((gy1 - gy0) / bsize)) + 1)
    inv_b = 1.0 / bsize
    bx0 = np.clip(np.floor((lx - gx0) * inv_b).astype(np.int32), 0, nbx - 1)
    bx1 = np.clip(np.floor((hx - gx0) * inv_b).astype(np.int32), 0, nbx - 1)
    by0 = np.clip(np.floor((ly - gy0) * inv_b).astype(np.int32), 0, nby - 1)
    by1 = np.clip(np.floor((hy - gy0) * inv_b).astype(np.int32), 0, nby - 1)
    sx = bx1 - bx0 + 1
    sy = by1 - by0 + 1
    cnt = sx.astype(np.int64) * sy.astype(np.int64)
    total = int(cnt.sum())
    if total == 0:
        return np.zeros(nbx * nby + 1, np.int32), np.zeros(0, np.int32), gx0, gy0, inv_b, nbx, nby
    owner = np.repeat(np.arange(n, dtype=np.int32), cnt)
    starts = np.empty(n, dtype=np.int64)
    starts[0] = 0
    if n > 1:
        np.cumsum(cnt[:-1], out=starts[1:])
    local = np.arange(total, dtype=np.int64) - np.repeat(starts, cnt)
    dx, dy = np.divmod(local, sy[owner])
    b_idx = (bx0[owner] + dx.astype(np.int32)) * nby + (by0[owner] + dy.astype(np.int32))
    order = np.argsort(b_idx, kind="quicksort")
    bin_ids = np.ascontiguousarray(owner[order], dtype=np.int32)
    counts = np.bincount(b_idx, minlength=nbx * nby).astype(np.int32, copy=False)
    bin_offsets = np.empty(nbx * nby + 1, dtype=np.int32)
    bin_offsets[0] = 0
    np.cumsum(counts, out=bin_offsets[1:])
    return bin_offsets, bin_ids, gx0, gy0, inv_b, nbx, nby


@dataclass
class _GpuSolidSet:
    """Device-resident CSR representation of a ``SolidIndex`` plus 2D spatial bin grid."""

    count: int
    lo_x: DeviceBuffer
    hi_x: DeviceBuffer
    lo_y: DeviceBuffer
    hi_y: DeviceBuffer
    eff_lo_z: DeviceBuffer
    eff_hi_z: DeviceBuffer
    is_box: DeviceBuffer
    v_off: DeviceBuffer
    v_cnt: DeviceBuffer
    u_off: DeviceBuffer
    u_cnt: DeviceBuffer
    d_off: DeviceBuffer
    d_cnt: DeviceBuffer
    v_nx: DeviceBuffer
    v_ny: DeviceBuffer
    v_d: DeviceBuffer
    u_nx: DeviceBuffer
    u_ny: DeviceBuffer
    u_d: DeviceBuffer
    u_nz: DeviceBuffer
    d_nx: DeviceBuffer
    d_ny: DeviceBuffer
    d_d: DeviceBuffer
    d_nz: DeviceBuffer
    bin_off: DeviceBuffer
    bin_ids: DeviceBuffer
    gx0: float
    gy0: float
    inv_bin: float
    nbx: int
    nby: int

    def kernel_args(self) -> tuple[Any, ...]:
        return (
            self.lo_x,
            self.hi_x,
            self.lo_y,
            self.hi_y,
            self.eff_lo_z,
            self.eff_hi_z,
            self.is_box,
            self.v_off,
            self.v_cnt,
            self.u_off,
            self.u_cnt,
            self.d_off,
            self.d_cnt,
            self.v_nx,
            self.v_ny,
            self.v_d,
            self.u_nx,
            self.u_ny,
            self.u_d,
            self.u_nz,
            self.d_nx,
            self.d_ny,
            self.d_d,
            self.d_nz,
            self.bin_off,
            self.bin_ids,
            np.float64(self.gx0),
            np.float64(self.gy0),
            np.float64(self.inv_bin),
            np.int32(self.nbx),
            np.int32(self.nby),
            np.int32(self.count),
        )


def _pack_plane_group(
    idx: SolidIndex,
    *,
    p_attr: str,
    nx_attr: str,
    ny_attr: str,
    d_attr: str,
    nz_attr: str | None,
) -> tuple[
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Flatten one plane group (vertical, up-sloped, or down-sloped) across all ``SolidIndex`` buckets."""
    n = idx.count
    off_arr = np.zeros(n, np.int32)
    cnt_arr = np.zeros(n, np.int32)
    nx_l: list[npt.NDArray[np.float64]] = []
    ny_l: list[npt.NDArray[np.float64]] = []
    d_l: list[npt.NDArray[np.float64]] = []
    nz_l: list[npt.NDArray[np.float64]] = []
    cursor = 0
    for bi, bucket in enumerate(idx.buckets):
        if bucket is None or getattr(bucket, p_attr) == 0:
            continue
        sids = np.flatnonzero(idx.bucket_id == bi)
        if not len(sids):
            continue
        cids = idx.bucket_pos[sids]
        d_vals = getattr(bucket, d_attr)[cids]
        finite = np.isfinite(d_vals)
        counts = finite.sum(axis=1).astype(np.int32)
        cnt_arr[sids] = counts
        offs = np.empty(len(counts), np.int32)
        offs[0] = cursor
        if len(counts) > 1:
            np.cumsum(counts[:-1], out=offs[1:])
            offs[1:] += cursor
        off_arr[sids] = offs
        cursor += int(counts.sum())
        nx_l.append(getattr(bucket, nx_attr)[cids][finite])
        ny_l.append(getattr(bucket, ny_attr)[cids][finite])
        d_l.append(d_vals[finite])
        if nz_attr is not None:
            nz_l.append(getattr(bucket, nz_attr)[cids][finite])
    empty = np.zeros(0, np.float64)
    return (
        off_arr,
        cnt_arr,
        np.concatenate(nx_l) if nx_l else empty,
        np.concatenate(ny_l) if ny_l else empty,
        np.concatenate(d_l) if d_l else empty,
        np.concatenate(nz_l) if nz_l else empty,
    )


def _pack_solid_index_host(idx: SolidIndex) -> dict[str, npt.NDArray[Any]]:
    """Flatten ``SolidIndex`` buckets into contiguous CSR plane arrays for GPU upload."""
    v_off, v_cnt, v_nx, v_ny, v_d, _ = _pack_plane_group(
        idx, p_attr="pv", nx_attr="v_nx", ny_attr="v_ny", d_attr="v_d", nz_attr=None
    )
    u_off, u_cnt, u_nx, u_ny, u_d, u_nz = _pack_plane_group(
        idx, p_attr="pu", nx_attr="u_nx", ny_attr="u_ny", d_attr="u_d", nz_attr="u_nz"
    )
    d_off, d_cnt, d_nx, d_ny, d_d, d_nz = _pack_plane_group(
        idx, p_attr="pd", nx_attr="d_nx", ny_attr="d_ny", d_attr="d_d", nz_attr="d_nz"
    )
    return {
        "v_off": v_off,
        "v_cnt": v_cnt,
        "u_off": u_off,
        "u_cnt": u_cnt,
        "d_off": d_off,
        "d_cnt": d_cnt,
        "v_nx": v_nx,
        "v_ny": v_ny,
        "v_d": v_d,
        "u_nx": u_nx,
        "u_ny": u_ny,
        "u_d": u_d,
        "u_nz": u_nz,
        "d_nx": d_nx,
        "d_ny": d_ny,
        "d_d": d_d,
        "d_nz": d_nz,
    }


def _get_gpu_solid_set(idx: SolidIndex) -> _GpuSolidSet:
    cached = _SOLID_SET_CACHE.get(idx)
    if cached is not None:
        return cached
    packed = _pack_solid_index_host(idx)
    bin_off, bin_ids, gx0, gy0, inv_b, nbx, nby = _build_bin_grid_2d(
        idx.lo_x, idx.hi_x, idx.lo_y, idx.hi_y, bin_size=_BIN_SIZE, pad=_CRACK + 4.0
    )
    gpu_set = _GpuSolidSet(
        count=idx.count,
        lo_x=DeviceBuffer.from_array(idx.lo_x),
        hi_x=DeviceBuffer.from_array(idx.hi_x),
        lo_y=DeviceBuffer.from_array(idx.lo_y),
        hi_y=DeviceBuffer.from_array(idx.hi_y),
        eff_lo_z=DeviceBuffer.from_array(idx.eff_lo_z),
        eff_hi_z=DeviceBuffer.from_array(idx.eff_hi_z),
        is_box=DeviceBuffer.from_array(idx.is_box.astype(np.uint8)),
        v_off=DeviceBuffer.from_array(packed["v_off"]),
        v_cnt=DeviceBuffer.from_array(packed["v_cnt"]),
        u_off=DeviceBuffer.from_array(packed["u_off"]),
        u_cnt=DeviceBuffer.from_array(packed["u_cnt"]),
        d_off=DeviceBuffer.from_array(packed["d_off"]),
        d_cnt=DeviceBuffer.from_array(packed["d_cnt"]),
        v_nx=DeviceBuffer.from_array(packed["v_nx"]),
        v_ny=DeviceBuffer.from_array(packed["v_ny"]),
        v_d=DeviceBuffer.from_array(packed["v_d"]),
        u_nx=DeviceBuffer.from_array(packed["u_nx"]),
        u_ny=DeviceBuffer.from_array(packed["u_ny"]),
        u_d=DeviceBuffer.from_array(packed["u_d"]),
        u_nz=DeviceBuffer.from_array(packed["u_nz"]),
        d_nx=DeviceBuffer.from_array(packed["d_nx"]),
        d_ny=DeviceBuffer.from_array(packed["d_ny"]),
        d_d=DeviceBuffer.from_array(packed["d_d"]),
        d_nz=DeviceBuffer.from_array(packed["d_nz"]),
        bin_off=DeviceBuffer.from_array(bin_off),
        bin_ids=DeviceBuffer.from_array(bin_ids),
        gx0=gx0,
        gy0=gy0,
        inv_bin=inv_b,
        nbx=nbx,
        nby=nby,
    )
    _SOLID_SET_CACHE[idx] = gpu_set
    return gpu_set


def _empty_gpu_solid_set() -> _GpuSolidSet:
    return _get_gpu_solid_set(SolidIndex(()))


def _finalize_openings_rows(
    clip_flag: bool,
    raw_cols: tuple[npt.NDArray[np.int32], npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.uint64]],
    *,
    sorted_keys: npt.NDArray[np.int64],
    ov_mask: npt.NDArray[np.uint8],
    has_ov: bool,
    fb_row: tuple[npt.NDArray[Any], ...] | None,
) -> tuple[npt.NDArray[Any], ...]:
    c_arr, lo_arr, hi_arr, mk_arr = raw_cols
    if has_ov and len(c_arr):
        keep = ov_mask[c_arr] == 0
        c_arr, lo_arr, hi_arr, mk_arr = c_arr[keep], lo_arr[keep], hi_arr[keep], mk_arr[keep]
    if len(c_arr) > 1:
        ord_c = np.argsort(c_arr, kind="stable")
        c_arr, lo_arr, hi_arr, mk_arr = c_arr[ord_c], lo_arr[ord_c], hi_arr[ord_c], mk_arr[ord_c]
    k_arr = sorted_keys[c_arr]
    cl_arr = np.full(len(k_arr), clip_flag, dtype=np.bool_)
    if fb_row is not None and len(fb_row[0]):
        fk, flo, fhi, fmk, fcl = fb_row
        k_arr = np.concatenate([k_arr, fk])
        lo_arr = np.concatenate([lo_arr, flo])
        hi_arr = np.concatenate([hi_arr, fhi])
        mk_arr = np.concatenate([mk_arr, fmk])
        cl_arr = np.concatenate([cl_arr, fcl])
        ord_k = np.argsort(k_arr, kind="stable")
        return k_arr[ord_k], lo_arr[ord_k], hi_arr[ord_k], mk_arr[ord_k], cl_arr[ord_k]
    return k_arr, lo_arr, hi_arr, mk_arr, cl_arr


def _run_openings_among_kernel(
    v_gpu: _GpuSolidSet,
    c_gpu: _GpuSolidSet,
    sorted_cells: npt.NDArray[np.int64],
) -> tuple[
    tuple[npt.NDArray[np.int32], npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.uint64]],
    tuple[npt.NDArray[np.int32], npt.NDArray[np.float32], npt.NDArray[np.float32], npt.NDArray[np.uint64]],
    npt.NDArray[np.uint8],
]:
    n_cells = len(sorted_cells)
    mod = _get_module("openings_among", OPENINGS_AMONG_CUDA, ("openings_among_kernel",), exact_fmad=True)
    kernel = mod["openings_among_kernel"]
    d_cells = DeviceBuffer.from_array(sorted_cells)
    cap_v = max(n_cells * 8, 65_536)
    cap_m = max(n_cells * 8, 65_536)
    try:
        while True:
            bufs = [
                DeviceBuffer(cap_v * 4),
                DeviceBuffer(cap_v * 4),
                DeviceBuffer(cap_v * 4),
                DeviceBuffer(cap_v * 8),
                DeviceBuffer.zeros(4),
                DeviceBuffer(cap_m * 4),
                DeviceBuffer(cap_m * 4),
                DeviceBuffer(cap_m * 4),
                DeviceBuffer(cap_m * 8),
                DeviceBuffer.zeros(4),
                DeviceBuffer.zeros(n_cells),
            ]
            d_vc, d_vlo, d_vhi, d_vm, d_vn, d_mc, d_mlo, d_mhi, d_mm, d_mn, d_ov = bufs
            try:
                kernel.launch(
                    n_cells,
                    64,
                    d_cells,
                    np.int32(n_cells),
                    *v_gpu.kernel_args(),
                    *c_gpu.kernel_args(),
                    d_vc,
                    d_vlo,
                    d_vhi,
                    d_vm,
                    d_vn,
                    np.int32(cap_v),
                    d_mc,
                    d_mlo,
                    d_mhi,
                    d_mm,
                    d_mn,
                    np.int32(cap_m),
                    d_ov,
                )
                cuda_synchronize()
                n_v = int(d_vn.to_array(np.int32, (1,))[0])
                n_m = int(d_mn.to_array(np.int32, (1,))[0])
                if n_v > cap_v or n_m > cap_m:
                    cap_v = max(cap_v, n_v + 1024)
                    cap_m = max(cap_m, n_m + 1024)
                    continue
                view_raw = (
                    d_vc.to_array(np.int32, (n_v,)),
                    d_vlo.to_array(np.float32, (n_v,)),
                    d_vhi.to_array(np.float32, (n_v,)),
                    d_vm.to_array(np.uint64, (n_v,)),
                )
                mover_raw = (
                    d_mc.to_array(np.int32, (n_m,)),
                    d_mlo.to_array(np.float32, (n_m,)),
                    d_mhi.to_array(np.float32, (n_m,)),
                    d_mm.to_array(np.uint64, (n_m,)),
                )
                return view_raw, mover_raw, d_ov.to_array(np.uint8, (n_cells,))
            finally:
                for buf in bufs:
                    buf.free()
    finally:
        d_cells.free()


def openings_among_cuda(
    v_idx: SolidIndex,
    c_idx: SolidIndex,
    cells: npt.NDArray[np.int64],
) -> Openings | None:
    """Compute ``Openings`` on GPU via native CUDA C++ in exact ``double`` precision.

    Returns ``None`` if CUDA NVRTC is unavailable or ``len(cells) < _CUDA_OPENINGS_MIN_CELLS``.
    """
    if len(cells) < _CUDA_OPENINGS_MIN_CELLS or not cuda_available():
        return None
    keys_all = _cell_keys(cells)
    order = np.argsort(keys_all, kind="quicksort")
    sorted_cells = np.ascontiguousarray(cells[order], dtype=np.int64)
    sorted_keys = keys_all[order]

    view_raw, mover_raw, ov_mask = _run_openings_among_kernel(
        _get_gpu_solid_set(v_idx), _get_gpu_solid_set(c_idx), sorted_cells
    )
    ov_cells_idx = np.flatnonzero(ov_mask != 0)
    fb_rows: dict[bool, tuple[npt.NDArray[Any], ...]] | None = None
    if len(ov_cells_idx):
        fb_rows = opening_rows_indexed(
            v_idx,
            c_idx,
            sorted_cells[ov_cells_idx],
            cell_grid_fn=_cell_grid,
            merge_spans_fn=_merge_spans,
            shared_spans_fn=_shared_spans,
            both_spans_fn=both_spans,
            empty_rows_fn=_empty_rows,
            cell_keys_fn=_cell_keys,
        )
    has_ov = len(ov_cells_idx) > 0
    cols_v = _finalize_openings_rows(
        False,
        view_raw,
        sorted_keys=sorted_keys,
        ov_mask=ov_mask,
        has_ov=has_ov,
        fb_row=None if fb_rows is None else fb_rows[False],
    )
    cols_m = _finalize_openings_rows(
        True,
        mover_raw,
        sorted_keys=sorted_keys,
        ov_mask=ov_mask,
        has_ov=has_ov,
        fb_row=None if fb_rows is None else fb_rows[True],
    )
    return Openings(*(np.concatenate([cv, cm]) for cv, cm in zip(cols_v, cols_m, strict=True)))


# ---------------------------------------------------------------------------
# Native CUDA C++ BVH inside-solid grids
# ---------------------------------------------------------------------------


@dataclass
class _GpuInsideBvh:
    """Device-resident copy of a ``JaxRayIntersector._bvh`` for native CUDA C++ traversal."""

    origin: npt.NDArray[np.float64]
    bmin_root: npt.NDArray[np.float64]
    bmax_root: npt.NDArray[np.float64]
    num_nodes: int
    bmin: DeviceBuffer
    bmax: DeviceBuffer
    miss_next: DeviceBuffer
    leaf_idx: DeviceBuffer
    leaf_v0: DeviceBuffer
    leaf_e1: DeviceBuffer
    leaf_e2: DeviceBuffer
    leaf_faces: DeviceBuffer


def _get_gpu_inside_bvh(intersector: Any) -> _GpuInsideBvh:
    cached = _INSIDE_BVH_CACHE.get(intersector)
    if cached is not None:
        return cached
    bvh = intersector._bvh
    gpu_bvh = _GpuInsideBvh(
        origin=np.asarray(bvh.origin, dtype=np.float64),
        bmin_root=np.asarray(bvh.bmin[0], dtype=np.float64),
        bmax_root=np.asarray(bvh.bmax[0], dtype=np.float64),
        num_nodes=len(bvh.bmin),
        bmin=DeviceBuffer.from_array(np.ascontiguousarray(bvh.bmin, dtype=np.float32)),
        bmax=DeviceBuffer.from_array(np.ascontiguousarray(bvh.bmax, dtype=np.float32)),
        miss_next=DeviceBuffer.from_array(np.ascontiguousarray(bvh.miss_next, dtype=np.int32)),
        leaf_idx=DeviceBuffer.from_array(np.ascontiguousarray(bvh.leaf_idx, dtype=np.int32)),
        leaf_v0=DeviceBuffer.from_array(np.ascontiguousarray(bvh.leaf_v0, dtype=np.float32)),
        leaf_e1=DeviceBuffer.from_array(np.ascontiguousarray(bvh.leaf_e1, dtype=np.float32)),
        leaf_e2=DeviceBuffer.from_array(np.ascontiguousarray(bvh.leaf_e2, dtype=np.float32)),
        leaf_faces=DeviceBuffer.from_array(np.ascontiguousarray(bvh.leaf_faces, dtype=np.int32)),
    )
    _INSIDE_BVH_CACHE[intersector] = gpu_bvh
    return gpu_bvh


def _pack_active_inside_grids(
    specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
    bvh: _GpuInsideBvh,
    touching: float,
) -> tuple[list[int], list[int], list[int], list[int], list[float], list[float], list[float], list[float], int]:
    bvh_lo = bvh.origin + bvh.bmin_root
    bvh_hi = bvh.origin + bvh.bmax_root
    active_ids: list[int] = []
    starts_l: list[int] = []
    ny_l: list[int] = []
    counts_l: list[int] = []
    ox_l: list[float] = []
    oy_l: list[float] = []
    oz_l: list[float] = []
    cell_l: list[float] = []
    total_pts = 0
    for idx, (origin, nx, ny, cell, top) in enumerate(specs):
        cnt = nx * ny
        if cnt == 0:
            continue
        gx0, gy0 = float(origin[0]), float(origin[1])
        gx1, gy1 = gx0 + (nx - 1) * float(cell), gy0 + (ny - 1) * float(cell)
        if (
            gx1 < bvh_lo[0] - touching
            or gx0 > bvh_hi[0] + touching
            or gy1 < bvh_lo[1] - touching
            or gy0 > bvh_hi[1] + touching
            or top < bvh_lo[2] - touching
            or top > bvh_hi[2] + touching
        ):
            continue
        active_ids.append(idx)
        starts_l.append(total_pts)
        ny_l.append(ny)
        counts_l.append(cnt)
        ox_l.append(gx0 - float(bvh.origin[0]))
        oy_l.append(gy0 - float(bvh.origin[1]))
        oz_l.append(float(top) - float(bvh.origin[2]))
        cell_l.append(float(cell))
        total_pts += cnt
    return active_ids, starts_l, ny_l, counts_l, ox_l, oy_l, oz_l, cell_l, total_pts


def _safe_inv_f32(v: float) -> float:
    return (1.0 / v) if abs(v) > 1e-12 else (1e12 if v >= 0.0 else -1e12)


def inside_solid_faces_grids_cuda(
    intersector: Any,
    specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
    directions: npt.ArrayLike,
    *,
    touching: float = 0.01,
    most_touching: int = 16,
) -> tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.int64]]] | None:
    """Native CUDA C++ replacement for ``JaxRayIntersector.inside_solid_faces_grids``."""
    if not cuda_available():
        return None
    if getattr(intersector, "_is_cuda_raytrace", False):
        return intersector.inside_solid_faces_grids(
            specs,
            directions,
            touching=touching,
            most_touching=most_touching,
        )
    out_faces: list[npt.NDArray[np.int64]] = [np.full(nx * ny, -1, dtype=np.int64) for _, nx, ny, _, _ in specs]
    empty_idx = np.zeros(0, dtype=np.int64)
    out_border: list[npt.NDArray[np.int64]] = [empty_idx for _ in specs]
    if intersector._empty or not specs:
        return out_faces, out_border

    bvh = _get_gpu_inside_bvh(intersector)
    active_ids, starts_l, ny_l, counts_l, ox_l, oy_l, oz_l, cell_l, total_pts = _pack_active_inside_grids(
        specs, bvh, touching
    )
    if total_pts == 0:
        return out_faces, out_border

    dirs_arr = np.asarray(directions, dtype=np.float64).reshape(2, 3)
    dirs_f32 = (dirs_arr / np.linalg.norm(dirs_arr, axis=1, keepdims=True)).astype(np.float32)
    d0x, d0y, d0z = float(dirs_f32[0, 0]), float(dirs_f32[0, 1]), float(dirs_f32[0, 2])
    d1x, d1y, d1z = float(dirs_f32[1, 0]), float(dirs_f32[1, 1]), float(dirs_f32[1, 2])

    mod = _get_module("inside_bvh", INSIDE_SOLID_BVH_CUDA, ("inside_solid_grids_kernel",), exact_fmad=False)
    kernel = mod["inside_solid_grids_kernel"]

    d_starts = DeviceBuffer.from_array(np.array(starts_l, dtype=np.int32))
    d_ny = DeviceBuffer.from_array(np.array(ny_l, dtype=np.int32))
    d_ox = DeviceBuffer.from_array(np.array(ox_l, dtype=np.float32))
    d_oy = DeviceBuffer.from_array(np.array(oy_l, dtype=np.float32))
    d_oz = DeviceBuffer.from_array(np.array(oz_l, dtype=np.float32))
    d_cell = DeviceBuffer.from_array(np.array(cell_l, dtype=np.float32))
    d_face = DeviceBuffer(total_pts * 4)
    d_border = DeviceBuffer(total_pts)
    try:
        block = 128
        grid = (total_pts + block - 1) // block
        kernel.launch(
            grid,
            block,
            bvh.bmin,
            bvh.bmax,
            bvh.miss_next,
            bvh.leaf_idx,
            bvh.leaf_v0,
            bvh.leaf_e1,
            bvh.leaf_e2,
            bvh.leaf_faces,
            np.int32(bvh.num_nodes),
            d_starts,
            d_ny,
            d_ox,
            d_oy,
            d_oz,
            d_cell,
            np.int32(len(active_ids)),
            np.int32(total_pts),
            np.float32(d0x),
            np.float32(d0y),
            np.float32(d0z),
            np.float32(_safe_inv_f32(d0x)),
            np.float32(_safe_inv_f32(d0y)),
            np.float32(_safe_inv_f32(d0z)),
            np.float32(d1x),
            np.float32(d1y),
            np.float32(d1z),
            np.float32(_safe_inv_f32(d1x)),
            np.float32(_safe_inv_f32(d1y)),
            np.float32(_safe_inv_f32(d1z)),
            np.float32(touching),
            np.int32(most_touching),
            d_face,
            d_border,
        )
        cuda_synchronize()
        faces_all = d_face.to_array(np.int32, (total_pts,)).astype(np.int64)
        border_all = d_border.to_array(np.uint8, (total_pts,)) != 0
    finally:
        for buf in (d_starts, d_ny, d_ox, d_oy, d_oz, d_cell, d_face, d_border):
            buf.free()

    cuts = np.cumsum(counts_l)[:-1]
    for idx, f_part, b_part in zip(active_ids, np.split(faces_all, cuts), np.split(border_all, cuts), strict=True):
        out_faces[idx] = f_part
        if b_part.any():
            out_border[idx] = np.flatnonzero(b_part)
    return out_faces, out_border


# ---------------------------------------------------------------------------
# Fused Stage 1 (`opening_cells_with_parts`) & Stage 3 (`unended_columns`)
# ---------------------------------------------------------------------------


@dataclass
class _GpuTriGrid:
    """Device-resident non-wall triangles (union of ``whole`` and ``sight``) + 2D spatial bin grid."""

    n_tris: int
    ax: DeviceBuffer
    ay: DeviceBuffer
    az: DeviceBuffer
    bx: DeviceBuffer
    by: DeviceBuffer
    bz: DeviceBuffer
    cx: DeviceBuffer
    cy: DeviceBuffer
    cz: DeviceBuffer
    lo_x: DeviceBuffer
    hi_x: DeviceBuffer
    lo_y: DeviceBuffer
    hi_y: DeviceBuffer
    lo_z: DeviceBuffer
    hi_z: DeviceBuffer
    tm8_x: DeviceBuffer
    tm8_y: DeviceBuffer
    tm4_x: DeviceBuffer
    tm4_y: DeviceBuffer
    crossing: DeviceBuffer
    in_whole: DeviceBuffer
    in_sight: DeviceBuffer
    whole_rank: DeviceBuffer
    sight_rank: DeviceBuffer
    bin_off: DeviceBuffer
    bin_ids: DeviceBuffer
    gx0: float
    gy0: float
    inv_bin: float
    nbx: int
    nby: int

    def kernel_args(self) -> tuple[Any, ...]:
        return (
            self.ax,
            self.ay,
            self.az,
            self.bx,
            self.by,
            self.bz,
            self.cx,
            self.cy,
            self.cz,
            self.lo_x,
            self.hi_x,
            self.lo_y,
            self.hi_y,
            self.lo_z,
            self.hi_z,
            self.tm8_x,
            self.tm8_y,
            self.tm4_x,
            self.tm4_y,
            self.crossing,
            self.in_whole,
            self.in_sight,
            self.whole_rank,
            self.sight_rank,
            self.bin_off,
            self.bin_ids,
            np.float64(self.gx0),
            np.float64(self.gy0),
            np.float64(self.inv_bin),
            np.int32(self.nbx),
            np.int32(self.nby),
            np.int32(self.n_tris),
        )


@dataclass
class _GpuSheetGrid:
    """Device-resident displacement sheet triangles (union of ``whole`` and ``sight``) + 2D bin grid."""

    n_sheets: int
    ax: DeviceBuffer
    ay: DeviceBuffer
    az: DeviceBuffer
    bx: DeviceBuffer
    by: DeviceBuffer
    bz: DeviceBuffer
    cx: DeviceBuffer
    cy: DeviceBuffer
    cz: DeviceBuffer
    lo_x: DeviceBuffer
    hi_x: DeviceBuffer
    lo_y: DeviceBuffer
    hi_y: DeviceBuffer
    flags: DeviceBuffer
    bin_off: DeviceBuffer
    bin_ids: DeviceBuffer
    gx0: float
    gy0: float
    inv_bin: float
    nbx: int
    nby: int

    def kernel_args(self) -> tuple[Any, ...]:
        return (
            self.ax,
            self.ay,
            self.az,
            self.bx,
            self.by,
            self.bz,
            self.cx,
            self.cy,
            self.cz,
            self.lo_x,
            self.hi_x,
            self.lo_y,
            self.hi_y,
            self.flags,
            self.bin_off,
            self.bin_ids,
            np.float64(self.gx0),
            np.float64(self.gy0),
            np.float64(self.inv_bin),
            np.int32(self.nbx),
            np.int32(self.nby),
            np.int32(self.n_sheets),
        )


@dataclass
class _GpuOpeningScene:
    """Static VRAM scene shared across ``opening_cells_with_parts`` and ``unended_columns``."""

    tri_grid: _GpuTriGrid
    sheet_grid: _GpuSheetGrid


def _merge_whole_sight_tris(
    whole: MeshTriangles, sight: MeshTriangles
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.int8],
    npt.NDArray[np.uint8],
    npt.NDArray[np.uint8],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    npt.NDArray[np.bool_],
    npt.NDArray[np.bool_],
]:
    """Deduplicate non-wall triangles shared between `whole` and `sight` whenever `flat8` and `crossing` agree."""
    from mapgen.sim._hullfield_build import CELL, _faces, _may_widen, _non_wall_index  # noqa: PLC0415

    w_ids, w_nz, w_lo, w_hi = _non_wall_index(whole)
    s_ids, s_nz, s_lo, s_hi = _non_wall_index(sight)
    w_tri, s_tri = whole.tri[w_ids], sight.tri[s_ids]
    w_cross, _ = _faces(whole.sheet[w_ids], w_nz)
    s_cross, _ = _faces(sight.sheet[s_ids], s_nz)
    w_flat8 = _may_widen(whole, w_ids, w_nz, CELL)
    s_flat8 = _may_widen(sight, s_ids, s_nz, CELL)
    s_flat4 = _may_widen(sight, s_ids, s_nz, CELL / 2.0)

    if sight is whole:
        ones = np.ones(len(w_ids), np.uint8)
        ranks = w_ids.astype(np.int32)
        return w_tri, w_lo, w_hi, w_cross.astype(np.int8), ones, ones, ranks, ranks, w_flat8, s_flat4

    if whole.own is not None and sight.own is not None and len(w_ids) > 0 and len(s_ids) > 0:
        w_orig = np.flatnonzero(whole.own)[w_ids]
        s_orig = np.flatnonzero(sight.own)[s_ids]
        pos = np.searchsorted(s_orig, w_orig)
        in_bounds = pos < len(s_orig)
        matched_s = np.where(in_bounds, pos, 0)
        can_merge = (
            in_bounds
            & (s_orig[matched_s] == w_orig)
            & (w_flat8 == s_flat8[matched_s])
            & (w_cross == s_cross[matched_s])
        )
        s_merged = np.zeros(len(s_ids), dtype=np.bool_)
        s_merged[matched_s[can_merge]] = True
        s_rem = np.flatnonzero(~s_merged)
        m_srank = np.where(can_merge, s_ids[matched_s], 0)
        m_flat4 = np.where(can_merge, s_flat4[matched_s], False)
        if len(s_rem) == 0:
            return (
                w_tri,
                w_lo,
                w_hi,
                w_cross.astype(np.int8),
                np.ones(len(w_ids), np.uint8),
                can_merge.astype(np.uint8),
                w_ids.astype(np.int32),
                m_srank.astype(np.int32),
                w_flat8,
                m_flat4,
            )
        return (
            np.concatenate([w_tri, s_tri[s_rem]], axis=0),
            np.concatenate([w_lo, s_lo[s_rem]], axis=0),
            np.concatenate([w_hi, s_hi[s_rem]], axis=0),
            np.concatenate([w_cross, s_cross[s_rem]]).astype(np.int8),
            np.concatenate([np.ones(len(w_ids), np.uint8), np.zeros(len(s_rem), np.uint8)]),
            np.concatenate([can_merge.astype(np.uint8), np.ones(len(s_rem), np.uint8)]),
            np.concatenate([w_ids, np.zeros(len(s_rem), np.int64)]).astype(np.int32),
            np.concatenate([m_srank, s_ids[s_rem]]).astype(np.int32),
            np.concatenate([w_flat8, s_flat8[s_rem]]),
            np.concatenate([m_flat4, s_flat4[s_rem]]),
        )

    return (
        np.concatenate([w_tri, s_tri], axis=0),
        np.concatenate([w_lo, s_lo], axis=0),
        np.concatenate([w_hi, s_hi], axis=0),
        np.concatenate([w_cross, s_cross]).astype(np.int8),
        np.concatenate([np.ones(len(w_ids), np.uint8), np.zeros(len(s_ids), np.uint8)]),
        np.concatenate([np.zeros(len(w_ids), np.uint8), np.ones(len(s_ids), np.uint8)]),
        np.concatenate([w_ids, np.zeros(len(s_ids), np.int64)]).astype(np.int32),
        np.concatenate([np.zeros(len(w_ids), np.int64), s_ids]).astype(np.int32),
        np.concatenate([w_flat8, s_flat8]),
        np.concatenate([np.zeros(len(w_ids), np.bool_), s_flat4]),
    )


def _build_tri_grid(whole: MeshTriangles, sight: MeshTriangles) -> _GpuTriGrid:
    from mapgen.sim._hullfield_build import CELL  # noqa: PLC0415

    tri, lo, hi, cross, in_w, in_s, wrank, srank, flat8, flat4 = _merge_whole_sight_tris(whole, sight)

    n_tris = len(tri)
    spans = hi[:, :2] - lo[:, :2] if n_tris else np.zeros((0, 2), np.float64)
    thin8 = flat8 & (spans.min(axis=1) < CELL) if n_tris else np.zeros(0, np.bool_)
    tm8 = np.where(thin8[:, None], np.maximum(CELL - spans, 0.0) / 2.0, -1.0) if n_tris else np.zeros((0, 2))
    thin4 = flat4 & (spans.min(axis=1) < CELL / 2.0) if n_tris else np.zeros(0, np.bool_)
    tm4 = np.where(thin4[:, None], np.maximum(CELL / 2.0 - spans, 0.0) / 2.0, -1.0) if n_tris else np.zeros((0, 2))

    pad_x = np.maximum(np.maximum(tm8[:, 0], tm4[:, 0]), 0.0) if n_tris else np.zeros(0, np.float64)
    pad_y = np.maximum(np.maximum(tm8[:, 1], tm4[:, 1]), 0.0) if n_tris else np.zeros(0, np.float64)
    lo_x_p = lo[:, 0] - pad_x if n_tris else np.zeros(0, np.float64)
    hi_x_p = hi[:, 0] + pad_x if n_tris else np.zeros(0, np.float64)
    lo_y_p = lo[:, 1] - pad_y if n_tris else np.zeros(0, np.float64)
    hi_y_p = hi[:, 1] + pad_y if n_tris else np.zeros(0, np.float64)
    bin_off, bin_ids, gx0, gy0, inv_b, nbx, nby = _build_bin_grid_2d(
        lo_x_p, hi_x_p, lo_y_p, hi_y_p, bin_size=_BIN_SIZE, pad=1e-6
    )
    empty_f = np.zeros(0, np.float64)
    return _GpuTriGrid(
        n_tris=n_tris,
        ax=DeviceBuffer.from_array(tri[:, 0, 0] if n_tris else empty_f),
        ay=DeviceBuffer.from_array(tri[:, 0, 1] if n_tris else empty_f),
        az=DeviceBuffer.from_array(tri[:, 0, 2] if n_tris else empty_f),
        bx=DeviceBuffer.from_array(tri[:, 1, 0] if n_tris else empty_f),
        by=DeviceBuffer.from_array(tri[:, 1, 1] if n_tris else empty_f),
        bz=DeviceBuffer.from_array(tri[:, 1, 2] if n_tris else empty_f),
        cx=DeviceBuffer.from_array(tri[:, 2, 0] if n_tris else empty_f),
        cy=DeviceBuffer.from_array(tri[:, 2, 1] if n_tris else empty_f),
        cz=DeviceBuffer.from_array(tri[:, 2, 2] if n_tris else empty_f),
        lo_x=DeviceBuffer.from_array(lo[:, 0] if n_tris else empty_f),
        hi_x=DeviceBuffer.from_array(hi[:, 0] if n_tris else empty_f),
        lo_y=DeviceBuffer.from_array(lo[:, 1] if n_tris else empty_f),
        hi_y=DeviceBuffer.from_array(hi[:, 1] if n_tris else empty_f),
        lo_z=DeviceBuffer.from_array(lo[:, 2] if n_tris else empty_f),
        hi_z=DeviceBuffer.from_array(hi[:, 2] if n_tris else empty_f),
        tm8_x=DeviceBuffer.from_array(tm8[:, 0] if n_tris else empty_f),
        tm8_y=DeviceBuffer.from_array(tm8[:, 1] if n_tris else empty_f),
        tm4_x=DeviceBuffer.from_array(tm4[:, 0] if n_tris else empty_f),
        tm4_y=DeviceBuffer.from_array(tm4[:, 1] if n_tris else empty_f),
        crossing=DeviceBuffer.from_array(cross),
        in_whole=DeviceBuffer.from_array(in_w),
        in_sight=DeviceBuffer.from_array(in_s),
        whole_rank=DeviceBuffer.from_array(wrank),
        sight_rank=DeviceBuffer.from_array(srank),
        bin_off=DeviceBuffer.from_array(bin_off),
        bin_ids=DeviceBuffer.from_array(bin_ids),
        gx0=gx0,
        gy0=gy0,
        inv_bin=inv_b,
        nbx=nbx,
        nby=nby,
    )


def _build_sheet_grid(whole: MeshTriangles, sight: MeshTriangles) -> _GpuSheetGrid:
    from mapgen.sim._hullfield_build import CELL, _upright_sheet_index  # noqa: PLC0415

    w_sh = whole.sheet_ids if whole.sheet_ids is not None else np.flatnonzero(whole.sheet)
    s_sh = sight.sheet_ids if sight.sheet_ids is not None else np.flatnonzero(sight.sheet)
    wu8_ids = _upright_sheet_index(whole, CELL)[0]
    su8_ids = _upright_sheet_index(sight, CELL)[0]
    su4_ids = _upright_sheet_index(sight, CELL / 2.0)[0]

    tri_parts: list[npt.NDArray[np.float64]] = []
    lo_parts: list[npt.NDArray[np.float64]] = []
    hi_parts: list[npt.NDArray[np.float64]] = []
    flag_parts: list[npt.NDArray[np.uint8]] = []

    if len(w_sh):
        wf = np.full(len(w_sh), 8, dtype=np.uint8)
        if len(wu8_ids):
            wf[np.isin(w_sh, wu8_ids)] |= np.uint8(1)
        if sight is whole:
            wf |= np.uint8(16)
            if len(su8_ids):
                wf[np.isin(w_sh, su8_ids)] |= np.uint8(2)
            if len(su4_ids):
                wf[np.isin(w_sh, su4_ids)] |= np.uint8(4)
        tri_parts.append(whole.tri[w_sh])
        lo_parts.append(whole.lo[w_sh, :2])
        hi_parts.append(whole.hi[w_sh, :2])
        flag_parts.append(wf)

    if sight is not whole and len(s_sh):
        sf = np.full(len(s_sh), 16, dtype=np.uint8)
        if len(su8_ids):
            sf[np.isin(s_sh, su8_ids)] |= np.uint8(2)
        if len(su4_ids):
            sf[np.isin(s_sh, su4_ids)] |= np.uint8(4)
        tri_parts.append(sight.tri[s_sh])
        lo_parts.append(sight.lo[s_sh, :2])
        hi_parts.append(sight.hi[s_sh, :2])
        flag_parts.append(sf)

    if tri_parts:
        tri = np.concatenate(tri_parts, axis=0)
        lo = np.concatenate(lo_parts, axis=0)
        hi = np.concatenate(hi_parts, axis=0)
        flags = np.concatenate(flag_parts)
    else:
        tri = np.zeros((0, 3, 3), np.float64)
        lo = np.zeros((0, 2), np.float64)
        hi = np.zeros((0, 2), np.float64)
        flags = np.zeros(0, np.uint8)

    n_sh = len(tri)
    bin_off, bin_ids, gx0, gy0, inv_b, nbx, nby = _build_bin_grid_2d(
        lo[:, 0] if n_sh else np.zeros(0),
        hi[:, 0] if n_sh else np.zeros(0),
        lo[:, 1] if n_sh else np.zeros(0),
        hi[:, 1] if n_sh else np.zeros(0),
        bin_size=_BIN_SIZE,
        pad=CELL / 2.0 + 1e-6,
    )
    empty_f = np.zeros(0, np.float64)
    return _GpuSheetGrid(
        n_sheets=n_sh,
        ax=DeviceBuffer.from_array(tri[:, 0, 0] if n_sh else empty_f),
        ay=DeviceBuffer.from_array(tri[:, 0, 1] if n_sh else empty_f),
        az=DeviceBuffer.from_array(tri[:, 0, 2] if n_sh else empty_f),
        bx=DeviceBuffer.from_array(tri[:, 1, 0] if n_sh else empty_f),
        by=DeviceBuffer.from_array(tri[:, 1, 1] if n_sh else empty_f),
        bz=DeviceBuffer.from_array(tri[:, 1, 2] if n_sh else empty_f),
        cx=DeviceBuffer.from_array(tri[:, 2, 0] if n_sh else empty_f),
        cy=DeviceBuffer.from_array(tri[:, 2, 1] if n_sh else empty_f),
        cz=DeviceBuffer.from_array(tri[:, 2, 2] if n_sh else empty_f),
        lo_x=DeviceBuffer.from_array(lo[:, 0] if n_sh else empty_f),
        hi_x=DeviceBuffer.from_array(hi[:, 0] if n_sh else empty_f),
        lo_y=DeviceBuffer.from_array(lo[:, 1] if n_sh else empty_f),
        hi_y=DeviceBuffer.from_array(hi[:, 1] if n_sh else empty_f),
        flags=DeviceBuffer.from_array(flags),
        bin_off=DeviceBuffer.from_array(bin_off),
        bin_ids=DeviceBuffer.from_array(bin_ids),
        gx0=gx0,
        gy0=gy0,
        inv_bin=inv_b,
        nbx=nbx,
        nby=nby,
    )


def _get_gpu_opening_scene(whole: MeshTriangles, sight: MeshTriangles) -> _GpuOpeningScene:
    key = ("cuda_opening_scene", id(sight))
    cached: _GpuOpeningScene | None = whole._gpu_cache.get(key)
    if cached is not None:
        return cached
    scene = _GpuOpeningScene(
        tri_grid=_build_tri_grid(whole, sight),
        sheet_grid=_build_sheet_grid(whole, sight),
    )
    whole._gpu_cache[key] = scene
    return scene


@dataclass
class _GpuInsideFlags:
    """Device-resident precomputed inside-solid boolean flags for ``(n_win, nx * ny * 4)`` points."""

    in_whole_v: DeviceBuffer
    in_whole_c: DeviceBuffer
    in_sight_v: DeviceBuffer


def _compute_inside_flags_gpu(
    mesh: CollisionMesh,
    whole: MeshTriangles,
    sight: MeshTriangles,
    *,
    corner: npt.NDArray[np.float64],
    nx: int,
    ny: int,
    windows: Sequence[tuple[float, float]],
) -> _GpuInsideFlags:
    """Compute exact inside-solid boolean flags on all ``nx * ny * 4`` points for each window."""
    from mapgen.geometry.collision import _INSIDE_DIRECTIONS, _MOST_TOUCHING, _TOUCHING  # noqa: PLC0415
    from mapgen.sim._hullfield_build import CELL  # noqa: PLC0415

    n_win = len(windows)
    total_pts = nx * ny * 4
    specs: list[tuple[npt.NDArray[np.float32], int, int, float, float]] = []
    for z_span in windows:
        for sa, sb in ((0, 0), (0, 1), (1, 0), (1, 1)):
            orig = np.array([corner[0] + sa * (CELL / 2.0), corner[1] + sb * (CELL / 2.0)], dtype=np.float32)
            specs.append((orig, nx, ny, CELL, float(z_span[1])))

    def _eval_kind(is_clip: bool) -> list[npt.NDArray[np.int64]]:
        intersector = mesh._get_inside_gpu_intersector(clip=is_clip)
        if intersector is None:
            return [np.full(nx * ny, -1, dtype=np.int64) for _ in specs]
        res = inside_solid_faces_grids_cuda(
            intersector, specs, _INSIDE_DIRECTIONS, touching=_TOUCHING, most_touching=_MOST_TOUCHING
        )
        assert res is not None
        faces_list, border_list = res
        b_pts_parts: list[npt.NDArray[np.float64]] = []
        b_owners: list[tuple[int, npt.NDArray[np.int64]]] = []
        for idx, b_idx in enumerate(border_list):
            if len(b_idx) == 0:
                continue
            origin, _, gny, cell, top = specs[idx]
            ix, iy = np.divmod(b_idx, gny)
            pts = np.column_stack(
                [
                    float(origin[0]) + ix.astype(np.float64) * cell,
                    float(origin[1]) + iy.astype(np.float64) * cell,
                    np.full(len(b_idx), top, dtype=np.float64),
                ]
            )
            b_pts_parts.append(pts)
            b_owners.append((idx, b_idx))
        if b_pts_parts:
            exact = mesh._inside_hits_cpu(np.concatenate(b_pts_parts, axis=0), clip=is_clip)[1]
            cur = 0
            for idx, b_idx in b_owners:
                nb = len(b_idx)
                faces_list[idx][b_idx] = exact[cur : cur + nb]
                cur += nb
        return faces_list

    view_faces = _eval_kind(False)
    clip_faces = _eval_kind(True) if whole.clip else None

    def _of_field(face: npt.NDArray[np.int64], own: npt.NDArray[np.bool_] | None) -> npt.NDArray[np.uint8]:
        pos = face >= 0
        if own is None:
            return pos.astype(np.uint8)
        if own.size == 0:
            return np.zeros(len(face), dtype=np.uint8)
        return (pos & own[np.maximum(face, 0)]).astype(np.uint8)

    in_wv = np.zeros((n_win, nx * ny, 4), dtype=np.uint8)
    in_wc = np.zeros((n_win, nx * ny, 4), dtype=np.uint8)
    in_sv = np.zeros((n_win, nx * ny, 4), dtype=np.uint8)
    for wi in range(n_win):
        for k in range(4):
            vf = view_faces[wi * 4 + k]
            in_wv[wi, :, k] = _of_field(vf, whole.own)
            in_sv[wi, :, k] = _of_field(vf, sight.own)
            if clip_faces is not None:
                in_wc[wi, :, k] = _of_field(clip_faces[wi * 4 + k], whole.own)

    return _GpuInsideFlags(
        in_whole_v=DeviceBuffer.from_array(in_wv.reshape(n_win * total_pts)),
        in_whole_c=DeviceBuffer.from_array(in_wc.reshape(n_win * total_pts)),
        in_sight_v=DeviceBuffer.from_array(in_sv.reshape(n_win * total_pts)),
    )


def _assemble_opening_cells_result(
    found_pts: npt.NDArray[np.int64],
    ov_parts: npt.NDArray[np.int64],
    *,
    corner: npt.NDArray[np.float64],
    ny: int,
    side: int,
    n_parts_y: int,
    n_parts: int,
    parts: Sequence[Any],
    searched: Any,
) -> tuple[npt.NDArray[np.int64], list[bool]]:
    from mapgen.sim._hullfield_build import CELL, _cells_of_part_single  # noqa: PLC0415

    active = [False] * n_parts
    cell_chunks: list[npt.NDArray[np.int64]] = []
    if len(found_pts):
        k_arr = found_pts & 3
        gi, gj = np.divmod(found_pts >> 2, ny)
        part_ids = (gi // side) * n_parts_y + (gj // side)
        if len(ov_parts):
            ov_set = set(ov_parts.tolist())
            keep = np.array([int(p) not in ov_set for p in part_ids], dtype=np.bool_)
            gi, gj, k_arr, part_ids = gi[keep], gj[keep], k_arr[keep], part_ids[keep]
        if len(part_ids):
            for p_id in np.unique(part_ids).tolist():
                active[int(p_id)] = True
            sa, sb = k_arr >> 1, k_arr & 1
            px = corner[0] + gi.astype(np.float64) * CELL + sa.astype(np.float64) * (CELL / 2.0)
            py = corner[1] + gj.astype(np.float64) * CELL + sb.astype(np.float64) * (CELL / 2.0)
            cell_chunks.append(
                np.column_stack(
                    [np.floor(px / OPENING_CELL).astype(np.int64), np.floor(py / OPENING_CELL).astype(np.int64)]
                )
            )
    for p_id in ov_parts.tolist():
        fb_cells = _cells_of_part_single(searched, parts[p_id])
        if len(fb_cells):
            active[p_id] = True
            cell_chunks.append(fb_cells)
    if not cell_chunks:
        return np.zeros((0, 2), np.int64), active
    near = np.array(list(itertools.product((-1, 0, 1), repeat=2)), np.int64)
    cells = np.unique((np.unique(np.concatenate(cell_chunks), axis=0)[:, None] + near).reshape(-1, 2), axis=0)
    return cells, active


def opening_cells_with_parts_cuda(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
    *,
    side: int,
    triangles: MeshTriangles | None = None,
    indexed_solids: tuple[SolidIndex, SolidIndex] | None = None,
    part_cache: dict[Any, Any] | None = None,
) -> tuple[npt.NDArray[np.int64], list[bool]] | None:
    """Fused native CUDA C++ ``opening_cells_with_parts``; returns ``None`` if CUDA NVRTC is unavailable."""
    if not cuda_available():
        return None
    from mapgen.sim._hullfield_build import (  # noqa: PLC0415
        CELL,
        _grid,
        _maximal_windows,
        _parts,
        _searched,
        sight_triangles,
    )

    searched = _searched(mesh, windows, solids, triangles=triangles, indexed_solids=indexed_solids)
    whole = searched.triangles
    sight = sight_triangles(whole)
    parts = _parts(box, side)
    if not parts:
        return np.zeros((0, 2), np.int64), []

    corner, nx, ny = _grid(box, CELL)
    nx_half = int(np.ceil((box[2] - corner[0]) / (CELL / 2.0))) + 1
    ny_half = int(np.ceil((box[3] - corner[1]) / (CELL / 2.0))) + 1
    n_parts_y, n_parts, total_pts = (ny + side - 1) // side, len(parts), nx * ny * 4

    assert searched.indexed_solids is not None
    v_gpu = _get_gpu_solid_set(searched.indexed_solids[0])
    c_gpu = _get_gpu_solid_set(searched.indexed_solids[1]) if whole.clip else _empty_gpu_solid_set()
    scene = _get_gpu_opening_scene(whole, sight)
    inside_gpu = _compute_inside_flags_gpu(mesh, whole, sight, corner=corner, nx=nx, ny=ny, windows=windows)
    if part_cache is not None:
        part_cache["__cuda_inside_flags__"] = (inside_gpu, tuple(corner.tolist()), nx, ny, tuple(windows))
        part_cache["__cuda_opening_scene__"] = (scene, whole.tri, sight.tri)

    over_windows = _maximal_windows(windows)
    bufs = [
        DeviceBuffer.from_array(np.array([w[0] for w in windows], dtype=np.float64)),
        DeviceBuffer.from_array(np.array([w[1] for w in windows], dtype=np.float64)),
        DeviceBuffer.from_array(np.array([w[0] for w in over_windows], dtype=np.float64)),
        DeviceBuffer.from_array(np.array([w[1] for w in over_windows], dtype=np.float64)),
        DeviceBuffer.zeros(total_pts),
        DeviceBuffer.zeros(n_parts),
    ]
    d_win_lo, d_win_hi, d_ow_lo, d_ow_hi, d_found, d_ov_part = bufs
    try:
        mod = _get_module(
            "opening_fields",
            OPENING_FIELDS_CUDA,
            ("opening_cells_kernel", "unended_columns_kernel"),
            exact_fmad=True,
        )
        mod["opening_cells_kernel"].launch(
            (total_pts + 127) // 128,
            128,
            np.float64(box[0]),
            np.float64(box[1]),
            np.float64(box[2]),
            np.float64(box[3]),
            np.float64(corner[0]),
            np.float64(corner[1]),
            np.int32(nx),
            np.int32(ny),
            np.int32(nx_half),
            np.int32(ny_half),
            np.int32(side),
            np.int32(n_parts_y),
            np.float64(searched.over_all[0]),
            np.float64(searched.over_all[1]),
            d_win_lo,
            d_win_hi,
            np.int32(len(windows)),
            d_ow_lo,
            d_ow_hi,
            np.int32(len(over_windows)),
            inside_gpu.in_whole_v,
            inside_gpu.in_whole_c,
            inside_gpu.in_sight_v,
            *v_gpu.kernel_args(),
            *c_gpu.kernel_args(),
            *scene.tri_grid.kernel_args(),
            *scene.sheet_grid.kernel_args(),
            d_found,
            d_ov_part,
        )
        cuda_synchronize()
        found_pts = np.flatnonzero(d_found.to_array(np.uint8, (total_pts,)) != 0)
        ov_parts = np.flatnonzero(d_ov_part.to_array(np.uint8, (n_parts,)) != 0)
    finally:
        for buf in bufs:
            buf.free()

    return _assemble_opening_cells_result(
        found_pts,
        ov_parts,
        corner=corner,
        ny=ny,
        side=side,
        n_parts_y=n_parts_y,
        n_parts=n_parts,
        parts=parts,
        searched=searched,
    )


def _select_active_unended_pts(
    *,
    corner: npt.NDArray[np.float64],
    nx: int,
    ny: int,
    side: int,
    n_parts_y: int,
    n_parts: int,
    active_part_set: set[int] | None,
    opening_cell_keys: npt.NDArray[np.int64] | None,
) -> npt.NDArray[np.int32]:
    from mapgen.sim._hullfield_build import CELL  # noqa: PLC0415

    total_pts = nx * ny * 4
    all_pts = np.arange(total_pts, dtype=np.int32)
    k_arr = all_pts & 3
    gi, gj = np.divmod(all_pts >> 2, ny)
    keep = np.ones(total_pts, dtype=np.bool_)
    if active_part_set is not None:
        p_ids = (gi // side) * n_parts_y + (gj // side)
        p_mask = np.zeros(n_parts, dtype=np.bool_)
        p_mask[list(active_part_set)] = True
        keep &= p_mask[p_ids]
    if opening_cell_keys is not None:
        sa, sb = k_arr >> 1, k_arr & 1
        px = corner[0] + gi.astype(np.float64) * CELL + sa.astype(np.float64) * (CELL / 2.0)
        py = corner[1] + gj.astype(np.float64) * CELL + sb.astype(np.float64) * (CELL / 2.0)
        pt_cells = np.column_stack(
            [np.floor(px / OPENING_CELL).astype(np.int64), np.floor(py / OPENING_CELL).astype(np.int64)]
        )
        wanted = _cell_keys(pt_cells)
        pos = np.searchsorted(opening_cell_keys, wanted)
        keep &= opening_cell_keys[np.minimum(pos, len(opening_cell_keys) - 1)] == wanted
    return all_pts[keep]


def _pack_openings_buffers(openings: Openings | None) -> tuple[list[DeviceBuffer], int, int]:
    empty_i64 = np.zeros(0, np.int64)
    empty_f32 = np.zeros(0, np.float32)
    empty_u64 = np.zeros(0, np.uint64)
    if openings is not None and len(openings.keys):
        rows_v, keys_v = openings._rows[False]
        rows_m, keys_m = openings._rows[True]
        ov_k, ov_lo, ov_hi, ov_mk = keys_v, openings.low[rows_v], openings.high[rows_v], openings.mask[rows_v]
        om_k, om_lo, om_hi, om_mk = keys_m, openings.low[rows_m], openings.high[rows_m], openings.mask[rows_m]
    else:
        ov_k, ov_lo, ov_hi, ov_mk = empty_i64, empty_f32, empty_f32, empty_u64
        om_k, om_lo, om_hi, om_mk = empty_i64, empty_f32, empty_f32, empty_u64
    bufs = [
        DeviceBuffer.from_array(ov_k),
        DeviceBuffer.from_array(ov_lo),
        DeviceBuffer.from_array(ov_hi),
        DeviceBuffer.from_array(ov_mk),
        DeviceBuffer.from_array(om_k),
        DeviceBuffer.from_array(om_lo),
        DeviceBuffer.from_array(om_hi),
        DeviceBuffer.from_array(om_mk),
    ]
    return bufs, len(ov_k), len(om_k)


def _resolve_inside_flags_cached(
    mesh: CollisionMesh,
    whole: MeshTriangles,
    sight: MeshTriangles,
    *,
    corner: npt.NDArray[np.float64],
    nx: int,
    ny: int,
    windows: Sequence[tuple[float, float]],
    part_cache: dict[Any, Any] | None,
) -> _GpuInsideFlags:
    if part_cache is not None and "__cuda_inside_flags__" in part_cache:
        cached_in, c_corner, c_nx, c_ny, c_win = part_cache["__cuda_inside_flags__"]
        if c_corner == tuple(corner.tolist()) and c_nx == nx and c_ny == ny and c_win == tuple(windows):
            return cached_in
    return _compute_inside_flags_gpu(mesh, whole, sight, corner=corner, nx=nx, ny=ny, windows=windows)


def unended_columns_cuda(
    mesh: CollisionMesh,
    box: npt.NDArray[np.float64],
    windows: Sequence[tuple[float, float]],
    solids: tuple[Sequence[Solid], Sequence[Solid]],
    *,
    side: int,
    triangles: MeshTriangles | None = None,
    active_parts: Sequence[bool] | None = None,
    opening_cell_coords: npt.NDArray[np.int64] | None = None,
    indexed_solids: tuple[SolidIndex, SolidIndex] | None = None,
    part_cache: dict[Any, Any] | None = None,
) -> npt.NDArray[np.float64] | None:
    """Fused native CUDA C++ ``unended_columns``; returns ``None`` if CUDA NVRTC is unavailable."""
    if not cuda_available():
        return None
    from mapgen.sim._hullfield_build import (  # noqa: PLC0415
        CELL,
        _filter_active_parts,
        _grid,
        _parts,
        _searched,
        _unended_of_part_single,
        sight_triangles,
    )

    parts = _parts(box, side)
    if not parts:
        return np.zeros((0, 2), np.float64)

    opening_cell_keys: npt.NDArray[np.int64] | None = None
    active_part_set: set[int] | None = None
    if active_parts is not None and len(active_parts) == len(parts):
        filt_parts, filt_indices = _filter_active_parts(parts, active_parts, opening_cell_coords)
        if not filt_parts:
            return np.zeros((0, 2), np.float64)
        active_part_set = set(filt_indices)
        if opening_cell_coords is not None and len(opening_cell_coords):
            opening_cell_keys = np.sort(_cell_keys(opening_cell_coords))

    searched = _searched(mesh, windows, solids, triangles=triangles, indexed_solids=indexed_solids)
    whole = searched.triangles
    sight = sight_triangles(whole)
    corner, nx, ny = _grid(box, CELL)
    nx_half = int(np.ceil((box[2] - corner[0]) / (CELL / 2.0))) + 1
    ny_half = int(np.ceil((box[3] - corner[1]) / (CELL / 2.0))) + 1
    n_parts_y, n_parts = (ny + side - 1) // side, len(parts)

    active_pts = _select_active_unended_pts(
        corner=corner,
        nx=nx,
        ny=ny,
        side=side,
        n_parts_y=n_parts_y,
        n_parts=n_parts,
        active_part_set=active_part_set,
        opening_cell_keys=opening_cell_keys,
    )
    if len(active_pts) == 0:
        return np.zeros((0, 2), np.float64)

    assert searched.indexed_solids is not None
    v_gpu = _get_gpu_solid_set(searched.indexed_solids[0])
    c_gpu = _get_gpu_solid_set(searched.indexed_solids[1]) if whole.clip else _empty_gpu_solid_set()
    scene: _GpuOpeningScene | None = None
    if part_cache is not None and "__cuda_opening_scene__" in part_cache:
        cached_sc, c_wtri, c_stri = part_cache["__cuda_opening_scene__"]
        if c_wtri is whole.tri and c_stri is sight.tri:
            scene = cached_sc
    if scene is None:
        scene = _get_gpu_opening_scene(whole, sight)
    inside_gpu = _resolve_inside_flags_cached(
        mesh, whole, sight, corner=corner, nx=nx, ny=ny, windows=windows, part_cache=part_cache
    )

    op_bufs, n_ov, n_om = _pack_openings_buffers(mesh.openings)
    extra_bufs = [
        DeviceBuffer.from_array(active_pts),
        DeviceBuffer.from_array(np.array([w[0] for w in windows], dtype=np.float64)),
        DeviceBuffer.from_array(np.array([w[1] for w in windows], dtype=np.float64)),
        DeviceBuffer.zeros(n_parts),
    ]
    d_active, d_win_lo, d_win_hi, d_suspect = extra_bufs
    try:
        mod = _get_module(
            "opening_fields",
            OPENING_FIELDS_CUDA,
            ("opening_cells_kernel", "unended_columns_kernel"),
            exact_fmad=True,
        )
        mod["unended_columns_kernel"].launch(
            (len(active_pts) + 127) // 128,
            128,
            d_active,
            np.int32(len(active_pts)),
            np.float64(box[0]),
            np.float64(box[1]),
            np.float64(box[2]),
            np.float64(box[3]),
            np.float64(corner[0]),
            np.float64(corner[1]),
            np.int32(nx),
            np.int32(ny),
            np.int32(nx_half),
            np.int32(ny_half),
            np.int32(side),
            np.int32(n_parts_y),
            d_win_lo,
            d_win_hi,
            np.int32(len(windows)),
            inside_gpu.in_whole_v,
            inside_gpu.in_whole_c,
            inside_gpu.in_sight_v,
            *op_bufs[:4],
            np.int32(n_ov),
            *op_bufs[4:],
            np.int32(n_om),
            *v_gpu.kernel_args(),
            *c_gpu.kernel_args(),
            *scene.tri_grid.kernel_args(),
            *scene.sheet_grid.kernel_args(),
            d_suspect,
        )
        cuda_synchronize()
        suspect_parts = np.flatnonzero(d_suspect.to_array(np.uint8, (n_parts,)) != 0)
    finally:
        for buf in (*op_bufs, *extra_bufs):
            buf.free()

    if len(suspect_parts) == 0:
        return np.zeros((0, 2), np.float64)
    found = [_unended_of_part_single(searched, parts[p_id]) for p_id in suspect_parts.tolist()]
    return np.unique(np.concatenate(found), axis=0)
