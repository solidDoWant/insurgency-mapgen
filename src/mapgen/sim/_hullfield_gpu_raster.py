"""Full-VRAM GPU map rasterizer: static mesh cache, vertical rasterizer, thin walls, and upright walls.

Uploads non-wall triangles, upright thin-wall faces, and upright displacement sheets once per `MeshTriangles`
to GPU VRAM (freed automatically when `MeshTriangles` is garbage-collected). All per-batch filtering,
prefix sums, Pallas-Triton vertical rasterization, upright displacement wall clipping/joining, and thin-wall
extraction run on GPU using coupled 1D shape ladders so XLA/Triton compiles a small fixed set of binaries.

Compacted hits, full-solid cells, and thin-wall spans remain resident in GPU VRAM inside `GpuFieldBatch`
for direct zero-copy handoff into `device_grids_from_hits`.
"""

from __future__ import annotations

import functools
import importlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.experimental import pallas as pl

from mapgen.geometry.collision import OPENING_CELL, Openings
from mapgen.sim._hullfield_build import (
    _EDGE,
    _HEIGHT_DIGITS,
    _SAME,
    _TIE,
    _WALL_EDGE,
    FieldHits,
    MeshTriangles,
    SheetWalls,
    ThinWalls,
    TileHits,
    _batch_solid_faces,
    _begun,
    _faces,
    _grid,
    _left_inside_from_depths,
    _left_inside_prepare,
    _may_widen,
    _no_hits,
    _non_wall_index,
    _open_undersides_from_depths,
    _upright_sheet_index,
    sheet_columns,
)
from mapgen.sim._hullfield_gpu import (
    _INT32_LIMIT,
    _MAX_GPU_RASTER_PAIRS,
    _MIN_FLAT_CELLS_PAD,
    _RASTER_LADDER,
    _SCAN_LADDER,
    _SENTINEL_RAY,
    PALLAS_RASTER_BLOCK,
    _compact_stretches_by_mask_gpu,
    _device_get_prefix,
    _expand_suspect_ray_mask_gpu,
    _grounded_stretches_mask_gpu,
    _next_pow4,
    _pad_1d,
    _select_coupled_caps,
    _select_stretch_cap,
    _select_thin_cap,
    _sort_and_stretches_vram_gpu,
    _uncovered_mask_for_window_gpu,
    depths_batch_gpu,
)
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK, _pallas_triton_available

_ORIG_DEPTHS_BATCH_GPU: Any = depths_batch_gpu


def _call_depths_batch_gpu(
    items: Sequence[tuple[FieldHits, npt.NDArray[np.int64], npt.NDArray[np.int64] | None]],
    *,
    need_extra: bool = True,
    interpret: bool = False,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]]:
    """Dispatch `depths_batch_gpu` while respecting monkeypatches on either `_hullfield_gpu` or this module."""
    from mapgen.sim import _hullfield_gpu  # noqa: PLC0415

    local_fn: Any = depths_batch_gpu
    fn: Any = local_fn if local_fn is not _ORIG_DEPTHS_BATCH_GPU else _hullfield_gpu.depths_batch_gpu
    result: list[
        tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64], npt.NDArray[np.int64]]
    ] = fn(items, need_extra=need_extra, interpret=interpret)
    return result


# Static mesh padding ladder (power-of-four) so XLA compiles at most 5 sizes across all maps.
_MESH_PAD_LADDER: Final[tuple[int, ...]] = (4096, 16384, 65536, 262144, 1048576)
# Hit-buffer padding ladder matching `_SCAN_LADDER` heights.
_HITS_PAD_LADDER: Final[tuple[int, ...]] = tuple(h for h, _ in _SCAN_LADDER)
# Active (box, tri) compaction ladder for vertical rasterizer.
_BT_PAD_LADDER: Final[tuple[int, ...]] = (4096, 16384, 65536, 262144, 524288)
# Coupled (active_bf, total_cuts) ladder for batched GPU `_thin_walls` (capped at <= 1 << 20 cuts).
_THIN_CUT_LADDER: Final[tuple[tuple[int, int], ...]] = (
    (4096, 16384),
    (16384, 65536),
    (65536, 262144),
    (131072, 524288),
    (262144, 1048576),
)
# Ladder for thin-wall pair expansion (capped at <= 1 << 20 pairs).
_THIN_PAIR_LADDER: Final[tuple[int, ...]] = (4096, 16384, 65536, 262144, 524288, 1048576)
# Coupled (active_bs, total_pairs) ladder for batched GPU `_upright_walls` (capped at <= 1 << 20 pairs).
_SHEET_PAIR_LADDER: Final[tuple[tuple[int, int], ...]] = (
    (4096, 16384),
    (16384, 65536),
    (65536, 262144),
    (131072, 524288),
    (262144, 1048576),
)
# Ladder for deduplicated unique XY box counts inside `thin_walls_batch_gpu_vram` / `upright_walls_batch_gpu_vram`.
_DEDUP_BOX_LADDER: Final[tuple[int, ...]] = (16, 64, 256)
# Box chunk size for GPU filtering (1 for single-box calls or 64 for batched calls).
_GPU_BOX_CHUNK: Final[int] = 64
# Maximum cuts per thin-wall expansion chunk to keep VRAM bounded (<= 1M elements per launch).
_MAX_GPU_THIN_CUTS: Final[int] = 1 << 20
# Maximum sheet-cell pairs per upright-wall expansion chunk (<= 1M elements per launch).
_MAX_GPU_SHEET_PAIRS: Final[int] = 1 << 20
# Conservative barycentric tolerance in float32 (shared-edge double hits are deduplicated by `_repeats`).
_VRAM_BARY_EPS: Final[float] = 1e-6
_VRAM_THIN_EPS: Final[float] = 1e-5
# Binary search iterations for thin-wall cut pairing (handles up to 2^16 = 65536 cuts per grid row).
_THIN_BSEARCH_STEPS: Final[int] = 16


def _quantize_z_f32_gpu(z: jax.Array) -> jax.Array:
    """Compute exact `rint(-10^_TIE * float64(z))` in int32 without float32 multiplication rounding error."""
    z_int = jnp.trunc(z)
    z_frac = z - z_int
    scale_i = jnp.int32(-(10**_TIE))
    scale_f = jnp.float32(-(10**_TIE))
    return scale_i * z_int.astype(jnp.int32) + jnp.rint(scale_f * z_frac).astype(jnp.int32)


def _select_1d_cap(count: int, ladder: tuple[int, ...], *, small: int | None = None) -> int:
    if small is not None and count <= small:
        return small
    for cap in ladder:
        if count <= cap:
            return cap
    return _next_pow4(count, ladder[-1])


@functools.partial(jax.jit, static_argnames=("h_cap",))
def _alloc_empty_hits_gpu(
    *, h_cap: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Allocate a ladder-padded empty 7-tuple of VRAM hit arrays."""
    return (
        jnp.full((h_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.float32),
        jnp.zeros((h_cap,), dtype=jnp.uint8),
        jnp.zeros((h_cap,), dtype=jnp.uint8),
    )


@functools.partial(jax.jit, static_argnames=("w_cap",))
def _alloc_empty_thin_walls_gpu(*, w_cap: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Allocate a ladder-padded empty 4-tuple of VRAM thin-wall arrays."""
    return (
        jnp.full((w_cap,), jnp.int32(-1), dtype=jnp.int32),
        jnp.full((w_cap,), jnp.int32(-1), dtype=jnp.int32),
        jnp.zeros((w_cap,), dtype=jnp.float32),
        jnp.zeros((w_cap,), dtype=jnp.float32),
    )


@functools.partial(jax.jit, static_argnames=("uw_cap",))
def _alloc_empty_upright_walls_gpu(*, uw_cap: int) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Allocate a ladder-padded empty 5-tuple of VRAM upright-wall arrays."""
    return (
        jnp.zeros((uw_cap,), dtype=jnp.int32),
        jnp.zeros((uw_cap,), dtype=jnp.float32),
        jnp.zeros((uw_cap,), dtype=jnp.float32),
        jnp.zeros((uw_cap,), dtype=jnp.int32),
        jnp.zeros((uw_cap,), dtype=jnp.int32),
    )


@jax.jit
def _append_tuple_at_offset_gpu(
    dst: tuple[jax.Array, ...],
    src: tuple[jax.Array, ...],
    dst_offset: jax.Array,
    src_count: jax.Array,
) -> tuple[jax.Array, ...]:
    """Scatter the first `src_count` elements of ladder-padded `src` into `dst` at runtime `dst_offset`."""
    dst_cap = dst[0].shape[0]
    src_cap = src[0].shape[0]
    idx = jnp.arange(src_cap, dtype=jnp.int32)
    target = jnp.where(idx < src_count, dst_offset + idx, jnp.int32(dst_cap))
    return tuple(d.at[target].set(s, mode="drop") for d, s in zip(dst, src, strict=True))


def _split_f64_to_f32_pair(arr: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Split float64 coordinates into `(hi, lo)` float32 pairs (~48-bit precision without x64)."""
    hi = arr.astype(np.float32)
    lo = (arr - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


@dataclass(frozen=True)
class _GpuNonWallMesh:
    """Static once-per-(MeshTriangles, cell) non-wall triangles resident in GPU VRAM."""

    count: int
    m_pad: int
    cell: float
    valid: jax.Array  # uint8[m_pad]
    lo_x: jax.Array  # float32[m_pad]
    lo_y: jax.Array
    lo_z: jax.Array
    hi_x: jax.Array
    hi_y: jax.Array
    hi_z: jax.Array
    lo_m_x: jax.Array  # float32[m_pad]: low_x - margin_x (rounded down 1 ULP)
    lo_m_y: jax.Array
    hi_m_x: jax.Array  # float32[m_pad]: high_x + margin_x (rounded up 1 ULP)
    hi_m_y: jax.Array
    ax_hi: jax.Array  # float32[m_pad]
    ax_lo: jax.Array
    ay_hi: jax.Array
    ay_lo: jax.Array
    az: jax.Array
    uvx: jax.Array  # float32[m_pad]: v1y / den
    uvy: jax.Array  # float32[m_pad]: -v1x / den
    vvx: jax.Array  # float32[m_pad]: -v0y / den
    vvy: jax.Array  # float32[m_pad]: v0x / den
    dz_ca: jax.Array
    dz_ba: jax.Array
    thin_u8: jax.Array  # uint8[m_pad]
    tlo_x: jax.Array
    thi_x: jax.Array
    tlo_y: jax.Array
    thi_y: jax.Array
    crossing: jax.Array  # int32[m_pad]
    walk_u8: jax.Array  # uint8[m_pad]
    nw_pos: jax.Array  # int32[m_pad]


@dataclass(frozen=True)
class _GpuUprightFaces:
    """Static once-per-MeshTriangles upright faces resident in GPU VRAM for `_thin_walls`."""

    count: int
    u_pad: int
    lo_x: jax.Array  # float32[u_pad]
    lo_y: jax.Array
    hi_x: jax.Array
    hi_y: jax.Array
    flag_x: jax.Array  # uint8[u_pad]: 0=inactive, 1=enters, 2=exits
    flag_y: jax.Array  # uint8[u_pad]: 0=inactive, 1=enters, 2=exits
    vx_hi: jax.Array  # float32[u_pad, 3]
    vx_lo: jax.Array
    vy_hi: jax.Array
    vy_lo: jax.Array
    vz: jax.Array  # float32[u_pad, 3]


@dataclass(frozen=True)
class _GpuUprightSheets:
    """Static once-per-(MeshTriangles, cell) upright displacement sheets resident in GPU VRAM."""

    count: int
    s_pad: int
    cell: float
    valid: jax.Array  # uint8[s_pad]
    lo_x: jax.Array  # float32[s_pad]
    lo_y: jax.Array
    hi_x: jax.Array
    hi_y: jax.Array
    tri_id: jax.Array  # int32[s_pad]
    vx_hi: jax.Array  # float32[s_pad, 3]
    vx_lo: jax.Array
    vy_hi: jax.Array
    vy_lo: jax.Array
    vz: jax.Array  # float32[s_pad, 3]


@dataclass(frozen=True)
class GpuFieldBatch:
    """VRAM-resident batch of rasterized hits, full-solid rays, and thin walls for `device_grids_from_hits`."""

    origins: tuple[npt.NDArray[np.float32], ...]
    nx_list: tuple[int, ...]
    ny_list: tuple[int, ...]
    ray_offsets: tuple[int, ...]
    total_cells: int
    cell: float
    walked: npt.NDArray[np.float64] | None
    n_hits: int
    g_ray: jax.Array  # int32[h_cap] (padded with _SENTINEL_RAY)
    q_depth: jax.Array  # int32[h_cap]
    steps: jax.Array  # int32[h_cap]
    faces: jax.Array  # int32[h_cap]
    heights: jax.Array  # float32[h_cap]
    walk_u8: jax.Array  # uint8[h_cap]
    inner_u8: jax.Array  # uint8[h_cap]
    n_full: int
    full_rays: jax.Array | None  # int32[f_cap] (padded with -1)
    n_thin: int
    thin_ray: jax.Array | None  # int32[w_cap] (padded with -1)
    thin_other: jax.Array | None  # int32[w_cap] (padded with -1)
    thin_low: jax.Array | None  # float32[w_cap]
    thin_high: jax.Array | None  # float32[w_cap]


def _empty_gpu_non_wall_mesh(m_pad: int, cell_f: float) -> _GpuNonWallMesh:
    """Create an empty padded `_GpuNonWallMesh` in GPU VRAM."""
    with JAX_DEVICE_LOCK:
        zf_d, zi_d, zu_d = jax.device_put(
            (np.zeros(m_pad, np.float32), np.zeros(m_pad, np.int32), np.zeros(m_pad, np.uint8))
        )
    return _GpuNonWallMesh(
        0,
        m_pad,
        cell_f,
        zu_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zu_d,
        zf_d,
        zf_d,
        zf_d,
        zf_d,
        zi_d,
        zu_d,
        zi_d,
    )


def get_gpu_non_wall_mesh(triangles: MeshTriangles, cell: float, *, interpret: bool = False) -> _GpuNonWallMesh:
    """Get or upload the static once-per-(MeshTriangles, cell) non-wall triangle cache in GPU VRAM."""
    cell_f = float(cell)
    key = ("nw", cell_f, interpret)
    with JAX_DEVICE_LOCK:
        cached: _GpuNonWallMesh | None = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached

    nw_ids, nw_nz, nw_lo, nw_hi = _non_wall_index(triangles)
    if len(nw_ids) > 0:
        tri = triangles.tri[nw_ids]
        a, b, c = tri[:, 0, :], tri[:, 1, :], tri[:, 2, :]
        v0x, v0y = c[:, 0] - a[:, 0], c[:, 1] - a[:, 1]
        v1x, v1y = b[:, 0] - a[:, 0], b[:, 1] - a[:, 1]
        den = v0x * v1y - v1x * v0y
        ok_idx = np.flatnonzero(np.abs(den) > 1e-9)
    else:
        ok_idx = np.zeros(0, np.int64)
        a = b = c = np.zeros((0, 3), np.float64)
        v0x = v0y = v1x = v1y = den = np.zeros(0, np.float64)

    count = len(ok_idx)
    m_pad = _select_1d_cap(max(count, 1), _MESH_PAD_LADDER, small=256 if interpret else None)
    if count == 0:
        with JAX_DEVICE_LOCK:
            cached = triangles._gpu_cache.get(key)
            if cached is not None:
                return cached
            res = _empty_gpu_non_wall_mesh(m_pad, cell_f)
            triangles._gpu_cache[key] = res
            return res

    ids_ok, nz_ok, lo_ok, hi_ok = nw_ids[ok_idx], nw_nz[ok_idx], nw_lo[ok_idx], nw_hi[ok_idx]
    a_ok, b_ok, c_ok = a[ok_idx], b[ok_idx], c[ok_idx]
    v0x_ok, v0y_ok, v1x_ok, v1y_ok, inv_den = v0x[ok_idx], v0y[ok_idx], v1x[ok_idx], v1y[ok_idx], 1.0 / den[ok_idx]

    flat = _may_widen(triangles, ids_ok, nz_ok, cell_f)
    spans = hi_ok[:, :2] - lo_ok[:, :2]
    thin_margin = np.maximum(cell_f - spans, 0.0) / 2.0
    margin = np.where(flat[:, None], thin_margin, 0.0)
    thin_face = flat & (spans.min(axis=1) < cell_f)
    crossing_i64, walkable_b = _faces(triangles.sheet[ids_ok], nz_ok)
    ax_hi, ax_lo = _split_f64_to_f32_pair(a_ok[:, 0])
    ay_hi, ay_lo = _split_f64_to_f32_pair(a_ok[:, 1])
    ninf, pinf = np.float32(-np.inf), np.float32(np.inf)

    host_arrays = (
        _pad_1d(np.ones(count, np.uint8), m_pad, 0),
        _pad_1d(np.nextafter(lo_ok[:, 0].astype(np.float32), ninf), m_pad, 0.0),
        _pad_1d(np.nextafter(lo_ok[:, 1].astype(np.float32), ninf), m_pad, 0.0),
        _pad_1d(lo_ok[:, 2].astype(np.float32), m_pad, 0.0),
        _pad_1d(np.nextafter(hi_ok[:, 0].astype(np.float32), pinf), m_pad, 0.0),
        _pad_1d(np.nextafter(hi_ok[:, 1].astype(np.float32), pinf), m_pad, 0.0),
        _pad_1d(hi_ok[:, 2].astype(np.float32), m_pad, 0.0),
        _pad_1d(np.nextafter((lo_ok[:, 0] - margin[:, 0]).astype(np.float32), ninf), m_pad, 0.0),
        _pad_1d(np.nextafter((lo_ok[:, 1] - margin[:, 1]).astype(np.float32), ninf), m_pad, 0.0),
        _pad_1d(np.nextafter((hi_ok[:, 0] + margin[:, 0]).astype(np.float32), pinf), m_pad, 0.0),
        _pad_1d(np.nextafter((hi_ok[:, 1] + margin[:, 1]).astype(np.float32), pinf), m_pad, 0.0),
        _pad_1d(ax_hi, m_pad, 0.0),
        _pad_1d(ax_lo, m_pad, 0.0),
        _pad_1d(ay_hi, m_pad, 0.0),
        _pad_1d(ay_lo, m_pad, 0.0),
        _pad_1d(a_ok[:, 2].astype(np.float32), m_pad, 0.0),
        _pad_1d((v1y_ok * inv_den).astype(np.float32), m_pad, 0.0),
        _pad_1d((-v1x_ok * inv_den).astype(np.float32), m_pad, 0.0),
        _pad_1d((-v0y_ok * inv_den).astype(np.float32), m_pad, 0.0),
        _pad_1d((v0x_ok * inv_den).astype(np.float32), m_pad, 0.0),
        _pad_1d((c_ok[:, 2] - a_ok[:, 2]).astype(np.float32), m_pad, 0.0),
        _pad_1d((b_ok[:, 2] - a_ok[:, 2]).astype(np.float32), m_pad, 0.0),
        _pad_1d(thin_face.astype(np.uint8), m_pad, 0),
        _pad_1d((lo_ok[:, 0] - thin_margin[:, 0]).astype(np.float32), m_pad, 0.0),
        _pad_1d((hi_ok[:, 0] + thin_margin[:, 0]).astype(np.float32), m_pad, 0.0),
        _pad_1d((lo_ok[:, 1] - thin_margin[:, 1]).astype(np.float32), m_pad, 0.0),
        _pad_1d((hi_ok[:, 1] + thin_margin[:, 1]).astype(np.float32), m_pad, 0.0),
        _pad_1d(crossing_i64.astype(np.int32), m_pad, 0),
        _pad_1d(walkable_b.astype(np.uint8), m_pad, 0),
        _pad_1d(ok_idx.astype(np.int32), m_pad, 0),
    )
    with JAX_DEVICE_LOCK:
        cached = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
        dev = jax.device_put(host_arrays)
        res = _GpuNonWallMesh(count, m_pad, cell_f, *dev)
        triangles._gpu_cache[key] = res
    return res


def get_gpu_upright_faces(triangles: MeshTriangles, *, interpret: bool = False) -> _GpuUprightFaces:
    """Get or upload the static once-per-MeshTriangles upright faces cache in GPU VRAM for `_thin_walls`."""
    key = ("upright_faces", interpret)
    with JAX_DEVICE_LOCK:
        cached: _GpuUprightFaces | None = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached

    faces = triangles.upright
    count = len(faces.ids)
    u_pad = _select_1d_cap(max(count, 1), _MESH_PAD_LADDER, small=256 if interpret else None)
    if count == 0:
        z_f = np.zeros(u_pad, np.float32)
        z_u = np.zeros(u_pad, np.uint8)
        z_v = np.zeros((u_pad, 3), np.float32)
        with JAX_DEVICE_LOCK:
            cached = triangles._gpu_cache.get(key)
            if cached is not None:
                return cached
            zf_d, zu_d, zv_d = jax.device_put((z_f, z_u, z_v))
            res = _GpuUprightFaces(0, u_pad, zf_d, zf_d, zf_d, zf_d, zu_d, zu_d, zv_d, zv_d, zv_d, zv_d, zv_d)
            triangles._gpu_cache[key] = res
            return res

    tri = triangles.tri[faces.ids]
    normal = faces.normal
    flag_x = np.where(np.abs(normal[:, 0]) > _EDGE, np.where(normal[:, 0] < 0, 1, 2), 0).astype(np.uint8)
    flag_y = np.where(np.abs(normal[:, 1]) > _EDGE, np.where(normal[:, 1] < 0, 1, 2), 0).astype(np.uint8)
    vx_hi, vx_lo = _split_f64_to_f32_pair(tri[:, :, 0])
    vy_hi, vy_lo = _split_f64_to_f32_pair(tri[:, :, 1])
    vz = tri[:, :, 2].astype(np.float32)

    pad_n = u_pad - count

    def _pad_v3(a: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return a if pad_n <= 0 else np.pad(a, ((0, pad_n), (0, 0)))

    host_arrays = (
        _pad_1d(np.nextafter(faces.lo[:, 0].astype(np.float32), np.float32(-np.inf)), u_pad, 0.0),
        _pad_1d(np.nextafter(faces.lo[:, 1].astype(np.float32), np.float32(-np.inf)), u_pad, 0.0),
        _pad_1d(np.nextafter(faces.hi[:, 0].astype(np.float32), np.float32(np.inf)), u_pad, 0.0),
        _pad_1d(np.nextafter(faces.hi[:, 1].astype(np.float32), np.float32(np.inf)), u_pad, 0.0),
        _pad_1d(flag_x, u_pad, 0),
        _pad_1d(flag_y, u_pad, 0),
        _pad_v3(vx_hi),
        _pad_v3(vx_lo),
        _pad_v3(vy_hi),
        _pad_v3(vy_lo),
        _pad_v3(vz),
    )
    with JAX_DEVICE_LOCK:
        cached = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
        dev = jax.device_put(host_arrays)
        res = _GpuUprightFaces(count, u_pad, *dev)
        triangles._gpu_cache[key] = res
    return res


def _upload_gpu_sheets(
    triangles: MeshTriangles,
    ids: npt.NDArray[np.int64],
    lo_xy: npt.NDArray[np.float64],
    hi_xy: npt.NDArray[np.float64],
    *,
    cell_f: float,
    key: tuple[Any, ...],
    interpret: bool,
) -> _GpuUprightSheets:
    """Upload a static displacement-sheet table `(ids, lo_xy, hi_xy)` into `triangles._gpu_cache[key]`."""
    count = len(ids)
    s_pad = _select_1d_cap(max(count, 1), _MESH_PAD_LADDER, small=256 if interpret else None)
    if count == 0:
        z_f = np.zeros(s_pad, np.float32)
        z_i = np.zeros(s_pad, np.int32)
        z_u = np.zeros(s_pad, np.uint8)
        z_v = np.zeros((s_pad, 3), np.float32)
        with JAX_DEVICE_LOCK:
            cached: _GpuUprightSheets | None = triangles._gpu_cache.get(key)
            if cached is not None:
                return cached
            zf_d, zi_d, zu_d, zv_d = jax.device_put((z_f, z_i, z_u, z_v))
            res = _GpuUprightSheets(0, s_pad, cell_f, zu_d, zf_d, zf_d, zf_d, zf_d, zi_d, zv_d, zv_d, zv_d, zv_d, zv_d)
            triangles._gpu_cache[key] = res
            return res

    tri = triangles.tri[ids]
    vx_hi, vx_lo = _split_f64_to_f32_pair(tri[:, :, 0])
    vy_hi, vy_lo = _split_f64_to_f32_pair(tri[:, :, 1])
    vz = tri[:, :, 2].astype(np.float32)
    pad_n = s_pad - count

    def _pad_v3(a: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return a if pad_n <= 0 else np.pad(a, ((0, pad_n), (0, 0)))

    host_arrays = (
        _pad_1d(np.ones(count, np.uint8), s_pad, 0),
        _pad_1d(lo_xy[:, 0].astype(np.float32), s_pad, 0.0),
        _pad_1d(lo_xy[:, 1].astype(np.float32), s_pad, 0.0),
        _pad_1d(hi_xy[:, 0].astype(np.float32), s_pad, 0.0),
        _pad_1d(hi_xy[:, 1].astype(np.float32), s_pad, 0.0),
        _pad_1d(ids.astype(np.int32), s_pad, 0),
        _pad_v3(vx_hi),
        _pad_v3(vx_lo),
        _pad_v3(vy_hi),
        _pad_v3(vy_lo),
        _pad_v3(vz),
    )
    with JAX_DEVICE_LOCK:
        cached = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
        dev = jax.device_put(host_arrays)
        res = _GpuUprightSheets(count, s_pad, cell_f, *dev)
        triangles._gpu_cache[key] = res
    return res


def get_gpu_upright_sheets(triangles: MeshTriangles, cell: float, *, interpret: bool = False) -> _GpuUprightSheets:
    """Get or upload the static once-per-(MeshTriangles, cell) upright displacement sheets in GPU VRAM."""
    cell_f = float(cell)
    key = ("upright_sheets", cell_f, interpret)
    with JAX_DEVICE_LOCK:
        cached: _GpuUprightSheets | None = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
    u_ids, u_lo, u_hi = _upright_sheet_index(triangles, cell_f)
    return _upload_gpu_sheets(triangles, u_ids, u_lo, u_hi, cell_f=cell_f, key=key, interpret=interpret)


def get_gpu_all_sheets(triangles: MeshTriangles, *, interpret: bool = False) -> _GpuUprightSheets:
    """Get or upload all displacement sheets of `triangles` in GPU VRAM for batched `sheet_columns`."""
    key = ("all_sheets", interpret)
    with JAX_DEVICE_LOCK:
        cached: _GpuUprightSheets | None = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
    s_ids = triangles.sheet_ids if triangles.sheet_ids is not None else np.flatnonzero(triangles.sheet)
    s_lo = triangles.lo[s_ids, :2] if len(s_ids) else np.zeros((0, 2), np.float64)
    s_hi = triangles.hi[s_ids, :2] if len(s_ids) else np.zeros((0, 2), np.float64)
    return _upload_gpu_sheets(triangles, s_ids, s_lo, s_hi, cell_f=0.0, key=key, interpret=interpret)


# ---------------------------------------------------------------------------
# 1. GPU-Resident Static-Mesh Vertical Rasterizer
# ---------------------------------------------------------------------------


@jax.jit
def _count_nw_boxes_gpu(  # noqa: PLR0917
    valid: jax.Array,
    lo_x: jax.Array,
    lo_y: jax.Array,
    lo_z: jax.Array,
    hi_x: jax.Array,
    hi_y: jax.Array,
    hi_z: jax.Array,
    lo_m_x: jax.Array,
    lo_m_y: jax.Array,
    hi_m_x: jax.Array,
    hi_m_y: jax.Array,
    box_active: jax.Array,
    box_lo_x: jax.Array,
    box_lo_y: jax.Array,
    box_hi_x: jax.Array,
    box_hi_y: jax.Array,
    box_z_lo: jax.Array,
    box_z_hi: jax.Array,
    corner_x: jax.Array,
    corner_y: jax.Array,
    nx_arr: jax.Array,
    ny_arr: jax.Array,
    inv_cell: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-box AABB filter and pair counts on GPU against static `_GpuNonWallMesh`."""
    keep = (
        (box_active[:, None] != jnp.uint8(0))
        & (valid[None, :] != jnp.uint8(0))
        & (hi_x[None, :] >= box_lo_x[:, None])
        & (lo_x[None, :] <= box_hi_x[:, None])
        & (hi_y[None, :] >= box_lo_y[:, None])
        & (lo_y[None, :] <= box_hi_y[:, None])
        & (hi_z[None, :] >= box_z_lo[:, None])
        & (lo_z[None, :] <= box_z_hi[:, None])
    )
    lo0 = jnp.maximum(jnp.floor((lo_m_x[None, :] - corner_x[:, None]) * inv_cell).astype(jnp.int32), jnp.int32(0))
    lo1 = jnp.maximum(jnp.floor((lo_m_y[None, :] - corner_y[:, None]) * inv_cell).astype(jnp.int32), jnp.int32(0))
    hi0 = jnp.minimum(
        jnp.floor((hi_m_x[None, :] - corner_x[:, None]) * inv_cell).astype(jnp.int32), nx_arr[:, None] - jnp.int32(1)
    )
    hi1 = jnp.minimum(
        jnp.floor((hi_m_y[None, :] - corner_y[:, None]) * inv_cell).astype(jnp.int32), ny_arr[:, None] - jnp.int32(1)
    )
    w0 = jnp.maximum(hi0 - lo0 + jnp.int32(1), jnp.int32(0))
    w1 = jnp.maximum(hi1 - lo1 + jnp.int32(1), jnp.int32(0))
    cnt = jnp.where(keep, w0 * w1, jnp.int32(0))
    n_active = jnp.sum((cnt > jnp.int32(0)).astype(jnp.int32), dtype=jnp.int32)
    total_pairs = jnp.sum(cnt, dtype=jnp.int32)
    return n_active, total_pairs, cnt.reshape(-1)


@functools.partial(jax.jit, static_argnames=("t_cap", "m_pad"))
def _compact_nw_bt_gpu(  # noqa: PLR0917
    flat_cnt: jax.Array,
    lo_m_x: jax.Array,
    lo_m_y: jax.Array,
    hi_m_x: jax.Array,
    hi_m_y: jax.Array,
    corner_x: jax.Array,
    corner_y: jax.Array,
    nx_arr: jax.Array,
    ny_arr: jax.Array,
    inv_cell: jax.Array,
    *,
    t_cap: int,
    m_pad: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact active `(box, tri)` pairs and recompute their grid bounds on GPU."""
    active = flat_cnt > jnp.int32(0)
    idx = jnp.nonzero(active, size=t_cap, fill_value=0)[0].astype(jnp.int32)
    n_act = jnp.sum(active.astype(jnp.int32), dtype=jnp.int32)
    is_real = jnp.arange(t_cap, dtype=jnp.int32) < n_act
    bt_b = jnp.where(is_real, idx // jnp.int32(m_pad), jnp.int32(0))
    bt_t = jnp.where(is_real, idx % jnp.int32(m_pad), jnp.int32(0))
    bt_cnt = jnp.where(is_real, flat_cnt[idx], jnp.int32(0))

    cx, cy = corner_x[bt_b], corner_y[bt_b]
    lo0 = jnp.maximum(jnp.floor((lo_m_x[bt_t] - cx) * inv_cell).astype(jnp.int32), jnp.int32(0))
    lo1 = jnp.maximum(jnp.floor((lo_m_y[bt_t] - cy) * inv_cell).astype(jnp.int32), jnp.int32(0))
    hi1 = jnp.minimum(jnp.floor((hi_m_y[bt_t] - cy) * inv_cell).astype(jnp.int32), ny_arr[bt_b] - jnp.int32(1))
    w1 = jnp.maximum(hi1 - lo1 + jnp.int32(1), jnp.int32(1))
    return bt_b, bt_t, bt_cnt, lo0, lo1, w1


def _eval_static_vertical_hit(  # noqa: PLR0917
    px: jax.Array,
    py: jax.Array,
    ax_hi: jax.Array,
    ax_lo: jax.Array,
    ay_hi: jax.Array,
    ay_lo: jax.Array,
    az: jax.Array,
    uvx: jax.Array,
    uvy: jax.Array,
    vvx: jax.Array,
    vvy: jax.Array,
    dz_ca: jax.Array,
    dz_ba: jax.Array,
    thin: jax.Array,
    tlo_x: jax.Array,
    thi_x: jax.Array,
    tlo_y: jax.Array,
    thi_y: jax.Array,
    active: jax.Array,
    edge_f: float,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate barycentric hit, thin-face AABB fallback, `within`, and `z` for one Pallas-Triton block."""
    v2x = (px - ax_hi) - ax_lo
    v2y = (py - ay_hi) - ay_lo
    u = v2x * uvx + v2y * uvy
    v = v2x * vvx + v2y * vvy
    uv = u + v
    bary_hit = (
        (u >= jnp.float32(-_VRAM_BARY_EPS))
        & (v >= jnp.float32(-_VRAM_BARY_EPS))
        & (uv <= jnp.float32(1.0 + _VRAM_BARY_EPS))
    )
    thin_eps = jnp.float32(_VRAM_THIN_EPS)
    thin_hit = (
        thin
        & (~bary_hit)
        & (px >= tlo_x - thin_eps)
        & (px <= thi_x + thin_eps)
        & (py >= tlo_y - thin_eps)
        & (py <= thi_y + thin_eps)
    )
    hit = active & (bary_hit | thin_hit)
    within = (~thin) & (u > jnp.float32(edge_f)) & (v > jnp.float32(edge_f)) & (uv < jnp.float32(1.0 - edge_f))
    return hit.astype(jnp.uint8), az + u * dz_ca + v * dz_ba, within.astype(jnp.uint8)


def _make_static_vertical_hits_pallas_kernel(num_pairs: int, cell_f: float) -> Any:
    """Create the Pallas-Triton vertical rasterizer reading directly from static `_GpuNonWallMesh` in VRAM."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store
    edge_f = float(_EDGE)

    def kernel(  # noqa: PLR0917
        local_bt_ref: Any,
        bt_b_ref: Any,
        bt_t_ref: Any,
        bt_starts_ref: Any,
        bt_lo0_ref: Any,
        bt_lo1_ref: Any,
        bt_w1_ref: Any,
        box_cx_ref: Any,
        box_cy_ref: Any,
        box_ny_ref: Any,
        box_ray_off_ref: Any,
        ax_hi_ref: Any,
        ax_lo_ref: Any,
        ay_hi_ref: Any,
        ay_lo_ref: Any,
        az_ref: Any,
        uvx_ref: Any,
        uvy_ref: Any,
        vvx_ref: Any,
        vvy_ref: Any,
        dz_ca_ref: Any,
        dz_ba_ref: Any,
        thin_ref: Any,
        tlo_x_ref: Any,
        thi_x_ref: Any,
        tlo_y_ref: Any,
        thi_y_ref: Any,
        out_hit_ref: Any,
        out_ray_ref: Any,
        out_tri_ref: Any,
        out_z_ref: Any,
        out_inner_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        p = pid * jnp.int32(PALLAS_RASTER_BLOCK) + jnp.arange(0, PALLAS_RASTER_BLOCK, dtype=jnp.int32)
        in_bounds = p < jnp.int32(num_pairs)
        safe_p = jnp.minimum(p, jnp.int32(num_pairs - 1))
        bt = load_fn(local_bt_ref.at[safe_p], mask=in_bounds, other=jnp.int32(-1))
        active = in_bounds & (bt >= jnp.int32(0))
        safe_bt = jnp.maximum(bt, jnp.int32(0))

        z_i, o_i, z_f = jnp.int32(0), jnp.int32(1), jnp.float32(0.0)
        b = load_fn(bt_b_ref.at[safe_bt], mask=active, other=z_i)
        t = load_fn(bt_t_ref.at[safe_bt], mask=active, other=z_i)
        start = load_fn(bt_starts_ref.at[safe_bt], mask=active, other=z_i)
        lo0 = load_fn(bt_lo0_ref.at[safe_bt], mask=active, other=z_i)
        lo1 = load_fn(bt_lo1_ref.at[safe_bt], mask=active, other=z_i)
        w1 = load_fn(bt_w1_ref.at[safe_bt], mask=active, other=o_i)

        cx = load_fn(box_cx_ref.at[b], mask=active, other=z_f)
        cy = load_fn(box_cy_ref.at[b], mask=active, other=z_f)
        ny = load_fn(box_ny_ref.at[b], mask=active, other=o_i)
        ray_off = load_fn(box_ray_off_ref.at[b], mask=active, other=z_i)

        off = jnp.where(active, p - start, z_i)
        q = off // w1
        i, j = lo0 + q, lo1 + (off - q * w1)
        px = cx + i.astype(jnp.float32) * jnp.float32(cell_f)
        py = cy + j.astype(jnp.float32) * jnp.float32(cell_f)

        hit_u8, z, inner_u8 = _eval_static_vertical_hit(
            px,
            py,
            load_fn(ax_hi_ref.at[t], mask=active, other=z_f),
            load_fn(ax_lo_ref.at[t], mask=active, other=z_f),
            load_fn(ay_hi_ref.at[t], mask=active, other=z_f),
            load_fn(ay_lo_ref.at[t], mask=active, other=z_f),
            load_fn(az_ref.at[t], mask=active, other=z_f),
            load_fn(uvx_ref.at[t], mask=active, other=z_f),
            load_fn(uvy_ref.at[t], mask=active, other=z_f),
            load_fn(vvx_ref.at[t], mask=active, other=z_f),
            load_fn(vvy_ref.at[t], mask=active, other=z_f),
            load_fn(dz_ca_ref.at[t], mask=active, other=z_f),
            load_fn(dz_ba_ref.at[t], mask=active, other=z_f),
            load_fn(thin_ref.at[t], mask=active, other=jnp.uint8(0)) != jnp.uint8(0),
            load_fn(tlo_x_ref.at[t], mask=active, other=z_f),
            load_fn(thi_x_ref.at[t], mask=active, other=z_f),
            load_fn(tlo_y_ref.at[t], mask=active, other=z_f),
            load_fn(thi_y_ref.at[t], mask=active, other=z_f),
            active,
            edge_f,
        )
        store_fn(out_hit_ref.at[safe_p], hit_u8, mask=in_bounds)
        store_fn(out_ray_ref.at[safe_p], ray_off + i * ny + j, mask=in_bounds)
        store_fn(out_tri_ref.at[safe_p], t, mask=in_bounds)
        store_fn(out_z_ref.at[safe_p], z, mask=in_bounds)
        store_fn(out_inner_ref.at[safe_p], inner_u8, mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("num_pairs_pad", "cell_f", "interpret"))
def _raster_static_pairs_gpu(  # noqa: PLR0917
    bt_b: jax.Array,
    bt_t: jax.Array,
    bt_cnt: jax.Array,
    bt_lo0: jax.Array,
    bt_lo1: jax.Array,
    bt_w1: jax.Array,
    box_cx: jax.Array,
    box_cy: jax.Array,
    box_ny: jax.Array,
    box_ray_off: jax.Array,
    ax_hi: jax.Array,
    ax_lo: jax.Array,
    ay_hi: jax.Array,
    ay_lo: jax.Array,
    az: jax.Array,
    uvx: jax.Array,
    uvy: jax.Array,
    vvx: jax.Array,
    vvy: jax.Array,
    dz_ca: jax.Array,
    dz_ba: jax.Array,
    thin_u8: jax.Array,
    tlo_x: jax.Array,
    thi_x: jax.Array,
    tlo_y: jax.Array,
    thi_y: jax.Array,
    crossing: jax.Array,
    walk_u8: jax.Array,
    nw_pos: jax.Array,
    bt_offset: jax.Array,
    bt_end: jax.Array,
    total_pairs: jax.Array,
    *,
    num_pairs_pad: int,
    cell_f: float,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Expand `(box, tri, cell)` pairs, rasterize via Pallas-Triton, compact and enrich hits in VRAM."""
    t_idx = jnp.arange(bt_cnt.shape[0], dtype=jnp.int32)
    masked_cnt = jnp.where((t_idx >= bt_offset) & (t_idx < bt_end), bt_cnt, jnp.int32(0))
    bt_ends = jnp.cumsum(masked_cnt, dtype=jnp.int32)
    bt_starts = bt_ends - masked_cnt
    p_idx = jnp.arange(num_pairs_pad, dtype=jnp.int32)
    raw_bt = jnp.searchsorted(bt_ends, p_idx, side="right").astype(jnp.int32)
    local_bt = jnp.where(
        p_idx < total_pairs,
        jnp.minimum(raw_bt, jnp.int32(bt_ends.shape[0] - 1)),
        jnp.int32(-1),
    )
    num_blocks = (num_pairs_pad + PALLAS_RASTER_BLOCK - 1) // PALLAS_RASTER_BLOCK
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=4)
    )
    out_hit, out_ray, out_tri, out_z, out_inner = pl.pallas_call(
        _make_static_vertical_hits_pallas_kernel(num_pairs_pad, cell_f),
        out_shape=(
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.uint8),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.int32),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.int32),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.float32),
            jax.ShapeDtypeStruct((num_pairs_pad,), jnp.uint8),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="hullfield_static_vertical_hits_pallas",
    )(
        local_bt,
        bt_b,
        bt_t,
        bt_starts,
        bt_lo0,
        bt_lo1,
        bt_w1,
        box_cx,
        box_cy,
        box_ny,
        box_ray_off,
        ax_hi,
        ax_lo,
        ay_hi,
        ay_lo,
        az,
        uvx,
        uvy,
        vvx,
        vvy,
        dz_ca,
        dz_ba,
        thin_u8,
        tlo_x,
        thi_x,
        tlo_y,
        thi_y,
    )
    hit_bool = out_hit != jnp.uint8(0)
    hit_i32 = hit_bool.astype(jnp.int32)
    pos = jnp.cumsum(hit_i32) - jnp.int32(1)
    n_hits = jnp.sum(hit_i32, dtype=jnp.int32)
    dst = jnp.where(hit_bool, pos, jnp.int32(num_pairs_pad))
    c_ray = jnp.full((num_pairs_pad,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst].set(out_ray, mode="drop")
    c_tri = jnp.zeros((num_pairs_pad,), dtype=jnp.int32).at[dst].set(out_tri, mode="drop")
    c_z = jnp.zeros((num_pairs_pad,), dtype=jnp.float32).at[dst].set(out_z, mode="drop")
    c_inner = jnp.zeros((num_pairs_pad,), dtype=jnp.uint8).at[dst].set(out_inner, mode="drop")
    c_q = _quantize_z_f32_gpu(c_z)
    return n_hits, c_ray, c_q, crossing[c_tri], nw_pos[c_tri], c_z, walk_u8[c_tri], c_inner


def _pack_box_chunk(
    boxes: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float], npt.NDArray[np.float64], int, int, int]],
    b_pad: int,
) -> tuple[npt.NDArray[Any], ...]:
    """Pack up to `b_pad` box descriptors into contiguous 32-bit arrays."""
    n = len(boxes)
    active = np.zeros(b_pad, np.uint8)
    active[:n] = 1
    b_lo_x = np.zeros(b_pad, np.float32)
    b_lo_y = np.zeros(b_pad, np.float32)
    b_hi_x = np.zeros(b_pad, np.float32)
    b_hi_y = np.zeros(b_pad, np.float32)
    b_z_lo = np.zeros(b_pad, np.float32)
    b_z_hi = np.zeros(b_pad, np.float32)
    cx = np.zeros(b_pad, np.float32)
    cy = np.zeros(b_pad, np.float32)
    nx_a = np.ones(b_pad, np.int32)
    ny_a = np.ones(b_pad, np.int32)
    r_off = np.zeros(b_pad, np.int32)
    for k, (box, z_span, corner, nx, ny, off) in enumerate(boxes):
        b_lo_x[k], b_lo_y[k], b_hi_x[k], b_hi_y[k] = box[0], box[1], box[2], box[3]
        b_z_lo[k], b_z_hi[k] = z_span[0], z_span[1]
        cx[k], cy[k] = corner[0], corner[1]
        nx_a[k], ny_a[k] = nx, ny
        r_off[k] = off
    return active, b_lo_x, b_lo_y, b_hi_x, b_hi_y, b_z_lo, b_z_hi, cx, cy, nx_a, ny_a, r_off


def _run_raster_bt_chunk(
    gpu_nw: _GpuNonWallMesh,
    *,
    bt_b: jax.Array,
    bt_t: jax.Array,
    bt_cnt: jax.Array,
    bt_lo0: jax.Array,
    bt_lo1: jax.Array,
    bt_w1: jax.Array,
    box_cx: jax.Array,
    box_cy: jax.Array,
    box_ny: jax.Array,
    box_ray_off: jax.Array,
    bt_offset: int,
    bt_end: int,
    total_pairs: int,
    p_cap: int,
    interpret: bool,
) -> tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]:
    """Rasterize one chunk of `<= _MAX_GPU_RASTER_PAIRS` pairs and return ladder-padded VRAM hits."""
    n_hits_d, c_ray, c_q, c_step, c_face, c_z, c_walk, c_inner = _raster_static_pairs_gpu(
        bt_b,
        bt_t,
        bt_cnt,
        bt_lo0,
        bt_lo1,
        bt_w1,
        box_cx,
        box_cy,
        box_ny,
        box_ray_off,
        gpu_nw.ax_hi,
        gpu_nw.ax_lo,
        gpu_nw.ay_hi,
        gpu_nw.ay_lo,
        gpu_nw.az,
        gpu_nw.uvx,
        gpu_nw.uvy,
        gpu_nw.vvx,
        gpu_nw.vvy,
        gpu_nw.dz_ca,
        gpu_nw.dz_ba,
        gpu_nw.thin_u8,
        gpu_nw.tlo_x,
        gpu_nw.thi_x,
        gpu_nw.tlo_y,
        gpu_nw.thi_y,
        gpu_nw.crossing,
        gpu_nw.walk_u8,
        gpu_nw.nw_pos,
        np.int32(bt_offset),
        np.int32(bt_end),
        np.int32(total_pairs),
        num_pairs_pad=p_cap,
        cell_f=gpu_nw.cell,
        interpret=interpret,
    )
    return int(n_hits_d), (c_ray, c_q, c_step, c_face, c_z, c_walk, c_inner)


def _raster_box_chunk_vram(
    gpu_nw: _GpuNonWallMesh,
    chunk_specs: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float], npt.NDArray[np.float64], int, int, int]],
    inv_cell_d: jax.Array,
    *,
    interpret: bool,
) -> list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]]:
    """Rasterize one chunk of up to `_GPU_BOX_CHUNK` boxes and return non-empty `(n_hits, padded_tuple)` entries."""
    b_pad = 1 if len(chunk_specs) == 1 else _GPU_BOX_CHUNK
    b_act, b_lo_x, b_lo_y, b_hi_x, b_hi_y, b_z_lo, b_z_hi, cx, cy, nx_a, ny_a, r_off = jax.device_put(
        _pack_box_chunk(chunk_specs, b_pad)
    )
    n_act_d, tot_p_d, flat_cnt = _count_nw_boxes_gpu(
        gpu_nw.valid,
        gpu_nw.lo_x,
        gpu_nw.lo_y,
        gpu_nw.lo_z,
        gpu_nw.hi_x,
        gpu_nw.hi_y,
        gpu_nw.hi_z,
        gpu_nw.lo_m_x,
        gpu_nw.lo_m_y,
        gpu_nw.hi_m_x,
        gpu_nw.hi_m_y,
        b_act,
        b_lo_x,
        b_lo_y,
        b_hi_x,
        b_hi_y,
        b_z_lo,
        b_z_hi,
        cx,
        cy,
        nx_a,
        ny_a,
        inv_cell_d,
    )
    n_act_v, tot_p_v = jax.device_get((n_act_d, tot_p_d))
    n_act, tot_p = int(n_act_v), int(tot_p_v)
    if tot_p == 0:
        return []
    if n_act > _RASTER_LADDER[-1][0] and len(chunk_specs) > 1:
        mid = len(chunk_specs) // 2
        return _raster_box_chunk_vram(
            gpu_nw, chunk_specs[:mid], inv_cell_d, interpret=interpret
        ) + _raster_box_chunk_vram(gpu_nw, chunk_specs[mid:], inv_cell_d, interpret=interpret)
    t_cap, p_cap_all = _select_coupled_caps(
        max(n_act, 1),
        max(min(tot_p, _MAX_GPU_RASTER_PAIRS), 1),
        _RASTER_LADDER,
        small=(256, 4096) if interpret else None,
    )
    bt_b, bt_t, bt_cnt, bt_lo0, bt_lo1, bt_w1 = _compact_nw_bt_gpu(
        flat_cnt,
        gpu_nw.lo_m_x,
        gpu_nw.lo_m_y,
        gpu_nw.hi_m_x,
        gpu_nw.hi_m_y,
        cx,
        cy,
        nx_a,
        ny_a,
        inv_cell_d,
        t_cap=t_cap,
        m_pad=gpu_nw.m_pad,
    )
    parts: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]] = []
    if tot_p <= _MAX_GPU_RASTER_PAIRS:
        nh, rest = _run_raster_bt_chunk(
            gpu_nw,
            bt_b=bt_b,
            bt_t=bt_t,
            bt_cnt=bt_cnt,
            bt_lo0=bt_lo0,
            bt_lo1=bt_lo1,
            bt_w1=bt_w1,
            box_cx=cx,
            box_cy=cy,
            box_ny=ny_a,
            box_ray_off=r_off,
            bt_offset=0,
            bt_end=n_act,
            total_pairs=tot_p,
            p_cap=p_cap_all,
            interpret=interpret,
        )
        if nh > 0:
            parts.append((nh, rest))
        return parts
    cum = np.cumsum(np.asarray(bt_cnt, dtype=np.int64)[:n_act])
    pos = 0
    while pos < n_act:
        base = int(cum[pos - 1]) if pos > 0 else 0
        end = max(pos + 1, int(np.searchsorted(cum, base + _MAX_GPU_RASTER_PAIRS, side="right")))
        sub_pairs = int(cum[end - 1]) - base
        _, sub_p_cap = _select_coupled_caps(
            max(end - pos, 1),
            max(sub_pairs, 1),
            _RASTER_LADDER,
            small=(256, 4096) if interpret else None,
        )
        nh, rest = _run_raster_bt_chunk(
            gpu_nw,
            bt_b=bt_b,
            bt_t=bt_t,
            bt_cnt=bt_cnt,
            bt_lo0=bt_lo0,
            bt_lo1=bt_lo1,
            bt_w1=bt_w1,
            box_cx=cx,
            box_cy=cy,
            box_ny=ny_a,
            box_ray_off=r_off,
            bt_offset=pos,
            bt_end=end,
            total_pairs=sub_pairs,
            p_cap=sub_p_cap,
            interpret=interpret,
        )
        if nh > 0:
            parts.append((nh, rest))
        pos = end
    return parts


def vertical_hits_batch_gpu_vram(
    triangles: MeshTriangles,
    box_specs: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float], npt.NDArray[np.float64], int, int, int]],
    cell: float,
    *,
    interpret: bool = False,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Rasterize vertical hits for all `box_specs` directly in GPU VRAM using the cached static mesh."""
    gpu_nw = get_gpu_non_wall_mesh(triangles, cell, interpret=interpret)
    if gpu_nw.count == 0 or not box_specs:
        with JAX_DEVICE_LOCK:
            e_i, e_f, e_u = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.uint8)))
        return 0, e_i, e_i, e_i, e_i, e_f, e_u, e_u

    b_step = 1 if len(box_specs) == 1 else _GPU_BOX_CHUNK
    chunks: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]] = []
    with JAX_DEVICE_LOCK:
        inv_cell_d = jax.device_put(np.float32(1.0 / float(cell)))
        for start in range(0, len(box_specs), b_step):
            chunks.extend(
                _raster_box_chunk_vram(gpu_nw, box_specs[start : start + b_step], inv_cell_d, interpret=interpret)
            )
        if not chunks:
            e_i, e_f, e_u = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.uint8)))
            return 0, e_i, e_i, e_i, e_i, e_f, e_u, e_u
        if len(chunks) == 1:
            total_hits, (g_ray, q_depth, steps, faces, heights, walk_u8, inner_u8) = chunks[0]
        else:
            total_hits = sum(nh for nh, _ in chunks)
            h_cap = _select_1d_cap(max(total_hits, 1), _HITS_PAD_LADDER, small=4096 if interpret else None)
            out = _alloc_empty_hits_gpu(h_cap=h_cap)
            cursor = 0
            for nh, arrs in chunks:
                out = _append_tuple_at_offset_gpu(out, arrs, np.int32(cursor), np.int32(nh))
                cursor += nh
            g_ray, q_depth, steps, faces, heights, walk_u8, inner_u8 = out
    return total_hits, g_ray, q_depth, steps, faces, heights, walk_u8, inner_u8


# ---------------------------------------------------------------------------
# 2. Batched GPU `_thin_walls`
# ---------------------------------------------------------------------------


@functools.partial(jax.jit, static_argnames=("axis",))
def _count_thin_cuts_gpu(  # noqa: PLR0917
    lo_x: jax.Array,
    lo_y: jax.Array,
    hi_x: jax.Array,
    hi_y: jax.Array,
    flag_axis: jax.Array,
    box_active: jax.Array,
    corner_x: jax.Array,
    corner_y: jax.Array,
    nx_arr: jax.Array,
    ny_arr: jax.Array,
    cell_f32: jax.Array,
    inv_cell: jax.Array,
    *,
    axis: int,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Count row cuts per `(box, upright_face)` on GPU for `axis` in `(0, 1)`."""
    reach_x = corner_x + (nx_arr - jnp.int32(1)).astype(jnp.float32) * cell_f32
    reach_y = corner_y + (ny_arr - jnp.int32(1)).astype(jnp.float32) * cell_f32
    near = (
        (box_active[:, None] != jnp.uint8(0))
        & (flag_axis[None, :] != jnp.uint8(0))
        & (hi_x[None, :] >= corner_x[:, None] - cell_f32)
        & (lo_x[None, :] <= reach_x[:, None] + cell_f32)
        & (hi_y[None, :] >= corner_y[:, None] - cell_f32)
        & (lo_y[None, :] <= reach_y[:, None] + cell_f32)
    )
    lo_ac = lo_y if axis == 0 else lo_x
    hi_ac = hi_y if axis == 0 else hi_x
    start_ac = corner_y if axis == 0 else corner_x
    rows_b = ny_arr if axis == 0 else nx_arr

    first = jnp.clip(
        jnp.ceil((lo_ac[None, :] - start_ac[:, None]) * inv_cell).astype(jnp.int32), jnp.int32(0), rows_b[:, None]
    )
    last = jnp.clip(
        jnp.floor((hi_ac[None, :] - start_ac[:, None]) * inv_cell).astype(jnp.int32),
        jnp.int32(-1),
        rows_b[:, None] - jnp.int32(1),
    )
    cnt = jnp.where(near, jnp.maximum(last - first + jnp.int32(1), jnp.int32(0)), jnp.int32(0))
    n_act = jnp.sum((cnt > jnp.int32(0)).astype(jnp.int32), dtype=jnp.int32)
    tot_cuts = jnp.sum(cnt, dtype=jnp.int32)
    return n_act, tot_cuts, cnt.reshape(-1)


def _bsearch_thin_range(
    s_out_at_clip: jax.Array,
    row_lo: jax.Array,
    row_hi: jax.Array,
    at_clip: jax.Array,
    cell_f32: jax.Array,
    *,
    c_cap: int,
) -> tuple[jax.Array, jax.Array]:
    """Binary-search `[row_lo, row_hi)` for `(begin, end)` matching `(edge, cell)` along each row."""

    def _bsearch(lo: jax.Array, hi: jax.Array, delta: jax.Array, *, strict: bool) -> jax.Array:
        def body(_i: Any, carry: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            l_cur, r_cur = carry
            active = l_cur < r_cur
            mid = (l_cur + r_cur) >> jnp.int32(1)
            diff = s_out_at_clip[jnp.minimum(mid, jnp.int32(c_cap - 1))] - at_clip
            cond = active & (diff <= delta if strict else diff < delta)
            return jnp.where(cond, mid + jnp.int32(1), l_cur), jnp.where(active & (~cond), mid, r_cur)

        return jax.lax.fori_loop(0, _THIN_BSEARCH_STEPS, body, (lo, hi))[0]

    return _bsearch(row_lo, row_hi, jnp.float32(_EDGE), strict=True), _bsearch(row_lo, row_hi, cell_f32, strict=False)


@functools.partial(jax.jit, static_argnames=("axis", "bf_cap", "c_cap", "u_pad"))
def _expand_and_match_thin_cuts_gpu(  # noqa: PLR0917
    flat_cnt: jax.Array,
    lo_ac: jax.Array,
    flag_axis: jax.Array,
    vx_hi: jax.Array,
    vx_lo: jax.Array,
    vy_hi: jax.Array,
    vy_lo: jax.Array,
    vz: jax.Array,
    corner_x: jax.Array,
    corner_y: jax.Array,
    nx_arr: jax.Array,
    ny_arr: jax.Array,
    cell_f32: jax.Array,
    inv_cell: jax.Array,
    tot_cuts: jax.Array,
    *,
    axis: int,
    bf_cap: int,
    c_cap: int,
    u_pad: int,
) -> tuple[
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
    jax.Array,
]:
    """Expand `(box, face, row)` cuts, sort exits, and binary-search entry->exit pair ranges on GPU."""
    active_bf = flat_cnt > jnp.int32(0)
    bf_idx = jnp.nonzero(active_bf, size=bf_cap, fill_value=0)[0].astype(jnp.int32)
    bf_real = jnp.arange(bf_cap, dtype=jnp.int32) < jnp.sum(active_bf.astype(jnp.int32), dtype=jnp.int32)
    bf_b = jnp.where(bf_real, bf_idx // jnp.int32(u_pad), jnp.int32(0))
    bf_f = jnp.where(bf_real, bf_idx % jnp.int32(u_pad), jnp.int32(0))
    bf_cnt = jnp.where(bf_real, flat_cnt[bf_idx], jnp.int32(0))

    start_ac, rows_b, points_b = (corner_y, ny_arr, nx_arr) if axis == 0 else (corner_x, nx_arr, ny_arr)
    bf_first = jnp.clip(
        jnp.ceil((lo_ac[bf_f] - start_ac[bf_b]) * inv_cell).astype(jnp.int32), jnp.int32(0), rows_b[bf_b]
    )
    bf_ends = jnp.cumsum(bf_cnt, dtype=jnp.int32)
    c_idx = jnp.arange(c_cap, dtype=jnp.int32)
    bf_owner = jnp.minimum(jnp.searchsorted(bf_ends, c_idx, side="right").astype(jnp.int32), jnp.int32(bf_cap - 1))
    b, f = bf_b[bf_owner], bf_f[bf_owner]
    row = bf_first[bf_owner] + (c_idx - (bf_ends - bf_cnt)[bf_owner])

    y_line = start_ac[b] + row.astype(jnp.float32) * cell_f32
    ac_hi, ac_lo, al_hi, al_lo, c_along = (
        (vy_hi[f], vy_lo[f], vx_hi[f], vx_lo[f], corner_x[b])
        if axis == 0
        else (vx_hi[f], vx_lo[f], vy_hi[f], vy_lo[f], corner_y[b])
    )
    off = (ac_hi - y_line[:, None]) + ac_lo
    off_next = jnp.roll(off, -1, axis=1)
    crosses = (off > jnp.float32(0.0)) != (off_next > jnp.float32(0.0))
    part = off / jnp.where(crosses, off - off_next, jnp.float32(1.0))
    al_rel = (al_hi - c_along[:, None]) + al_lo
    along = al_rel + part * (jnp.roll(al_rel, -1, axis=1) - al_rel)
    z_v = vz[f]
    z_cut = z_v + part * (jnp.roll(z_v, -1, axis=1) - z_v)

    hit = (c_idx < tot_cuts) & jnp.any(crosses, axis=1)
    inf_f, ninf_f = jnp.float32(jnp.inf), jnp.float32(-jnp.inf)
    at_rel = (
        jnp.min(jnp.where(crosses, along, inf_f), axis=1) + jnp.max(jnp.where(crosses, along, ninf_f), axis=1)
    ) * jnp.float32(0.5)
    at_clip = jnp.clip(at_rel, -cell_f32, points_b[b].astype(jnp.float32) * cell_f32)
    bottom = jnp.min(jnp.where(crosses, z_cut, inf_f), axis=1)
    top = jnp.max(jnp.where(crosses, z_cut, ninf_f), axis=1)

    brow = b * jnp.maximum(jnp.max(rows_b), jnp.int32(1)) + row
    is_into = hit & (flag_axis[f] == jnp.uint8(1))
    is_out = hit & (flag_axis[f] == jnp.uint8(2))
    s_out_brow, s_out_at_clip, s_out_at_rel, s_out_bot, s_out_top = jax.lax.sort(
        (
            jnp.where(is_out, brow, jnp.int32(_SENTINEL_RAY)),
            jnp.where(is_out, at_clip, jnp.float32(0.0)),
            at_rel,
            bottom,
            top,
        ),
        num_keys=2,
    )
    row_lo = jnp.searchsorted(s_out_brow, brow, side="left").astype(jnp.int32)
    row_hi = jnp.searchsorted(s_out_brow, brow, side="right").astype(jnp.int32)
    begin, end = _bsearch_thin_range(s_out_at_clip, row_lo, row_hi, at_clip, cell_f32, c_cap=c_cap)
    pair_cnt = jnp.where(is_into, jnp.maximum(end - begin, jnp.int32(0)), jnp.int32(0))
    return (
        jnp.sum(pair_cnt, dtype=jnp.int32),
        pair_cnt,
        begin,
        b,
        row,
        at_rel,
        bottom,
        top,
        s_out_at_rel,
        s_out_bot,
        s_out_top,
        is_into,
    )


@functools.partial(jax.jit, static_argnames=("axis", "p_cap"))
def _expand_thin_pairs_gpu(  # noqa: PLR0917
    pair_cnt: jax.Array,
    begin: jax.Array,
    into_b: jax.Array,
    into_row: jax.Array,
    into_at_rel: jax.Array,
    into_bot: jax.Array,
    into_top: jax.Array,
    s_out_at_rel: jax.Array,
    s_out_bot: jax.Array,
    s_out_top: jax.Array,
    nx_arr: jax.Array,
    ny_arr: jax.Array,
    ny_stride: jax.Array,
    ray_off: jax.Array,
    inv_cell: jax.Array,
    total_pairs: jax.Array,
    *,
    axis: int,
    p_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Expand entry->exit pairs, filter valid thin walls, and compact `(g_ray, g_other, low, high)` in VRAM."""
    p_ends = jnp.cumsum(pair_cnt, dtype=jnp.int32)
    p_starts = p_ends - pair_cnt
    p_idx = jnp.arange(p_cap, dtype=jnp.int32)
    p_valid = p_idx < total_pairs
    u = jnp.minimum(jnp.searchsorted(p_ends, p_idx, side="right").astype(jnp.int32), jnp.int32(pair_cnt.shape[0] - 1))
    v = jnp.minimum(begin[u] + (p_idx - p_starts[u]), jnp.int32(s_out_at_rel.shape[0] - 1))

    low = jnp.maximum(into_bot[u], s_out_bot[v])
    high = jnp.minimum(into_top[u], s_out_top[v])
    solid = p_valid & ((high - low) > jnp.float32(_EDGE))

    b = into_b[u]
    row = into_row[u]
    points = nx_arr[b] if axis == 0 else ny_arr[b]
    ny_b = ny_stride[b]
    r_off_b = ray_off[b]

    enter = into_at_rel[u] * inv_cell
    leave = s_out_at_rel[v] * inv_cell
    middle = (enter + leave) * jnp.float32(0.5)
    gap = jnp.floor(middle).astype(jnp.int32)
    nearer = jnp.floor(middle + jnp.float32(0.5)).astype(jnp.int32)
    other = gap + (gap + jnp.int32(1) - nearer)
    other = jnp.where(
        (enter <= nearer.astype(jnp.float32)) & (nearer.astype(jnp.float32) <= leave), jnp.int32(-1), other
    )
    beyond = (nearer < jnp.int32(0)) | (nearer >= points)
    nearer = jnp.where(beyond, gap + (gap + jnp.int32(1) - nearer), nearer)
    other = jnp.where(beyond | (other < jnp.int32(0)) | (other >= points), jnp.int32(-1), other)
    kept = solid & (nearer >= jnp.int32(0)) & (nearer < points)

    if axis == 0:
        g_ray = r_off_b + nearer * ny_b + row
        g_other = jnp.where(other < jnp.int32(0), jnp.int32(-1), r_off_b + other * ny_b + row)
    else:
        g_ray = r_off_b + row * ny_b + nearer
        g_other = jnp.where(other < jnp.int32(0), jnp.int32(-1), r_off_b + row * ny_b + other)

    kept_i32 = kept.astype(jnp.int32)
    pos = jnp.cumsum(kept_i32) - jnp.int32(1)
    n_kept = jnp.sum(kept_i32, dtype=jnp.int32)
    dst = jnp.where(kept, pos, jnp.int32(p_cap))
    out_ray = jnp.full((p_cap,), jnp.int32(-1), dtype=jnp.int32).at[dst].set(g_ray, mode="drop")
    out_other = jnp.full((p_cap,), jnp.int32(-1), dtype=jnp.int32).at[dst].set(g_other, mode="drop")
    out_low = jnp.zeros((p_cap,), dtype=jnp.float32).at[dst].set(low, mode="drop")
    out_high = jnp.zeros((p_cap,), dtype=jnp.float32).at[dst].set(high, mode="drop")
    return n_kept, out_ray, out_other, out_low, out_high


type _ThinSpec = tuple[float, float, int, int, int, int]


def _pack_thin_chunk(specs: Sequence[_ThinSpec], b_pad: int) -> tuple[npt.NDArray[Any], ...]:
    """Pack up to `b_pad` thin-wall `(corner_x, corner_y, nx, ny, ny_stride, ray_off)` items into 32-bit arrays."""
    n = len(specs)
    active = np.zeros(b_pad, np.uint8)
    active[:n] = 1
    cx = np.zeros(b_pad, np.float32)
    cy = np.zeros(b_pad, np.float32)
    nx_a = np.ones(b_pad, np.int32)
    ny_a = np.ones(b_pad, np.int32)
    ny_stride = np.ones(b_pad, np.int32)
    r_off = np.zeros(b_pad, np.int32)
    for k, (x0, y0, nx, ny, stride, off) in enumerate(specs):
        cx[k], cy[k] = x0, y0
        nx_a[k], ny_a[k], ny_stride[k] = nx, ny, stride
        r_off[k] = off
    return active, cx, cy, nx_a, ny_a, ny_stride, r_off


def _split_thin_spec_strips(spec: _ThinSpec, *, axis: int, cell: float, n_strips: int) -> list[_ThinSpec]:
    """Split a single thin-wall box/strip along its row axis (`ny` for axis=0, `nx` for axis=1)."""
    x0, y0, nx, ny, stride, off = spec
    rows = ny if axis == 0 else nx
    k = min(rows, max(2, n_strips))
    strips: list[_ThinSpec] = []
    for s in range(k):
        r0 = (s * rows) // k
        r1 = ((s + 1) * rows) // k
        if r1 <= r0:
            continue
        if axis == 0:
            strips.append((x0, y0 + r0 * cell, nx, r1 - r0, stride, off + r0))
        else:
            strips.append((x0 + r0 * cell, y0, r1 - r0, ny, stride, off + r0 * stride))
    return strips


def _split_and_run_thin_axis_vram(
    gpu_uf: _GpuUprightFaces,
    specs: Sequence[_ThinSpec],
    *,
    axis: int,
    overflow_count: int,
    cell: float,
    cell_d: jax.Array,
    inv_cell_d: jax.Array,
    interpret: bool,
) -> list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]]:
    """Split an oversized thin-wall chunk (multi-box halving or single-box row strips) and run on GPU."""
    if len(specs) > 1:
        mid = len(specs) // 2
        return _thin_walls_axis_chunk_vram(
            gpu_uf, specs[:mid], axis=axis, cell=cell, cell_d=cell_d, inv_cell_d=inv_cell_d, interpret=interpret
        ) + _thin_walls_axis_chunk_vram(
            gpu_uf, specs[mid:], axis=axis, cell=cell, cell_d=cell_d, inv_cell_d=inv_cell_d, interpret=interpret
        )
    n_strips = 2 if overflow_count < 0 else max(2, (overflow_count + _MAX_GPU_THIN_CUTS - 1) // _MAX_GPU_THIN_CUTS)
    out: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]] = []
    for strip in _split_thin_spec_strips(specs[0], axis=axis, cell=cell, n_strips=n_strips):
        out.extend(
            _thin_walls_axis_chunk_vram(
                gpu_uf, (strip,), axis=axis, cell=cell, cell_d=cell_d, inv_cell_d=inv_cell_d, interpret=interpret
            )
        )
    return out


def _thin_walls_axis_chunk_vram(
    gpu_uf: _GpuUprightFaces,
    specs: Sequence[_ThinSpec],
    *,
    axis: int,
    cell: float,
    cell_d: jax.Array,
    inv_cell_d: jax.Array,
    interpret: bool,
) -> list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]]:
    """Compute GPU thin walls for `specs` along one `axis`, sub-chunking on GPU instead of falling back to CPU."""
    b_pad = 1 if len(specs) == 1 else _GPU_BOX_CHUNK
    b_act, cx, cy, nx_a, ny_a, ny_stride, r_off = jax.device_put(_pack_thin_chunk(specs, b_pad))
    flag_axis = gpu_uf.flag_x if axis == 0 else gpu_uf.flag_y
    lo_ac = gpu_uf.lo_y if axis == 0 else gpu_uf.lo_x
    n_act_d, tot_cuts_d, flat_cnt = _count_thin_cuts_gpu(
        gpu_uf.lo_x,
        gpu_uf.lo_y,
        gpu_uf.hi_x,
        gpu_uf.hi_y,
        flag_axis,
        b_act,
        cx,
        cy,
        nx_a,
        ny_a,
        cell_d,
        inv_cell_d,
        axis=axis,
    )
    n_act_v, tot_cuts_v = jax.device_get((n_act_d, tot_cuts_d))
    n_act, tot_cuts = int(n_act_v), int(tot_cuts_v)
    if tot_cuts == 0:
        return []

    rows_single = (specs[0][3] if axis == 0 else specs[0][2]) if len(specs) == 1 else 0
    can_split = len(specs) > 1 or rows_single > 1
    if can_split and (tot_cuts < 0 or tot_cuts > _MAX_GPU_THIN_CUTS or n_act > _THIN_CUT_LADDER[-1][0]):
        return _split_and_run_thin_axis_vram(
            gpu_uf,
            specs,
            axis=axis,
            overflow_count=tot_cuts,
            cell=cell,
            cell_d=cell_d,
            inv_cell_d=inv_cell_d,
            interpret=interpret,
        )

    bf_cap, c_cap = _select_coupled_caps(
        max(n_act, 1), max(tot_cuts, 1), _THIN_CUT_LADDER, small=(256, 4096) if interpret else None
    )
    (tot_p_d, p_cnt, beg, ib, irow, iat, ibot, itop, oat, obot, otop, _) = _expand_and_match_thin_cuts_gpu(
        flat_cnt,
        lo_ac,
        flag_axis,
        gpu_uf.vx_hi,
        gpu_uf.vx_lo,
        gpu_uf.vy_hi,
        gpu_uf.vy_lo,
        gpu_uf.vz,
        cx,
        cy,
        nx_a,
        ny_a,
        cell_d,
        inv_cell_d,
        np.int32(tot_cuts),
        axis=axis,
        bf_cap=bf_cap,
        c_cap=c_cap,
        u_pad=gpu_uf.u_pad,
    )
    tot_pairs = int(tot_p_d)
    if tot_pairs == 0:
        return []
    if can_split and (tot_pairs < 0 or tot_pairs > _MAX_GPU_THIN_CUTS):
        return _split_and_run_thin_axis_vram(
            gpu_uf,
            specs,
            axis=axis,
            overflow_count=tot_pairs,
            cell=cell,
            cell_d=cell_d,
            inv_cell_d=inv_cell_d,
            interpret=interpret,
        )

    p_cap = _select_1d_cap(tot_pairs, _THIN_PAIR_LADDER, small=1024 if interpret else None)
    nk_d, o_ray, o_other, o_low, o_high = _expand_thin_pairs_gpu(
        p_cnt,
        beg,
        ib,
        irow,
        iat,
        ibot,
        itop,
        oat,
        obot,
        otop,
        nx_a,
        ny_a,
        ny_stride,
        r_off,
        inv_cell_d,
        np.int32(tot_pairs),
        axis=axis,
        p_cap=p_cap,
    )
    nk = int(nk_d)
    return [(nk, (o_ray, o_other, o_low, o_high))] if nk > 0 else []


@functools.partial(jax.jit, static_argnames=("u_pad",))
def _thin_wall_owners_gpu(
    u_r: jax.Array,
    u_off: jax.Array,
    total_u_tw: jax.Array,
    u_count: jax.Array,
    *,
    u_pad: int,
) -> tuple[jax.Array, jax.Array]:
    """Map each unique thin wall to its owning unique XY box index and count walls per unique box."""
    valid = jnp.arange(u_r.shape[0], dtype=jnp.int32) < total_u_tw
    raw_owner = jnp.searchsorted(u_off, u_r, side="right").astype(jnp.int32) - jnp.int32(1)
    max_u = jnp.maximum(u_count - jnp.int32(1), jnp.int32(0))
    owner_safe = jnp.where(valid, jnp.clip(raw_owner, jnp.int32(0), max_u), jnp.int32(0))
    counts = jnp.bincount(owner_safe, weights=valid.astype(jnp.int32), length=u_pad).astype(jnp.int32)
    return owner_safe, counts


@jax.jit
def _shift_thin_walls_all_gpu(  # noqa: PLR0917
    u_r: jax.Array,
    u_o: jax.Array,
    u_l: jax.Array,
    u_h: jax.Array,
    owner_safe: jax.Array,
    delta_m: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Shift all unique thin walls into one duplicate height-band layer on GPU."""
    d = delta_m[owner_safe]
    return u_r + d, jnp.where(u_o >= jnp.int32(0), u_o + d, jnp.int32(-1)), u_l, u_h


@jax.jit
def _shift_thin_walls_masked_gpu(  # noqa: PLR0917
    u_r: jax.Array,
    u_o: jax.Array,
    u_l: jax.Array,
    u_h: jax.Array,
    owner_safe: jax.Array,
    has_m: jax.Array,
    delta_m: jax.Array,
    total_u_tw: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact and shift the subset of unique thin walls active in duplicate layer `m` on GPU."""
    cap = u_r.shape[0]
    keep = (jnp.arange(cap, dtype=jnp.int32) < total_u_tw) & (has_m[owner_safe] != jnp.uint8(0))
    sel = jnp.nonzero(keep, size=cap, fill_value=0)[0].astype(jnp.int32)
    d = delta_m[owner_safe[sel]]
    o_sel = u_o[sel]
    return u_r[sel] + d, jnp.where(o_sel >= jnp.int32(0), o_sel + d, jnp.int32(-1)), u_l[sel], u_h[sel]


def _replicate_thin_walls_gpu(
    total_u_tw: int,
    u_arrs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    u_offsets: Sequence[int],
    dups: Sequence[Sequence[int]],
    *,
    interpret: bool,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Replicate deduplicated unique-box thin walls across all height bands sharing each XY box on GPU."""
    u_r, u_o, u_l, u_h = u_arrs
    u_count = len(u_offsets)
    u_pad = _select_1d_cap(u_count, _DEDUP_BOX_LADDER)
    u_off_arr = _pad_1d(np.asarray(u_offsets, dtype=np.int32), u_pad, _SENTINEL_RAY)
    owner_safe, counts_d = _thin_wall_owners_gpu(
        u_r, jax.device_put(u_off_arr), np.int32(total_u_tw), np.int32(u_count), u_pad=u_pad
    )
    counts_np = np.asarray(counts_d, dtype=np.int64)[:u_count]
    total_tw = int(sum(int(counts_np[u]) * len(dups[u]) for u in range(u_count)))
    w_cap = _select_thin_cap(total_tw, interpret=interpret)
    out = _alloc_empty_thin_walls_gpu(w_cap=w_cap)
    cursor = 0
    max_mult = max(len(d) for d in dups)
    for m in range(max_mult):
        n_m = int(sum(int(counts_np[u]) for u, d in enumerate(dups) if m < len(d)))
        if n_m == 0:
            continue
        delta_m = np.zeros(u_pad, np.int32)
        has_m = np.zeros(u_pad, np.uint8)
        for u, d in enumerate(dups):
            if m < len(d):
                has_m[u] = 1
                delta_m[u] = d[m] - u_offsets[u]
        if n_m == total_u_tw:
            shifted = _shift_thin_walls_all_gpu(u_r, u_o, u_l, u_h, owner_safe, jax.device_put(delta_m))
        else:
            has_d, delta_d = jax.device_put((has_m, delta_m))
            shifted = _shift_thin_walls_masked_gpu(u_r, u_o, u_l, u_h, owner_safe, has_d, delta_d, np.int32(total_u_tw))
        out = _append_tuple_at_offset_gpu(out, shifted, np.int32(cursor), np.int32(n_m))
        cursor += n_m
    return total_tw, *out


def _assemble_thin_chunks_gpu(
    chunks: Sequence[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]],
    *,
    interpret: bool,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Concatenate ladder-padded thin-wall chunks into one ladder-padded 4-tuple on GPU."""
    total_tw = sum(nk for nk, _ in chunks)
    w_cap = _select_thin_cap(total_tw, interpret=interpret)
    if len(chunks) == 1 and int(chunks[0][1][0].shape[0]) == w_cap:
        return total_tw, *chunks[0][1]
    out = _alloc_empty_thin_walls_gpu(w_cap=w_cap)
    cursor = 0
    for nk, arrs in chunks:
        out = _append_tuple_at_offset_gpu(out, arrs, np.int32(cursor), np.int32(nk))
        cursor += nk
    return total_tw, *out


def thin_walls_batch_gpu_vram(
    triangles: MeshTriangles,
    box_specs: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float], npt.NDArray[np.float64], int, int, int]],
    cell: float,
    *,
    interpret: bool = False,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute batched `_thin_walls` for all `box_specs` directly in GPU VRAM (ladder-padded output).

    Deduplicates unique `(corner, nx, ny)` XY boxes since thin walls do not depend on `z_span`, computing
    each unique XY box once and replicating on GPU across all height bands sharing that XY box.
    """
    gpu_uf = get_gpu_upright_faces(triangles, interpret=interpret)
    if gpu_uf.count == 0 or not box_specs:
        with JAX_DEVICE_LOCK:
            e_i, e_f = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32)))
        return 0, e_i, e_i, e_f, e_f

    cell_f = float(cell)
    key_to_u: dict[tuple[float, float, int, int], int] = {}
    unique_specs: list[_ThinSpec] = []
    u_offsets: list[int] = []
    dups: list[list[int]] = []
    u_cursor = 0
    for _, _, corner, nx, ny, off in box_specs:
        key = (float(corner[0]), float(corner[1]), nx, ny)
        u = key_to_u.get(key)
        if u is None:
            key_to_u[key] = len(unique_specs)
            unique_specs.append((key[0], key[1], nx, ny, ny, u_cursor))
            u_offsets.append(u_cursor)
            dups.append([off])
            u_cursor += nx * ny
        else:
            dups[u].append(off)

    deduped = len(unique_specs) < len(box_specs)
    thin_specs: list[_ThinSpec] = (
        unique_specs
        if deduped
        else [(float(corner[0]), float(corner[1]), nx, ny, ny, off) for _, _, corner, nx, ny, off in box_specs]
    )
    b_step = 1 if len(thin_specs) == 1 else _GPU_BOX_CHUNK
    chunks: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array]]] = []
    with JAX_DEVICE_LOCK:
        cell_d, inv_cell_d = jax.device_put((np.float32(cell_f), np.float32(1.0 / cell_f)))
        for start in range(0, len(thin_specs), b_step):
            chunk_specs = thin_specs[start : start + b_step]
            for axis in (0, 1):
                chunks.extend(
                    _thin_walls_axis_chunk_vram(
                        gpu_uf,
                        chunk_specs,
                        axis=axis,
                        cell=cell_f,
                        cell_d=cell_d,
                        inv_cell_d=inv_cell_d,
                        interpret=interpret,
                    )
                )
        if not chunks:
            e_i, e_f = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32)))
            return 0, e_i, e_i, e_f, e_f
        total_u, all_r, all_o, all_l, all_h = _assemble_thin_chunks_gpu(chunks, interpret=interpret)
        if deduped:
            return _replicate_thin_walls_gpu(
                total_u, (all_r, all_o, all_l, all_h), u_offsets, dups, interpret=interpret
            )
    return total_u, all_r, all_o, all_l, all_h


def thin_walls_batch_gpu(
    triangles: MeshTriangles,
    grids: Sequence[tuple[npt.NDArray[np.float32], int, int]],
    cell: float,
    *,
    interpret: bool = False,
) -> list[ThinWalls]:
    """Host-returning wrapper around `thin_walls_batch_gpu_vram`, split per grid."""
    if not grids:
        return []
    box_specs = []
    offsets: list[int] = []
    total_cells = 0
    for origin, nx, ny in grids:
        corner = np.asarray(origin, np.float64)
        box = np.array([corner[0], corner[1], corner[0] + nx * cell, corner[1] + ny * cell], np.float64)
        box_specs.append((box, (0.0, 0.0), corner, nx, ny, total_cells))
        offsets.append(total_cells)
        total_cells += nx * ny
    n_tw, r_d, o_d, l_d, h_d = thin_walls_batch_gpu_vram(triangles, box_specs, cell, interpret=interpret)
    if n_tw == 0:
        empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
        return [ThinWalls(empty_i, empty_i, empty_f, empty_f) for _ in grids]
    with JAX_DEVICE_LOCK:
        r_np = np.asarray(r_d, dtype=np.int64)[:n_tw]
        o_np = np.asarray(o_d, dtype=np.int64)[:n_tw]
        l_np = np.asarray(l_d, dtype=np.float64)[:n_tw]
        h_np = np.asarray(h_d, dtype=np.float64)[:n_tw]
    owner = np.searchsorted(np.asarray(offsets, dtype=np.int64), r_np, side="right") - 1
    out: list[ThinWalls] = []
    for k, off in enumerate(offsets):
        sel = np.flatnonzero(owner == k)
        if len(sel) == 0:
            empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
            out.append(ThinWalls(empty_i, empty_i, empty_f, empty_f))
        else:
            o_sel = o_np[sel]
            out.append(ThinWalls(r_np[sel] - off, np.where(o_sel >= 0, o_sel - off, -1), l_np[sel], h_np[sel]))
    return out


# ---------------------------------------------------------------------------
# 3. Batched GPU `_upright_walls`
# ---------------------------------------------------------------------------


@jax.jit
def _count_sheet_pairs_gpu(  # noqa: PLR0917
    valid: jax.Array,
    lo_x: jax.Array,
    lo_y: jax.Array,
    hi_x: jax.Array,
    hi_y: jax.Array,
    box_active: jax.Array,
    box_lo_x: jax.Array,
    box_lo_y: jax.Array,
    box_hi_x: jax.Array,
    box_hi_y: jax.Array,
    corner_x: jax.Array,
    corner_y: jax.Array,
    nx_arr: jax.Array,
    ny_arr: jax.Array,
    half_f32: jax.Array,
    inv_cell: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Count `(box, sheet_tri, cell)` pairs on GPU against static `_GpuUprightSheets`."""
    near = (
        (box_active[:, None] != jnp.uint8(0))
        & (valid[None, :] != jnp.uint8(0))
        & (hi_x[None, :] >= box_lo_x[:, None] - half_f32)
        & (lo_x[None, :] <= box_hi_x[:, None] + half_f32)
        & (hi_y[None, :] >= box_lo_y[:, None] - half_f32)
        & (lo_y[None, :] <= box_hi_y[:, None] + half_f32)
    )
    first_x = jnp.maximum(
        jnp.ceil((lo_x[None, :] - half_f32 - corner_x[:, None]) * inv_cell).astype(jnp.int32), jnp.int32(0)
    )
    first_y = jnp.maximum(
        jnp.ceil((lo_y[None, :] - half_f32 - corner_y[:, None]) * inv_cell).astype(jnp.int32), jnp.int32(0)
    )
    last_x = jnp.minimum(
        jnp.floor((hi_x[None, :] + half_f32 - corner_x[:, None]) * inv_cell).astype(jnp.int32),
        nx_arr[:, None] - jnp.int32(1),
    )
    last_y = jnp.minimum(
        jnp.floor((hi_y[None, :] + half_f32 - corner_y[:, None]) * inv_cell).astype(jnp.int32),
        ny_arr[:, None] - jnp.int32(1),
    )
    sx = jnp.maximum(last_x - first_x + jnp.int32(1), jnp.int32(0))
    sy = jnp.maximum(last_y - first_y + jnp.int32(1), jnp.int32(0))
    cnt = jnp.where(near, sx * sy, jnp.int32(0))
    n_act = jnp.sum((cnt > jnp.int32(0)).astype(jnp.int32), dtype=jnp.int32)
    tot_p = jnp.sum(cnt, dtype=jnp.int32)
    return n_act, tot_p, cnt.reshape(-1)


def _heights_in_cells_gpu(
    rx: jax.Array,
    ry: jax.Array,
    rz: jax.Array,
    half_f32: jax.Array,
    p_cap: int,
) -> tuple[jax.Array, jax.Array]:
    """GPU vectorized equivalent of `_heights_in_cells` on recentered triangle vertices `(rx, ry, rz)`."""
    reach = half_f32 + jnp.float32(1e-6)
    inf_f, ninf_f = jnp.float32(jnp.inf), jnp.float32(-jnp.inf)
    low = jnp.full((p_cap,), inf_f, dtype=jnp.float32)
    high = jnp.full((p_cap,), ninf_f, dtype=jnp.float32)

    def _take(
        lo_c: jax.Array, hi_c: jax.Array, *, x: jax.Array, y: jax.Array, z: jax.Array, real: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        ok = real & (jnp.abs(x) <= reach) & (jnp.abs(y) <= reach)
        return jnp.minimum(lo_c, jnp.where(ok, z, inf_f)), jnp.maximum(hi_c, jnp.where(ok, z, ninf_f))

    ones_b = jnp.ones((p_cap,), dtype=jnp.bool_)
    eps9 = jnp.float32(1e-9)
    for k in range(3):
        kn = (k + 1) % 3
        ax, ay, az = rx[:, k], ry[:, k], rz[:, k]
        dx_e, dy_e, dz_e = rx[:, kn] - ax, ry[:, kn] - ay, rz[:, kn] - az
        low, high = _take(low, high, x=ax, y=ay, z=az, real=ones_b)
        real_x = jnp.abs(dx_e) > eps9
        safe_dx = jnp.where(real_x, dx_e, jnp.float32(1.0))
        for side in (-half_f32, half_f32):
            sh = (side - ax) / safe_dx
            low, high = _take(
                low,
                high,
                x=side,
                y=ay + dy_e * sh,
                z=az + dz_e * sh,
                real=real_x & (sh >= jnp.float32(0.0)) & (sh <= jnp.float32(1.0)),
            )
        real_y = jnp.abs(dy_e) > eps9
        safe_dy = jnp.where(real_y, dy_e, jnp.float32(1.0))
        for side in (-half_f32, half_f32):
            sh = (side - ay) / safe_dy
            low, high = _take(
                low,
                high,
                x=ax + dx_e * sh,
                y=side,
                z=az + dz_e * sh,
                real=real_y & (sh >= jnp.float32(0.0)) & (sh <= jnp.float32(1.0)),
            )

    ux, uy, uz = rx[:, 1] - rx[:, 0], ry[:, 1] - ry[:, 0], rz[:, 1] - rz[:, 0]
    vx_e, vy_e, vz_e = rx[:, 2] - rx[:, 0], ry[:, 2] - ry[:, 0], rz[:, 2] - rz[:, 0]
    area = ux * vy_e - uy * vx_e
    real_a = jnp.abs(area) > eps9
    safe_a = jnp.where(real_a, area, jnp.float32(1.0))
    for cx_s in (-half_f32, half_f32):
        for cy_s in (-half_f32, half_f32):
            wx, wy = cx_s - rx[:, 0], cy_s - ry[:, 0]
            sc = (wx * vy_e - wy * vx_e) / safe_a
            tc = (ux * wy - uy * wx) / safe_a
            ok_c = real_a & (sc >= jnp.float32(0.0)) & (tc >= jnp.float32(0.0)) & (sc + tc <= jnp.float32(1.0))
            low, high = _take(low, high, x=cx_s, y=cy_s, z=rz[:, 0] + sc * uz + tc * vz_e, real=ok_c)
    return low, high


def _join_sheet_walls_gpu(  # noqa: PLR0917
    g_ray: jax.Array,
    low: jax.Array,
    high: jax.Array,
    tri_id: jax.Array,
    box_id: jax.Array,
    cut: jax.Array,
    p_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort and merge overlapping upright sheet walls per cell on GPU (matching `_joined_walls`)."""
    s_ray, s_low, s_tri, s_high, s_b = jax.lax.sort(
        (
            g_ray,
            jnp.where(cut, low, jnp.float32(0.0)),
            jnp.where(cut, tri_id, jnp.int32(0)),
            jnp.where(cut, high, jnp.float32(-jnp.inf)),
            box_id,
        ),
        num_keys=3,
    )
    is_valid = s_ray < jnp.int32(_SENTINEL_RAY)
    same_ray = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_ray[1:] == s_ray[:-1]])
    seg_id = jnp.cumsum((~same_ray).astype(jnp.int32)) - jnp.int32(1)

    def seg_max(a_in: tuple[jax.Array, jax.Array], b_in: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b_in[0], jnp.where(a_in[0] == b_in[0], jnp.maximum(a_in[1], b_in[1]), b_in[1])

    _, cum_hi = jax.lax.associative_scan(seg_max, (seg_id, s_high))
    prev_top = jnp.concatenate([jnp.full((1,), jnp.float32(-jnp.inf), dtype=jnp.float32), cum_hi[:-1]])
    fresh = is_valid & ((~same_ray) | (s_low > prev_top + jnp.float32(_SAME)))
    span_id = jnp.cumsum(fresh.astype(jnp.int32)) - jnp.int32(1)
    _, rev_hi = jax.lax.associative_scan(seg_max, (span_id[::-1], s_high[::-1]))
    merged_hi = rev_hi[::-1]

    f_i32 = fresh.astype(jnp.int32)
    dst = jnp.where(fresh, jnp.cumsum(f_i32) - jnp.int32(1), jnp.int32(p_cap))
    return (
        jnp.sum(f_i32, dtype=jnp.int32),
        jnp.zeros((p_cap,), dtype=jnp.int32).at[dst].set(s_ray, mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.float32).at[dst].set(s_low, mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.float32).at[dst].set(merged_hi, mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.int32).at[dst].set(s_tri, mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.int32).at[dst].set(s_b, mode="drop"),
    )


@functools.partial(jax.jit, static_argnames=("bs_cap", "p_cap", "s_pad"))
def _clip_and_join_sheets_gpu(  # noqa: PLR0917
    flat_cnt: jax.Array,
    lo_x: jax.Array,
    lo_y: jax.Array,
    hi_y: jax.Array,
    tri_id: jax.Array,
    vx_hi: jax.Array,
    vx_lo: jax.Array,
    vy_hi: jax.Array,
    vy_lo: jax.Array,
    vz: jax.Array,
    corner_x: jax.Array,
    corner_y: jax.Array,
    ny_arr: jax.Array,
    ray_off: jax.Array,
    cell_f32: jax.Array,
    half_f32: jax.Array,
    inv_cell: jax.Array,
    tot_pairs: jax.Array,
    box_offset: jax.Array,
    *,
    bs_cap: int,
    p_cap: int,
    s_pad: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Clip upright displacement triangles to cell columns and join overlapping spans per cell on GPU."""
    active_bs = flat_cnt > jnp.int32(0)
    bs_idx = jnp.nonzero(active_bs, size=bs_cap, fill_value=0)[0].astype(jnp.int32)
    bs_real = jnp.arange(bs_cap, dtype=jnp.int32) < jnp.sum(active_bs.astype(jnp.int32), dtype=jnp.int32)
    bs_b = jnp.where(bs_real, bs_idx // jnp.int32(s_pad), jnp.int32(0))
    bs_s = jnp.where(bs_real, bs_idx % jnp.int32(s_pad), jnp.int32(0))
    bs_cnt = jnp.where(bs_real, flat_cnt[bs_idx], jnp.int32(0))

    cx, cy = corner_x[bs_b], corner_y[bs_b]
    fx = jnp.maximum(jnp.ceil((lo_x[bs_s] - half_f32 - cx) * inv_cell).astype(jnp.int32), jnp.int32(0))
    fy = jnp.maximum(jnp.ceil((lo_y[bs_s] - half_f32 - cy) * inv_cell).astype(jnp.int32), jnp.int32(0))
    ly = jnp.minimum(jnp.floor((hi_y[bs_s] + half_f32 - cy) * inv_cell).astype(jnp.int32), ny_arr[bs_b] - jnp.int32(1))
    sy = jnp.maximum(ly - fy + jnp.int32(1), jnp.int32(1))

    bs_ends = jnp.cumsum(bs_cnt, dtype=jnp.int32)
    p_idx = jnp.arange(p_cap, dtype=jnp.int32)
    own = jnp.minimum(jnp.searchsorted(bs_ends, p_idx, side="right").astype(jnp.int32), jnp.int32(bs_cap - 1))
    b, s = bs_b[own], bs_s[own]
    off = p_idx - (bs_ends - bs_cnt)[own]
    i, j = fx[own] + off // sy[own], fy[own] + off % sy[own]

    mid_x = corner_x[b] + i.astype(jnp.float32) * cell_f32
    mid_y = corner_y[b] + j.astype(jnp.float32) * cell_f32
    rx = (vx_hi[s] - mid_x[:, None]) + vx_lo[s]
    ry = (vy_hi[s] - mid_y[:, None]) + vy_lo[s]
    low, high = _heights_in_cells_gpu(rx, ry, vz[s], half_f32, p_cap)
    cut = (p_idx < tot_pairs) & (high >= low)
    g_ray = jnp.where(cut, ray_off[b] + i * ny_arr[b] + j, jnp.int32(_SENTINEL_RAY))
    return _join_sheet_walls_gpu(g_ray, low, high, tri_id[s], b + box_offset, cut, p_cap)


type _BoxSpec = tuple[npt.NDArray[np.float64], tuple[float, float], npt.NDArray[np.float64], int, int, int]


def _split_sheet_box_strips(spec: _BoxSpec, *, cell: float, n_strips: int) -> list[_BoxSpec]:
    """Split a single upright-wall box along X (or Y when `nx == 1`) with exact global ray offsets."""
    box, z_span, corner, nx, ny, off = spec
    strips: list[_BoxSpec] = []
    if nx > 1:
        k = min(nx, max(2, n_strips))
        for s in range(k):
            i0 = (s * nx) // k
            i1 = ((s + 1) * nx) // k
            if i1 <= i0:
                continue
            cx_sub = float(corner[0]) + i0 * cell
            sub_box = np.array(
                [max(float(box[0]), cx_sub), box[1], min(float(box[2]), cx_sub + (i1 - i0 - 1) * cell), box[3]],
                dtype=np.float64,
            )
            sub_corner = np.array([cx_sub, corner[1]], dtype=np.float64)
            strips.append((sub_box, z_span, sub_corner, i1 - i0, ny, off + i0 * ny))
        return strips
    k = min(ny, max(2, n_strips))
    for s in range(k):
        j0 = (s * ny) // k
        j1 = ((s + 1) * ny) // k
        if j1 <= j0:
            continue
        cy_sub = float(corner[1]) + j0 * cell
        sub_box = np.array(
            [box[0], max(float(box[1]), cy_sub), box[2], min(float(box[3]), cy_sub + (j1 - j0 - 1) * cell)],
            dtype=np.float64,
        )
        sub_corner = np.array([corner[0], cy_sub], dtype=np.float64)
        strips.append((sub_box, z_span, sub_corner, 1, j1 - j0, off + j0))
    return strips


def _upright_walls_chunk_vram(
    gpu_us: _GpuUprightSheets,
    chunk_specs: Sequence[_BoxSpec],
    start_box: int,
    *,
    cell: float,
    cell_d: jax.Array,
    half_d: jax.Array,
    inv_cell_d: jax.Array,
    interpret: bool,
) -> list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]]:
    """Compute GPU upright walls for `chunk_specs`, sub-chunking on GPU instead of falling back to CPU."""
    b_pad = 1 if len(chunk_specs) == 1 else _GPU_BOX_CHUNK
    b_act, b_lo_x, b_lo_y, b_hi_x, b_hi_y, _, _, cx, cy, nx_a, ny_a, r_off = jax.device_put(
        _pack_box_chunk(chunk_specs, b_pad)
    )
    n_act_d, tot_p_d, flat_cnt = _count_sheet_pairs_gpu(
        gpu_us.valid,
        gpu_us.lo_x,
        gpu_us.lo_y,
        gpu_us.hi_x,
        gpu_us.hi_y,
        b_act,
        b_lo_x,
        b_lo_y,
        b_hi_x,
        b_hi_y,
        cx,
        cy,
        nx_a,
        ny_a,
        half_d,
        inv_cell_d,
    )
    n_act_v, tot_p_v = jax.device_get((n_act_d, tot_p_d))
    n_act, tot_p = int(n_act_v), int(tot_p_v)
    if tot_p == 0:
        return []

    can_split = len(chunk_specs) > 1 or chunk_specs[0][3] > 1 or chunk_specs[0][4] > 1
    max_bs = _SHEET_PAIR_LADDER[-1][0]
    if can_split and (tot_p < 0 or tot_p > _MAX_GPU_SHEET_PAIRS or n_act > max_bs):
        if len(chunk_specs) > 1:
            mid = len(chunk_specs) // 2
            return _upright_walls_chunk_vram(
                gpu_us,
                chunk_specs[:mid],
                start_box,
                cell=cell,
                cell_d=cell_d,
                half_d=half_d,
                inv_cell_d=inv_cell_d,
                interpret=interpret,
            ) + _upright_walls_chunk_vram(
                gpu_us,
                chunk_specs[mid:],
                start_box + mid,
                cell=cell,
                cell_d=cell_d,
                half_d=half_d,
                inv_cell_d=inv_cell_d,
                interpret=interpret,
            )
        n_strips = 2 if tot_p < 0 else max(2, (tot_p + _MAX_GPU_SHEET_PAIRS - 1) // _MAX_GPU_SHEET_PAIRS)
        out: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]] = []
        for strip in _split_sheet_box_strips(chunk_specs[0], cell=cell, n_strips=n_strips):
            out.extend(
                _upright_walls_chunk_vram(
                    gpu_us,
                    (strip,),
                    start_box,
                    cell=cell,
                    cell_d=cell_d,
                    half_d=half_d,
                    inv_cell_d=inv_cell_d,
                    interpret=interpret,
                )
            )
        return out

    bs_cap, p_cap = _select_coupled_caps(
        max(n_act, 1), max(tot_p, 1), _SHEET_PAIR_LADDER, small=(256, 4096) if interpret else None
    )
    nw_d, o_ray, o_low, o_high, o_tri, o_b = _clip_and_join_sheets_gpu(
        flat_cnt,
        gpu_us.lo_x,
        gpu_us.lo_y,
        gpu_us.hi_y,
        gpu_us.tri_id,
        gpu_us.vx_hi,
        gpu_us.vx_lo,
        gpu_us.vy_hi,
        gpu_us.vy_lo,
        gpu_us.vz,
        cx,
        cy,
        ny_a,
        r_off,
        cell_d,
        half_d,
        inv_cell_d,
        np.int32(tot_p),
        np.int32(start_box),
        bs_cap=bs_cap,
        p_cap=p_cap,
        s_pad=gpu_us.s_pad,
    )
    nw = int(nw_d)
    return [(nw, (o_ray, o_low, o_high, o_tri, o_b))] if nw > 0 else []


@functools.partial(jax.jit, static_argnames=("u_pad",))
def _upright_wall_counts_gpu(u_b: jax.Array, total_u_uw: jax.Array, *, u_pad: int) -> tuple[jax.Array, jax.Array]:
    """Count unique upright walls per owning unique XY box index on GPU."""
    valid = jnp.arange(u_b.shape[0], dtype=jnp.int32) < total_u_uw
    owner_safe = jnp.where(valid, u_b, jnp.int32(0))
    counts = jnp.bincount(owner_safe, weights=valid.astype(jnp.int32), length=u_pad).astype(jnp.int32)
    return owner_safe, counts


@jax.jit
def _shift_upright_walls_all_gpu(  # noqa: PLR0917
    u_r: jax.Array,
    u_l: jax.Array,
    u_h: jax.Array,
    u_t: jax.Array,
    owner_safe: jax.Array,
    delta_m: jax.Array,
    target_b_m: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Shift all unique upright walls into one duplicate height-band layer on GPU."""
    return u_r + delta_m[owner_safe], u_l, u_h, u_t, target_b_m[owner_safe]


@jax.jit
def _shift_upright_walls_masked_gpu(  # noqa: PLR0917
    u_r: jax.Array,
    u_l: jax.Array,
    u_h: jax.Array,
    u_t: jax.Array,
    owner_safe: jax.Array,
    has_m: jax.Array,
    delta_m: jax.Array,
    target_b_m: jax.Array,
    total_u_uw: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact and shift the subset of unique upright walls active in duplicate layer `m` on GPU."""
    cap = u_r.shape[0]
    keep = (jnp.arange(cap, dtype=jnp.int32) < total_u_uw) & (has_m[owner_safe] != jnp.uint8(0))
    sel = jnp.nonzero(keep, size=cap, fill_value=0)[0].astype(jnp.int32)
    own = owner_safe[sel]
    return u_r[sel] + delta_m[own], u_l[sel], u_h[sel], u_t[sel], target_b_m[own]


def _replicate_upright_walls_gpu(
    total_u_uw: int,
    u_arrs: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    u_offsets: Sequence[int],
    dups: Sequence[Sequence[tuple[int, int]]],
    *,
    interpret: bool,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Replicate deduplicated unique-box upright walls across all height bands sharing each XY box on GPU."""
    u_r, u_l, u_h, u_t, u_b = u_arrs
    u_count = len(u_offsets)
    u_pad = _select_1d_cap(u_count, _DEDUP_BOX_LADDER)
    owner_safe, counts_d = _upright_wall_counts_gpu(u_b, np.int32(total_u_uw), u_pad=u_pad)
    counts_np = np.asarray(counts_d, dtype=np.int64)[:u_count]
    total_uw = int(sum(int(counts_np[u]) * len(dups[u]) for u in range(u_count)))
    uw_cap = _select_1d_cap(total_uw, _HITS_PAD_LADDER, small=4096 if interpret else None)
    out = _alloc_empty_upright_walls_gpu(uw_cap=uw_cap)
    cursor = 0
    max_mult = max(len(d) for d in dups)
    for m in range(max_mult):
        n_m = int(sum(int(counts_np[u]) for u, d in enumerate(dups) if m < len(d)))
        if n_m == 0:
            continue
        delta_m = np.zeros(u_pad, np.int32)
        target_b_m = np.zeros(u_pad, np.int32)
        has_m = np.zeros(u_pad, np.uint8)
        for u, d in enumerate(dups):
            if m < len(d):
                has_m[u] = 1
                target_b_m[u] = d[m][0]
                delta_m[u] = d[m][1] - u_offsets[u]
        if n_m == total_u_uw:
            delta_d, tb_d = jax.device_put((delta_m, target_b_m))
            shifted = _shift_upright_walls_all_gpu(u_r, u_l, u_h, u_t, owner_safe, delta_d, tb_d)
        else:
            has_d, delta_d, tb_d = jax.device_put((has_m, delta_m, target_b_m))
            shifted = _shift_upright_walls_masked_gpu(
                u_r, u_l, u_h, u_t, owner_safe, has_d, delta_d, tb_d, np.int32(total_u_uw)
            )
        out = _append_tuple_at_offset_gpu(out, shifted, np.int32(cursor), np.int32(n_m))
        cursor += n_m
    return total_uw, *out


def upright_walls_batch_gpu_vram(
    triangles: MeshTriangles,
    box_specs: Sequence[_BoxSpec],
    cell: float,
    *,
    interpret: bool = False,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute batched `_upright_walls` for all `box_specs` directly in GPU VRAM (ladder-padded output).

    Deduplicates unique XY boxes since upright walls do not depend on `z_span`, computing each unique XY box
    once and replicating on GPU across all height bands sharing that XY box.
    """
    gpu_us = get_gpu_upright_sheets(triangles, cell, interpret=interpret)
    if gpu_us.count == 0 or not box_specs:
        with JAX_DEVICE_LOCK:
            e_i, e_f = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32)))
        return 0, e_i, e_f, e_f, e_i, e_i

    key_to_u: dict[tuple[float, float, float, float, float, float, int, int], int] = {}
    unique_specs: list[_BoxSpec] = []
    u_offsets: list[int] = []
    dups: list[list[tuple[int, int]]] = []
    u_cursor = 0
    for b_idx, (box, z_span, corner, nx, ny, off) in enumerate(box_specs):
        key = (
            float(box[0]),
            float(box[1]),
            float(box[2]),
            float(box[3]),
            float(corner[0]),
            float(corner[1]),
            nx,
            ny,
        )
        u = key_to_u.get(key)
        if u is None:
            key_to_u[key] = len(unique_specs)
            unique_specs.append((box, z_span, corner, nx, ny, u_cursor))
            u_offsets.append(u_cursor)
            dups.append([(b_idx, off)])
            u_cursor += nx * ny
        else:
            dups[u].append((b_idx, off))

    deduped = len(unique_specs) < len(box_specs)
    run_specs: Sequence[_BoxSpec] = unique_specs if deduped else box_specs
    cell_f = float(cell)
    b_step = 1 if len(run_specs) == 1 else _GPU_BOX_CHUNK
    chunks: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]] = []
    with JAX_DEVICE_LOCK:
        cell_d, half_d, inv_cell_d = jax.device_put(
            (np.float32(cell_f), np.float32(cell_f / 2.0), np.float32(1.0 / cell_f))
        )
        for start in range(0, len(run_specs), b_step):
            chunks.extend(
                _upright_walls_chunk_vram(
                    gpu_us,
                    run_specs[start : start + b_step],
                    start,
                    cell=cell_f,
                    cell_d=cell_d,
                    half_d=half_d,
                    inv_cell_d=inv_cell_d,
                    interpret=interpret,
                )
            )
        if not chunks:
            e_i, e_f = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32)))
            return 0, e_i, e_f, e_f, e_i, e_i
        if len(chunks) == 1:
            total_u, (all_r, all_l, all_h, all_t, all_b) = chunks[0]
        else:
            total_u = sum(nw for nw, _ in chunks)
            uw_cap = _select_1d_cap(total_u, _HITS_PAD_LADDER, small=4096 if interpret else None)
            out = _alloc_empty_upright_walls_gpu(uw_cap=uw_cap)
            cursor = 0
            for nw, arrs in chunks:
                out = _append_tuple_at_offset_gpu(out, arrs, np.int32(cursor), np.int32(nw))
                cursor += nw
            all_r, all_l, all_h, all_t, all_b = out
        if deduped:
            return _replicate_upright_walls_gpu(
                total_u, (all_r, all_l, all_h, all_t, all_b), u_offsets, dups, interpret=interpret
            )
    return total_u, all_r, all_l, all_h, all_t, all_b


def upright_walls_batch_gpu(
    triangles: MeshTriangles,
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float,
    *,
    interpret: bool = False,
) -> list[SheetWalls]:
    """Host-returning wrapper around `upright_walls_batch_gpu_vram`, split per box."""
    if not boxes:
        return []
    box_specs = []
    offsets: list[int] = []
    total_cells = 0
    for box in boxes:
        corner, nx, ny = _grid(box, cell)
        box_specs.append((box, (0.0, 0.0), corner, nx, ny, total_cells))
        offsets.append(total_cells)
        total_cells += nx * ny
    n_uw, r_d, l_d, h_d, t_d, b_d = upright_walls_batch_gpu_vram(triangles, box_specs, cell, interpret=interpret)
    if n_uw == 0:
        empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
        return [SheetWalls(empty_i, empty_f, empty_f, empty_i) for _ in boxes]
    with JAX_DEVICE_LOCK:
        r_np = np.asarray(r_d, dtype=np.int64)[:n_uw]
        l_np = np.asarray(l_d, dtype=np.float64)[:n_uw]
        h_np = np.asarray(h_d, dtype=np.float64)[:n_uw]
        t_np = np.asarray(t_d, dtype=np.int64)[:n_uw]
        b_np = np.asarray(b_d, dtype=np.int64)[:n_uw]
    out: list[SheetWalls] = []
    for k, off in enumerate(offsets):
        sel = np.flatnonzero(b_np == k)
        if len(sel) == 0:
            empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
            out.append(SheetWalls(empty_i, empty_f, empty_f, empty_i))
        else:
            out.append(SheetWalls(r_np[sel] - off, l_np[sel], h_np[sel], t_np[sel]))
    return out


@functools.partial(jax.jit, static_argnames=("bs_cap", "p_cap", "s_pad"))
def _clip_sheets_raw_gpu(  # noqa: PLR0917
    flat_cnt: jax.Array,
    lo_x: jax.Array,
    lo_y: jax.Array,
    hi_y: jax.Array,
    tri_id: jax.Array,
    vx_hi: jax.Array,
    vx_lo: jax.Array,
    vy_hi: jax.Array,
    vy_lo: jax.Array,
    vz: jax.Array,
    corner_x: jax.Array,
    corner_y: jax.Array,
    ny_arr: jax.Array,
    ray_off: jax.Array,
    cell_f32: jax.Array,
    half_f32: jax.Array,
    inv_cell: jax.Array,
    tot_pairs: jax.Array,
    box_offset: jax.Array,
    *,
    bs_cap: int,
    p_cap: int,
    s_pad: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Clip displacement triangles to cell columns and compact hits without joining (matching `sheet_columns`)."""
    active_bs = flat_cnt > jnp.int32(0)
    bs_idx = jnp.nonzero(active_bs, size=bs_cap, fill_value=0)[0].astype(jnp.int32)
    bs_real = jnp.arange(bs_cap, dtype=jnp.int32) < jnp.sum(active_bs.astype(jnp.int32), dtype=jnp.int32)
    bs_b = jnp.where(bs_real, bs_idx // jnp.int32(s_pad), jnp.int32(0))
    bs_s = jnp.where(bs_real, bs_idx % jnp.int32(s_pad), jnp.int32(0))
    bs_cnt = jnp.where(bs_real, flat_cnt[bs_idx], jnp.int32(0))

    cx, cy = corner_x[bs_b], corner_y[bs_b]
    fx = jnp.maximum(jnp.ceil((lo_x[bs_s] - half_f32 - cx) * inv_cell).astype(jnp.int32), jnp.int32(0))
    fy = jnp.maximum(jnp.ceil((lo_y[bs_s] - half_f32 - cy) * inv_cell).astype(jnp.int32), jnp.int32(0))
    ly = jnp.minimum(jnp.floor((hi_y[bs_s] + half_f32 - cy) * inv_cell).astype(jnp.int32), ny_arr[bs_b] - jnp.int32(1))
    sy = jnp.maximum(ly - fy + jnp.int32(1), jnp.int32(1))

    bs_ends = jnp.cumsum(bs_cnt, dtype=jnp.int32)
    p_idx = jnp.arange(p_cap, dtype=jnp.int32)
    own = jnp.minimum(jnp.searchsorted(bs_ends, p_idx, side="right").astype(jnp.int32), jnp.int32(bs_cap - 1))
    b, s = bs_b[own], bs_s[own]
    off = p_idx - (bs_ends - bs_cnt)[own]
    i, j = fx[own] + off // sy[own], fy[own] + off % sy[own]

    mid_x = corner_x[b] + i.astype(jnp.float32) * cell_f32
    mid_y = corner_y[b] + j.astype(jnp.float32) * cell_f32
    rx = (vx_hi[s] - mid_x[:, None]) + vx_lo[s]
    ry = (vy_hi[s] - mid_y[:, None]) + vy_lo[s]
    low, high = _heights_in_cells_gpu(rx, ry, vz[s], half_f32, p_cap)
    cut = (p_idx < tot_pairs) & (high >= low)
    c_i32 = cut.astype(jnp.int32)
    n_out = jnp.sum(c_i32, dtype=jnp.int32)
    dst = jnp.where(cut, jnp.cumsum(c_i32) - jnp.int32(1), jnp.int32(p_cap))
    g_ray = ray_off[b] + i * ny_arr[b] + j
    return (
        n_out,
        jnp.zeros((p_cap,), dtype=jnp.int32).at[dst].set(g_ray, mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.float32).at[dst].set(low, mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.float32).at[dst].set(high, mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.int32).at[dst].set(tri_id[s], mode="drop"),
        jnp.zeros((p_cap,), dtype=jnp.int32).at[dst].set(b + box_offset, mode="drop"),
    )


def _sheet_columns_chunk_gpu(
    triangles: MeshTriangles,
    gpu_s: _GpuUprightSheets,
    chunk_specs: Sequence[_BoxSpec],
    start_box: int,
    *,
    cell: float,
    cell_d: jax.Array,
    half_d: jax.Array,
    inv_cell_d: jax.Array,
    offsets: Sequence[int],
    per_box_parts: list[list[SheetWalls]],
    interpret: bool,
) -> None:
    """Compute GPU `sheet_columns` for `chunk_specs`, recursively sub-chunking and strip-splitting on GPU."""
    b_pad = 1 if len(chunk_specs) == 1 else _GPU_BOX_CHUNK
    b_act, b_lo_x, b_lo_y, b_hi_x, b_hi_y, _, _, cx, cy, nx_a, ny_a, r_off = jax.device_put(
        _pack_box_chunk(chunk_specs, b_pad)
    )
    n_act_d, tot_p_d, flat_cnt = _count_sheet_pairs_gpu(
        gpu_s.valid,
        gpu_s.lo_x,
        gpu_s.lo_y,
        gpu_s.hi_x,
        gpu_s.hi_y,
        b_act,
        b_lo_x,
        b_lo_y,
        b_hi_x,
        b_hi_y,
        cx,
        cy,
        nx_a,
        ny_a,
        half_d,
        inv_cell_d,
    )
    n_act_v, tot_p_v = jax.device_get((n_act_d, tot_p_d))
    n_act, tot_p = int(n_act_v), int(tot_p_v)
    if tot_p == 0:
        return

    can_split = len(chunk_specs) > 1 or chunk_specs[0][3] > 1 or chunk_specs[0][4] > 1
    max_bs = _SHEET_PAIR_LADDER[-1][0]
    if tot_p < 0 or tot_p > _MAX_GPU_SHEET_PAIRS or n_act > max_bs:
        if not can_split:
            per_box_parts[start_box].append(sheet_columns(triangles, chunk_specs[0][0], cell, upright=False))
            return
        if len(chunk_specs) > 1:
            mid = len(chunk_specs) // 2
            _sheet_columns_chunk_gpu(
                triangles,
                gpu_s,
                chunk_specs[:mid],
                start_box,
                cell=cell,
                cell_d=cell_d,
                half_d=half_d,
                inv_cell_d=inv_cell_d,
                offsets=offsets,
                per_box_parts=per_box_parts,
                interpret=interpret,
            )
            _sheet_columns_chunk_gpu(
                triangles,
                gpu_s,
                chunk_specs[mid:],
                start_box + mid,
                cell=cell,
                cell_d=cell_d,
                half_d=half_d,
                inv_cell_d=inv_cell_d,
                offsets=offsets,
                per_box_parts=per_box_parts,
                interpret=interpret,
            )
            return
        n_strips = 2 if tot_p < 0 else max(2, (tot_p + _MAX_GPU_SHEET_PAIRS - 1) // _MAX_GPU_SHEET_PAIRS)
        for strip in _split_sheet_box_strips(chunk_specs[0], cell=cell, n_strips=n_strips):
            _sheet_columns_chunk_gpu(
                triangles,
                gpu_s,
                (strip,),
                start_box,
                cell=cell,
                cell_d=cell_d,
                half_d=half_d,
                inv_cell_d=inv_cell_d,
                offsets=offsets,
                per_box_parts=per_box_parts,
                interpret=interpret,
            )
        return

    bs_cap, p_cap = _select_coupled_caps(
        max(n_act, 1), max(tot_p, 1), _SHEET_PAIR_LADDER, small=(256, 4096) if interpret else None
    )
    nw_d, o_ray, o_low, o_high, o_tri, o_b = _clip_sheets_raw_gpu(
        flat_cnt,
        gpu_s.lo_x,
        gpu_s.lo_y,
        gpu_s.hi_y,
        gpu_s.tri_id,
        gpu_s.vx_hi,
        gpu_s.vx_lo,
        gpu_s.vy_hi,
        gpu_s.vy_lo,
        gpu_s.vz,
        cx,
        cy,
        ny_a,
        r_off,
        cell_d,
        half_d,
        inv_cell_d,
        np.int32(tot_p),
        np.int32(start_box),
        bs_cap=bs_cap,
        p_cap=p_cap,
        s_pad=gpu_s.s_pad,
    )
    nw = int(nw_d)
    if nw == 0:
        return
    r_raw, l_raw, h_raw, t_raw, b_raw = jax.device_get((o_ray, o_low, o_high, o_tri, o_b))
    r_np = np.asarray(r_raw[:nw], dtype=np.int64)
    l_np = np.asarray(l_raw[:nw], dtype=np.float64)
    h_np = np.asarray(h_raw[:nw], dtype=np.float64)
    t_np = np.asarray(t_raw[:nw], dtype=np.int64)
    b_np = np.asarray(b_raw[:nw], dtype=np.int64)
    for local_b in range(len(chunk_specs)):
        k = start_box + local_b
        sel = np.flatnonzero(b_np == k)
        if len(sel):
            per_box_parts[k].append(SheetWalls(r_np[sel] - offsets[k], l_np[sel], h_np[sel], t_np[sel]))


def sheet_columns_batch_gpu(
    triangles: MeshTriangles,
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float,
    *,
    interpret: bool = False,
) -> list[SheetWalls]:
    """Batched GPU `sheet_columns(..., upright=False)` across many `boxes` of the same `cell`."""
    if not boxes:
        return []
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    gpu_s = get_gpu_all_sheets(triangles, interpret=interpret)
    if gpu_s.count == 0:
        return [SheetWalls(empty_i, empty_f, empty_f, empty_i) for _ in boxes]

    cell_f = float(cell)
    box_specs: list[_BoxSpec] = []
    offsets: list[int] = []
    total_cells = 0
    for box in boxes:
        corner, nx, ny = _grid(box, cell_f)
        box_specs.append((box, (0.0, 0.0), corner, nx, ny, total_cells))
        offsets.append(total_cells)
        total_cells += nx * ny

    b_step = 1 if len(box_specs) == 1 else _GPU_BOX_CHUNK
    per_box_parts: list[list[SheetWalls]] = [[] for _ in boxes]
    with JAX_DEVICE_LOCK:
        cell_d, half_d, inv_cell_d = jax.device_put(
            (np.float32(cell_f), np.float32(cell_f / 2.0), np.float32(1.0 / cell_f))
        )
        for start in range(0, len(box_specs), b_step):
            _sheet_columns_chunk_gpu(
                triangles,
                gpu_s,
                box_specs[start : start + b_step],
                start,
                cell=cell_f,
                cell_d=cell_d,
                half_d=half_d,
                inv_cell_d=inv_cell_d,
                offsets=offsets,
                per_box_parts=per_box_parts,
                interpret=interpret,
            )
    empty = SheetWalls(empty_i, empty_f, empty_f, empty_i)
    out: list[SheetWalls] = []
    for parts in per_box_parts:
        if not parts:
            out.append(empty)
        elif len(parts) == 1:
            out.append(parts[0])
        else:
            out.append(
                SheetWalls(
                    np.concatenate([p.rays for p in parts]),
                    np.concatenate([p.low for p in parts]),
                    np.concatenate([p.high for p in parts]),
                    np.concatenate([p.triangle for p in parts]),
                )
            )
    return out


# ---------------------------------------------------------------------------
# 4. End-to-End Full-VRAM Batch Builder (`build_gpu_field_batch`)
# ---------------------------------------------------------------------------


@jax.jit
def _count_entered_over_tops_gpu(
    v_ray: jax.Array,
    v_z: jax.Array,
    v_step: jax.Array,
    tops_d: jax.Array,
    n_vert: jax.Array,
) -> jax.Array:
    """Accumulate `v_step` per cell for hits strictly above each box's `z_span[1] - _WALL_EDGE`."""
    cells_pad = tops_d.shape[0]
    idx = jnp.arange(v_ray.shape[0], dtype=jnp.int32)
    valid = (idx < n_vert) & (v_ray >= jnp.int32(0)) & (v_ray < jnp.int32(cells_pad))
    safe_ray = jnp.where(valid, v_ray, jnp.int32(0))
    over = valid & (v_z > (tops_d[safe_ray] - jnp.float32(_WALL_EDGE)))
    dst = jnp.where(over, safe_ray, jnp.int32(cells_pad))
    return jnp.zeros((cells_pad,), dtype=jnp.int32).at[dst].add(v_step, mode="drop")


@jax.jit
def _compact_masked_hits_gpu(  # noqa: PLR0917
    v_ray: jax.Array,
    v_step: jax.Array,
    v_face: jax.Array,
    v_z: jax.Array,
    v_inner: jax.Array,
    need_mask_d: jax.Array,
    n_vert: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact hits on cells flagged by `need_mask_d` into ladder-sized VRAM buffers."""
    v_cap = v_ray.shape[0]
    cells_pad = need_mask_d.shape[0]
    idx = jnp.arange(v_cap, dtype=jnp.int32)
    valid = (idx < n_vert) & (v_ray >= jnp.int32(0)) & (v_ray < jnp.int32(cells_pad))
    safe_ray = jnp.where(valid, v_ray, jnp.int32(0))
    keep = valid & need_mask_d[safe_ray]
    keep_i32 = keep.astype(jnp.int32)
    n_keep = jnp.sum(keep_i32, dtype=jnp.int32)
    dst = jnp.where(keep, jnp.cumsum(keep_i32) - jnp.int32(1), jnp.int32(v_cap))
    return (
        n_keep,
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_ray, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_step, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_face, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.float32).at[dst].set(v_z, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.uint8).at[dst].set(v_inner, mode="drop"),
    )


@functools.partial(jax.jit, static_argnames=("out_cap",))
def _upright_wall_hits_gpu(  # noqa: PLR0917
    uw_ray: jax.Array,
    uw_low: jax.Array,
    uw_high: jax.Array,
    uw_box: jax.Array,
    n_uw: jax.Array,
    z_lo: jax.Array,
    z_hi: jax.Array,
    face_cursor: jax.Array,
    *,
    out_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Filter upright walls overlapping each box's `z_span` and emit top/bottom hits into ladder-padded VRAM."""
    uw_cap = uw_ray.shape[0]
    idx = jnp.arange(uw_cap, dtype=jnp.int32)
    safe_box = jnp.clip(uw_box, jnp.int32(0), jnp.int32(z_lo.shape[0] - 1))
    keep = (idx < n_uw) & (uw_high >= z_lo[safe_box]) & (uw_low <= z_hi[safe_box])
    keep_i32 = keep.astype(jnp.int32)
    pos = jnp.cumsum(keep_i32) - jnp.int32(1)
    n_kept = jnp.sum(keep_i32, dtype=jnp.int32)

    oob = jnp.int32(out_cap)
    dst_top = jnp.where(keep, pos, oob)
    dst_bot = jnp.where(keep, n_kept + pos, oob)
    z_top = uw_high + jnp.float32(_WALL_EDGE)
    z_bot = uw_low - jnp.float32(_WALL_EDGE)
    q_top = _quantize_z_f32_gpu(z_top)
    q_bot = _quantize_z_f32_gpu(z_bot)

    w_ray = (
        jnp.full((out_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32)
        .at[dst_top]
        .set(uw_ray, mode="drop")
        .at[dst_bot]
        .set(uw_ray, mode="drop")
    )
    w_q = jnp.zeros((out_cap,), dtype=jnp.int32).at[dst_top].set(q_top, mode="drop").at[dst_bot].set(q_bot, mode="drop")
    w_step = (
        jnp.zeros((out_cap,), dtype=jnp.int32)
        .at[dst_top]
        .set(jnp.int32(1), mode="drop")
        .at[dst_bot]
        .set(jnp.int32(-1), mode="drop")
    )
    w_face = (
        jnp.zeros((out_cap,), dtype=jnp.int32)
        .at[dst_top]
        .set(face_cursor + pos, mode="drop")
        .at[dst_bot]
        .set(face_cursor + n_kept + pos, mode="drop")
    )
    w_z = (
        jnp.zeros((out_cap,), dtype=jnp.float32).at[dst_top].set(z_top, mode="drop").at[dst_bot].set(z_bot, mode="drop")
    )
    w_walk = jnp.zeros((out_cap,), dtype=jnp.uint8).at[dst_top].set(jnp.uint8(1), mode="drop")
    w_inner = (
        jnp.zeros((out_cap,), dtype=jnp.uint8)
        .at[dst_top]
        .set(jnp.uint8(1), mode="drop")
        .at[dst_bot]
        .set(jnp.uint8(1), mode="drop")
    )
    return n_kept * jnp.int32(2), w_ray, w_q, w_step, w_face, w_z, w_walk, w_inner


def _download_masked_hits_host(
    *,
    v_ray: jax.Array,
    v_step: jax.Array,
    v_face: jax.Array,
    v_z: jax.Array,
    v_inner: jax.Array,
    need_mask: npt.NDArray[np.bool_],
    n_vert: int,
    cells_pad: int,
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]:
    """Compact and download only hits on `need_mask` cells using ladder-padded GPU buffers."""
    if n_vert <= 0:
        empty_i = np.zeros(0, np.int64)
        return empty_i, empty_i, empty_i, np.zeros(0, np.float64), np.zeros(0, np.bool_)
    need_pad = _pad_1d(need_mask, cells_pad, False)
    with JAX_DEVICE_LOCK:
        n_keep_d, c_ray, c_step, c_face, c_z, c_inner = _compact_masked_hits_gpu(
            v_ray, v_step, v_face, v_z, v_inner, jax.device_put(need_pad), np.int32(n_vert)
        )
        n_keep = int(n_keep_d)
        if n_keep <= 0:
            empty_i = np.zeros(0, np.int64)
            return empty_i, empty_i, empty_i, np.zeros(0, np.float64), np.zeros(0, np.bool_)
        r_raw, s_raw, f_raw, z_raw, i_raw = _device_get_prefix((c_ray, c_step, c_face, c_z, c_inner), n_keep)
    return (
        r_raw.astype(np.int64, copy=False),
        s_raw.astype(np.int64, copy=False),
        f_raw.astype(np.int64, copy=False),
        z_raw.astype(np.float64, copy=False),
        i_raw.astype(np.bool_, copy=False),
    )


def _partition_masked_hits_by_box(
    ray_offsets: Sequence[int],
    n_boxes: int,
    *,
    s_ray_np: npt.NDArray[np.int64],
    s_step_np: npt.NDArray[np.int64],
    s_face_np: npt.NDArray[np.int64],
    s_z_np: npt.NDArray[np.float64],
    s_inner_np: npt.NDArray[np.bool_],
) -> tuple[
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.int64],
    npt.NDArray[np.float64],
    npt.NDArray[np.bool_],
]:
    """Group downloaded masked hits by owning box in O(N) without per-box full scans."""
    if len(s_ray_np) == 0:
        zeros = np.zeros(n_boxes, dtype=np.int64)
        return zeros, zeros, s_ray_np, s_step_np, s_face_np, s_z_np, s_inner_np
    hit_owner = np.searchsorted(np.asarray(ray_offsets, dtype=np.int64), s_ray_np, side="right") - 1
    counts = np.bincount(hit_owner, minlength=n_boxes)
    if n_boxes > 1 and np.any(hit_owner[1:] < hit_owner[:-1]):
        order = np.argsort(hit_owner, kind="stable")
        s_ray_np = s_ray_np[order]
        s_step_np = s_step_np[order]
        s_face_np = s_face_np[order]
        s_z_np = s_z_np[order]
        s_inner_np = s_inner_np[order]
    hit_ends = np.cumsum(counts)
    return hit_ends - counts, hit_ends, s_ray_np, s_step_np, s_face_np, s_z_np, s_inner_np


def _append_batched_left_inside_cuts(
    *,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    nx_list: Sequence[int],
    ny_list: Sequence[int],
    ray_offsets: Sequence[int],
    per_box_started: Sequence[
        tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.float64]], list[npt.NDArray[np.int64]]]
    ],
    sub_hits_by_box: dict[int, FieldHits],
    cuts_by_box: dict[int, tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]]],
    uw_host: tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
    ],
    extra_ray: list[npt.NDArray[np.int32]],
    extra_z: list[npt.NDArray[np.float32]],
    extra_step: list[npt.NDArray[np.int32]],
    extra_walk: list[npt.NDArray[np.uint8]],
    interpret: bool,
) -> None:
    """Batch `_left_inside` depth scans across all boxes with upright displacement walls via `depths_batch_gpu`."""
    uw_rays_np, uw_low_np, uw_high_np, uw_tri_np, uw_box_np = uw_host
    empty_cuts = (np.zeros(0, np.int64), np.zeros(0, np.float64), np.zeros(0, np.int64))
    left_req_meta: list[tuple[int, SheetWalls]] = []
    left_depth_items: list[tuple[FieldHits, npt.NDArray[np.int64], npt.NDArray[np.int64] | None]] = []
    for b_idx, (nx, ny, off, (_, z_span), (b_rays, _, _)) in enumerate(
        zip(nx_list, ny_list, ray_offsets, requests, per_box_started, strict=True)
    ):
        sub_hits = sub_hits_by_box.get(b_idx)
        if sub_hits is None:
            continue
        w_sel = np.flatnonzero((uw_box_np == b_idx) & (uw_high_np >= z_span[0]) & (uw_low_np <= z_span[1]))
        if len(w_sel) == 0:
            continue
        b_walls = SheetWalls(uw_rays_np[w_sel] - off, uw_low_np[w_sel], uw_high_np[w_sel], uw_tri_np[w_sel])
        started = np.bincount(np.concatenate(b_rays), minlength=nx * ny)
        near, count = _left_inside_prepare(sub_hits, cuts_by_box.get(b_idx, empty_cuts), b_walls)
        if count > 0:
            left_req_meta.append((off, b_walls))
            left_depth_items.append((near, np.arange(count, dtype=np.int64), started))
    if not left_depth_items:
        return
    left_depths = _call_depths_batch_gpu(left_depth_items, need_extra=True, interpret=interpret)
    for (off, b_walls), (rays_d, z_d, _, extra_d) in zip(left_req_meta, left_depths, strict=True):
        li_ray, li_z, li_step, _ = _left_inside_from_depths(b_walls, rays_d, z_d, extra_d)
        if len(li_ray):
            extra_ray.append((li_ray + off).astype(np.int32))
            extra_z.append(li_z.astype(np.float32))
            extra_step.append(li_step.astype(np.int32))
            extra_walk.append(np.zeros(len(li_ray), np.uint8))


def _download_filtered_uw_host(
    uw_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    uw_n: int,
    ray_keep_mask: npt.NDArray[np.bool_] | None,
) -> (
    tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
    ]
    | None
):
    """Download `uw_n` upright walls to host and optionally filter by `ray_keep_mask`."""
    if uw_n <= 0:
        return None
    with JAX_DEVICE_LOCK:
        ur_raw, ul_raw, uh_raw, ut_raw, ub_raw = _device_get_prefix(uw_arrays, uw_n)
    uw_rays_np = ur_raw.astype(np.int64, copy=False)
    ul_np = ul_raw.astype(np.float64, copy=False)
    uh_np = uh_raw.astype(np.float64, copy=False)
    ut_np = ut_raw.astype(np.int64, copy=False)
    ub_np = ub_raw.astype(np.int64, copy=False)
    if ray_keep_mask is not None and len(uw_rays_np):
        uw_keep = ray_keep_mask[uw_rays_np]
        uw_rays_np, ul_np, uh_np, ut_np, ub_np = (
            uw_rays_np[uw_keep],
            ul_np[uw_keep],
            uh_np[uw_keep],
            ut_np[uw_keep],
            ub_np[uw_keep],
        )
    return (uw_rays_np, ul_np, uh_np, ut_np, ub_np) if len(uw_rays_np) else None


def _resolve_sparse_openings_cuts(
    triangles: MeshTriangles,
    *,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    origins: Sequence[npt.NDArray[np.float32]],
    nx_list: Sequence[int],
    ny_list: Sequence[int],
    ray_offsets: Sequence[int],
    cells_pad: int,
    cell: float,
    need_mask: npt.NDArray[np.bool_],
    per_box_started: Sequence[
        tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.float64]], list[npt.NDArray[np.int64]]]
    ],
    n_vert: int,
    v_ray: jax.Array,
    v_step: jax.Array,
    v_face: jax.Array,
    v_z: jax.Array,
    v_inner: jax.Array,
    uw_n: int,
    uw_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    extra_ray: list[npt.NDArray[np.int32]],
    extra_z: list[npt.NDArray[np.float32]],
    extra_step: list[npt.NDArray[np.int32]],
    extra_walk: list[npt.NDArray[np.uint8]],
    interpret: bool,
    ray_keep_mask: npt.NDArray[np.bool_] | None = None,
) -> None:
    """Download hits on sparse opening/upright-wall cells and batch `_open_undersides`/`_left_inside` via GPU."""
    open_mask = need_mask
    download_mask = open_mask
    uw_host = _download_filtered_uw_host(uw_arrays, uw_n, ray_keep_mask)
    if uw_host is not None:
        download_mask = open_mask.copy()
        download_mask[uw_host[0]] = True
    if not download_mask.any():
        return
    s_ray_np, s_step_np, s_face_np, s_z_np, s_inner_np = _download_masked_hits_host(
        v_ray=v_ray,
        v_step=v_step,
        v_face=v_face,
        v_z=v_z,
        v_inner=v_inner,
        need_mask=download_mask,
        n_vert=n_vert,
        cells_pad=cells_pad,
    )
    hit_starts, hit_ends, s_ray_np, s_step_np, s_face_np, s_z_np, s_inner_np = _partition_masked_hits_by_box(
        ray_offsets,
        len(origins),
        s_ray_np=s_ray_np,
        s_step_np=s_step_np,
        s_face_np=s_face_np,
        s_z_np=s_z_np,
        s_inner_np=s_inner_np,
    )

    sub_hits_by_box: dict[int, FieldHits] = {}
    open_req_meta: list[tuple[int, int, FieldHits]] = []
    open_depth_items: list[tuple[FieldHits, npt.NDArray[np.int64], npt.NDArray[np.int64] | None]] = []
    for b_idx, (origin, nx, ny, off, (b_rays, b_heights, b_steps)) in enumerate(
        zip(origins, nx_list, ny_list, ray_offsets, per_box_started, strict=True)
    ):
        count = nx * ny
        if count == 0 or not download_mask[off : off + count].any():
            continue
        s_k, e_k = int(hit_starts[b_idx]), int(hit_ends[b_idx])
        if s_k < e_k:
            ord_f = np.argsort(s_face_np[s_k:e_k], kind="stable")
            sub_hits = FieldHits(
                origin,
                nx,
                ny,
                s_ray_np[s_k:e_k][ord_f] - off,
                np.arange(e_k - s_k, dtype=np.int64),
                s_z_np[s_k:e_k][ord_f],
                s_step_np[s_k:e_k][ord_f],
                np.zeros(e_k - s_k, np.bool_),
                inner=s_inner_np[s_k:e_k][ord_f],
            )
        else:
            sub_hits = _no_hits(triangles, origin, nx, ny)
        sub_hits_by_box[b_idx] = sub_hits
        box_open = open_mask[off : off + count]
        if box_open.any():
            begun = _begun(sub_hits, b_rays, b_heights, b_steps)
            open_some = np.flatnonzero(box_open[begun.rays])
            if len(open_some) > 0:
                open_req_meta.append((b_idx, off, begun))
                open_depth_items.append((begun, open_some, None))

    cuts_by_box: dict[int, tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.int64]]] = {}
    if open_depth_items:
        open_depths = _call_depths_batch_gpu(open_depth_items, need_extra=False, interpret=interpret)
        for (b_idx, off, begun), (rays_d, z_d, depth_d, _) in zip(open_req_meta, open_depths, strict=True):
            cuts = _open_undersides_from_depths(begun, triangles, cell, rays=rays_d, z=z_d, depth=depth_d)
            cuts_by_box[b_idx] = cuts
            if len(cuts[0]):
                extra_ray.append((cuts[0] + off).astype(np.int32))
                extra_z.append(cuts[1].astype(np.float32))
                extra_step.append(cuts[2].astype(np.int32))
                extra_walk.append(np.zeros(len(cuts[0]), np.uint8))

    if uw_host is not None:
        _append_batched_left_inside_cuts(
            requests=requests,
            nx_list=nx_list,
            ny_list=ny_list,
            ray_offsets=ray_offsets,
            per_box_started=per_box_started,
            sub_hits_by_box=sub_hits_by_box,
            cuts_by_box=cuts_by_box,
            uw_host=uw_host,
            extra_ray=extra_ray,
            extra_z=extra_z,
            extra_step=extra_step,
            extra_walk=extra_walk,
            interpret=interpret,
        )


def _mark_openings_over_box(
    openings: Openings,
    origin: npt.NDArray[np.float32],
    nx: int,
    ny: int,
    *,
    cell: float,
    out: npt.NDArray[np.bool_],
) -> None:
    """Mark grid cells in `out` (length `nx * ny`) that fall in `openings._cells`, matching `openings.over`."""
    count = nx * ny
    if count <= 0:
        return
    keys = openings._cells
    if not len(keys):
        return
    ox, oy = float(origin[0]), float(origin[1])
    cx0 = math.floor(ox / OPENING_CELL)
    cx1 = math.floor((ox + (nx - 1) * cell) / OPENING_CELL)
    cy0 = math.floor(oy / OPENING_CELL)
    cy1 = math.floor((oy + (ny - 1) * cell) / OPENING_CELL)
    lo_key = cx0 * (1 << 32) + cy0
    hi_key = cx1 * (1 << 32) + cy1
    start = int(np.searchsorted(keys, lo_key, side="left"))
    stop = int(np.searchsorted(keys, hi_key, side="right"))
    if start >= stop:
        return
    sub = keys[start:stop]
    # `_cell_keys` packs `cx * 2^32 + cy` with signed `cy`; two's-complement int32 recovers `cy` exactly.
    kcy = sub.astype(np.int32).astype(np.int64)
    kcx = (sub - kcy) >> 32
    in_y = (kcy >= cy0) & (kcy <= cy1)
    if not np.any(in_y):
        return
    if cell == float(OPENING_CELL):
        ix = kcx[in_y] - cx0
        iy = kcy[in_y] - cy0
        out[ix * ny + iy] = True
        return
    out[:] = openings.over(origin.astype(np.float64) + np.stack(np.divmod(np.arange(count), ny), axis=1) * cell)


def _build_inside_and_openings_extra_hits(
    triangles: MeshTriangles,
    *,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    origins: Sequence[npt.NDArray[np.float32]],
    nx_list: Sequence[int],
    ny_list: Sequence[int],
    ray_offsets: Sequence[int],
    total_cells: int,
    cell: float,
    n_vert: int,
    v_ray: jax.Array,
    v_step: jax.Array,
    v_face: jax.Array,
    v_z: jax.Array,
    v_inner: jax.Array,
    uw_n: int,
    uw_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    interpret: bool,
) -> tuple[
    list[npt.NDArray[np.int32]],
    list[npt.NDArray[np.float32]],
    list[npt.NDArray[np.int32]],
    list[npt.NDArray[np.uint8]],
    npt.NDArray[np.int32],
]:
    """Resolve `solid_faces` starts and sparse `openings` cuts without bulk GPU->CPU hit copies."""
    extra_ray: list[npt.NDArray[np.int32]] = []
    extra_z: list[npt.NDArray[np.float32]] = []
    extra_step: list[npt.NDArray[np.int32]] = []
    extra_walk: list[npt.NDArray[np.uint8]] = []
    full_rays_list: list[npt.NDArray[np.int32]] = []

    if triangles.mesh is None:
        return extra_ray, extra_z, extra_step, extra_walk, np.zeros(0, np.int32)

    specs = [
        (origin, nx, ny, cell, float(z_span[1]))
        for origin, nx, ny, (_, z_span) in zip(origins, nx_list, ny_list, requests, strict=True)
    ]
    inside_list = _batch_solid_faces(triangles.mesh, specs, clip=triangles.clip)
    cells_pad = 1024 if (interpret and total_cells <= 1024) else _next_pow4(max(total_cells, 1), _MIN_FLAT_CELLS_PAD)

    if n_vert > 0:
        box_tops_per_cell = np.concatenate(
            [
                np.full(nx * ny, float(z_span[1]), np.float32)
                for nx, ny, (_, z_span) in zip(nx_list, ny_list, requests, strict=True)
            ]
        )
        tops_pad = _pad_1d(box_tops_per_cell, cells_pad, 0.0)
        with JAX_DEVICE_LOCK:
            entered_d = _count_entered_over_tops_gpu(v_ray, v_z, v_step, jax.device_put(tops_pad), np.int32(n_vert))
            entered_all = np.asarray(entered_d, dtype=np.int64)[:total_cells]
    else:
        entered_all = np.zeros(total_cells, np.int64)

    openings = triangles.mesh.openings
    need_mask = np.zeros(total_cells, np.bool_) if openings is not None else None
    per_box_started: list[
        tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.float64]], list[npt.NDArray[np.int64]]]
    ] = []
    for origin, nx, ny, off, (_, z_span), resolved in zip(
        origins, nx_list, ny_list, ray_offsets, requests, inside_list, strict=True
    ):
        count = nx * ny
        top = float(z_span[1])
        entered = entered_all[off : off + count]
        b_rays, b_heights, b_steps = [], [], []
        for k, face in enumerate(resolved):
            of_field = (
                np.ones(count, np.bool_)
                if triangles.own is None
                else np.zeros(count, np.bool_)
                if triangles.own.size == 0
                else np.where(face >= 0, triangles.own[np.maximum(face, 0)], False)
            )
            at = np.flatnonzero((face >= 0) & (entered <= k) & of_field)
            h_val = top + (2 - k) * 2 * _WALL_EDGE
            b_rays.append(at)
            b_heights.append(np.full(len(at), h_val, np.float64))
            b_steps.append(np.ones(len(at), np.int64))
            if len(at):
                extra_ray.append((at + off).astype(np.int32))
                extra_z.append(np.full(len(at), h_val, np.float32))
                extra_step.append(np.ones(len(at), np.int32))
                extra_walk.append(np.zeros(len(at), np.uint8))
        if len(b_rays[0]):
            full_rays_list.append((b_rays[0] + off).astype(np.int32))
        per_box_started.append((b_rays, b_heights, b_steps))
        if openings is not None and need_mask is not None and count > 0:
            _mark_openings_over_box(openings, origin, nx, ny, cell=cell, out=need_mask[off : off + count])

    if openings is not None and need_mask is not None:
        _resolve_sparse_openings_cuts(
            triangles,
            requests=requests,
            origins=origins,
            nx_list=nx_list,
            ny_list=ny_list,
            ray_offsets=ray_offsets,
            cells_pad=cells_pad,
            cell=cell,
            need_mask=need_mask,
            per_box_started=per_box_started,
            n_vert=n_vert,
            v_ray=v_ray,
            v_step=v_step,
            v_face=v_face,
            v_z=v_z,
            v_inner=v_inner,
            uw_n=uw_n,
            uw_arrays=uw_arrays,
            extra_ray=extra_ray,
            extra_z=extra_z,
            extra_step=extra_step,
            extra_walk=extra_walk,
            interpret=interpret,
        )
    return (
        extra_ray,
        extra_z,
        extra_step,
        extra_walk,
        np.concatenate(full_rays_list) if full_rays_list else np.zeros(0, np.int32),
    )


def _upload_extra_hits(
    extra_ray_l: Sequence[npt.NDArray[np.int32]],
    extra_z_l: Sequence[npt.NDArray[np.float32]],
    extra_step_l: Sequence[npt.NDArray[np.int32]],
    extra_walk_l: Sequence[npt.NDArray[np.uint8]],
    face_cursor: int,
    *,
    interpret: bool,
) -> tuple[int, tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] | None]:
    """Pad host extra hits (inside-starts and sparse openings cuts) in NumPy to a ladder cap and upload to VRAM."""
    if not extra_ray_l:
        return face_cursor, None
    er = np.concatenate(extra_ray_l)
    ez = np.concatenate(extra_z_l)
    es = np.concatenate(extra_step_l)
    ew = np.concatenate(extra_walk_l)
    n_ex = len(er)
    eq = np.rint(ez.astype(np.float64) * float(-(10**_TIE))).astype(np.int32)
    ef = np.arange(face_cursor, face_cursor + n_ex, dtype=np.int32)
    ei = np.ones(n_ex, np.uint8)
    ex_cap = _select_1d_cap(n_ex, _HITS_PAD_LADDER, small=1024 if interpret else None)
    dev = jax.device_put(
        (
            _pad_1d(er, ex_cap, _SENTINEL_RAY),
            _pad_1d(eq, ex_cap, 0),
            _pad_1d(es, ex_cap, 0),
            _pad_1d(ef, ex_cap, 0),
            _pad_1d(ez, ex_cap, 0.0),
            _pad_1d(ew, ex_cap, 0),
            _pad_1d(ei, ex_cap, 0),
        )
    )
    return face_cursor + n_ex, (n_ex, dev)


def _upright_wall_vram_hits(
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    n_uw: int,
    uw_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    face_cursor: int,
    *,
    interpret: bool,
) -> tuple[int, tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] | None]:
    """Convert VRAM upright displacement walls overlapping each box's `z_span` into ladder-padded top/bottom hits."""
    uw_ray, uw_low, uw_high, _, uw_box = uw_arrays
    b_pad = _next_pow4(max(len(requests), 1), _GPU_BOX_CHUNK)
    z_lo_np = _pad_1d(np.array([req[1][0] for req in requests], np.float32), b_pad, 0.0)
    z_hi_np = _pad_1d(np.array([req[1][1] for req in requests], np.float32), b_pad, 0.0)
    z_lo_d, z_hi_d = jax.device_put((z_lo_np, z_hi_np))
    out_cap = _select_1d_cap(max(2 * n_uw, 1), _HITS_PAD_LADDER, small=1024 if interpret else None)
    n_hits_d, w_ray, w_q, w_step, w_face, w_z, w_walk, w_inner = _upright_wall_hits_gpu(
        uw_ray,
        uw_low,
        uw_high,
        uw_box,
        np.int32(n_uw),
        z_lo_d,
        z_hi_d,
        np.int32(face_cursor),
        out_cap=out_cap,
    )
    n_hits_uw = int(n_hits_d)
    if n_hits_uw == 0:
        return face_cursor, None
    return face_cursor + n_hits_uw, (n_hits_uw, (w_ray, w_q, w_step, w_face, w_z, w_walk, w_inner))


def _concat_and_pad_vram_hits(
    parts: Sequence[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]],
    total_cells: int,
    *,
    interpret: bool,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Assemble ladder-padded VRAM hit tuples into the coupled `_SCAN_LADDER` height with zero dynamic shapes."""
    n_total = sum(n_k for n_k, _ in parts)
    if n_total == 0:
        h_cap = 1024 if interpret else _SCAN_LADDER[0][0]
        return 0, *_alloc_empty_hits_gpu(h_cap=h_cap)
    h_cap, _ = _select_coupled_caps(
        n_total, min(total_cells, n_total), _SCAN_LADDER, small=(1024, 1024) if interpret else None
    )
    if len(parts) == 1 and int(parts[0][1][0].shape[0]) == h_cap:
        return n_total, *parts[0][1]
    out = _alloc_empty_hits_gpu(h_cap=h_cap)
    cursor = 0
    for n_k, arrs in parts:
        out = _append_tuple_at_offset_gpu(out, arrs, np.int32(cursor), np.int32(n_k))
        cursor += n_k
    return n_total, *out


def build_gpu_field_batch(
    triangles: MeshTriangles,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    cell: float,
    *,
    interpret: bool = False,
) -> GpuFieldBatch | None:
    """Build a 100% GPU-resident `GpuFieldBatch` for `requests` using static cached mesh arrays.

    Returns ``None`` if total cells or face indices exceed 32-bit device bounds so callers fall back cleanly.
    """
    origins: list[npt.NDArray[np.float32]] = []
    nx_list: list[int] = []
    ny_list: list[int] = []
    ray_offsets: list[int] = []
    box_specs = []
    total_cells = 0
    max_flat_cells = _SENTINEL_RAY // 4
    for box, z_span in requests:
        corner, nx, ny = _grid(box, cell)
        cells = nx * ny
        if total_cells + cells >= max_flat_cells:
            return None
        origins.append(corner.astype(np.float32))
        nx_list.append(nx)
        ny_list.append(ny)
        ray_offsets.append(total_cells)
        box_specs.append((box, z_span, corner, nx, ny, total_cells))
        total_cells += cells

    n_vert, v_ray, v_q, v_step, v_face, v_z, v_walk, v_inner = vertical_hits_batch_gpu_vram(
        triangles, box_specs, cell, interpret=interpret
    )
    n_uw, uw_ray, uw_low, uw_high, uw_tri, uw_box = upright_walls_batch_gpu_vram(
        triangles, box_specs, cell, interpret=interpret
    )
    n_tw, tw_ray, tw_other, tw_low, tw_high = thin_walls_batch_gpu_vram(triangles, box_specs, cell, interpret=interpret)

    uw_arrays = (uw_ray, uw_low, uw_high, uw_tri, uw_box)
    extra_ray_l, extra_z_l, extra_step_l, extra_walk_l, full_all = _build_inside_and_openings_extra_hits(
        triangles,
        requests=requests,
        origins=origins,
        nx_list=nx_list,
        ny_list=ny_list,
        ray_offsets=ray_offsets,
        total_cells=total_cells,
        cell=cell,
        n_vert=n_vert,
        v_ray=v_ray,
        v_step=v_step,
        v_face=v_face,
        v_z=v_z,
        v_inner=v_inner,
        uw_n=n_uw,
        uw_arrays=uw_arrays,
        interpret=interpret,
    )

    face_cursor = get_gpu_non_wall_mesh(triangles, cell, interpret=interpret).m_pad
    with JAX_DEVICE_LOCK:
        hit_parts: list[
            tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]
        ] = []
        if n_vert > 0:
            hit_parts.append((n_vert, (v_ray, v_q, v_step, v_face, v_z, v_walk, v_inner)))
        face_cursor, ex_part = _upload_extra_hits(
            extra_ray_l, extra_z_l, extra_step_l, extra_walk_l, face_cursor, interpret=interpret
        )
        if ex_part is not None:
            hit_parts.append(ex_part)
        if n_uw > 0:
            face_cursor, uw_part = _upright_wall_vram_hits(requests, n_uw, uw_arrays, face_cursor, interpret=interpret)
            if uw_part is not None:
                hit_parts.append(uw_part)
        if face_cursor > _INT32_LIMIT:
            return None
        n_total, g_ray_d, q_d, s_d, f_d, z_d, w_d, in_d = _concat_and_pad_vram_hits(
            hit_parts, total_cells, interpret=interpret
        )
        n_full = len(full_all)
        full_d = (
            jax.device_put(_pad_1d(full_all, _next_pow4(n_full, 1024 if interpret else 4096), -1))
            if n_full > 0
            else None
        )

    return GpuFieldBatch(
        origins=tuple(origins),
        nx_list=tuple(nx_list),
        ny_list=tuple(ny_list),
        ray_offsets=tuple(ray_offsets),
        total_cells=total_cells,
        cell=float(cell),
        walked=None if triangles.mesh is None else triangles.mesh.walked,
        n_hits=n_total,
        g_ray=g_ray_d,
        q_depth=q_d,
        steps=s_d,
        faces=f_d,
        heights=z_d,
        walk_u8=w_d,
        inner_u8=in_d,
        n_full=n_full,
        full_rays=full_d,
        n_thin=n_tw,
        thin_ray=tw_ray if n_tw > 0 else None,
        thin_other=tw_other if n_tw > 0 else None,
        thin_low=tw_low if n_tw > 0 else None,
        thin_high=tw_high if n_tw > 0 else None,
    )


def shell_field_hits_from_gpu_batch(batch: GpuFieldBatch) -> list[FieldHits]:
    """Wrap `batch` in lightweight `FieldHits` shells with zero GPU->CPU hit/thin-wall copies."""
    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0, np.float64)
    empty_b = np.zeros(0, np.bool_)
    return [
        FieldHits(
            origin=origin,
            nx=nx,
            ny=ny,
            rays=empty_i,
            faces=empty_i,
            heights=empty_f,
            crossing=empty_i,
            walkable=empty_b,
            cell=batch.cell,
            walked=batch.walked,
            _gpu_batch=batch,
            _gpu_index=k,
        )
        for k, (origin, nx, ny) in enumerate(zip(batch.origins, batch.nx_list, batch.ny_list, strict=True))
    ]


def _materialize_one_field_hits(
    batch: GpuFieldBatch,
    k: int,
    *,
    hit_arrays: tuple[
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        npt.NDArray[np.int64],
        npt.NDArray[np.float64],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
    ],
    hit_owner: npt.NDArray[np.int64],
    full_np: npt.NDArray[np.int64] | None,
    full_owner: npt.NDArray[np.int64],
    thin_arrays: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]],
    thin_owner: npt.NDArray[np.int64],
) -> FieldHits:
    """Slice host-copied batch arrays into a single `FieldHits` for box `k`."""
    r_np, s_np, f_np, z_np, w_np, i_np = hit_arrays
    tr_np, to_np, tl_np, th_np = thin_arrays
    off = batch.ray_offsets[k]
    sel = np.flatnonzero(hit_owner == k)
    if len(sel):
        sel = sel[np.argsort(f_np[sel], kind="stable")]
        local_rays, local_faces = r_np[sel] - off, np.arange(len(sel), dtype=np.int64)
        local_heights, local_crossing, local_walkable, local_inner = z_np[sel], s_np[sel], w_np[sel], i_np[sel]
    else:
        local_rays = local_faces = local_crossing = np.zeros(0, np.int64)
        local_heights = np.zeros(0, np.float64)
        local_walkable = local_inner = np.zeros(0, np.bool_)

    if full_np is not None and len(full_np):
        f_sel = np.flatnonzero(full_owner == k)
        local_full: npt.NDArray[np.int64] | None = full_np[f_sel] - off
        local_full_mat: npt.NDArray[np.uint8] | None = np.zeros(len(f_sel), np.uint8)
    else:
        local_full = local_full_mat = None

    t_sel = np.flatnonzero(thin_owner == k)
    if len(t_sel):
        o_sel = to_np[t_sel]
        local_thin = ThinWalls(tr_np[t_sel] - off, np.where(o_sel >= 0, o_sel - off, -1), tl_np[t_sel], th_np[t_sel])
    else:
        empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
        local_thin = ThinWalls(empty_i, empty_i, empty_f, empty_f)

    return FieldHits(
        origin=batch.origins[k],
        nx=batch.nx_list[k],
        ny=batch.ny_list[k],
        rays=local_rays,
        faces=local_faces,
        heights=local_heights,
        crossing=local_crossing,
        walkable=local_walkable,
        full=local_full,
        full_material=local_full_mat,
        inner=local_inner,
        cell=batch.cell,
        walked=batch.walked,
        thin=local_thin,
        _gpu_batch=batch,
        _gpu_index=k,
    )


def materialize_gpu_field_batch(batch: GpuFieldBatch) -> list[FieldHits]:
    """Materialize CPU `FieldHits` from `batch` while also retaining `_gpu_batch` for zero-copy GPU handoff."""
    n = batch.n_hits
    with JAX_DEVICE_LOCK:
        if n > 0:
            r_np = np.asarray(batch.g_ray, dtype=np.int64)[:n]
            s_np = np.asarray(batch.steps, dtype=np.int64)[:n]
            f_np = np.asarray(batch.faces, dtype=np.int64)[:n]
            z_np = np.round(np.asarray(batch.heights, dtype=np.float64)[:n], _HEIGHT_DIGITS)
            w_np = np.asarray(batch.walk_u8, dtype=np.bool_)[:n]
            i_np = np.asarray(batch.inner_u8, dtype=np.bool_)[:n]
        else:
            r_np = s_np = f_np = np.zeros(0, np.int64)
            z_np = np.zeros(0, np.float64)
            w_np = i_np = np.zeros(0, np.bool_)
        full_np = np.asarray(batch.full_rays, dtype=np.int64)[: batch.n_full] if batch.full_rays is not None else None
        if batch.n_thin > 0 and batch.thin_ray is not None and batch.thin_other is not None:
            tr_np = np.asarray(batch.thin_ray, dtype=np.int64)[: batch.n_thin]
            to_np = np.asarray(batch.thin_other, dtype=np.int64)[: batch.n_thin]
            tl_np = np.asarray(batch.thin_low, dtype=np.float64)[: batch.n_thin]
            th_np = np.asarray(batch.thin_high, dtype=np.float64)[: batch.n_thin]
        else:
            tr_np = to_np = np.zeros(0, np.int64)
            tl_np = th_np = np.zeros(0, np.float64)

    offsets_np = np.asarray(batch.ray_offsets, dtype=np.int64)
    hit_owner = np.searchsorted(offsets_np, r_np, side="right") - 1 if n > 0 else np.zeros(0, np.int64)
    full_owner = (
        np.searchsorted(offsets_np, full_np, side="right") - 1
        if full_np is not None and len(full_np)
        else np.zeros(0, np.int64)
    )
    thin_owner = np.searchsorted(offsets_np, tr_np, side="right") - 1 if len(tr_np) else np.zeros(0, np.int64)
    hit_arrays = (r_np, s_np, f_np, z_np, w_np, i_np)
    thin_arrays = (tr_np, to_np, tl_np, th_np)
    return [
        _materialize_one_field_hits(
            batch,
            k,
            hit_arrays=hit_arrays,
            hit_owner=hit_owner,
            full_np=full_np,
            full_owner=full_owner,
            thin_arrays=thin_arrays,
            thin_owner=thin_owner,
        )
        for k in range(len(batch.origins))
    ]


def _unique_faces_lut(fk: npt.NDArray[np.int64]) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """Fast `np.unique(fk, return_inverse=True)` via dense LUT when face span is compact."""
    f_min = int(fk.min())
    f_max = int(fk.max())
    span = f_max - f_min + 1
    if span <= 4 * len(fk) + 65536:
        shifted = fk - f_min
        present = np.zeros(span, np.bool_)
        present[shifted] = True
        used_off = np.flatnonzero(present)
        used = used_off + f_min
        lut = np.empty(span, np.int64)
        lut[used_off] = np.arange(len(used), dtype=np.int64)
        return used, lut[shifted]
    used, inv = np.unique(fk, return_inverse=True)
    return used, inv


def _materialize_chunk_tiles(
    chunk_meta: Sequence[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], int, int]],
    offsets: Sequence[int],
    walls_list: Sequence[SheetWalls],
    *,
    cell: float,
    nw_ids: npt.NDArray[np.int64],
    nw_nz: npt.NDArray[np.float64],
    hits: tuple[int, jax.Array, jax.Array, jax.Array, jax.Array],
) -> list[TileHits]:
    """Download one GPU chunk's hits and split them into per-box `TileHits`."""
    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0, np.float64)
    empty_b = np.zeros(0, np.bool_)
    n_hits, g_ray_d, faces_d, heights_d, inner_d = hits
    if n_hits > 0:
        with JAX_DEVICE_LOCK:
            r_raw, f_raw, z_raw, in_raw = _device_get_prefix((g_ray_d, faces_d, heights_d, inner_d), n_hits)
        r_np = np.asarray(r_raw, dtype=np.int64)
        f_np = np.asarray(f_raw, dtype=np.int64)
        z_np = np.round(np.asarray(z_raw, dtype=np.float64), _HEIGHT_DIGITS)
        in_np = np.asarray(in_raw, dtype=np.bool_)
        hit_owner = np.searchsorted(np.asarray(offsets, dtype=np.int64), r_np, side="right") - 1
        n_chunk = len(chunk_meta)
        counts = np.bincount(hit_owner, minlength=n_chunk)
        if n_chunk > 1 and np.any(hit_owner[1:] < hit_owner[:-1]):
            order = np.argsort(hit_owner, kind="stable")
            r_np, f_np, z_np, in_np = r_np[order], f_np[order], z_np[order], in_np[order]
        ends = np.cumsum(counts)
        starts = ends - counts
    else:
        r_np = f_np = empty_i
        z_np = empty_f
        in_np = empty_b
        starts = ends = np.zeros(len(chunk_meta), dtype=np.int64)

    tiles: list[TileHits] = []
    for k, ((box, corner, nx, ny), off, walls) in enumerate(zip(chunk_meta, offsets, walls_list, strict=True)):
        key = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
        s_k, e_k = int(starts[k]), int(ends[k])
        if s_k >= e_k:
            tiles.append(
                TileHits(
                    key,
                    cell,
                    corner.astype(np.float32),
                    nx,
                    ny,
                    empty_i,
                    empty_f,
                    empty_i,
                    empty_i,
                    empty_f,
                    empty_b,
                    walls,
                )
            )
        else:
            used, inv = _unique_faces_lut(f_np[s_k:e_k])
            tiles.append(
                TileHits(
                    key,
                    cell,
                    corner.astype(np.float32),
                    nx,
                    ny,
                    nw_ids[used],
                    nw_nz[used],
                    r_np[s_k:e_k] - off,
                    inv,
                    z_np[s_k:e_k],
                    in_np[s_k:e_k],
                    walls,
                )
            )
    return tiles


def tile_hits_many_gpu(
    triangles: MeshTriangles,
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float,
    *,
    interpret: bool = False,
) -> list[TileHits] | None:
    """Build `TileHits` for `boxes` using the static once-per-mesh VRAM vertical rasterizer and upright walls."""
    if not boxes:
        return []
    nw_ids, nw_nz, _, _ = _non_wall_index(triangles)
    if len(triangles.tri) > 0:
        z_span = (float(triangles.lo[:, 2].min()) - 1.0, float(triangles.hi[:, 2].max()) + 1.0)
    else:
        z_span = (-1.0, 1.0)

    has_upright_sheets = len(_upright_sheet_index(triangles, cell)[0]) > 0
    empty_i = np.zeros(0, np.int64)
    empty_f = np.zeros(0, np.float64)
    empty_walls = SheetWalls(empty_i, empty_f, empty_f, empty_i)
    max_flat_cells = _SENTINEL_RAY // 4
    out: list[TileHits] = []

    for start in range(0, len(boxes), _GPU_BOX_CHUNK):
        chunk_boxes = boxes[start : start + _GPU_BOX_CHUNK]
        chunk_specs = []
        chunk_meta = []
        offsets: list[int] = []
        total_cells = 0
        for box in chunk_boxes:
            corner, nx, ny = _grid(box, cell)
            cells = nx * ny
            if total_cells + cells >= max_flat_cells:
                return None
            chunk_specs.append((box, z_span, corner, nx, ny, total_cells))
            chunk_meta.append((box, corner, nx, ny))
            offsets.append(total_cells)
            total_cells += cells

        n_hits, g_ray_d, _, _, faces_d, heights_d, _, inner_d = vertical_hits_batch_gpu_vram(
            triangles, chunk_specs, cell, interpret=interpret
        )
        walls_list = (
            upright_walls_batch_gpu(triangles, chunk_boxes, cell, interpret=interpret)
            if has_upright_sheets
            else [empty_walls] * len(chunk_boxes)
        )
        out.extend(
            _materialize_chunk_tiles(
                chunk_meta,
                offsets,
                walls_list,
                cell=cell,
                nw_ids=nw_ids,
                nw_nz=nw_nz,
                hits=(n_hits, g_ray_d, faces_d, heights_d, inner_d),
            )
        )
    return out


def _default_interpret() -> bool:
    """Use Pallas interpret mode and small ladder caps when no GPU Triton backend is available."""
    return not _pallas_triton_available()


@dataclass(frozen=True)
class GpuTileBatch:
    """VRAM-resident batch of rasterized vertical hits and upright walls for `opening_cells`/`unended_columns`."""

    triangles: MeshTriangles
    cell: float
    boxes: tuple[npt.NDArray[np.float64], ...]
    origins: tuple[npt.NDArray[np.float32], ...]
    nx_list: tuple[int, ...]
    ny_list: tuple[int, ...]
    ray_offsets: tuple[int, ...]
    total_cells: int
    n_vert: int
    v_ray: jax.Array  # int32[v_cap] (global ray idx, padded with _SENTINEL_RAY)
    v_q: jax.Array  # int32[v_cap]
    v_step: jax.Array  # int32[v_cap]
    v_face: jax.Array  # int32[v_cap] (index into `_non_wall_index(triangles)`)
    v_z: jax.Array  # float32[v_cap]
    v_inner: jax.Array  # uint8[v_cap]
    n_uw: int
    uw_ray: jax.Array  # int32[uw_cap]
    uw_low: jax.Array  # float32[uw_cap]
    uw_high: jax.Array  # float32[uw_cap]
    uw_tri: jax.Array  # int32[uw_cap]
    uw_box: jax.Array  # int32[uw_cap]


def _empty_uw_vram() -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    with JAX_DEVICE_LOCK:
        e_i, e_f = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32)))
    return e_i, e_f, e_f, e_i, e_i


def build_gpu_tile_batch(
    triangles: MeshTriangles,
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float,
    *,
    interpret: bool | None = None,
) -> GpuTileBatch | None:
    """Rasterize `boxes` into a VRAM-resident `GpuTileBatch` with zero GPU->CPU hit copies."""
    interp = _default_interpret() if interpret is None else interpret
    if not boxes:
        with JAX_DEVICE_LOCK:
            e_i, e_f, e_u = jax.device_put((np.zeros(0, np.int32), np.zeros(0, np.float32), np.zeros(0, np.uint8)))
        return GpuTileBatch(
            triangles=triangles,
            cell=float(cell),
            boxes=(),
            origins=(),
            nx_list=(),
            ny_list=(),
            ray_offsets=(),
            total_cells=0,
            n_vert=0,
            v_ray=e_i,
            v_q=e_i,
            v_step=e_i,
            v_face=e_i,
            v_z=e_f,
            v_inner=e_u,
            n_uw=0,
            uw_ray=e_i,
            uw_low=e_f,
            uw_high=e_f,
            uw_tri=e_i,
            uw_box=e_i,
        )

    if len(triangles.tri) > 0:
        z_span = (float(triangles.lo[:, 2].min()) - 1.0, float(triangles.hi[:, 2].max()) + 1.0)
    else:
        z_span = (-1.0, 1.0)

    origins: list[npt.NDArray[np.float32]] = []
    nx_list: list[int] = []
    ny_list: list[int] = []
    ray_offsets: list[int] = []
    box_specs = []
    total_cells = 0
    max_flat_cells = _SENTINEL_RAY // 4
    for box in boxes:
        corner, nx, ny = _grid(box, cell)
        cells = nx * ny
        if total_cells + cells >= max_flat_cells:
            return None
        origins.append(corner.astype(np.float32))
        nx_list.append(nx)
        ny_list.append(ny)
        ray_offsets.append(total_cells)
        box_specs.append((box, z_span, corner, nx, ny, total_cells))
        total_cells += cells

    n_vert, v_ray, v_q, v_step, v_face, v_z, _, v_inner = vertical_hits_batch_gpu_vram(
        triangles, box_specs, cell, interpret=interp
    )
    has_upright_sheets = len(_upright_sheet_index(triangles, cell)[0]) > 0
    if has_upright_sheets:
        n_uw, uw_ray, uw_low, uw_high, uw_tri, uw_box = upright_walls_batch_gpu_vram(
            triangles, box_specs, cell, interpret=interp
        )
    else:
        n_uw = 0
        uw_ray, uw_low, uw_high, uw_tri, uw_box = _empty_uw_vram()

    return GpuTileBatch(
        triangles=triangles,
        cell=float(cell),
        boxes=tuple(boxes),
        origins=tuple(origins),
        nx_list=tuple(nx_list),
        ny_list=tuple(ny_list),
        ray_offsets=tuple(ray_offsets),
        total_cells=total_cells,
        n_vert=n_vert,
        v_ray=v_ray,
        v_q=v_q,
        v_step=v_step,
        v_face=v_face,
        v_z=v_z,
        v_inner=v_inner,
        n_uw=n_uw,
        uw_ray=uw_ray,
        uw_low=uw_low,
        uw_high=uw_high,
        uw_tri=uw_tri,
        uw_box=uw_box,
    )


@functools.partial(jax.jit, static_argnames=("b_pad",))
def _filter_tile_hits_for_sight_gpu(  # noqa: PLR0917
    v_ray: jax.Array,
    v_q: jax.Array,
    v_step: jax.Array,
    v_face: jax.Array,
    v_z: jax.Array,
    v_inner: jax.Array,
    n_vert: jax.Array,
    nw_w_to_s: jax.Array,
    box_of_ray: jax.Array,
    *,
    b_pad: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Filter and remap `whole` VRAM vertical hits into `sight` non-wall face indices and flag dropped boxes."""
    v_cap = int(v_ray.shape[0])
    idx = jnp.arange(v_cap, dtype=jnp.int32)
    valid = idx < n_vert
    safe_face = jnp.clip(v_face, jnp.int32(0), jnp.int32(nw_w_to_s.shape[0] - 1))
    mapped = jnp.where(valid, nw_w_to_s[safe_face], jnp.int32(-1))
    keep = valid & (mapped >= jnp.int32(0))
    dropped = valid & (mapped < jnp.int32(0))

    safe_ray = jnp.clip(v_ray, jnp.int32(0), jnp.int32(box_of_ray.shape[0] - 1))
    hit_box = box_of_ray[safe_ray]
    box_dropped = (
        jnp.zeros((b_pad,), dtype=jnp.bool_).at[jnp.where(dropped, hit_box, jnp.int32(b_pad))].set(True, mode="drop")
    )

    keep_i32 = keep.astype(jnp.int32)
    n_kept = jnp.sum(keep_i32, dtype=jnp.int32)
    oob = jnp.int32(v_cap)
    dst = jnp.where(keep, jnp.cumsum(keep_i32) - jnp.int32(1), oob)
    return (
        n_kept,
        box_dropped,
        jnp.full((v_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst].set(v_ray, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_q, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_step, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(mapped, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.float32).at[dst].set(v_z, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.uint8).at[dst].set(v_inner, mode="drop"),
    )


@functools.partial(jax.jit, static_argnames=("b_pad",))
def _box_has_uw_gpu(uw_box: jax.Array, n_uw: jax.Array, *, b_pad: int) -> jax.Array:
    """Flag which boxes in a `GpuTileBatch` have at least one upright displacement wall."""
    idx = jnp.arange(int(uw_box.shape[0]), dtype=jnp.int32)
    valid = idx < n_uw
    return jnp.zeros((b_pad,), dtype=jnp.bool_).at[jnp.where(valid, uw_box, jnp.int32(b_pad))].set(True, mode="drop")


def _sight_nw_face_map(
    whole: MeshTriangles,
    sight: MeshTriangles,
    cell: float,
) -> npt.NDArray[np.int32] | None:
    """Map `whole` non-wall indices to `sight` non-wall indices (`-1` if dropped), or None if not derivable."""
    if whole.own is None or sight.own is None or whole.own.shape != sight.own.shape:
        return None
    n_mesh = len(whole.own)
    sight_pos = np.full(n_mesh, -1, np.int64)
    sight_pos[sight.own] = np.arange(len(sight.tri), dtype=np.int64)
    whole_to_sight = sight_pos[whole.own]
    shared_w = np.flatnonzero(whole_to_sight >= 0)
    shared_s = whole_to_sight[shared_w]
    if whole.width is not None and sight.width is not None and len(shared_w):
        same_widen = (whole.width[shared_w] < cell) == (sight.width[shared_s] < cell)
        if not same_widen.all():
            whole_to_sight[shared_w[~same_widen]] = -1
            shared_w = shared_w[same_widen]
            shared_s = shared_s[same_widen]
    covered_s = np.zeros(len(sight.tri), np.bool_)
    covered_s[shared_s] = True
    s_nw_ids, _, _, _ = _non_wall_index(sight)
    if len(s_nw_ids) and not covered_s[s_nw_ids].all():
        return None
    w_nw_ids, _, _, _ = _non_wall_index(whole)
    s_tri_to_nw = np.full(len(sight.tri), -1, np.int32)
    if len(s_nw_ids):
        s_tri_to_nw[s_nw_ids] = np.arange(len(s_nw_ids), dtype=np.int32)
    nw_w_to_s = np.full(len(w_nw_ids), -1, np.int32)
    if len(w_nw_ids):
        mapped_tri = whole_to_sight[w_nw_ids]
        ok = mapped_tri >= 0
        nw_w_to_s[ok] = s_tri_to_nw[mapped_tri[ok]]
    return nw_w_to_s


def _sight_upright_walls_vram(
    sight: MeshTriangles,
    whole_batch: GpuTileBatch,
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float,
    *,
    b_pad: int,
    interpret: bool,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, npt.NDArray[np.bool_]]:
    """Rasterize `sight` upright walls in VRAM and return per-box `same_walls` flags."""
    n_boxes = len(boxes)
    if len(_upright_sheet_index(sight, cell)[0]) > 0:
        z_span = (
            (float(sight.lo[:, 2].min()) - 1.0, float(sight.hi[:, 2].max()) + 1.0)
            if len(sight.tri) > 0
            else (-1.0, 1.0)
        )
        box_specs = [
            (box, z_span, origin.astype(np.float64), nx, ny, off)
            for box, origin, nx, ny, off in zip(
                boxes,
                whole_batch.origins,
                whole_batch.nx_list,
                whole_batch.ny_list,
                whole_batch.ray_offsets,
                strict=True,
            )
        ]
        n_uw_s, uw_ray_s, uw_low_s, uw_high_s, uw_tri_s, uw_box_s = upright_walls_batch_gpu_vram(
            sight, box_specs, cell, interpret=interpret
        )
    else:
        n_uw_s = 0
        uw_ray_s, uw_low_s, uw_high_s, uw_tri_s, uw_box_s = _empty_uw_vram()

    if whole_batch.n_uw == 0 and n_uw_s == 0:
        same_walls = np.ones(n_boxes, np.bool_)
    else:
        with JAX_DEVICE_LOCK:
            w_raw = (
                jax.device_get(_box_has_uw_gpu(whole_batch.uw_box, np.int32(whole_batch.n_uw), b_pad=b_pad))
                if whole_batch.n_uw > 0
                else None
            )
            s_raw = jax.device_get(_box_has_uw_gpu(uw_box_s, np.int32(n_uw_s), b_pad=b_pad)) if n_uw_s > 0 else None
        w_has = np.asarray(w_raw, dtype=np.bool_)[:n_boxes] if w_raw is not None else np.zeros(n_boxes, np.bool_)
        s_has = np.asarray(s_raw, dtype=np.bool_)[:n_boxes] if s_raw is not None else np.zeros(n_boxes, np.bool_)
        same_walls = (~w_has) & (~s_has)
    return n_uw_s, uw_ray_s, uw_low_s, uw_high_s, uw_tri_s, uw_box_s, same_walls


def derive_sight_gpu_tile_batch(
    whole: MeshTriangles,
    sight: MeshTriangles,
    whole_batch: GpuTileBatch,
    boxes: Sequence[npt.NDArray[np.float64]],
    cell: float,
    *,
    interpret: bool | None = None,
) -> tuple[GpuTileBatch | None, npt.NDArray[np.bool_]]:
    """Derive a VRAM-resident `sight` `GpuTileBatch` from `whole_batch` and return per-box `same_ws` flags."""
    interp = _default_interpret() if interpret is None else interpret
    n_boxes = len(boxes)
    if n_boxes == 0:
        return build_gpu_tile_batch(sight, boxes, cell, interpret=interp), np.ones(0, np.bool_)

    nw_w_to_s = _sight_nw_face_map(whole, sight, cell)
    if nw_w_to_s is None:
        return build_gpu_tile_batch(sight, boxes, cell, interpret=interp), np.zeros(n_boxes, np.bool_)

    b_pad = _next_pow4(max(n_boxes, 1), _GPU_BOX_CHUNK)
    is_identity = len(nw_w_to_s) == 0 or bool(np.array_equal(nw_w_to_s, np.arange(len(nw_w_to_s), dtype=np.int32)))
    if whole_batch.n_vert == 0 or is_identity:
        n_kept = whole_batch.n_vert
        s_ray, s_q, s_step, s_face, s_z, s_inner = (
            whole_batch.v_ray,
            whole_batch.v_q,
            whole_batch.v_step,
            whole_batch.v_face,
            whole_batch.v_z,
            whole_batch.v_inner,
        )
        same_vert = np.ones(n_boxes, np.bool_)
    else:
        nw_pad = _select_1d_cap(max(len(nw_w_to_s), 1), _MESH_PAD_LADDER, small=256 if interp else None)
        cells_pad = (
            1024
            if (interp and whole_batch.total_cells <= 1024)
            else _next_pow4(max(whole_batch.total_cells, 1), _MIN_FLAT_CELLS_PAD)
        )
        box_of_ray = np.repeat(
            np.arange(n_boxes, dtype=np.int32),
            [nx * ny for nx, ny in zip(whole_batch.nx_list, whole_batch.ny_list, strict=True)],
        )
        with JAX_DEVICE_LOCK:
            nw_map_d, bor_d = jax.device_put((_pad_1d(nw_w_to_s, nw_pad, -1), _pad_1d(box_of_ray, cells_pad, 0)))
            n_kept_d, dropped_d, s_ray, s_q, s_step, s_face, s_z, s_inner = _filter_tile_hits_for_sight_gpu(
                whole_batch.v_ray,
                whole_batch.v_q,
                whole_batch.v_step,
                whole_batch.v_face,
                whole_batch.v_z,
                whole_batch.v_inner,
                np.int32(whole_batch.n_vert),
                nw_map_d,
                bor_d,
                b_pad=b_pad,
            )
            n_kept = int(n_kept_d)
            dropped_np = np.asarray(jax.device_get(dropped_d), dtype=np.bool_)[:n_boxes]
        same_vert = ~dropped_np

    n_uw_s, uw_ray_s, uw_low_s, uw_high_s, uw_tri_s, uw_box_s, same_walls = _sight_upright_walls_vram(
        sight, whole_batch, boxes, cell, b_pad=b_pad, interpret=interp
    )
    sight_batch = GpuTileBatch(
        triangles=sight,
        cell=whole_batch.cell,
        boxes=whole_batch.boxes,
        origins=whole_batch.origins,
        nx_list=whole_batch.nx_list,
        ny_list=whole_batch.ny_list,
        ray_offsets=whole_batch.ray_offsets,
        total_cells=whole_batch.total_cells,
        n_vert=n_kept,
        v_ray=s_ray,
        v_q=s_q,
        v_step=s_step,
        v_face=s_face,
        v_z=s_z,
        v_inner=s_inner,
        n_uw=n_uw_s,
        uw_ray=uw_ray_s,
        uw_low=uw_low_s,
        uw_high=uw_high_s,
        uw_tri=uw_tri_s,
        uw_box=uw_box_s,
    )
    return sight_batch, same_vert & same_walls


@jax.jit
def _filter_tile_hits_for_window_gpu(  # noqa: PLR0917
    v_ray: jax.Array,
    v_q: jax.Array,
    v_step: jax.Array,
    v_face: jax.Array,
    v_z: jax.Array,
    v_inner: jax.Array,
    n_vert: jax.Array,
    tri_keep_u8: jax.Array,
    ray_keep_u8: jax.Array,
    z_hi: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Filter VRAM vertical hits by triangle Z-overlap + ray mask and accumulate `entered` above `z_hi - _WALL_EDGE`."""
    v_cap = int(v_ray.shape[0])
    cells_pad = int(ray_keep_u8.shape[0])
    idx = jnp.arange(v_cap, dtype=jnp.int32)
    valid = (idx < n_vert) & (v_ray >= jnp.int32(0)) & (v_ray < jnp.int32(cells_pad))
    safe_face = jnp.clip(v_face, jnp.int32(0), jnp.int32(tri_keep_u8.shape[0] - 1))
    safe_ray = jnp.where(valid, v_ray, jnp.int32(0))
    keep = valid & (tri_keep_u8[safe_face] != jnp.uint8(0)) & (ray_keep_u8[safe_ray] != jnp.uint8(0))

    over = keep & (v_z > (z_hi - jnp.float32(_WALL_EDGE)))
    entered = (
        jnp.zeros((cells_pad,), dtype=jnp.int32)
        .at[jnp.where(over, safe_ray, jnp.int32(cells_pad))]
        .add(v_step, mode="drop")
    )

    keep_i32 = keep.astype(jnp.int32)
    n_kept = jnp.sum(keep_i32, dtype=jnp.int32)
    oob = jnp.int32(v_cap)
    dst = jnp.where(keep, jnp.cumsum(keep_i32) - jnp.int32(1), oob)
    return (
        n_kept,
        entered,
        jnp.full((v_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst].set(v_ray, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_q, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_step, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.int32).at[dst].set(v_face, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.float32).at[dst].set(v_z, mode="drop"),
        jnp.zeros((v_cap,), dtype=jnp.uint8).at[dst].set(v_inner, mode="drop"),
    )


@functools.partial(jax.jit, static_argnames=("out_cap",))
def _emit_inside_starts_gpu(  # noqa: PLR0917
    cand_u8: jax.Array,
    entered: jax.Array,
    k_thresh: jax.Array,
    z_val: jax.Array,
    q_val: jax.Array,
    face_cursor: jax.Array,
    *,
    out_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Emit inside-solid top hits in VRAM for rays flagged in `cand_u8` with `entered <= k_thresh`."""
    cells_pad = int(cand_u8.shape[0])
    rays = jnp.arange(cells_pad, dtype=jnp.int32)
    at = (cand_u8 != jnp.uint8(0)) & (entered <= k_thresh)
    at_i32 = at.astype(jnp.int32)
    pos = jnp.cumsum(at_i32) - jnp.int32(1)
    n_at = jnp.sum(at_i32, dtype=jnp.int32)
    oob = jnp.int32(out_cap)
    dst = jnp.where(at, pos, oob)
    return (
        n_at,
        jnp.full((out_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst].set(rays, mode="drop"),
        jnp.zeros((out_cap,), dtype=jnp.int32).at[dst].set(q_val, mode="drop"),
        jnp.zeros((out_cap,), dtype=jnp.int32).at[dst].set(jnp.int32(1), mode="drop"),
        jnp.zeros((out_cap,), dtype=jnp.int32).at[dst].set(face_cursor + pos, mode="drop"),
        jnp.zeros((out_cap,), dtype=jnp.float32).at[dst].set(z_val, mode="drop"),
        jnp.zeros((out_cap,), dtype=jnp.uint8).at[dst].set(jnp.uint8(1), mode="drop"),
    )


@functools.partial(jax.jit, static_argnames=("out_cap",))
def _upright_wall_hits_masked_gpu(  # noqa: PLR0917
    uw_ray: jax.Array,
    uw_low: jax.Array,
    uw_high: jax.Array,
    n_uw: jax.Array,
    ray_keep_u8: jax.Array,
    z_lo: jax.Array,
    z_hi: jax.Array,
    face_cursor: jax.Array,
    *,
    out_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Filter VRAM upright walls by scalar `(z_lo, z_hi)` + `ray_keep_u8` and emit top/bottom stretch hits."""
    uw_cap = int(uw_ray.shape[0])
    cells_pad = int(ray_keep_u8.shape[0])
    idx = jnp.arange(uw_cap, dtype=jnp.int32)
    valid = (idx < n_uw) & (uw_ray >= jnp.int32(0)) & (uw_ray < jnp.int32(cells_pad))
    safe_ray = jnp.where(valid, uw_ray, jnp.int32(0))
    keep = valid & (uw_high >= z_lo) & (uw_low <= z_hi) & (ray_keep_u8[safe_ray] != jnp.uint8(0))
    keep_i32 = keep.astype(jnp.int32)
    pos = jnp.cumsum(keep_i32) - jnp.int32(1)
    n_kept = jnp.sum(keep_i32, dtype=jnp.int32)

    oob = jnp.int32(out_cap)
    dst_top = jnp.where(keep, pos, oob)
    dst_bot = jnp.where(keep, n_kept + pos, oob)
    z_top = uw_high + jnp.float32(_WALL_EDGE)
    z_bot = uw_low - jnp.float32(_WALL_EDGE)
    q_top = _quantize_z_f32_gpu(z_top)
    q_bot = _quantize_z_f32_gpu(z_bot)

    w_ray = (
        jnp.full((out_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32)
        .at[dst_top]
        .set(uw_ray, mode="drop")
        .at[dst_bot]
        .set(uw_ray, mode="drop")
    )
    w_q = jnp.zeros((out_cap,), dtype=jnp.int32).at[dst_top].set(q_top, mode="drop").at[dst_bot].set(q_bot, mode="drop")
    w_step = (
        jnp.zeros((out_cap,), dtype=jnp.int32)
        .at[dst_top]
        .set(jnp.int32(1), mode="drop")
        .at[dst_bot]
        .set(jnp.int32(-1), mode="drop")
    )
    w_face = (
        jnp.zeros((out_cap,), dtype=jnp.int32)
        .at[dst_top]
        .set(face_cursor + pos, mode="drop")
        .at[dst_bot]
        .set(face_cursor + n_kept + pos, mode="drop")
    )
    w_z = (
        jnp.zeros((out_cap,), dtype=jnp.float32).at[dst_top].set(z_top, mode="drop").at[dst_bot].set(z_bot, mode="drop")
    )
    w_inner = (
        jnp.zeros((out_cap,), dtype=jnp.uint8)
        .at[dst_top]
        .set(jnp.uint8(1), mode="drop")
        .at[dst_bot]
        .set(jnp.uint8(1), mode="drop")
    )
    return jnp.int32(2) * n_kept, w_ray, w_q, w_step, w_face, w_z, w_inner


@functools.partial(jax.jit, static_argnames=("h_cap",))
def _alloc_empty_stretch_hits_gpu(
    *, h_cap: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    return (
        jnp.full((h_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.int32),
        jnp.zeros((h_cap,), dtype=jnp.float32),
        jnp.zeros((h_cap,), dtype=jnp.uint8),
    )


@jax.jit
def _append_stretch_tuple_at_offset_gpu(
    dst: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    src: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    offset: jax.Array,
    count: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Copy `src[:count]` into `dst[offset : offset + count]` in VRAM."""
    dst_cap = int(dst[0].shape[0])
    src_cap = int(src[0].shape[0])
    idx = jnp.arange(src_cap, dtype=jnp.int32)
    pos = jnp.where(idx < count, offset + idx, jnp.int32(dst_cap))
    return (
        dst[0].at[pos].set(src[0], mode="drop"),
        dst[1].at[pos].set(src[1], mode="drop"),
        dst[2].at[pos].set(src[2], mode="drop"),
        dst[3].at[pos].set(src[3], mode="drop"),
        dst[4].at[pos].set(src[4], mode="drop"),
        dst[5].at[pos].set(src[5], mode="drop"),
    )


def _concat_vram_stretch_hits(
    parts: Sequence[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]],
    *,
    interpret: bool,
) -> tuple[int, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Concatenate 6-tuple VRAM hit parts into a `_select_stretch_cap`-padded buffer."""
    n_total = sum(n_k for n_k, _ in parts)
    h_cap = _select_stretch_cap(max(n_total, 1), interpret=interpret)
    if n_total == 0:
        return 0, *_alloc_empty_stretch_hits_gpu(h_cap=h_cap)
    if len(parts) == 1 and int(parts[0][1][0].shape[0]) == h_cap:
        return n_total, *parts[0][1]
    out = _alloc_empty_stretch_hits_gpu(h_cap=h_cap)
    cursor = 0
    for n_k, arrs in parts:
        out = _append_stretch_tuple_at_offset_gpu(out, arrs, np.int32(cursor), np.int32(n_k))
        cursor += n_k
    return n_total, *out


def _upload_extra_stretch_hits(
    extra_ray_l: Sequence[npt.NDArray[np.int32]],
    extra_z_l: Sequence[npt.NDArray[np.float32]],
    extra_step_l: Sequence[npt.NDArray[np.int32]],
    face_cursor: int,
    *,
    interpret: bool,
) -> tuple[int, tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]] | None]:
    """Upload sparse host opening-cut hits into a ladder-padded VRAM 6-tuple."""
    if not extra_ray_l:
        return face_cursor, None
    er = np.concatenate(extra_ray_l)
    ez = np.concatenate(extra_z_l)
    es = np.concatenate(extra_step_l)
    n_ex = len(er)
    eq = np.rint(ez.astype(np.float64) * float(-(10**_TIE))).astype(np.int32)
    ef = np.arange(face_cursor, face_cursor + n_ex, dtype=np.int32)
    ei = np.ones(n_ex, np.uint8)
    ex_cap = _select_stretch_cap(n_ex, interpret=interpret)
    dev = jax.device_put(
        (
            _pad_1d(er, ex_cap, _SENTINEL_RAY),
            _pad_1d(eq, ex_cap, 0),
            _pad_1d(es, ex_cap, 0),
            _pad_1d(ef, ex_cap, 0),
            _pad_1d(ez, ex_cap, 0.0),
            _pad_1d(ei, ex_cap, 0),
        )
    )
    return face_cursor + n_ex, (n_ex, dev)


def _emit_window_inside_starts_vram(
    batch: GpuTileBatch,
    *,
    z_hi: float,
    cells_pad: int,
    ray_keep_mask_np: npt.NDArray[np.bool_],
    entered_d: jax.Array,
    inside_per_box: Sequence[tuple[npt.NDArray[np.int64], ...] | None] | None,
    face_cursor: int,
    hit_parts: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]],
    interpret: bool,
) -> tuple[int, list[npt.NDArray[np.uint8]]]:
    """Emit inside-solid top hits in VRAM for one window and return updated `(face_cursor, cand_masks_per_k)`."""
    triangles = batch.triangles
    n_kinds = (2 if triangles.clip else 1) if (triangles.mesh is not None and inside_per_box is not None) else 0
    cand_masks_per_k: list[npt.NDArray[np.uint8]] = []
    if n_kinds == 0 or inside_per_box is None:
        return face_cursor, cand_masks_per_k
    own = triangles.own
    for k_idx in range(n_kinds):
        cand = np.zeros(cells_pad, dtype=np.uint8)
        for nx, ny, off, resolved in zip(batch.nx_list, batch.ny_list, batch.ray_offsets, inside_per_box, strict=True):
            count = nx * ny
            if count == 0 or resolved is None or k_idx >= len(resolved):
                continue
            face = resolved[k_idx]
            of_field = (
                np.ones(count, np.bool_)
                if own is None
                else np.zeros(count, np.bool_)
                if own.size == 0
                else np.where(face >= 0, own[np.maximum(face, 0)], False)
            )
            box_cand = (face >= 0) & of_field & ray_keep_mask_np[off : off + count]
            if box_cand.any():
                cand[off : off + count] = box_cand.astype(np.uint8)
        cand_masks_per_k.append(cand)
        n_cand = int(cand.sum())
        if n_cand > 0:
            h_val = z_hi + (2 - k_idx) * 2 * _WALL_EDGE
            q_val = int(np.rint(float(np.float32(h_val)) * float(-(10**_TIE))))
            out_cap = _select_stretch_cap(n_cand, interpret=interpret)
            with JAX_DEVICE_LOCK:
                cand_d = jax.device_put(cand)
                n_at_d, ir, iq, ist, ifc, iz, iin = _emit_inside_starts_gpu(
                    cand_d,
                    entered_d,
                    np.int32(k_idx),
                    np.float32(h_val),
                    np.int32(q_val),
                    np.int32(face_cursor),
                    out_cap=out_cap,
                )
                n_at = int(n_at_d)
            if n_at > 0:
                hit_parts.append((n_at, (ir, iq, ist, ifc, iz, iin)))
                face_cursor += n_at
    return face_cursor, cand_masks_per_k


def _emit_window_openings_cuts_vram(
    batch: GpuTileBatch,
    *,
    z_span: tuple[float, float],
    cells_pad: int,
    ray_keep_mask_np: npt.NDArray[np.bool_],
    entered_d: jax.Array,
    cand_masks_per_k: Sequence[npt.NDArray[np.uint8]],
    n_kept: int,
    k_hits: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    face_cursor: int,
    hit_parts: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]],
    interpret: bool,
) -> int:
    """Resolve sparse `_open_undersides`/`_left_inside` cuts when `mesh.openings` is set and append to `hit_parts`."""
    triangles = batch.triangles
    openings = None if triangles.mesh is None else triangles.mesh.openings
    if openings is None:
        return face_cursor
    need_mask = np.zeros(batch.total_cells, dtype=np.bool_)
    for origin, nx, ny, off in zip(batch.origins, batch.nx_list, batch.ny_list, batch.ray_offsets, strict=True):
        count = nx * ny
        if count > 0 and ray_keep_mask_np[off : off + count].any():
            _mark_openings_over_box(openings, origin, nx, ny, cell=batch.cell, out=need_mask[off : off + count])
            need_mask[off : off + count] &= ray_keep_mask_np[off : off + count]
    if not need_mask.any() and batch.n_uw == 0:
        return face_cursor

    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    z_hi = float(z_span[1])
    with JAX_DEVICE_LOCK:
        entered_all = np.asarray(_device_get_prefix((entered_d,), batch.total_cells)[0], dtype=np.int64)
    per_box_started: list[
        tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.float64]], list[npt.NDArray[np.int64]]]
    ] = []
    for nx, ny, off in zip(batch.nx_list, batch.ny_list, batch.ray_offsets, strict=True):
        count = nx * ny
        b_rays: list[npt.NDArray[np.int64]] = []
        b_heights: list[npt.NDArray[np.float64]] = []
        b_steps: list[npt.NDArray[np.int64]] = []
        for k_idx, cand in enumerate(cand_masks_per_k):
            at = np.flatnonzero((cand[off : off + count] != 0) & (entered_all[off : off + count] <= k_idx))
            b_rays.append(at)
            b_heights.append(np.full(len(at), z_hi + (2 - k_idx) * 2 * _WALL_EDGE, np.float64))
            b_steps.append(np.ones(len(at), np.int64))
        if not b_rays:
            b_rays, b_heights, b_steps = [empty_i], [empty_f], [empty_i]
        per_box_started.append((b_rays, b_heights, b_steps))

    extra_ray: list[npt.NDArray[np.int32]] = []
    extra_z: list[npt.NDArray[np.float32]] = []
    extra_step: list[npt.NDArray[np.int32]] = []
    extra_walk: list[npt.NDArray[np.uint8]] = []
    k_ray, k_step, k_face, k_z, k_inner = k_hits
    _resolve_sparse_openings_cuts(
        triangles,
        requests=[(box, z_span) for box in batch.boxes],
        origins=batch.origins,
        nx_list=batch.nx_list,
        ny_list=batch.ny_list,
        ray_offsets=batch.ray_offsets,
        cells_pad=cells_pad,
        cell=batch.cell,
        need_mask=need_mask,
        per_box_started=per_box_started,
        n_vert=n_kept,
        v_ray=k_ray,
        v_step=k_step,
        v_face=k_face,
        v_z=k_z,
        v_inner=k_inner,
        uw_n=batch.n_uw,
        uw_arrays=(batch.uw_ray, batch.uw_low, batch.uw_high, batch.uw_tri, batch.uw_box),
        extra_ray=extra_ray,
        extra_z=extra_z,
        extra_step=extra_step,
        extra_walk=extra_walk,
        interpret=interpret,
        ray_keep_mask=ray_keep_mask_np,
    )
    if extra_ray:
        with JAX_DEVICE_LOCK:
            face_cursor, ex_part = _upload_extra_stretch_hits(
                extra_ray, extra_z, extra_step, face_cursor, interpret=interpret
            )
        if ex_part is not None:
            hit_parts.append(ex_part)
    return face_cursor


def _partition_uncovered_stretches(
    offsets: Sequence[int],
    z_lo: float,
    raw: tuple[npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any], npt.NDArray[Any]],
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Convert compact D2H uncovered stretches into exact float64 per-box `(local_rays, top, low)` tuples."""
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    out: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]] = [
        (empty_i, empty_f, empty_f) for _ in offsets
    ]
    r_raw, h_raw, l_raw, b_raw = raw
    u_ray = np.asarray(r_raw, dtype=np.int64)
    u_top = np.round(np.asarray(h_raw, dtype=np.float64), _HEIGHT_DIGITS)
    u_low_raw = np.round(np.asarray(l_raw, dtype=np.float64), _HEIGHT_DIGITS)
    u_low = np.where(np.asarray(b_raw, dtype=np.uint8) != 0, z_lo, u_low_raw)

    ends = np.searchsorted(u_ray, [*offsets[1:], _SENTINEL_RAY], side="left")
    starts = np.concatenate([[0], ends[:-1]])
    for b_idx, off in enumerate(offsets):
        lo_k, hi_k = int(starts[b_idx]), int(ends[b_idx])
        if lo_k >= hi_k:
            continue
        top_b, low_b = u_top[lo_k:hi_k], u_low[lo_k:hi_k]
        pos = top_b > low_b
        if pos.any():
            out[b_idx] = (u_ray[lo_k:hi_k][pos] - off, top_b[pos], low_b[pos])
    return out


def _run_vram_stretch_and_filter(
    hit_parts: Sequence[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]],
    *,
    z_span: tuple[float, float],
    cells_pad: int,
    ray_offsets: Sequence[int],
    global_col_of_ray_d: jax.Array,
    real_gcol_d: jax.Array,
    real_lo_up_d: jax.Array,
    real_hi_dn_d: jax.Array,
    check_windows: Sequence[tuple[float, float]] | None,
    to_the_bottom: bool,
    interpret: bool,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]]:
    """Concatenate VRAM hit parts, compute stretches, filter conservatively in VRAM, and slice-readback."""
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    empty_res: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]] = [
        (empty_i, empty_f, empty_f) for _ in ray_offsets
    ]
    z_lo, z_hi = float(z_span[0]), float(z_span[1])
    with JAX_DEVICE_LOCK:
        n_total, all_r, all_q, all_s, all_f, all_z, all_in = _concat_vram_stretch_hits(hit_parts, interpret=interpret)
        if n_total == 0:
            return empty_res
        n_st_d, st_ray, st_high, st_low, st_is_bot = _sort_and_stretches_vram_gpu(
            all_r, all_q, all_s, all_f, all_in, all_z, np.float32(z_lo)
        )
        n_pad = int(st_ray.shape[0])
        valid_mask = jnp.arange(n_pad, dtype=jnp.int32) < n_st_d
        if to_the_bottom:
            active_mask = _grounded_stretches_mask_gpu(st_ray, st_high, st_low, n_st_d, np.float32(z_lo))
            uncov = _uncovered_mask_for_window_gpu(
                st_ray,
                st_high,
                st_low,
                active_mask,
                global_col_of_ray_d,
                real_gcol_d,
                real_lo_up_d,
                real_hi_dn_d,
                np.float32(z_lo),
                np.float32(z_hi),
                clip_window=False,
            )
            keep_mask = _expand_suspect_ray_mask_gpu(st_ray, uncov, valid_mask, cells_pad=cells_pad)
        else:
            windows_to_check = check_windows if check_windows else (z_span,)
            keep_mask = jnp.zeros((n_pad,), dtype=jnp.bool_)
            for w_lo, w_hi in windows_to_check:
                keep_mask = keep_mask | _uncovered_mask_for_window_gpu(
                    st_ray,
                    st_high,
                    st_low,
                    valid_mask,
                    global_col_of_ray_d,
                    real_gcol_d,
                    real_lo_up_d,
                    real_hi_dn_d,
                    np.float32(w_lo),
                    np.float32(w_hi),
                    clip_window=True,
                )
        n_keep_d, out_ray_d, out_high_d, out_low_d, out_bot_d = _compact_stretches_by_mask_gpu(
            st_ray, st_high, st_low, st_is_bot, keep_mask
        )
        n_keep = int(n_keep_d)
        if n_keep == 0:
            return empty_res
        raw_out = _device_get_prefix((out_ray_d, out_high_d, out_low_d, out_bot_d), n_keep)
    return _partition_uncovered_stretches(ray_offsets, z_lo, (raw_out[0], raw_out[1], raw_out[2], raw_out[3]))


def tile_batch_uncovered_stretches_gpu(
    batch: GpuTileBatch,
    *,
    z_span: tuple[float, float],
    ray_keep_mask_np: npt.NDArray[np.bool_],
    ray_keep_u8_d: jax.Array,
    global_col_of_ray_d: jax.Array,
    real_gcol_d: jax.Array,
    real_lo_up_d: jax.Array,
    real_hi_dn_d: jax.Array,
    inside_per_box: Sequence[tuple[npt.NDArray[np.int64], ...] | None] | None,
    check_windows: Sequence[tuple[float, float]] | None = None,
    to_the_bottom: bool = False,
    interpret: bool | None = None,
) -> list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None:
    """Run window filtering, inside-starts, stretches, and conservative coverage filtering in VRAM.

    Returns per-box `(local_rays, top_f64, low_f64)` containing ONLY stretches that could fail `_more_than`
    (or all valid stretches on suspect rays when `to_the_bottom=True`). Returns ``None`` if face IDs overflow int32.
    """
    interp = _default_interpret() if interpret is None else interpret
    n_boxes = len(batch.boxes)
    empty_i, empty_f = np.zeros(0, np.int64), np.zeros(0, np.float64)
    empty_res: list[tuple[npt.NDArray[np.int64], npt.NDArray[np.float64], npt.NDArray[np.float64]]] = [
        (empty_i, empty_f, empty_f) for _ in range(n_boxes)
    ]
    if n_boxes == 0 or not ray_keep_mask_np.any():
        return empty_res

    z_lo, z_hi = float(z_span[0]), float(z_span[1])
    cells_pad = int(ray_keep_u8_d.shape[0])
    nw_ids, _, nw_lo, nw_hi = _non_wall_index(batch.triangles)
    face_cursor = len(nw_ids)
    tri_keep = (
        ((nw_hi[:, 2] >= z_lo) & (nw_lo[:, 2] <= z_hi)).astype(np.uint8) if len(nw_ids) > 0 else np.zeros(0, np.uint8)
    )

    with JAX_DEVICE_LOCK:
        if batch.n_vert > 0 and len(nw_ids) > 0 and tri_keep.any():
            nw_pad = _select_1d_cap(max(len(nw_ids), 1), _MESH_PAD_LADDER, small=256 if interp else None)
            tri_keep_d = jax.device_put(_pad_1d(tri_keep, nw_pad, 0))
            n_kept_d, entered_d, k_ray, k_q, k_step, k_face, k_z, k_inner = _filter_tile_hits_for_window_gpu(
                batch.v_ray,
                batch.v_q,
                batch.v_step,
                batch.v_face,
                batch.v_z,
                batch.v_inner,
                np.int32(batch.n_vert),
                tri_keep_d,
                ray_keep_u8_d,
                np.float32(z_hi),
            )
            n_kept = int(n_kept_d)
        else:
            n_kept = 0
            entered_d = jnp.zeros((cells_pad,), dtype=jnp.int32)
            k_ray = k_q = k_step = k_face = batch.v_ray
            k_z, k_inner = batch.v_z, batch.v_inner

    hit_parts: list[tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]] = []
    if n_kept > 0:
        hit_parts.append((n_kept, (k_ray, k_q, k_step, k_face, k_z, k_inner)))

    face_cursor, cand_masks_per_k = _emit_window_inside_starts_vram(
        batch,
        z_hi=z_hi,
        cells_pad=cells_pad,
        ray_keep_mask_np=ray_keep_mask_np,
        entered_d=entered_d,
        inside_per_box=inside_per_box,
        face_cursor=face_cursor,
        hit_parts=hit_parts,
        interpret=interp,
    )
    face_cursor = _emit_window_openings_cuts_vram(
        batch,
        z_span=z_span,
        cells_pad=cells_pad,
        ray_keep_mask_np=ray_keep_mask_np,
        entered_d=entered_d,
        cand_masks_per_k=cand_masks_per_k,
        n_kept=n_kept,
        k_hits=(k_ray, k_step, k_face, k_z, k_inner),
        face_cursor=face_cursor,
        hit_parts=hit_parts,
        interpret=interp,
    )

    if batch.n_uw > 0:
        uw_out_cap = _select_stretch_cap(max(2 * batch.n_uw, 1), interpret=interp)
        with JAX_DEVICE_LOCK:
            n_uw_hits_d, wr, wq, wst, wfc, wz, win = _upright_wall_hits_masked_gpu(
                batch.uw_ray,
                batch.uw_low,
                batch.uw_high,
                np.int32(batch.n_uw),
                ray_keep_u8_d,
                np.float32(z_lo),
                np.float32(z_hi),
                np.int32(face_cursor),
                out_cap=uw_out_cap,
            )
            n_uw_hits = int(n_uw_hits_d)
        if n_uw_hits > 0:
            hit_parts.append((n_uw_hits, (wr, wq, wst, wfc, wz, win)))
            face_cursor += n_uw_hits

    if face_cursor > _INT32_LIMIT:
        return None
    if not hit_parts:
        return empty_res
    return _run_vram_stretch_and_filter(
        hit_parts,
        z_span=z_span,
        cells_pad=cells_pad,
        ray_offsets=batch.ray_offsets,
        global_col_of_ray_d=global_col_of_ray_d,
        real_gcol_d=real_gcol_d,
        real_lo_up_d=real_lo_up_d,
        real_hi_dn_d=real_hi_dn_d,
        check_windows=check_windows,
        to_the_bottom=to_the_bottom,
        interpret=interp,
    )


__all__ = [
    "GpuFieldBatch",
    "GpuTileBatch",
    "build_gpu_field_batch",
    "build_gpu_tile_batch",
    "derive_sight_gpu_tile_batch",
    "get_gpu_all_sheets",
    "get_gpu_non_wall_mesh",
    "get_gpu_upright_faces",
    "get_gpu_upright_sheets",
    "materialize_gpu_field_batch",
    "sheet_columns_batch_gpu",
    "shell_field_hits_from_gpu_batch",
    "thin_walls_batch_gpu",
    "thin_walls_batch_gpu_vram",
    "tile_batch_uncovered_stretches_gpu",
    "tile_hits_many_gpu",
    "upright_walls_batch_gpu",
    "upright_walls_batch_gpu_vram",
    "vertical_hits_batch_gpu_vram",
]
