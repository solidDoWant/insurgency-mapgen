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
import weakref
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.experimental import pallas as pl

from mapgen.geometry.collision import (
    _INSIDE_DIRECTIONS,
    _MOST_TOUCHING,
    _TOUCHING,
    OPENING_CELL,
    CollisionMesh,
    Openings,
)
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
    _faces,
    _grid,
    _may_widen,
    _non_wall_index,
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
    _next_pow4,
    _pad_1d,
    _select_coupled_caps,
    _select_thin_cap,
)
from mapgen.sim.gpu_raytrace import (
    JAX_DEVICE_LOCK,
    _pallas_triton_available,
    patch_inside_faces_gpu,
    select_border_cap,
)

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
# Box chunk size for GPU filtering (only 1 for single-box calls or 16 for batched calls).
_GPU_BOX_CHUNK: Final[int] = 16
# Maximum cuts per thin-wall expansion chunk to keep VRAM bounded (<= 1M elements per launch).
_MAX_GPU_THIN_CUTS: Final[int] = 1 << 20
# Maximum sheet-cell pairs per upright-wall expansion chunk (<= 1M elements per launch).
_MAX_GPU_SHEET_PAIRS: Final[int] = 1 << 20
# Conservative barycentric tolerance in float32 (shared-edge double hits are deduplicated by `_repeats`).
_VRAM_BARY_EPS: Final[float] = 1e-6
_VRAM_THIN_EPS: Final[float] = 1e-5
# Binary search iterations for thin-wall cut pairing (handles up to 2^16 = 65536 cuts per grid row).
_THIN_BSEARCH_STEPS: Final[int] = 16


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
class _GpuOpenings:
    """Static once-per-(Openings, clip) sorted opening intervals resident in GPU VRAM."""

    count: int
    n_pad: int
    key_cx: jax.Array  # int32[n_pad], padded with _INT32_LIMIT
    key_cy: jax.Array  # int32[n_pad], padded with _INT32_LIMIT
    low: jax.Array  # float32[n_pad]
    high: jax.Array  # float32[n_pad]
    mask_lo: jax.Array  # uint32[n_pad] (bits 0..31)
    mask_hi: jax.Array  # uint32[n_pad] (bits 32..63)


_OPENINGS_GPU_CACHE: dict[int, tuple[weakref.ref[Openings], dict[tuple[bool, bool], _GpuOpenings]]] = {}


def _evict_openings_gpu_cache(op_id: int, op_ref: weakref.ref[Openings]) -> None:
    """Remove cached VRAM opening arrays when the owning `Openings` instance is garbage-collected."""
    with JAX_DEVICE_LOCK:
        entry = _OPENINGS_GPU_CACHE.get(op_id)
        if entry is not None and entry[0] is op_ref:
            _OPENINGS_GPU_CACHE.pop(op_id, None)


def _store_gpu_openings(openings: Openings, cache_key: tuple[bool, bool], res: _GpuOpenings) -> _GpuOpenings:
    """Insert `res` into `_OPENINGS_GPU_CACHE` under `JAX_DEVICE_LOCK`, returning any existing entry."""
    op_id = id(openings)
    entry = _OPENINGS_GPU_CACHE.get(op_id)
    if entry is not None and entry[0]() is openings:
        existing = entry[1].get(cache_key)
        if existing is not None:
            return existing
        entry[1][cache_key] = res
        return res
    op_ref = weakref.ref(openings)
    _OPENINGS_GPU_CACHE[op_id] = (op_ref, {cache_key: res})
    weakref.finalize(openings, _evict_openings_gpu_cache, op_id, op_ref)
    return res


def get_gpu_openings(openings: Openings, *, clip: bool, interpret: bool = False) -> _GpuOpenings:
    """Get or upload sorted `(clip)` opening intervals once per `Openings` instance in GPU VRAM."""
    cache_key = (bool(clip), interpret)
    op_id = id(openings)
    with JAX_DEVICE_LOCK:
        entry = _OPENINGS_GPU_CACHE.get(op_id)
        if entry is not None and entry[0]() is openings and cache_key in entry[1]:
            return entry[1][cache_key]

    rows, keys = openings._rows[bool(clip)]
    count = len(rows)
    n_pad = _select_1d_cap(max(count, 1), _MESH_PAD_LADDER, small=256 if interpret else None)
    if count == 0:
        sent_i = np.full(n_pad, _INT32_LIMIT, dtype=np.int32)
        zero_f = np.zeros(n_pad, dtype=np.float32)
        zero_u = np.zeros(n_pad, dtype=np.uint32)
        with JAX_DEVICE_LOCK:
            si_d, zf_d, zu_d = jax.device_put((sent_i, zero_f, zero_u))
            return _store_gpu_openings(openings, cache_key, _GpuOpenings(0, n_pad, si_d, si_d, zf_d, zf_d, zu_d, zu_d))

    kcy = keys.astype(np.int32)
    kcx = ((keys - kcy.astype(np.int64)) >> 32).astype(np.int32)
    mask_u64 = openings.mask[rows]
    mask_lo = (mask_u64 & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    mask_hi = (mask_u64 >> np.uint64(32)).astype(np.uint32)
    host_arrays = (
        _pad_1d(kcx, n_pad, _INT32_LIMIT),
        _pad_1d(kcy, n_pad, _INT32_LIMIT),
        _pad_1d(openings.low[rows].astype(np.float32, copy=False), n_pad, 0.0),
        _pad_1d(openings.high[rows].astype(np.float32, copy=False), n_pad, 0.0),
        _pad_1d(mask_lo, n_pad, 0),
        _pad_1d(mask_hi, n_pad, 0),
    )
    with JAX_DEVICE_LOCK:
        dev = jax.device_put(host_arrays)
        return _store_gpu_openings(openings, cache_key, _GpuOpenings(count, n_pad, *dev))


def _get_gpu_own_u8(triangles: MeshTriangles, *, interpret: bool = False) -> jax.Array | None:
    """Get or upload `triangles.own` (`uint8[m_pad]`) once per `MeshTriangles`, or None if `own` is None."""
    if triangles.own is None:
        return None
    key = ("own_u8", interpret)
    with JAX_DEVICE_LOCK:
        cached: jax.Array | None = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
    count = len(triangles.own)
    m_pad = _select_1d_cap(max(count, 1), _MESH_PAD_LADDER, small=256 if interpret else None)
    host = _pad_1d(triangles.own.astype(np.uint8), m_pad, 0)
    with JAX_DEVICE_LOCK:
        cached = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
        dev = jax.device_put(host)
        triangles._gpu_cache[key] = dev
    return dev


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
    c_q = jnp.rint(jnp.float32(-(10**_TIE)) * c_z).astype(jnp.int32)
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
    scale = jnp.float32(-(10**_TIE))
    q_top = jnp.rint(scale * z_top).astype(jnp.int32)
    q_bot = jnp.rint(scale * z_bot).astype(jnp.int32)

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


@functools.partial(jax.jit, static_argnames=("cells_pad",))
def _cell_tops_gpu(box_end: jax.Array, box_z_hi: jax.Array, *, cells_pad: int) -> jax.Array:
    """Broadcast per-box `z_span[1]` to each flat cell index directly in VRAM."""
    c = jnp.arange(cells_pad, dtype=jnp.int32)
    b = jnp.minimum(jnp.searchsorted(box_end, c, side="right"), jnp.int32(box_end.shape[0] - 1))
    return box_z_hi[b]


@functools.partial(jax.jit, static_argnames=("has_own",))
def _inside_start_mask_gpu(
    faces_d: jax.Array,
    entered_d: jax.Array,
    own_u8_d: jax.Array,
    total_cells: jax.Array,
    k_val: jax.Array,
    *,
    has_own: bool,
) -> tuple[jax.Array, jax.Array]:
    """Compute boolean mask and count of cells starting inside solid layer `k_val`."""
    c = jnp.arange(faces_d.shape[0], dtype=jnp.int32)
    valid = c < total_cells
    if has_own:
        safe_f = jnp.clip(faces_d, jnp.int32(0), jnp.int32(own_u8_d.shape[0] - 1))
        of_field = (faces_d >= jnp.int32(0)) & (own_u8_d[safe_f] != jnp.uint8(0))
    else:
        of_field = faces_d >= jnp.int32(0)
    mask = valid & of_field & (entered_d <= k_val)
    return mask, jnp.sum(mask.astype(jnp.int32), dtype=jnp.int32)


@functools.partial(jax.jit, static_argnames=("f_cap",))
def _compact_full_rays_gpu(mask0: jax.Array, *, f_cap: int) -> jax.Array:
    """Compact `mask0` cell indices into a ladder-padded `int32[f_cap]` array padded with -1."""
    c = jnp.arange(mask0.shape[0], dtype=jnp.int32)
    pos = jnp.cumsum(mask0.astype(jnp.int32)) - jnp.int32(1)
    dst = jnp.where(mask0, pos, jnp.int32(f_cap))
    return jnp.full((f_cap,), jnp.int32(-1), dtype=jnp.int32).at[dst].set(c, mode="drop")


@functools.partial(jax.jit, static_argnames=("s_cap", "has_clip"))
def _compact_inside_starts_gpu(
    mask0: jax.Array,
    mask1: jax.Array,
    tops_d: jax.Array,
    n0: jax.Array,
    face_cursor: jax.Array,
    *,
    s_cap: int,
    has_clip: bool,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact inside-start hits (`k=0` and optional `k=1`) directly into a ladder-padded VRAM hit tuple."""
    c = jnp.arange(mask0.shape[0], dtype=jnp.int32)
    oob = jnp.int32(s_cap)
    scale = jnp.float32(-(10**_TIE))

    pos0 = jnp.cumsum(mask0.astype(jnp.int32)) - jnp.int32(1)
    dst0 = jnp.where(mask0, pos0, oob)
    z0 = tops_d + jnp.float32(4.0 * _WALL_EDGE)
    q0 = jnp.rint(scale * z0).astype(jnp.int32)

    s_ray = jnp.full((s_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst0].set(c, mode="drop")
    s_q = jnp.zeros((s_cap,), dtype=jnp.int32).at[dst0].set(q0, mode="drop")
    s_step = jnp.zeros((s_cap,), dtype=jnp.int32).at[dst0].set(jnp.int32(1), mode="drop")
    s_face = jnp.zeros((s_cap,), dtype=jnp.int32).at[dst0].set(face_cursor + pos0, mode="drop")
    s_z = jnp.zeros((s_cap,), dtype=jnp.float32).at[dst0].set(z0, mode="drop")
    s_walk = jnp.zeros((s_cap,), dtype=jnp.uint8)
    s_inner = jnp.zeros((s_cap,), dtype=jnp.uint8).at[dst0].set(jnp.uint8(1), mode="drop")

    if has_clip:
        pos1 = jnp.cumsum(mask1.astype(jnp.int32)) - jnp.int32(1)
        dst1 = jnp.where(mask1, n0 + pos1, oob)
        z1 = tops_d + jnp.float32(2.0 * _WALL_EDGE)
        q1 = jnp.rint(scale * z1).astype(jnp.int32)
        s_ray = s_ray.at[dst1].set(c, mode="drop")
        s_q = s_q.at[dst1].set(q1, mode="drop")
        s_step = s_step.at[dst1].set(jnp.int32(1), mode="drop")
        s_face = s_face.at[dst1].set(face_cursor + n0 + pos1, mode="drop")
        s_z = s_z.at[dst1].set(z1, mode="drop")
        s_inner = s_inner.at[dst1].set(jnp.uint8(1), mode="drop")

    return s_ray, s_q, s_step, s_face, s_z, s_walk, s_inner


def _lex_searchsorted(k0: jax.Array, k1: jax.Array, q0: jax.Array, q1: jax.Array, *, right: bool) -> jax.Array:
    """Binary search on sorted `(k0, k1)` pairs for `(q0, q1)` (`side='right'` if `right` else `'left'`)."""
    n = int(k0.shape[0])
    n_steps = max(1, (n - 1).bit_length() + 1)
    lo0 = jnp.zeros(q0.shape, dtype=jnp.int32)
    hi0 = jnp.full(q0.shape, jnp.int32(n), dtype=jnp.int32)

    def body(_i: jax.Array, state: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        lo, hi = state
        mid = (lo + hi) >> jnp.int32(1)
        safe = jnp.minimum(mid, jnp.int32(n - 1))
        cmp1 = (k1[safe] <= q1) if right else (k1[safe] < q1)
        adv = (mid < jnp.int32(n)) & ((k0[safe] < q0) | ((k0[safe] == q0) & cmp1))
        return jnp.where(adv, mid + jnp.int32(1), lo), jnp.where(adv, hi, mid)

    lo_out, _ = jax.lax.fori_loop(0, n_steps, body, (lo0, hi0))
    return lo_out


def _cell_opening_coords(  # noqa: PLR0917
    rays: jax.Array,
    box_ox: jax.Array,
    box_oy: jax.Array,
    box_ny: jax.Array,
    box_start: jax.Array,
    box_end: jax.Array,
    cell_f: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compute `(cx, cy, bit, on_half)` in `Openings` coordinates for flat cell indices `rays`."""
    b = jnp.minimum(jnp.searchsorted(box_end, rays, side="right"), jnp.int32(box_end.shape[0] - 1))
    off = jnp.maximum(rays - box_start[b], jnp.int32(0))
    ny = jnp.maximum(box_ny[b], jnp.int32(1))
    ix = off // ny
    iy = off - ix * ny
    px = box_ox[b] + ix.astype(jnp.float32) * jnp.float32(cell_f)
    py = box_oy[b] + iy.astype(jnp.float32) * jnp.float32(cell_f)
    inv_op = jnp.float32(1.0 / OPENING_CELL)
    op_f = jnp.float32(OPENING_CELL)
    cx = jnp.floor(px * inv_op).astype(jnp.int32)
    cy = jnp.floor(py * inv_op).astype(jnp.int32)
    in_x = px - cx.astype(jnp.float32) * op_f - jnp.float32(0.5)
    in_y = py - cy.astype(jnp.float32) * op_f - jnp.float32(0.5)
    on_half = (in_x == jnp.round(in_x)) & (in_y == jnp.round(in_y))
    bit = jnp.clip(
        jnp.round(in_x).astype(jnp.int32) * jnp.int32(OPENING_CELL) + jnp.round(in_y).astype(jnp.int32),
        jnp.int32(0),
        jnp.int32(63),
    )
    return cx, cy, bit, on_half


@functools.partial(jax.jit, static_argnames=("cells_pad", "cell_f"))
def _open_mask_gpu(  # noqa: PLR0917
    box_ox: jax.Array,
    box_oy: jax.Array,
    box_ny: jax.Array,
    box_start: jax.Array,
    box_end: jax.Array,
    op_cx: jax.Array,
    op_cy: jax.Array,
    total_cells: jax.Array,
    *,
    cells_pad: int,
    cell_f: float,
) -> jax.Array:
    """Mark flat cells `0..cells_pad-1` that lie on half-unit columns inside `_GpuOpenings`."""
    c = jnp.arange(cells_pad, dtype=jnp.int32)
    cx, cy, _, on_half = _cell_opening_coords(c, box_ox, box_oy, box_ny, box_start, box_end, cell_f)
    first = _lex_searchsorted(op_cx, op_cy, cx, cy, right=False)
    safe = jnp.minimum(first, jnp.int32(op_cx.shape[0] - 1))
    hit = (first < jnp.int32(op_cx.shape[0])) & (op_cx[safe] == cx) & (op_cy[safe] == cy)
    return (c < total_cells) & on_half & hit


@jax.jit
def _count_hits_on_mask_gpu(ray: jax.Array, n_valid: jax.Array, mask_d: jax.Array) -> jax.Array:
    """Count hits in `ray[:n_valid]` whose cell is flagged in `mask_d`."""
    idx = jnp.arange(ray.shape[0], dtype=jnp.int32)
    cells_pad = mask_d.shape[0]
    valid = (idx < n_valid) & (ray >= jnp.int32(0)) & (ray < jnp.int32(cells_pad))
    safe = jnp.where(valid, ray, jnp.int32(0))
    return jnp.sum((valid & mask_d[safe]).astype(jnp.int32), dtype=jnp.int32)


@functools.partial(jax.jit, static_argnames=("out_cap",))
def _compact_masked_into_gpu(  # noqa: PLR0917
    dst: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    src_ray: jax.Array,
    src_q: jax.Array,
    src_step: jax.Array,
    src_face: jax.Array,
    src_z: jax.Array,
    src_inner: jax.Array,
    n_src: jax.Array,
    mask_d: jax.Array,
    dst_offset: jax.Array,
    *,
    out_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact hits from `src[:n_src]` flagged in `mask_d` into `dst` starting at `dst_offset`."""
    idx = jnp.arange(src_ray.shape[0], dtype=jnp.int32)
    cells_pad = mask_d.shape[0]
    valid = (idx < n_src) & (src_ray >= jnp.int32(0)) & (src_ray < jnp.int32(cells_pad))
    safe = jnp.where(valid, src_ray, jnp.int32(0))
    keep = valid & mask_d[safe]
    pos = jnp.cumsum(keep.astype(jnp.int32)) - jnp.int32(1)
    target = jnp.where(keep, dst_offset + pos, jnp.int32(out_cap))
    d_ray, d_q, d_step, d_face, d_z, d_inner = dst
    return (
        d_ray.at[target].set(src_ray, mode="drop"),
        d_q.at[target].set(src_q, mode="drop"),
        d_step.at[target].set(src_step, mode="drop"),
        d_face.at[target].set(src_face, mode="drop"),
        d_z.at[target].set(src_z, mode="drop"),
        d_inner.at[target].set(src_inner, mode="drop"),
    )


def _depths_scan_vram(  # noqa: PLR0917
    d_ray: jax.Array,
    d_q: jax.Array,
    d_step: jax.Array,
    d_face: jax.Array,
    d_z: jax.Array,
    d_inner_u8: jax.Array,
    d_start: jax.Array | None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Sort VRAM hits by `(ray, q, step, face)` and compute `(s_ray, s_z, depth, extra, is_first, seg_id)`."""
    if d_start is None:
        s_ray, s_q, s_step, _s_face, s_z, s_inner_u8 = jax.lax.sort(
            (d_ray, d_q, d_step, d_face, d_z, d_inner_u8), num_keys=4
        )
        s_start = jnp.zeros_like(s_ray)
    else:
        s_ray, s_q, s_step, _s_face, s_z, s_inner_u8, s_start = jax.lax.sort(
            (d_ray, d_q, d_step, d_face, d_z, d_inner_u8, d_start), num_keys=4
        )

    same_ray = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_ray[1:] == s_ray[:-1]])
    s_inner = s_inner_u8 != jnp.uint8(0)
    prev_q = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_q[:-1]])
    prev_s = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), s_step[:-1]])
    prev_inner = jnp.concatenate([jnp.zeros((1,), dtype=jnp.bool_), s_inner[:-1]])
    is_repeat = same_ray & (s_q == prev_q) & (s_step == prev_s) & (s_step != jnp.int32(0)) & (~(s_inner | prev_inner))
    eff_step = jnp.where(is_repeat, jnp.int32(0), s_step)

    is_first = ~same_ray
    seg_id = jnp.cumsum(is_first.astype(jnp.int32)) - jnp.int32(1)
    step_init = jnp.where(is_first, eff_step + s_start, eff_step)

    def seg_add(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], a[1] + b[1], b[1])

    def seg_min(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], jnp.minimum(a[1], b[1]), b[1])

    _, total = jax.lax.associative_scan(seg_add, (seg_id, step_init))
    _, lowest = jax.lax.associative_scan(seg_min, (seg_id, jnp.minimum(total, jnp.int32(0))))
    depth = total - lowest
    before = jnp.where(is_first, s_start, jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), depth[:-1]]))
    extra = depth - before - eff_step
    return s_ray, s_z, depth, extra, is_first, seg_id


@functools.partial(jax.jit, static_argnames=("cell_f",))
def _open_undersides_depths_and_counts_gpu(  # noqa: PLR0917
    d_ray: jax.Array,
    d_q: jax.Array,
    d_step: jax.Array,
    d_face: jax.Array,
    d_z: jax.Array,
    d_inner_u8: jax.Array,
    box_ox: jax.Array,
    box_oy: jax.Array,
    box_ny: jax.Array,
    box_start: jax.Array,
    box_end: jax.Array,
    op_cx: jax.Array,
    op_cy: jax.Array,
    *,
    cell_f: float,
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
    """Run VRAM `_depths` on opening-cell hits and count matching `(stretch, opening_row)` pairs."""
    s_ray, s_z, depth, _, is_first, seg_id = _depths_scan_vram(d_ray, d_q, d_step, d_face, d_z, d_inner_u8, None)
    valid = s_ray < jnp.int32(_SENTINEL_RAY)
    same_next = jnp.concatenate([s_ray[1:] == s_ray[:-1], jnp.zeros((1,), dtype=jnp.bool_)])
    next_z = jnp.concatenate([s_z[1:], jnp.full((1,), jnp.float32(-jnp.inf), dtype=jnp.float32)])
    below = jnp.where(same_next, next_z, jnp.float32(-jnp.inf))
    is_solid = valid & (depth > jnp.int32(0)) & ((s_z - below) > jnp.float32(_SAME))

    safe_ray = jnp.where(is_solid, s_ray, jnp.int32(0))
    cx, cy, bit, on_half = _cell_opening_coords(safe_ray, box_ox, box_oy, box_ny, box_start, box_end, cell_f)
    first = _lex_searchsorted(op_cx, op_cy, cx, cy, right=False)
    last = _lex_searchsorted(op_cx, op_cy, cx, cy, right=True)
    cnt = jnp.where(is_solid & on_half, jnp.maximum(last - first, jnp.int32(0)), jnp.int32(0))
    ends = jnp.cumsum(cnt)
    starts = ends - cnt
    n_pairs = ends[-1]
    return n_pairs, s_ray, s_z, below, depth, is_first, seg_id, is_solid, bit, first, starts, ends


@functools.partial(jax.jit, static_argnames=("p_cap",))
def _open_undersides_eval_pairs_gpu(  # noqa: PLR0917
    n_pairs: jax.Array,
    s_z: jax.Array,
    below: jax.Array,
    is_first: jax.Array,
    seg_id: jax.Array,
    is_solid: jax.Array,
    bit: jax.Array,
    first: jax.Array,
    starts: jax.Array,
    ends: jax.Array,
    op_low: jax.Array,
    op_high: jax.Array,
    op_mask_lo: jax.Array,
    op_mask_hi: jax.Array,
    *,
    p_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Expand `(stretch, opening_row)` pairs in VRAM, test 64-bit masks, and identify `open_`, `again`, `after`."""
    d_cap = int(s_z.shape[0])
    op_pad = int(op_low.shape[0])
    p = jnp.arange(p_cap, dtype=jnp.int32)
    p_valid = p < n_pairs
    st_idx = jnp.minimum(jnp.searchsorted(ends, p, side="right"), jnp.int32(d_cap - 1))
    row = jnp.clip(first[st_idx] + (p - starts[st_idx]), jnp.int32(0), jnp.int32(op_pad - 1))

    b_val = bit[st_idx]
    word = jnp.where(b_val < jnp.int32(32), op_mask_lo[row], op_mask_hi[row])
    shift = (b_val & jnp.int32(31)).astype(jnp.uint32)
    here = p_valid & (((word >> shift) & jnp.uint32(1)) != jnp.uint32(0))

    o_low = op_low[row]
    o_high = op_high[row]
    st_z = s_z[st_idx]
    st_below = below[st_idx]
    top = jnp.minimum(o_high, st_z - jnp.float32(_WALL_EDGE))
    open_ = here & ((top - jnp.maximum(o_low, st_below)) > jnp.float32(_SAME))
    again = open_ & (o_low > (st_below + jnp.float32(_SAME)))

    oob_d = jnp.int32(d_cap)
    to_end = jnp.zeros((d_cap,), dtype=jnp.bool_).at[jnp.where(open_ & (~again), st_idx, oob_d)].set(True, mode="drop")
    from_top = (
        jnp.zeros((d_cap,), dtype=jnp.bool_)
        .at[jnp.where(open_ & (top >= (st_z - jnp.float32(_SAME))), st_idx, oob_d)]
        .set(True, mode="drop")
    )

    prev_to_end = jnp.where(
        is_first, jnp.int32(0), jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), to_end[:-1].astype(jnp.int32)])
    )

    def seg_add(a: tuple[jax.Array, jax.Array], b: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
        return b[0], jnp.where(a[0] == b[0], a[1] + b[1], b[1])

    _, ended = jax.lax.associative_scan(seg_add, (seg_id, prev_to_end))
    after = is_solid & (ended > jnp.int32(0)) & (~from_top)

    n_open = jnp.sum(open_.astype(jnp.int32), dtype=jnp.int32)
    n_again = jnp.sum(again.astype(jnp.int32), dtype=jnp.int32)
    n_after = jnp.sum(after.astype(jnp.int32), dtype=jnp.int32)
    return n_open, n_again, n_after, st_idx, top, o_low, open_, again, after


@functools.partial(jax.jit, static_argnames=("c_cap",))
def _compact_open_undersides_cuts_gpu(  # noqa: PLR0917
    s_ray: jax.Array,
    s_z: jax.Array,
    depth: jax.Array,
    st_idx: jax.Array,
    top: jax.Array,
    o_low: jax.Array,
    open_: jax.Array,
    again: jax.Array,
    after: jax.Array,
    n_open: jax.Array,
    n_again: jax.Array,
    n_after: jax.Array,
    face_cursor: jax.Array,
    *,
    c_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact all 4 `_open_undersides` cut groups directly into a ladder-padded VRAM hit tuple."""
    oob = jnp.int32(c_cap)
    scale = jnp.float32(-(10**_TIE))

    pos_o = jnp.cumsum(open_.astype(jnp.int32)) - jnp.int32(1)
    dst_o = jnp.where(open_, pos_o, oob)
    r_o = s_ray[st_idx]
    d_o = depth[st_idx]
    q_o = jnp.rint(scale * top).astype(jnp.int32)

    pos_g = jnp.cumsum(again.astype(jnp.int32)) - jnp.int32(1)
    off_g = n_open
    dst_g = jnp.where(again, off_g + pos_g, oob)
    q_g = jnp.rint(scale * o_low).astype(jnp.int32)

    pos_a = jnp.cumsum(after.astype(jnp.int32)) - jnp.int32(1)
    off_a1 = n_open + n_again
    off_a2 = off_a1 + n_after
    dst_a1 = jnp.where(after, off_a1 + pos_a, oob)
    dst_a2 = jnp.where(after, off_a2 + pos_a, oob)
    z_a1 = s_z - jnp.float32(_WALL_EDGE)
    z_a2 = s_z - jnp.float32(2.0 * _WALL_EDGE)
    q_a1 = jnp.rint(scale * z_a1).astype(jnp.int32)
    q_a2 = jnp.rint(scale * z_a2).astype(jnp.int32)

    c_ray = (
        jnp.full((c_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32)
        .at[dst_o]
        .set(r_o, mode="drop")
        .at[dst_g]
        .set(r_o, mode="drop")
        .at[dst_a1]
        .set(s_ray, mode="drop")
        .at[dst_a2]
        .set(s_ray, mode="drop")
    )
    c_q = (
        jnp.zeros((c_cap,), dtype=jnp.int32)
        .at[dst_o]
        .set(q_o, mode="drop")
        .at[dst_g]
        .set(q_g, mode="drop")
        .at[dst_a1]
        .set(q_a1, mode="drop")
        .at[dst_a2]
        .set(q_a2, mode="drop")
    )
    c_step = (
        jnp.zeros((c_cap,), dtype=jnp.int32)
        .at[dst_o]
        .set(-d_o, mode="drop")
        .at[dst_g]
        .set(d_o, mode="drop")
        .at[dst_a1]
        .set(-depth, mode="drop")
        .at[dst_a2]
        .set(depth, mode="drop")
    )
    c_face = (
        jnp.zeros((c_cap,), dtype=jnp.int32)
        .at[dst_o]
        .set(face_cursor + pos_o, mode="drop")
        .at[dst_g]
        .set(face_cursor + off_g + pos_g, mode="drop")
        .at[dst_a1]
        .set(face_cursor + off_a1 + pos_a, mode="drop")
        .at[dst_a2]
        .set(face_cursor + off_a2 + pos_a, mode="drop")
    )
    c_z = (
        jnp.zeros((c_cap,), dtype=jnp.float32)
        .at[dst_o]
        .set(top, mode="drop")
        .at[dst_g]
        .set(o_low, mode="drop")
        .at[dst_a1]
        .set(z_a1, mode="drop")
        .at[dst_a2]
        .set(z_a2, mode="drop")
    )
    c_walk = jnp.zeros((c_cap,), dtype=jnp.uint8)
    c_inner = (
        jnp.zeros((c_cap,), dtype=jnp.uint8)
        .at[dst_o]
        .set(jnp.uint8(1), mode="drop")
        .at[dst_g]
        .set(jnp.uint8(1), mode="drop")
        .at[dst_a1]
        .set(jnp.uint8(1), mode="drop")
        .at[dst_a2]
        .set(jnp.uint8(1), mode="drop")
    )
    return c_ray, c_q, c_step, c_face, c_z, c_walk, c_inner


@functools.partial(jax.jit, static_argnames=("cells_pad",))
def _prepare_active_upright_walls_gpu(  # noqa: PLR0917
    uw_ray: jax.Array,
    uw_low: jax.Array,
    uw_high: jax.Array,
    uw_box: jax.Array,
    n_uw: jax.Array,
    box_z_lo: jax.Array,
    box_z_hi: jax.Array,
    *,
    cells_pad: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Filter upright walls to each box's `z_span`, build `wall_mask_d`, and sort by `(ray, low)`."""
    idx = jnp.arange(uw_ray.shape[0], dtype=jnp.int32)
    safe_box = jnp.clip(uw_box, jnp.int32(0), jnp.int32(box_z_lo.shape[0] - 1))
    keep = (idx < n_uw) & (uw_high >= box_z_lo[safe_box]) & (uw_low <= box_z_hi[safe_box])
    wall_mask_d = (
        jnp.zeros((cells_pad,), dtype=jnp.bool_)
        .at[jnp.where(keep, uw_ray, jnp.int32(cells_pad))]
        .set(True, mode="drop")
    )
    s_wray, s_wlow, s_whigh = jax.lax.sort(
        (
            jnp.where(keep, uw_ray, jnp.int32(_SENTINEL_RAY)),
            jnp.where(keep, uw_low, jnp.float32(0.0)),
            jnp.where(keep, uw_high, jnp.float32(0.0)),
        ),
        num_keys=2,
    )
    return wall_mask_d, s_wray, s_wlow, s_whigh


@jax.jit
def _left_inside_eval_gpu(  # noqa: PLR0917
    l_ray: jax.Array,
    l_q: jax.Array,
    l_step: jax.Array,
    l_face: jax.Array,
    l_z: jax.Array,
    l_inner_u8: jax.Array,
    started_d: jax.Array,
    s_wray: jax.Array,
    s_wlow: jax.Array,
    s_whigh: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Run VRAM `_depths` with `started_d` and match `extra > 0` hits against sorted upright walls."""
    cells_pad = int(started_d.shape[0])
    safe_r = jnp.where(l_ray < jnp.int32(cells_pad), jnp.maximum(l_ray, jnp.int32(0)), jnp.int32(0))
    l_start = jnp.where(l_ray < jnp.int32(cells_pad), started_d[safe_r], jnp.int32(0))
    s_ray, s_z, _, extra, _, _ = _depths_scan_vram(l_ray, l_q, l_step, l_face, l_z, l_inner_u8, l_start)

    valid = s_ray < jnp.int32(_SENTINEL_RAY)
    uw_cap = int(s_wray.shape[0])
    wall = _lex_searchsorted(s_wray, s_wlow - jnp.float32(_WALL_EDGE), s_ray, s_z, right=True) - jnp.int32(1)
    safe_w = jnp.clip(wall, jnp.int32(0), jnp.int32(uw_cap - 1))
    w_hi = s_whigh[safe_w]
    scale = jnp.float32(10**_TIE)
    inside = jnp.rint(s_z * scale) < jnp.rint((w_hi + jnp.float32(_WALL_EDGE)) * scale)
    held = valid & (extra > jnp.int32(0)) & (wall >= jnp.int32(0)) & (s_wray[safe_w] == s_ray) & inside
    out_z = jnp.minimum(s_z, w_hi) + jnp.float32(_WALL_EDGE)
    n_li = jnp.sum(held.astype(jnp.int32), dtype=jnp.int32)
    return n_li, held, s_ray, out_z, extra


@functools.partial(jax.jit, static_argnames=("li_cap",))
def _compact_left_inside_cuts_gpu(
    held: jax.Array,
    s_ray: jax.Array,
    out_z: jax.Array,
    extra: jax.Array,
    face_cursor: jax.Array,
    *,
    li_cap: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Compact `_left_inside` repair hits directly into a ladder-padded VRAM hit tuple."""
    oob = jnp.int32(li_cap)
    pos = jnp.cumsum(held.astype(jnp.int32)) - jnp.int32(1)
    dst = jnp.where(held, pos, oob)
    q_val = jnp.rint(jnp.float32(-(10**_TIE)) * out_z).astype(jnp.int32)
    return (
        jnp.full((li_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32).at[dst].set(s_ray, mode="drop"),
        jnp.zeros((li_cap,), dtype=jnp.int32).at[dst].set(q_val, mode="drop"),
        jnp.zeros((li_cap,), dtype=jnp.int32).at[dst].set(extra, mode="drop"),
        jnp.zeros((li_cap,), dtype=jnp.int32).at[dst].set(face_cursor + pos, mode="drop"),
        jnp.zeros((li_cap,), dtype=jnp.float32).at[dst].set(out_z, mode="drop"),
        jnp.zeros((li_cap,), dtype=jnp.uint8),
        jnp.zeros((li_cap,), dtype=jnp.uint8).at[dst].set(jnp.uint8(1), mode="drop"),
    )


@functools.partial(jax.jit, static_argnames=("out_cap",))
def _alloc_empty_depths_buf_gpu(
    *, out_cap: int
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Allocate a ladder-padded 6-tuple buffer for VRAM `_depths` inputs."""
    return (
        jnp.full((out_cap,), jnp.int32(_SENTINEL_RAY), dtype=jnp.int32),
        jnp.zeros((out_cap,), dtype=jnp.int32),
        jnp.zeros((out_cap,), dtype=jnp.int32),
        jnp.zeros((out_cap,), dtype=jnp.int32),
        jnp.zeros((out_cap,), dtype=jnp.float32),
        jnp.zeros((out_cap,), dtype=jnp.uint8),
    )


def _pack_box_meta_gpu(
    *,
    requests: Sequence[tuple[npt.NDArray[np.float64], tuple[float, float]]],
    origins: Sequence[npt.NDArray[np.float32]],
    nx_list: Sequence[int],
    ny_list: Sequence[int],
    ray_offsets: Sequence[int],
    total_cells: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """Upload compact per-box metadata `(ox, oy, ny, start, end, z_lo, z_hi)` padded to a power-of-4 ladder."""
    b_pad = _next_pow4(max(len(requests), 1), _GPU_BOX_CHUNK)
    ox = np.array([float(o[0]) for o in origins], dtype=np.float32)
    oy = np.array([float(o[1]) for o in origins], dtype=np.float32)
    ny = np.array(ny_list, dtype=np.int32)
    starts = np.array(ray_offsets, dtype=np.int32)
    ends = np.array(
        [off + nx * n_y for off, nx, n_y in zip(ray_offsets, nx_list, ny_list, strict=True)], dtype=np.int32
    )
    z_lo = np.array([float(req[1][0]) for req in requests], dtype=np.float32)
    z_hi = np.array([float(req[1][1]) for req in requests], dtype=np.float32)
    return jax.device_put(
        (
            _pad_1d(ox, b_pad, 0.0),
            _pad_1d(oy, b_pad, 0.0),
            _pad_1d(ny, b_pad, 1),
            _pad_1d(starts, b_pad, total_cells),
            _pad_1d(ends, b_pad, total_cells),
            _pad_1d(z_lo, b_pad, 0.0),
            _pad_1d(z_hi, b_pad, 0.0),
        )
    )


def _batch_solid_faces_device(
    mesh: CollisionMesh,
    specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
    *,
    ray_offsets: Sequence[int],
    total_cells: int,
    cells_pad: int,
    clip: bool,
    interpret: bool,
) -> tuple[jax.Array, ...]:
    """Evaluate `solid_faces` keeping `faces_d` (`int32[cells_pad]`) resident in VRAM."""
    if not mesh._use_gpu_inside(total_cells):
        inside_list = _batch_solid_faces(mesh, specs, clip=clip)
        n_kinds = 2 if clip else 1
        host_kinds: list[npt.NDArray[np.int32]] = []
        for k in range(n_kinds):
            parts = [resolved[k].astype(np.int32, copy=False) for resolved in inside_list]
            flat = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int32)
            host_kinds.append(_pad_1d(flat, cells_pad, -1))
        with JAX_DEVICE_LOCK:
            return tuple(jax.device_put(arr) for arr in host_kinds)

    offsets_np = np.asarray(ray_offsets, dtype=np.int64)
    ox_s = np.array([float(s[0][0]) for s in specs], dtype=np.float64)
    oy_s = np.array([float(s[0][1]) for s in specs], dtype=np.float64)
    ny_s = np.array([s[2] for s in specs], dtype=np.int64)
    cell_s = np.array([s[3] for s in specs], dtype=np.float64)
    top_s = np.array([s[4] for s in specs], dtype=np.float64)

    out_kinds: list[jax.Array] = []
    for is_clip in (False, True) if clip else (False,):
        intersector = mesh._get_inside_gpu_intersector(clip=is_clip)
        if intersector is None:
            with JAX_DEVICE_LOCK:
                out_kinds.append(jnp.full((cells_pad,), jnp.int32(-1), dtype=jnp.int32))
            continue
        faces_d, border_idx = intersector.inside_solid_faces_grids_device(
            specs,
            _INSIDE_DIRECTIONS,
            ray_offsets=ray_offsets,
            cells_pad=cells_pad,
            touching=_TOUCHING,
            most_touching=_MOST_TOUCHING,
            interpret=interpret,
        )
        if len(border_idx) > 0:
            owners = np.searchsorted(offsets_np, border_idx, side="right") - 1
            local_i = border_idx - offsets_np[owners]
            ix, iy = np.divmod(local_i, ny_s[owners])
            pts = np.column_stack(
                [
                    ox_s[owners] + ix.astype(np.float64) * cell_s[owners],
                    oy_s[owners] + iy.astype(np.float64) * cell_s[owners],
                    top_s[owners],
                ]
            )
            exact_faces = mesh._inside_hits_cpu(pts, clip=is_clip)[1].astype(np.int32)
            p_cap = select_border_cap(len(border_idx))
            p_idx_host = _pad_1d(border_idx.astype(np.int32), p_cap, cells_pad)
            p_val_host = _pad_1d(exact_faces, p_cap, -1)
            with JAX_DEVICE_LOCK:
                p_idx_d, p_val_d = jax.device_put((p_idx_host, p_val_host))
                faces_d = patch_inside_faces_gpu(faces_d, p_idx_d, p_val_d)
        out_kinds.append(faces_d)
    return tuple(out_kinds)


type _VramHitPart = tuple[int, tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]]


def _resolve_open_undersides_vram(
    *,
    gpu_op: _GpuOpenings,
    box_meta_d: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    total_cells: int,
    cells_pad: int,
    cell_f: float,
    n_vert: int,
    v_hits: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    starts_part: _VramHitPart | None,
    face_cursor: int,
    interpret: bool,
) -> tuple[int, _VramHitPart | None]:
    """Run `_open_undersides` directly on VRAM-compacted opening-cell hits."""
    if gpu_op.count == 0:
        return face_cursor, None
    box_ox_d, box_oy_d, box_ny_d, box_start_d, box_end_d, _, _ = box_meta_d
    v_ray, v_q, v_step, v_face, v_z, v_inner = v_hits
    open_mask_d = _open_mask_gpu(
        box_ox_d,
        box_oy_d,
        box_ny_d,
        box_start_d,
        box_end_d,
        gpu_op.key_cx,
        gpu_op.key_cy,
        np.int32(total_cells),
        cells_pad=cells_pad,
        cell_f=cell_f,
    )
    n_ov_d = _count_hits_on_mask_gpu(v_ray, np.int32(n_vert), open_mask_d) if n_vert > 0 else jnp.int32(0)
    n_os_d = (
        _count_hits_on_mask_gpu(starts_part[1][0], np.int32(starts_part[0]), open_mask_d)
        if starts_part is not None
        else jnp.int32(0)
    )
    n_ov_v, n_os_v = jax.device_get((n_ov_d, n_os_d))
    n_ov, n_os = int(n_ov_v), int(n_os_v)
    n_open_in = n_ov + n_os
    if n_open_in == 0:
        return face_cursor, None

    d_cap = _select_1d_cap(n_open_in, _HITS_PAD_LADDER, small=1024 if interpret else None)
    d_buf = _alloc_empty_depths_buf_gpu(out_cap=d_cap)
    if n_ov > 0:
        d_buf = _compact_masked_into_gpu(
            d_buf, v_ray, v_q, v_step, v_face, v_z, v_inner, np.int32(n_vert), open_mask_d, np.int32(0), out_cap=d_cap
        )
    if n_os > 0 and starts_part is not None:
        n_s, s_tup = starts_part
        d_buf = _compact_masked_into_gpu(
            d_buf,
            s_tup[0],
            s_tup[1],
            s_tup[2],
            s_tup[3],
            s_tup[4],
            s_tup[6],
            np.int32(n_s),
            open_mask_d,
            np.int32(n_ov),
            out_cap=d_cap,
        )
    n_pairs_d, s_ray, s_z, below, depth, is_first, seg_id, is_solid, bit, first, starts, ends = (
        _open_undersides_depths_and_counts_gpu(
            *d_buf,
            box_ox_d,
            box_oy_d,
            box_ny_d,
            box_start_d,
            box_end_d,
            gpu_op.key_cx,
            gpu_op.key_cy,
            cell_f=cell_f,
        )
    )
    n_pairs = int(n_pairs_d)
    if n_pairs == 0:
        return face_cursor, None
    p_cap = _select_1d_cap(n_pairs, _HITS_PAD_LADDER, small=1024 if interpret else None)
    n_open_d, n_again_d, n_after_d, st_idx, top, o_low, open_, again, after = _open_undersides_eval_pairs_gpu(
        np.int32(n_pairs),
        s_z,
        below,
        is_first,
        seg_id,
        is_solid,
        bit,
        first,
        starts,
        ends,
        gpu_op.low,
        gpu_op.high,
        gpu_op.mask_lo,
        gpu_op.mask_hi,
        p_cap=p_cap,
    )
    n_o_v, n_g_v, n_a_v = jax.device_get((n_open_d, n_again_d, n_after_d))
    n_o, n_g, n_a = int(n_o_v), int(n_g_v), int(n_a_v)
    n_cuts = n_o + n_g + 2 * n_a
    if n_cuts == 0:
        return face_cursor, None
    c_cap = _select_1d_cap(n_cuts, _HITS_PAD_LADDER, small=1024 if interpret else None)
    cuts_tup = _compact_open_undersides_cuts_gpu(
        s_ray,
        s_z,
        depth,
        st_idx,
        top,
        o_low,
        open_,
        again,
        after,
        np.int32(n_o),
        np.int32(n_g),
        np.int32(n_a),
        np.int32(face_cursor),
        c_cap=c_cap,
    )
    return face_cursor + n_cuts, (n_cuts, cuts_tup)


def _resolve_left_inside_vram(
    *,
    box_z_lo_d: jax.Array,
    box_z_hi_d: jax.Array,
    cells_pad: int,
    n_vert: int,
    v_hits: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    open_cuts_part: _VramHitPart | None,
    started_d: jax.Array,
    uw_n: int,
    uw_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    face_cursor: int,
    interpret: bool,
) -> tuple[int, _VramHitPart | None]:
    """Run `_left_inside` wall-repair scan directly on VRAM-compacted hits overlapping upright sheets."""
    if uw_n <= 0:
        return face_cursor, None
    v_ray, v_q, v_step, v_face, v_z, v_inner = v_hits
    uw_ray, uw_low, uw_high, _, uw_box = uw_arrays
    wall_mask_d, s_wray, s_wlow, s_whigh = _prepare_active_upright_walls_gpu(
        uw_ray, uw_low, uw_high, uw_box, np.int32(uw_n), box_z_lo_d, box_z_hi_d, cells_pad=cells_pad
    )
    n_lv_d = _count_hits_on_mask_gpu(v_ray, np.int32(n_vert), wall_mask_d) if n_vert > 0 else jnp.int32(0)
    n_lc_d = (
        _count_hits_on_mask_gpu(open_cuts_part[1][0], np.int32(open_cuts_part[0]), wall_mask_d)
        if open_cuts_part is not None
        else jnp.int32(0)
    )
    n_lv_v, n_lc_v = jax.device_get((n_lv_d, n_lc_d))
    n_lv, n_lc = int(n_lv_v), int(n_lc_v)
    n_left_in = n_lv + n_lc
    if n_left_in == 0:
        return face_cursor, None

    l_cap = _select_1d_cap(n_left_in, _HITS_PAD_LADDER, small=1024 if interpret else None)
    l_buf = _alloc_empty_depths_buf_gpu(out_cap=l_cap)
    if n_lv > 0:
        l_buf = _compact_masked_into_gpu(
            l_buf, v_ray, v_q, v_step, v_face, v_z, v_inner, np.int32(n_vert), wall_mask_d, np.int32(0), out_cap=l_cap
        )
    if n_lc > 0 and open_cuts_part is not None:
        n_oc, oc_tup = open_cuts_part
        l_buf = _compact_masked_into_gpu(
            l_buf,
            oc_tup[0],
            oc_tup[1],
            oc_tup[2],
            oc_tup[3],
            oc_tup[4],
            oc_tup[6],
            np.int32(n_oc),
            wall_mask_d,
            np.int32(n_lv),
            out_cap=l_cap,
        )
    n_li_d, held, ls_ray, out_z, extra = _left_inside_eval_gpu(*l_buf, started_d, s_wray, s_wlow, s_whigh)
    n_li = int(n_li_d)
    if n_li == 0:
        return face_cursor, None
    li_cap = _select_1d_cap(n_li, _HITS_PAD_LADDER, small=1024 if interpret else None)
    li_tup = _compact_left_inside_cuts_gpu(held, ls_ray, out_z, extra, np.int32(face_cursor), li_cap=li_cap)
    return face_cursor + n_li, (n_li, li_tup)


def _resolve_sparse_openings_cuts(
    triangles: MeshTriangles,
    *,
    openings: Openings,
    box_meta_d: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    total_cells: int,
    cells_pad: int,
    cell: float,
    n_vert: int,
    v_hits: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    starts_part: _VramHitPart | None,
    started_d: jax.Array,
    uw_n: int,
    uw_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    face_cursor: int,
    interpret: bool,
) -> tuple[int, list[_VramHitPart]]:
    """Resolve `_open_undersides` and `_left_inside` cuts directly in VRAM with zero hit D2H/H2D ping-pong."""
    gpu_op = get_gpu_openings(openings, clip=triangles.clip, interpret=interpret)
    out_parts: list[_VramHitPart] = []
    with JAX_DEVICE_LOCK:
        face_cursor, open_cuts_part = _resolve_open_undersides_vram(
            gpu_op=gpu_op,
            box_meta_d=box_meta_d,
            total_cells=total_cells,
            cells_pad=cells_pad,
            cell_f=float(cell),
            n_vert=n_vert,
            v_hits=v_hits,
            starts_part=starts_part,
            face_cursor=face_cursor,
            interpret=interpret,
        )
        if open_cuts_part is not None:
            out_parts.append(open_cuts_part)
        face_cursor, li_part = _resolve_left_inside_vram(
            box_z_lo_d=box_meta_d[5],
            box_z_hi_d=box_meta_d[6],
            cells_pad=cells_pad,
            n_vert=n_vert,
            v_hits=v_hits,
            open_cuts_part=open_cuts_part,
            started_d=started_d,
            uw_n=uw_n,
            uw_arrays=uw_arrays,
            face_cursor=face_cursor,
            interpret=interpret,
        )
        if li_part is not None:
            out_parts.append(li_part)
    return face_cursor, out_parts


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
    v_q: jax.Array,
    v_step: jax.Array,
    v_face: jax.Array,
    v_z: jax.Array,
    v_inner: jax.Array,
    uw_n: int,
    uw_arrays: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    face_cursor: int,
    interpret: bool,
) -> tuple[int, list[_VramHitPart], int, jax.Array | None]:
    """Resolve `solid_faces` starts, `full_rays`, and sparse `openings`/`_left_inside` cuts directly in VRAM."""
    if triangles.mesh is None or total_cells <= 0:
        return face_cursor, [], 0, None

    specs = [
        (origin, nx, ny, cell, float(z_span[1]))
        for origin, nx, ny, (_, z_span) in zip(origins, nx_list, ny_list, requests, strict=True)
    ]
    cells_pad = 1024 if (interpret and total_cells <= 1024) else _next_pow4(max(total_cells, 1), _MIN_FLAT_CELLS_PAD)
    faces_kinds = _batch_solid_faces_device(
        triangles.mesh,
        specs,
        ray_offsets=ray_offsets,
        total_cells=total_cells,
        cells_pad=cells_pad,
        clip=triangles.clip,
        interpret=interpret,
    )
    own_u8_d = _get_gpu_own_u8(triangles, interpret=interpret)
    has_own = own_u8_d is not None
    extra_parts: list[_VramHitPart] = []

    with JAX_DEVICE_LOCK:
        box_meta_d = _pack_box_meta_gpu(
            requests=requests,
            origins=origins,
            nx_list=nx_list,
            ny_list=ny_list,
            ray_offsets=ray_offsets,
            total_cells=total_cells,
        )
        tops_d = _cell_tops_gpu(box_meta_d[4], box_meta_d[6], cells_pad=cells_pad)
        if n_vert > 0:
            entered_d = _count_entered_over_tops_gpu(v_ray, v_z, v_step, tops_d, np.int32(n_vert))
        else:
            entered_d = jnp.zeros((cells_pad,), dtype=jnp.int32)
        own_arg = own_u8_d if own_u8_d is not None else jnp.ones((1,), dtype=jnp.uint8)
        tc_i32 = np.int32(total_cells)
        mask0, n0_d = _inside_start_mask_gpu(faces_kinds[0], entered_d, own_arg, tc_i32, np.int32(0), has_own=has_own)
        has_clip = len(faces_kinds) > 1
        if has_clip:
            mask1, n1_d = _inside_start_mask_gpu(
                faces_kinds[1], entered_d, own_arg, tc_i32, np.int32(1), has_own=has_own
            )
            n0_v, n1_v = jax.device_get((n0_d, n1_d))
            n0, n1 = int(n0_v), int(n1_v)
            started_d = mask0.astype(jnp.int32) + mask1.astype(jnp.int32)
        else:
            mask1 = mask0
            n0 = int(n0_d)
            n1 = 0
            started_d = mask0.astype(jnp.int32)

        n_full = n0
        full_d: jax.Array | None = None
        if n_full > 0:
            f_cap = _next_pow4(n_full, 1024 if interpret else 4096)
            full_d = _compact_full_rays_gpu(mask0, f_cap=f_cap)

        n_starts = n0 + n1
        starts_part: _VramHitPart | None = None
        if n_starts > 0:
            s_cap = _select_1d_cap(n_starts, _HITS_PAD_LADDER, small=1024 if interpret else None)
            starts_tup = _compact_inside_starts_gpu(
                mask0,
                mask1,
                tops_d,
                np.int32(n0),
                np.int32(face_cursor),
                s_cap=s_cap,
                has_clip=has_clip,
            )
            face_cursor += n_starts
            starts_part = (n_starts, starts_tup)
            extra_parts.append(starts_part)

    openings = triangles.mesh.openings
    if openings is not None:
        face_cursor, open_parts = _resolve_sparse_openings_cuts(
            triangles,
            openings=openings,
            box_meta_d=box_meta_d,
            total_cells=total_cells,
            cells_pad=cells_pad,
            cell=cell,
            n_vert=n_vert,
            v_hits=(v_ray, v_q, v_step, v_face, v_z, v_inner),
            starts_part=starts_part,
            started_d=started_d,
            uw_n=uw_n,
            uw_arrays=uw_arrays,
            face_cursor=face_cursor,
            interpret=interpret,
        )
        extra_parts.extend(open_parts)

    return face_cursor, extra_parts, n_full, full_d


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
    face_cursor = get_gpu_non_wall_mesh(triangles, cell, interpret=interpret).m_pad
    face_cursor, extra_parts, n_full, full_d = _build_inside_and_openings_extra_hits(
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
        v_q=v_q,
        v_step=v_step,
        v_face=v_face,
        v_z=v_z,
        v_inner=v_inner,
        uw_n=n_uw,
        uw_arrays=uw_arrays,
        face_cursor=face_cursor,
        interpret=interpret,
    )

    with JAX_DEVICE_LOCK:
        hit_parts: list[_VramHitPart] = []
        if n_vert > 0:
            hit_parts.append((n_vert, (v_ray, v_q, v_step, v_face, v_z, v_walk, v_inner)))
        hit_parts.extend(extra_parts)
        if n_uw > 0:
            face_cursor, uw_part = _upright_wall_vram_hits(requests, n_uw, uw_arrays, face_cursor, interpret=interpret)
            if uw_part is not None:
                hit_parts.append(uw_part)
        if face_cursor > _INT32_LIMIT:
            return None
        n_total, g_ray_d, q_d, s_d, f_d, z_d, w_d, in_d = _concat_and_pad_vram_hits(
            hit_parts, total_cells, interpret=interpret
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
            r_raw, f_raw, z_raw, in_raw = jax.device_get((g_ray_d, faces_d, heights_d, inner_d))
        r_np = np.asarray(r_raw[:n_hits], dtype=np.int64)
        f_np = np.asarray(f_raw[:n_hits], dtype=np.int64)
        z_np = np.round(np.asarray(z_raw[:n_hits], dtype=np.float64), _HEIGHT_DIGITS)
        in_np = np.asarray(in_raw[:n_hits], dtype=np.bool_)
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


__all__ = [
    "GpuFieldBatch",
    "build_gpu_field_batch",
    "get_gpu_all_sheets",
    "get_gpu_non_wall_mesh",
    "get_gpu_openings",
    "get_gpu_upright_faces",
    "get_gpu_upright_sheets",
    "materialize_gpu_field_batch",
    "sheet_columns_batch_gpu",
    "shell_field_hits_from_gpu_batch",
    "thin_walls_batch_gpu",
    "thin_walls_batch_gpu_vram",
    "tile_hits_many_gpu",
    "upright_walls_batch_gpu",
    "upright_walls_batch_gpu_vram",
    "vertical_hits_batch_gpu_vram",
]
