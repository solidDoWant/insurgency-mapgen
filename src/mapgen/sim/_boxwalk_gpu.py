"""GPU-accelerated batched exact-box walking (`box_walks_many_gpu`) via JAX + Pallas-Triton.

Uploads a map's collision triangles once per `MeshTriangles` to GPU VRAM (freed automatically when
`MeshTriangles` is garbage-collected). Link-to-triangle filtering and compaction run on GPU using fixed
power-of-four ladders, and per-wave `_stand(_heights_under(...), feet)` queries across all active links
run in a single Pallas-Triton kernel with zero dynamic allocations and zero retracing.

Any link that encounters a float32 boundary tolerance or wavefront height-tie ambiguity is flagged and
re-verified with exact float64 CPU `box_walks`, guaranteeing 100% boolean parity (0 decision diffs).
"""

from __future__ import annotations

import functools
import importlib
import math
from dataclasses import dataclass
from typing import Any, Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.experimental import pallas as pl

from mapgen.sim._hullfield_build import HULL_HALF_WIDTH, STANCE_HEIGHTS, STEP_HEIGHT, MeshTriangles
from mapgen.sim._hullfield_gpu import _any_lane_triton, _next_pow4, _pad_1d, gpu_hullfield_available
from mapgen.sim.gpu_raytrace import JAX_DEVICE_LOCK, _pallas_triton_available
from mapgen.sim.hullfield import FATAL_DROP

# Box-walk geometry constants (mirrored from `mapgen.sim.boxwalk` to avoid circular imports).
_MOVE: Final[float] = 4.0
_SKIN: Final[float] = 0.03
_NEAR: Final[float] = 8.0
_DETOUR: Final[float] = 48.0
_HALF: Final[float] = HULL_HALF_WIDTH - _SKIN

# Pallas-Triton block size (queries per program).
PALLAS_BOXWALK_BLOCK: Final[int] = 128
# Fixed link-chunk size for GPU triangle AABB filtering (always 16 -> single XLA shape per m_pad).
_GPU_LINK_CHUNK: Final[int] = 16
# Static mesh padding ladder (power-of-two/four) so XLA compiles at most 6 sizes across all maps.
_MESH_PAD_LADDER: Final[tuple[int, ...]] = (4096, 16384, 65536, 262144, 524288, 1048576)
# Active (link, tri) compaction ladder (max 262k entries = 1 MiB int32 in VRAM).
_LT_PAD_LADDER: Final[tuple[int, ...]] = (16384, 65536, 262144)
# Query batch padding ladder for `_stand_many_gpu`.
_QUERY_PAD_LADDER: Final[tuple[int, ...]] = (1024, 4096, 16384, 65536)
# Maximum `_stand` step-up iterations inside the Pallas kernel before flagging CPU fallback.
_MAX_STAND_ITERS: Final[int] = 8
# Borderline tolerances that trigger exact float64 CPU verification on that link.
_XY_BORDER_EPS: Final[float] = 1e-4
_Z_BORDER_EPS: Final[float] = 1e-3
_LEVEL_BORDER_EPS: Final[float] = 1e-6
_UPRIGHT_BORDER_EPS: Final[float] = 1e-6
_DIRS: Final[tuple[tuple[int, int], ...]] = ((1, 0), (-1, 0), (0, 1), (0, -1))


def gpu_boxwalk_available() -> bool:
    """Return ``True`` when the GPU Pallas-Triton box-walk path should be used."""
    return jax.default_backend() == "gpu" and gpu_hullfield_available()


def _select_cap(count: int, ladder: tuple[int, ...], *, small: int | None = None) -> int:
    if small is not None and count <= small:
        return small
    for cap in ladder:
        if count <= cap:
            return cap
    return _next_pow4(count, ladder[-1])


def _split_f64_to_f32_pair(arr: npt.NDArray[np.float64]) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Split float64 coordinates into `(hi, lo)` float32 pairs (~48-bit precision without x64)."""
    hi = arr.astype(np.float32)
    lo = (arr - hi.astype(np.float64)).astype(np.float32)
    return hi, lo


@dataclass(frozen=True)
class _GpuBoxwalkMesh:
    """Static once-per-`MeshTriangles` triangle cache resident in GPU VRAM for `box_walks_many_gpu`."""

    count: int
    m_pad: int
    valid: jax.Array  # uint8[m_pad]
    lo_x: jax.Array  # float32[m_pad] (rounded down 1 ULP)
    lo_y: jax.Array
    lo_z: jax.Array
    hi_x: jax.Array  # float32[m_pad] (rounded up 1 ULP)
    hi_y: jax.Array
    hi_z: jax.Array
    vx_hi: jax.Array  # float32[m_pad, 3]
    vx_lo: jax.Array
    vy_hi: jax.Array
    vy_lo: jax.Array
    vz: jax.Array  # float32[m_pad, 3]
    sx: jax.Array  # float32[m_pad, 3]
    sy: jax.Array
    sz: jax.Array
    nx: jax.Array  # float32[m_pad]
    ny: jax.Array
    safe_nz: jax.Array
    upright: jax.Array  # uint8[m_pad]
    near_upright: jax.Array  # uint8[m_pad]


def build_gpu_boxwalk_mesh(
    tri: npt.NDArray[np.float64],
    lo: npt.NDArray[np.float64] | None = None,
    hi: npt.NDArray[np.float64] | None = None,
    *,
    interpret: bool = False,
) -> _GpuBoxwalkMesh:
    """Upload `tri` (N x 3 x 3 float64) into a ladder-padded `_GpuBoxwalkMesh` in GPU VRAM."""
    count = len(tri)
    m_pad = _select_cap(max(count, 1), _MESH_PAD_LADDER, small=256 if interpret else None)
    if count == 0:
        zf1 = np.zeros(m_pad, np.float32)
        zf3 = np.zeros((m_pad, 3), np.float32)
        zu1 = np.zeros(m_pad, np.uint8)
        with JAX_DEVICE_LOCK:
            zf1_d, zf3_d, zu1_d = jax.device_put((zf1, zf3, zu1))
        return _GpuBoxwalkMesh(
            0,
            m_pad,
            zu1_d,
            zf1_d,
            zf1_d,
            zf1_d,
            zf1_d,
            zf1_d,
            zf1_d,
            zf3_d,
            zf3_d,
            zf3_d,
            zf3_d,
            zf3_d,
            zf3_d,
            zf3_d,
            zf3_d,
            zf1_d,
            zf1_d,
            zf1_d,
            zu1_d,
            zu1_d,
        )

    t_lo = tri.min(axis=1) if lo is None else lo
    t_hi = tri.max(axis=1) if hi is None else hi
    side = np.roll(tri, -1, axis=1) - tri
    normal = np.cross(side[:, 0], side[:, 1])
    abs_nz = np.abs(normal[:, 2])
    upright = abs_nz < 1e-9
    near_upright = abs_nz < _UPRIGHT_BORDER_EPS
    safe_nz = np.where(upright, 1.0, normal[:, 2])

    vx_hi, vx_lo = _split_f64_to_f32_pair(tri[:, :, 0])
    vy_hi, vy_lo = _split_f64_to_f32_pair(tri[:, :, 1])
    vz = tri[:, :, 2].astype(np.float32)
    sx, sy, sz = side[:, :, 0].astype(np.float32), side[:, :, 1].astype(np.float32), side[:, :, 2].astype(np.float32)
    pad_n = m_pad - count

    def _pad_v3(a: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        return a if pad_n <= 0 else np.pad(a, ((0, pad_n), (0, 0)))

    ninf, pinf = np.float32(-np.inf), np.float32(np.inf)
    host_arrays = (
        _pad_1d(np.ones(count, np.uint8), m_pad, 0),
        _pad_1d(np.nextafter(t_lo[:, 0].astype(np.float32), ninf), m_pad, 0.0),
        _pad_1d(np.nextafter(t_lo[:, 1].astype(np.float32), ninf), m_pad, 0.0),
        _pad_1d(np.nextafter(t_lo[:, 2].astype(np.float32), ninf), m_pad, 0.0),
        _pad_1d(np.nextafter(t_hi[:, 0].astype(np.float32), pinf), m_pad, 0.0),
        _pad_1d(np.nextafter(t_hi[:, 1].astype(np.float32), pinf), m_pad, 0.0),
        _pad_1d(np.nextafter(t_hi[:, 2].astype(np.float32), pinf), m_pad, 0.0),
        _pad_v3(vx_hi),
        _pad_v3(vx_lo),
        _pad_v3(vy_hi),
        _pad_v3(vy_lo),
        _pad_v3(vz),
        _pad_v3(sx),
        _pad_v3(sy),
        _pad_v3(sz),
        _pad_1d(normal[:, 0].astype(np.float32), m_pad, 0.0),
        _pad_1d(normal[:, 1].astype(np.float32), m_pad, 0.0),
        _pad_1d(safe_nz.astype(np.float32), m_pad, 1.0),
        _pad_1d(upright.astype(np.uint8), m_pad, 0),
        _pad_1d(near_upright.astype(np.uint8), m_pad, 0),
    )
    with JAX_DEVICE_LOCK:
        dev = jax.device_put(host_arrays)
    return _GpuBoxwalkMesh(count, m_pad, *dev)


def get_gpu_boxwalk_mesh(triangles: MeshTriangles, *, interpret: bool = False) -> _GpuBoxwalkMesh:
    """Get or upload the static once-per-`MeshTriangles` box-walk cache in GPU VRAM."""
    key = ("boxwalk", interpret)
    with JAX_DEVICE_LOCK:
        cached: _GpuBoxwalkMesh | None = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
    built = build_gpu_boxwalk_mesh(triangles.tri, triangles.lo, triangles.hi, interpret=interpret)
    with JAX_DEVICE_LOCK:
        cached = triangles._gpu_cache.get(key)
        if cached is not None:
            return cached
        triangles._gpu_cache[key] = built
    return built


@jax.jit
def _count_link_tris_gpu(  # noqa: PLR0917
    valid: jax.Array,
    lo_x: jax.Array,
    lo_y: jax.Array,
    lo_z: jax.Array,
    hi_x: jax.Array,
    hi_y: jax.Array,
    hi_z: jax.Array,
    link_active: jax.Array,
    link_lo_x: jax.Array,
    link_lo_y: jax.Array,
    link_lo_z: jax.Array,
    link_hi_x: jax.Array,
    link_hi_y: jax.Array,
    link_hi_z: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Per-link AABB filter against static `_GpuBoxwalkMesh` in a single fixed-shape GPU launch."""
    keep = (
        (link_active[:, None] != jnp.uint8(0))
        & (valid[None, :] != jnp.uint8(0))
        & (lo_x[None, :] <= link_hi_x[:, None])
        & (hi_x[None, :] >= link_lo_x[:, None])
        & (lo_y[None, :] <= link_hi_y[:, None])
        & (hi_y[None, :] >= link_lo_y[:, None])
        & (lo_z[None, :] <= link_hi_z[:, None])
        & (hi_z[None, :] >= link_lo_z[:, None])
    )
    per_link = jnp.sum(keep.astype(jnp.int32), axis=1, dtype=jnp.int32)
    total = jnp.sum(per_link, dtype=jnp.int32)
    return per_link, total, keep.reshape(-1)


@functools.partial(jax.jit, static_argnames=("lt_cap", "m_pad"))
def _compact_link_tris_gpu(keep_flat: jax.Array, *, lt_cap: int, m_pad: int) -> jax.Array:
    """Compact active `(link, tri)` pairs into CSR-ordered triangle indices on GPU."""
    idx = jnp.nonzero(keep_flat, size=lt_cap, fill_value=0)[0].astype(jnp.int32)
    n_act = jnp.sum(keep_flat.astype(jnp.int32), dtype=jnp.int32)
    is_real = jnp.arange(lt_cap, dtype=jnp.int32) < n_act
    return jnp.where(is_real, idx % jnp.int32(m_pad), jnp.int32(0))


def _clip_vertices_and_edges_pallas(
    near: jax.Array,
    verts: tuple[jax.Array, ...],
    edges: tuple[jax.Array, ...],
    acc: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Clip triangle vertices and edges against the square `[-_HALF, _HALF]^2`."""
    lx0, lx1, lx2, ly0, ly1, ly2, lz0, lz1, lz2 = verts
    sx0, sx1, sx2, sy0, sy1, sy2, sz0, sz1, sz2 = edges
    z_min, z_max, touched, xy_border = acc
    zero_f, one_f = jnp.float32(0.0), jnp.float32(1.0)
    half_f, neg_half_f = jnp.float32(_HALF), jnp.float32(-_HALF)
    xy_eps_f = jnp.float32(_XY_BORDER_EPS)
    neg_xy_eps = jnp.float32(-_XY_BORDER_EPS)
    one_plus_xy_eps = jnp.float32(1.0 + _XY_BORDER_EPS)
    lvl_eps, lvl_border_eps = jnp.float32(1e-9), jnp.float32(_LEVEL_BORDER_EPS)

    for lx_v, ly_v, lz_v in ((lx0, ly0, lz0), (lx1, ly1, lz1), (lx2, ly2, lz2)):
        ax, ay = jnp.abs(lx_v), jnp.abs(ly_v)
        ok = near & (ax <= half_f) & (ay <= half_f)
        z_min = jnp.where(ok, jnp.minimum(z_min, lz_v), z_min)
        z_max = jnp.where(ok, jnp.maximum(z_max, lz_v), z_max)
        touched = touched | ok
        xy_border = xy_border | (
            near
            & (ax <= half_f + xy_eps_f)
            & (ay <= half_f + xy_eps_f)
            & ((jnp.abs(ax - half_f) < xy_eps_f) | (jnp.abs(ay - half_f) < xy_eps_f))
        )

    for lx_v, ly_v, lz_v, sx_v, sy_v, sz_v in (
        (lx0, ly0, lz0, sx0, sy0, sz0),
        (lx1, ly1, lz1, sx1, sy1, sz1),
        (lx2, ly2, lz2, sx2, sy2, sz2),
    ):
        for pos, run, opos, orun in ((lx_v, sx_v, ly_v, sy_v), (ly_v, sy_v, lx_v, sx_v)):
            level = jnp.abs(run) < lvl_eps
            safe_run = jnp.where(level, one_f, run)
            for lim in (neg_half_f, half_f):
                share = (lim - pos) / safe_run
                other = opos + share * orun
                a_other = jnp.abs(other)
                z_val = lz_v + share * sz_v
                ok = near & (~level) & (share >= zero_f) & (share <= one_f) & (a_other <= half_f)
                z_min = jnp.where(ok, jnp.minimum(z_min, z_val), z_min)
                z_max = jnp.where(ok, jnp.maximum(z_max, z_val), z_max)
                touched = touched | ok
                xy_border = xy_border | (
                    near
                    & (
                        ((jnp.abs(run) < lvl_border_eps) & (jnp.abs(pos - lim) < xy_eps_f))
                        | (
                            (~level)
                            & (share >= neg_xy_eps)
                            & (share <= one_plus_xy_eps)
                            & (a_other <= half_f + xy_eps_f)
                            & (
                                (jnp.abs(share) < xy_eps_f)
                                | (jnp.abs(share - one_f) < xy_eps_f)
                                | (jnp.abs(a_other - half_f) < xy_eps_f)
                            )
                        )
                    )
                )
    return z_min, z_max, touched, xy_border


def _clip_corners_pallas(
    near: jax.Array,
    verts: tuple[jax.Array, ...],
    edges: tuple[jax.Array, ...],
    plane: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    acc: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate the 4 square corners against the triangle plane in Pallas-Triton registers."""
    lx0, lx1, lx2, ly0, ly1, ly2, lz0, _, _ = verts
    sx0, sx1, sx2, sy0, sy1, sy2, _, _, _ = edges
    tnx, tny, tsafe_nz, tupright, tnear_upright = plane
    z_min, z_max, touched, xy_border = acc
    zero_f, one_f = jnp.float32(0.0), jnp.float32(1.0)
    half_f, neg_half_f = jnp.float32(_HALF), jnp.float32(-_HALF)
    xy_eps_f = jnp.float32(_XY_BORDER_EPS)

    e0_s = jnp.maximum(jnp.abs(sx0) + jnp.abs(sy0), one_f) * xy_eps_f
    e1_s = jnp.maximum(jnp.abs(sx1) + jnp.abs(sy1), one_f) * xy_eps_f
    e2_s = jnp.maximum(jnp.abs(sx2) + jnp.abs(sy2), one_f) * xy_eps_f
    neg_e0_s, neg_e1_s, neg_e2_s = zero_f - e0_s, zero_f - e1_s, zero_f - e2_s
    for cx, cy in ((neg_half_f, neg_half_f), (neg_half_f, half_f), (half_f, neg_half_f), (half_f, half_f)):
        t0 = sx0 * (cy - ly0) - sy0 * (cx - lx0)
        t1 = sx1 * (cy - ly1) - sy1 * (cx - lx1)
        t2 = sx2 * (cy - ly2) - sy2 * (cx - lx2)
        within = ((t0 >= zero_f) & (t1 >= zero_f) & (t2 >= zero_f)) | ((t0 <= zero_f) & (t1 <= zero_f) & (t2 <= zero_f))
        z_val = lz0 - ((cx - lx0) * tnx + (cy - ly0) * tny) / tsafe_nz
        ok = near & within & (~tupright)
        z_min = jnp.where(ok, jnp.minimum(z_min, z_val), z_min)
        z_max = jnp.where(ok, jnp.maximum(z_max, z_val), z_max)
        touched = touched | ok
        near_pos = (t0 >= neg_e0_s) & (t1 >= neg_e1_s) & (t2 >= neg_e2_s)
        near_neg = (t0 <= e0_s) & (t1 <= e1_s) & (t2 <= e2_s)
        near_edge = (jnp.abs(t0) < e0_s) | (jnp.abs(t1) < e1_s) | (jnp.abs(t2) < e2_s)
        xy_border = xy_border | (near & (near_pos | near_neg) & (near_edge | tnear_upright))
    return z_min, z_max, touched, xy_border


def _eval_tri_clip_pallas(
    t: jax.Array,
    near_aabb: jax.Array,
    q_xy: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    mesh_refs: tuple[Any, ...],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Clip triangle `t` to the box outline about `(qx, qy)` in Pallas-Triton registers."""
    qx_hi, qx_lo, qy_hi, qy_lo = q_xy
    vx_hi_r, vx_lo_r, vy_hi_r, vy_lo_r, vz_r, sx_r, sy_r, sz_r, nx_r, ny_r, snz_r, up_r, nup_r = mesh_refs
    zero_f, one_f = jnp.float32(0.0), jnp.float32(1.0)
    half_f, neg_half_f, xy_eps_f = jnp.float32(_HALF), jnp.float32(-_HALF), jnp.float32(_XY_BORDER_EPS)

    lx = tuple(
        (load_fn(vx_hi_r.at[t, i], mask=near_aabb, other=zero_f) - qx_hi)
        + (load_fn(vx_lo_r.at[t, i], mask=near_aabb, other=zero_f) - qx_lo)
        for i in (0, 1, 2)
    )
    ly = tuple(
        (load_fn(vy_hi_r.at[t, i], mask=near_aabb, other=zero_f) - qy_hi)
        + (load_fn(vy_lo_r.at[t, i], mask=near_aabb, other=zero_f) - qy_lo)
        for i in (0, 1, 2)
    )
    min_lx, max_lx = jnp.minimum(lx[0], jnp.minimum(lx[1], lx[2])), jnp.maximum(lx[0], jnp.maximum(lx[1], lx[2]))
    min_ly, max_ly = jnp.minimum(ly[0], jnp.minimum(ly[1], ly[2])), jnp.maximum(ly[0], jnp.maximum(ly[1], ly[2]))
    near = near_aabb & (min_lx < half_f) & (max_lx > neg_half_f) & (min_ly < half_f) & (max_ly > neg_half_f)
    xy_border = (
        near_aabb
        & (min_lx < half_f + xy_eps_f)
        & (max_lx > neg_half_f - xy_eps_f)
        & (min_ly < half_f + xy_eps_f)
        & (max_ly > neg_half_f - xy_eps_f)
        & (
            (jnp.abs(min_lx - half_f) < xy_eps_f)
            | (jnp.abs(max_lx - neg_half_f) < xy_eps_f)
            | (jnp.abs(min_ly - half_f) < xy_eps_f)
            | (jnp.abs(max_ly - neg_half_f) < xy_eps_f)
        )
    )
    lz = tuple(load_fn(vz_r.at[t, i], mask=near, other=zero_f) for i in (0, 1, 2))
    sx = tuple(load_fn(sx_r.at[t, i], mask=near, other=zero_f) for i in (0, 1, 2))
    sy = tuple(load_fn(sy_r.at[t, i], mask=near, other=zero_f) for i in (0, 1, 2))
    sz = tuple(load_fn(sz_r.at[t, i], mask=near, other=zero_f) for i in (0, 1, 2))
    plane = (
        load_fn(nx_r.at[t], mask=near, other=zero_f),
        load_fn(ny_r.at[t], mask=near, other=zero_f),
        load_fn(snz_r.at[t], mask=near, other=one_f),
        load_fn(up_r.at[t], mask=near, other=jnp.uint8(0)) != jnp.uint8(0),
        load_fn(nup_r.at[t], mask=near, other=jnp.uint8(0)) != jnp.uint8(0),
    )
    verts = (*lx, *ly, *lz)
    edges = (*sx, *sy, *sz)
    init_acc = (
        jnp.full((PALLAS_BOXWALK_BLOCK,), jnp.float32(jnp.inf), dtype=jnp.float32),
        jnp.full((PALLAS_BOXWALK_BLOCK,), jnp.float32(-jnp.inf), dtype=jnp.float32),
        jnp.zeros((PALLAS_BOXWALK_BLOCK,), dtype=jnp.bool_),
        xy_border,
    )
    acc = _clip_vertices_and_edges_pallas(near, verts, edges, init_acc)
    return _clip_corners_pallas(near, verts, edges, plane, acc)


def _stand_inner_step_pallas(
    ist: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ctx: tuple[Any, ...],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One triangle iteration inside the Pallas-Triton `_stand` kernel."""
    k, any_touch, next_at, cur_under, cur_ambig = ist
    end_active, at, z_top_limit, q_xy, active_tri_ref, aabb_refs, mesh_refs, load_fn = ctx
    lo_x_r, lo_y_r, lo_z_r, hi_x_r, hi_y_r, hi_z_r = aabb_refs
    zero_i, one_i, zero_f = jnp.int32(0), jnp.int32(1), jnp.float32(0.0)
    half_pad_f = jnp.float32(_HALF + _XY_BORDER_EPS + 1e-3)
    stance_skin_f, skin_f, z_eps_f = (
        jnp.float32(STANCE_HEIGHTS[0] - _SKIN),
        jnp.float32(_SKIN),
        jnp.float32(_Z_BORDER_EPS),
    )

    act = k < end_active
    safe_k = jnp.where(act, k, zero_i)
    t = load_fn(active_tri_ref.at[safe_k], mask=act, other=zero_i)
    tlx = load_fn(lo_x_r.at[t], mask=act, other=zero_f)
    thx = load_fn(hi_x_r.at[t], mask=act, other=zero_f)
    tly = load_fn(lo_y_r.at[t], mask=act, other=zero_f)
    thy = load_fn(hi_y_r.at[t], mask=act, other=zero_f)
    tlz = load_fn(lo_z_r.at[t], mask=act, other=zero_f)
    thz = load_fn(hi_z_r.at[t], mask=act, other=zero_f)

    near_aabb = (
        act
        & (tlx < q_xy[0] + half_pad_f)
        & (thx > q_xy[0] - half_pad_f)
        & (tly < q_xy[2] + half_pad_f)
        & (thy > q_xy[2] - half_pad_f)
        & (tlz < z_top_limit)
    )
    z_min, z_max, touched, xy_border = _eval_tri_clip_pallas(t, near_aabb, q_xy, mesh_refs, load_fn)
    tri_low, tri_high = z_min - stance_skin_f, z_max - skin_f
    touching = touched & (tri_low < at) & (at < tri_high)
    any_touch = any_touch | touching
    next_at = jnp.where(touching, jnp.maximum(next_at, tri_high), next_at)
    cur_under = jnp.where(touched & (tri_high <= at), jnp.maximum(cur_under, tri_high), cur_under)
    z_rel = (tlz - stance_skin_f < at + z_eps_f) & (thz - skin_f > cur_under - z_eps_f)
    z_border = touched & ((jnp.abs(tri_low - at) < z_eps_f) | (jnp.abs(tri_high - at) < z_eps_f))
    return jnp.where(act, k + one_i, k), any_touch, next_at, cur_under, cur_ambig | z_border | (xy_border & z_rel)


def _make_boxwalk_stand_pallas_kernel(q_pad: int) -> Any:
    """Create the fused Pallas-Triton `_stand(_heights_under(...), feet)` kernel for static `q_pad`."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn, store_fn = triton_mod.load, triton_mod.store

    def kernel(  # noqa: PLR0917
        q_start_ref: Any,
        q_end_ref: Any,
        q_x_hi_ref: Any,
        q_x_lo_ref: Any,
        q_y_hi_ref: Any,
        q_y_lo_ref: Any,
        q_feet_ref: Any,
        active_tri_ref: Any,
        lo_x_ref: Any,
        lo_y_ref: Any,
        lo_z_ref: Any,
        hi_x_ref: Any,
        hi_y_ref: Any,
        hi_z_ref: Any,
        vx_hi_ref: Any,
        vx_lo_ref: Any,
        vy_hi_ref: Any,
        vy_lo_ref: Any,
        vz_ref: Any,
        sx_ref: Any,
        sy_ref: Any,
        sz_ref: Any,
        nx_ref: Any,
        ny_ref: Any,
        snz_ref: Any,
        up_ref: Any,
        nup_ref: Any,
        out_feet_ref: Any,
        out_ambig_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        q_idx = pid * jnp.int32(PALLAS_BOXWALK_BLOCK) + jnp.arange(0, PALLAS_BOXWALK_BLOCK, dtype=jnp.int32)
        in_bounds = q_idx < jnp.int32(q_pad)
        safe_q = jnp.minimum(q_idx, jnp.int32(q_pad - 1))
        zero_i, one_i, zero_f = jnp.int32(0), jnp.int32(1), jnp.float32(0.0)
        ninf_f, step_f, z_eps_f = jnp.float32(-jnp.inf), jnp.float32(STEP_HEIGHT), jnp.float32(_Z_BORDER_EPS)

        t_start = load_fn(q_start_ref.at[safe_q], mask=in_bounds, other=zero_i)
        t_end = load_fn(q_end_ref.at[safe_q], mask=in_bounds, other=zero_i)
        q_xy = (
            load_fn(q_x_hi_ref.at[safe_q], mask=in_bounds, other=zero_f),
            load_fn(q_x_lo_ref.at[safe_q], mask=in_bounds, other=zero_f),
            load_fn(q_y_hi_ref.at[safe_q], mask=in_bounds, other=zero_f),
            load_fn(q_y_lo_ref.at[safe_q], mask=in_bounds, other=zero_f),
        )
        feet = load_fn(q_feet_ref.at[safe_q], mask=in_bounds, other=zero_f)
        z_top_limit = feet + jnp.float32(STEP_HEIGHT + STANCE_HEIGHTS[0] + 1.0)
        aabb_refs = (lo_x_ref, lo_y_ref, lo_z_ref, hi_x_ref, hi_y_ref, hi_z_ref)
        mesh_refs = (
            vx_hi_ref,
            vx_lo_ref,
            vy_hi_ref,
            vy_lo_ref,
            vz_ref,
            sx_ref,
            sy_ref,
            sz_ref,
            nx_ref,
            ny_ref,
            snz_ref,
            up_ref,
            nup_ref,
        )

        def outer_body(
            st: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            it, done, at, best_under, ambig = st
            active_lane = ~done
            end_active = jnp.where(active_lane, t_end, t_start)
            ctx = (end_active, at, z_top_limit, q_xy, active_tri_ref, aabb_refs, mesh_refs, load_fn)
            init_inner = (
                t_start,
                jnp.zeros((PALLAS_BOXWALK_BLOCK,), dtype=jnp.bool_),
                at,
                jnp.full((PALLAS_BOXWALK_BLOCK,), ninf_f, dtype=jnp.float32),
                ambig,
            )
            _, any_touch, next_at, cur_under, ambig = jax.lax.while_loop(
                lambda ist: _any_lane_triton(ist[0] < end_active),
                lambda ist: _stand_inner_step_pallas(ist, ctx),
                init_inner,
            )
            step_lim = feet + step_f
            ambig = ambig | (active_lane & any_touch & (jnp.abs(next_at - step_lim) < z_eps_f))
            exceeded = any_touch & (next_at > step_lim)
            finished_now = active_lane & ((~any_touch) | exceeded)
            best_under = jnp.where(finished_now, jnp.where(exceeded, ninf_f, cur_under), best_under)
            done = done | finished_now
            return it + one_i, done, jnp.where(~done, next_at, at), best_under, ambig

        init_st = (
            zero_i,
            (~in_bounds) | (t_start >= t_end),
            feet,
            jnp.full((PALLAS_BOXWALK_BLOCK,), ninf_f, dtype=jnp.float32),
            jnp.zeros((PALLAS_BOXWALK_BLOCK,), dtype=jnp.bool_),
        )
        _, done, _, best_under, ambig = jax.lax.while_loop(
            lambda st: (st[0] < jnp.int32(_MAX_STAND_ITERS)) & _any_lane_triton(~st[1]),
            outer_body,
            init_st,
        )
        store_fn(out_feet_ref.at[safe_q], jnp.where(done, best_under, ninf_f), mask=in_bounds)
        store_fn(out_ambig_ref.at[safe_q], (ambig | (~done)).astype(jnp.uint8), mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("q_pad", "interpret"))
def _stand_many_gpu(  # noqa: PLR0917
    q_start: jax.Array,
    q_end: jax.Array,
    q_x_hi: jax.Array,
    q_x_lo: jax.Array,
    q_y_hi: jax.Array,
    q_y_lo: jax.Array,
    q_feet: jax.Array,
    active_tri: jax.Array,
    lo_x: jax.Array,
    lo_y: jax.Array,
    lo_z: jax.Array,
    hi_x: jax.Array,
    hi_y: jax.Array,
    hi_z: jax.Array,
    vx_hi: jax.Array,
    vx_lo: jax.Array,
    vy_hi: jax.Array,
    vy_lo: jax.Array,
    vz: jax.Array,
    sx: jax.Array,
    sy: jax.Array,
    sz: jax.Array,
    nx: jax.Array,
    ny: jax.Array,
    safe_nz: jax.Array,
    upright: jax.Array,
    near_upright: jax.Array,
    *,
    q_pad: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Run Pallas-Triton `_stand(_heights_under(...), feet)` for `q_pad` padded queries."""
    num_blocks = (q_pad + PALLAS_BOXWALK_BLOCK - 1) // PALLAS_BOXWALK_BLOCK
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=4)
    )
    out_feet, out_ambig = pl.pallas_call(
        _make_boxwalk_stand_pallas_kernel(q_pad),
        out_shape=(
            jax.ShapeDtypeStruct((q_pad,), jnp.float32),
            jax.ShapeDtypeStruct((q_pad,), jnp.uint8),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="boxwalk_stand_pallas",
    )(
        q_start,
        q_end,
        q_x_hi,
        q_x_lo,
        q_y_hi,
        q_y_lo,
        q_feet,
        active_tri,
        lo_x,
        lo_y,
        lo_z,
        hi_x,
        hi_y,
        hi_z,
        vx_hi,
        vx_lo,
        vy_hi,
        vy_lo,
        vz,
        sx,
        sy,
        sz,
        nx,
        ny,
        safe_nz,
        upright,
        near_upright,
    )
    return out_feet, out_ambig


def _eval_stand_queries(
    mesh: _GpuBoxwalkMesh,
    active_tri: jax.Array,
    tri_starts: npt.NDArray[np.int32],
    tri_ends: npt.NDArray[np.int32],
    *,
    q_link: npt.NDArray[np.int32],
    q_x: npt.NDArray[np.float64],
    q_y: npt.NDArray[np.float64],
    q_feet: npt.NDArray[np.float64],
    interpret: bool = False,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_]]:
    """Evaluate a batch of `(link, x, y, feet)` queries on GPU using ladder-padded chunks."""
    n = len(q_link)
    if n == 0:
        return np.zeros(0, np.float64), np.zeros(0, np.bool_)
    out_feet = np.full(n, -np.inf, np.float64)
    out_ambig = np.zeros(n, np.bool_)
    max_chunk = _QUERY_PAD_LADDER[-1]
    small_q = 256 if interpret else None
    q_s_all, q_e_all = tri_starts[q_link], tri_ends[q_link]
    qx_hi_all, qx_lo_all = _split_f64_to_f32_pair(q_x)
    qy_hi_all, qy_lo_all = _split_f64_to_f32_pair(q_y)
    qf_all = q_feet.astype(np.float32)

    for first in range(0, n, max_chunk):
        end = min(first + max_chunk, n)
        cnt = end - first
        q_pad = _select_cap(cnt, _QUERY_PAD_LADDER, small=small_q)
        part = slice(first, end)
        host_q = (
            _pad_1d(q_s_all[part], q_pad, 0),
            _pad_1d(q_e_all[part], q_pad, 0),
            _pad_1d(qx_hi_all[part], q_pad, 0.0),
            _pad_1d(qx_lo_all[part], q_pad, 0.0),
            _pad_1d(qy_hi_all[part], q_pad, 0.0),
            _pad_1d(qy_lo_all[part], q_pad, 0.0),
            _pad_1d(qf_all[part], q_pad, 0.0),
        )
        with JAX_DEVICE_LOCK:
            dev_q = jax.device_put(host_q)
            res_f, res_a = _stand_many_gpu(
                *dev_q,
                active_tri,
                mesh.lo_x,
                mesh.lo_y,
                mesh.lo_z,
                mesh.hi_x,
                mesh.hi_y,
                mesh.hi_z,
                mesh.vx_hi,
                mesh.vx_lo,
                mesh.vy_hi,
                mesh.vy_lo,
                mesh.vz,
                mesh.sx,
                mesh.sy,
                mesh.sz,
                mesh.nx,
                mesh.ny,
                mesh.safe_nz,
                mesh.upright,
                mesh.near_upright,
                q_pad=q_pad,
                interpret=interpret,
            )
            out_feet[part] = np.asarray(res_f)[:cnt].astype(np.float64)
            out_ambig[part] = np.asarray(res_a)[:cnt] != 0
    return out_feet, out_ambig


def _filter_links_gpu(
    mesh: _GpuBoxwalkMesh,
    lo_bounds: npt.NDArray[np.float64],
    hi_bounds: npt.NDArray[np.float64],
    *,
    interpret: bool = False,
) -> list[tuple[list[int], npt.NDArray[np.int32], npt.NDArray[np.int32], jax.Array, list[int]]]:
    """Filter triangles for all links in fixed `_GPU_LINK_CHUNK` batches and pack into VRAM sub-batches."""
    n_links = len(lo_bounds)
    max_lt = _LT_PAD_LADDER[-1]
    small_lt = 1024 if interpret else None
    ninf, pinf = np.float32(-np.inf), np.float32(np.inf)
    chunk_results: list[tuple[list[int], npt.NDArray[np.int32], npt.NDArray[np.int32]]] = []
    overflow_links: list[int] = []

    for first in range(0, n_links, _GPU_LINK_CHUNK):
        cnt = min(_GPU_LINK_CHUNK, n_links - first)
        part = slice(first, first + cnt)
        act = np.zeros(_GPU_LINK_CHUNK, np.uint8)
        act[:cnt] = 1
        host_b = (
            act,
            _pad_1d(np.nextafter(lo_bounds[part, 0].astype(np.float32), ninf), _GPU_LINK_CHUNK, 0.0),
            _pad_1d(np.nextafter(lo_bounds[part, 1].astype(np.float32), ninf), _GPU_LINK_CHUNK, 0.0),
            _pad_1d(np.nextafter(lo_bounds[part, 2].astype(np.float32), ninf), _GPU_LINK_CHUNK, 0.0),
            _pad_1d(np.nextafter(hi_bounds[part, 0].astype(np.float32), pinf), _GPU_LINK_CHUNK, 0.0),
            _pad_1d(np.nextafter(hi_bounds[part, 1].astype(np.float32), pinf), _GPU_LINK_CHUNK, 0.0),
            _pad_1d(np.nextafter(hi_bounds[part, 2].astype(np.float32), pinf), _GPU_LINK_CHUNK, 0.0),
        )
        with JAX_DEVICE_LOCK:
            dev_b = jax.device_put(host_b)
            per_link_d, total_d, keep_flat = _count_link_tris_gpu(
                mesh.valid, mesh.lo_x, mesh.lo_y, mesh.lo_z, mesh.hi_x, mesh.hi_y, mesh.hi_z, *dev_b
            )
            per_link = np.asarray(per_link_d)[:cnt]
            total = int(np.asarray(total_d))
            if total == 0:
                chunk_results.append((list(range(first, first + cnt)), per_link, np.zeros(0, np.int32)))
            elif total <= max_lt:
                lt_cap = _select_cap(total, _LT_PAD_LADDER, small=small_lt)
                tri_ids = np.asarray(_compact_link_tris_gpu(keep_flat, lt_cap=lt_cap, m_pad=mesh.m_pad))[:total]
                chunk_results.append((list(range(first, first + cnt)), per_link, tri_ids))
            else:
                overflow_links.extend(range(first, first + cnt))

    return _pack_filtered_chunks(chunk_results, overflow_links, max_lt=max_lt, small_lt=small_lt)


def _pack_filtered_chunks(
    chunk_results: list[tuple[list[int], npt.NDArray[np.int32], npt.NDArray[np.int32]]],
    overflow_links: list[int],
    *,
    max_lt: int,
    small_lt: int | None,
) -> list[tuple[list[int], npt.NDArray[np.int32], npt.NDArray[np.int32], jax.Array, list[int]]]:
    """Pack per-chunk active triangle lists into sub-batches fitting `max_lt` in VRAM."""
    batches: list[tuple[list[int], npt.NDArray[np.int32], npt.NDArray[np.int32], jax.Array, list[int]]] = []
    cur_links: list[int] = []
    cur_counts: list[npt.NDArray[np.int32]] = []
    cur_tris: list[npt.NDArray[np.int32]] = []
    cur_total = 0

    def _flush(ov: list[int]) -> None:
        nonlocal cur_links, cur_counts, cur_tris, cur_total
        if not cur_links:
            return
        counts = np.concatenate(cur_counts)
        ends = np.cumsum(counts, dtype=np.int32)
        starts = ends - counts
        lt_cap = _select_cap(max(cur_total, 1), _LT_PAD_LADDER, small=small_lt)
        packed = np.concatenate(cur_tris) if cur_total > 0 else np.zeros(0, np.int32)
        with JAX_DEVICE_LOCK:
            dev_tris = jax.device_put(_pad_1d(packed, lt_cap, 0))
        batches.append((cur_links, starts, ends, dev_tris, ov))
        cur_links, cur_counts, cur_tris, cur_total = [], [], [], 0

    for links_c, counts_c, tris_c in chunk_results:
        if cur_links and cur_total + len(tris_c) > max_lt:
            _flush([])
        cur_links.extend(links_c)
        cur_counts.append(counts_c)
        if len(tris_c) > 0:
            cur_tris.append(tris_c)
            cur_total += len(tris_c)
    _flush(overflow_links)
    if not batches and overflow_links:
        with JAX_DEVICE_LOCK:
            dev_tris = jax.device_put(np.zeros(_select_cap(1, _LT_PAD_LADDER, small=small_lt), np.int32))
        batches.append(([], np.zeros(0, np.int32), np.zeros(0, np.int32), dev_tris, overflow_links))
    return batches


def _area_grid_queries(
    sub_idx: int,
    corners: npt.NDArray[np.float64],
    origin: npt.NDArray[np.float64],
    reach: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Generate grid `(i, j)` queries for `places(corners)` with the given `reach`."""
    centre = corners.mean(axis=0)
    first = np.ceil((centre[:2] - reach - origin[:2]) / _MOVE).astype(np.int32)
    last = np.floor((centre[:2] + reach - origin[:2]) / _MOVE).astype(np.int32)
    if first[0] > last[0] or first[1] > last[1]:
        empty_i = np.zeros(0, np.int32)
        return empty_i, empty_i, empty_i, np.zeros(0, np.float64)
    ii = np.arange(first[0], last[0] + 1, dtype=np.int32)
    jj = np.arange(first[1], last[1] + 1, dtype=np.int32)
    gi, gj = np.meshgrid(ii, jj, indexing="ij")
    gi_f, gj_f = gi.reshape(-1), gj.reshape(-1)
    return (
        np.full(len(gi_f), sub_idx, np.int32),
        gi_f,
        gj_f,
        np.full(len(gi_f), float(centre[2]), np.float64),
    )


@dataclass
class _SubBatchState:
    """Mutable wavefront BFS state for a sub-batch of links."""

    link_ids: list[int]
    i_mins: npt.NDArray[np.int32]
    j_mins: npt.NDArray[np.int32]
    nxs: npt.NDArray[np.int32]
    nys: npt.NDArray[np.int32]
    passed: npt.NDArray[np.bool_]
    ambig: npt.NDArray[np.bool_]
    done: npt.NDArray[np.bool_]
    reached_grid: list[npt.NDArray[np.float64] | None]
    lowest_grid: list[npt.NDArray[np.float64] | None]
    ends_grid: list[npt.NDArray[np.float64] | None]
    front_i: list[npt.NDArray[np.int32]]
    front_j: list[npt.NDArray[np.int32]]


def _eval_places_pass(  # noqa: PLR0917
    mesh: _GpuBoxwalkMesh,
    active_tri: jax.Array,
    tri_starts: npt.NDArray[np.int32],
    tri_ends: npt.NDArray[np.int32],
    link_ids: list[int],
    sources: npt.NDArray[np.float64],
    targets: npt.NDArray[np.float64],
    origins: npt.NDArray[np.float64],
    todo: list[tuple[int, int]],
    reached_maps: list[dict[tuple[int, int], float]],
    ends_maps: list[dict[tuple[int, int], float]],
    ambig: npt.NDArray[np.bool_],
    *,
    use_half: bool,
    interpret: bool,
) -> None:
    """Evaluate `places(corners)` for all `(k, side)` entries in `todo` in one GPU call."""
    if not todo:
        return
    near_reach = np.full(2, _NEAR, np.float64)
    ql_list, qi_list, qj_list, qf_list, qside_list = [], [], [], [], []
    for k, side in todo:
        lid = link_ids[k]
        corners = sources[lid] if side == 0 else targets[lid]
        reach = np.ptp(corners[:, :2], axis=0) / 2.0 if use_half else near_reach
        lk, gi, gj, gf = _area_grid_queries(k, corners, origins[lid], reach)
        if len(lk):
            ql_list.append(lk)
            qi_list.append(gi)
            qj_list.append(gj)
            qf_list.append(gf)
            qside_list.append(np.full(len(lk), side, np.int8))
    if not ql_list:
        return
    ql, qi, qj, qf, qside = (
        np.concatenate(ql_list),
        np.concatenate(qi_list),
        np.concatenate(qj_list),
        np.concatenate(qf_list),
        np.concatenate(qside_list),
    )
    lids = np.array([link_ids[k] for k in ql], np.int32)
    res_f, res_a = _eval_stand_queries(
        mesh,
        active_tri,
        tri_starts,
        tri_ends,
        q_link=ql,
        q_x=origins[lids, 0] + qi * _MOVE,
        q_y=origins[lids, 1] + qj * _MOVE,
        q_feet=qf,
        interpret=interpret,
    )
    for idx in range(len(ql)):
        k = int(ql[idx])
        if res_a[idx]:
            ambig[k] = True
            continue
        fz = float(res_f[idx])
        if not math.isfinite(fz):
            continue
        diff = abs(fz - float(qf[idx]))
        if abs(diff - STEP_HEIGHT) < _Z_BORDER_EPS:
            ambig[k] = True
            continue
        if diff <= STEP_HEIGHT:
            place = (int(qi[idx]), int(qj[idx]))
            (reached_maps[k] if qside[idx] == 0 else ends_maps[k])[place] = fz


def _init_subbatch_state(  # noqa: PLR0917
    link_ids: list[int],
    lows: npt.NDArray[np.float64],
    highs: npt.NDArray[np.float64],
    origins: npt.NDArray[np.float64],
    reached_maps: list[dict[tuple[int, int], float]],
    ends_maps: list[dict[tuple[int, int], float]],
    ambig: npt.NDArray[np.bool_],
    *,
    finite_rise: bool,
) -> _SubBatchState:
    """Build per-link dense BFS grids and initial frontiers from `places(source)` / `places(target)`."""
    n_sub = len(link_ids)
    i_mins, j_mins = np.empty(n_sub, np.int32), np.empty(n_sub, np.int32)
    nxs, nys = np.empty(n_sub, np.int32), np.empty(n_sub, np.int32)
    passed = np.zeros(n_sub, np.bool_)
    done = np.zeros(n_sub, np.bool_)
    reached_grid: list[npt.NDArray[np.float64] | None] = [None] * n_sub
    lowest_grid: list[npt.NDArray[np.float64] | None] = [None] * n_sub
    ends_grid: list[npt.NDArray[np.float64] | None] = [None] * n_sub
    front_i = [np.zeros(0, np.int32)] * n_sub
    front_j = [np.zeros(0, np.int32)] * n_sub

    for k, lid in enumerate(link_ids):
        i0 = math.ceil((lows[lid, 0] - origins[lid, 0]) / _MOVE)
        i1 = math.floor((highs[lid, 0] - origins[lid, 0]) / _MOVE)
        j0 = math.ceil((lows[lid, 1] - origins[lid, 1]) / _MOVE)
        j1 = math.floor((highs[lid, 1] - origins[lid, 1]) / _MOVE)
        i_mins[k], j_mins[k] = i0, j0
        nx, ny = max(i1 - i0 + 1, 0), max(j1 - j0 + 1, 0)
        nxs[k], nys[k] = nx, ny
        if ambig[k] or not reached_maps[k] or not ends_maps[k] or nx <= 0 or ny <= 0:
            done[k] = True
            continue
        if _check_initial_overlap(reached_maps[k], ends_maps[k], k, passed, ambig):
            done[k] = True
            continue
        rg = np.full((nx, ny), np.nan, np.float64)
        eg = np.full((nx, ny), np.nan, np.float64)
        lg = np.full((nx, ny), np.nan, np.float64) if finite_rise else None
        fi_list, fj_list = [], []
        for (pi, pj), fz in reached_maps[k].items():
            li, lj = pi - i0, pj - j0
            if 0 <= li < nx and 0 <= lj < ny:
                rg[li, lj] = fz
                if lg is not None:
                    lg[li, lj] = fz
                fi_list.append(li)
                fj_list.append(lj)
            else:
                ambig[k] = True
        for (pi, pj), ez in ends_maps[k].items():
            li, lj = pi - i0, pj - j0
            if 0 <= li < nx and 0 <= lj < ny:
                eg[li, lj] = ez
        if ambig[k]:
            done[k] = True
            continue
        reached_grid[k], lowest_grid[k], ends_grid[k] = rg, lg, eg
        front_i[k], front_j[k] = np.array(fi_list, np.int32), np.array(fj_list, np.int32)

    return _SubBatchState(
        link_ids, i_mins, j_mins, nxs, nys, passed, ambig, done, reached_grid, lowest_grid, ends_grid, front_i, front_j
    )


def _check_initial_overlap(
    reached: dict[tuple[int, int], float],
    ends: dict[tuple[int, int], float],
    k: int,
    passed: npt.NDArray[np.bool_],
    ambig: npt.NDArray[np.bool_],
) -> bool:
    for place, fz in reached.items():
        ez = ends.get(place)
        if ez is not None:
            diff = abs(ez - fz)
            if abs(diff - STEP_HEIGHT) < _Z_BORDER_EPS:
                ambig[k] = True
                return True
            if diff <= STEP_HEIGHT:
                passed[k] = True
                return True
    return False


def _expand_frontier_wave(
    st: _SubBatchState,
    origins: npt.NDArray[np.float64],
) -> (
    tuple[
        npt.NDArray[np.int32],
        npt.NDArray[np.int32],
        npt.NDArray[np.int32],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
        npt.NDArray[np.float64],
    ]
    | None
):
    """Expand active frontiers in all 4 cardinal directions into one batched query array."""
    ql_l, qni_l, qnj_l, qx_l, qy_l, qf_l, qlow_l = [], [], [], [], [], [], []
    for k in range(len(st.link_ids)):
        if st.done[k] or len(st.front_i[k]) == 0:
            continue
        rg = st.reached_grid[k]
        assert rg is not None
        lg = st.lowest_grid[k]
        fi, fj = st.front_i[k], st.front_j[k]
        feet_here = rg[fi, fj]
        low_here = lg[fi, fj] if lg is not None else feet_here
        nx, ny, i0, j0 = int(st.nxs[k]), int(st.nys[k]), int(st.i_mins[k]), int(st.j_mins[k])
        lid = st.link_ids[k]
        ox, oy = float(origins[lid, 0]), float(origins[lid, 1])

        cand_ni, cand_nj, cand_f, cand_low = [], [], [], []
        for di, dj in _DIRS:
            ni, nj = fi + di, fj + dj
            in_b = (ni >= 0) & (ni < nx) & (nj >= 0) & (nj < ny)
            if not in_b.any():
                continue
            ni, nj, fh, lh = ni[in_b], nj[in_b], feet_here[in_b], low_here[in_b]
            unseen = np.isnan(rg[ni, nj])
            better = unseen | (lh > lg[ni, nj]) if lg is not None else unseen
            if better.any():
                cand_ni.append(ni[better])
                cand_nj.append(nj[better])
                cand_f.append(fh[better])
                cand_low.append(lh[better])
        if not cand_ni:
            st.front_i[k], st.front_j[k] = np.zeros(0, np.int32), np.zeros(0, np.int32)
            st.done[k] = True
            continue
        ni_a, nj_a = np.concatenate(cand_ni), np.concatenate(cand_nj)
        ql_l.append(np.full(len(ni_a), k, np.int32))
        qni_l.append(ni_a)
        qnj_l.append(nj_a)
        qx_l.append(ox + (ni_a + i0) * _MOVE)
        qy_l.append(oy + (nj_a + j0) * _MOVE)
        qf_l.append(np.concatenate(cand_f))
        qlow_l.append(np.concatenate(cand_low))
    if not ql_l:
        return None
    return (
        np.concatenate(ql_l),
        np.concatenate(qni_l),
        np.concatenate(qnj_l),
        np.concatenate(qx_l),
        np.concatenate(qy_l),
        np.concatenate(qf_l),
        np.concatenate(qlow_l),
    )


def _filter_wave_transitions(  # noqa: PLR0917
    st: _SubBatchState,
    k: int,
    ni: npt.NDArray[np.int32],
    nj: npt.NDArray[np.int32],
    there: npt.NDArray[np.float64],
    fh: npt.NDArray[np.float64],
    lh: npt.NDArray[np.float64],
    *,
    most_fall: float,
    most_rise: float,
    finite_rise: bool,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32], npt.NDArray[np.float64], npt.NDArray[np.float64]] | None:
    """Filter valid transitions for link `k` in one wave; returns None when done or ambiguous."""
    valid = np.isfinite(there)
    if not valid.any():
        st.done[k] = True
        return None
    there, fh, lh, ni, nj = there[valid], fh[valid], lh[valid], ni[valid], nj[valid]
    fall = fh - there
    if (np.abs(fall - most_fall) < _Z_BORDER_EPS).any():
        st.ambig[k] = st.done[k] = True
        return None
    ok = fall < most_fall
    if finite_rise:
        rise = there - lh
        if (np.abs(rise - most_rise) < _Z_BORDER_EPS).any():
            st.ambig[k] = st.done[k] = True
            return None
        ok &= rise <= most_rise
    if not ok.any():
        st.done[k] = True
        return None
    return ni[ok], nj[ok], there[ok], lh[ok]


def _scatter_link_wave(  # noqa: PLR0917
    st: _SubBatchState,
    k: int,
    ni: npt.NDArray[np.int32],
    nj: npt.NDArray[np.int32],
    there: npt.NDArray[np.float64],
    fh: npt.NDArray[np.float64],
    lh: npt.NDArray[np.float64],
    *,
    most_fall: float,
    most_rise: float,
    finite_rise: bool,
) -> None:
    """Apply valid transitions from one wave into link `k`'s BFS grid and next frontier."""
    kept = _filter_wave_transitions(
        st, k, ni, nj, there, fh, lh, most_fall=most_fall, most_rise=most_rise, finite_rise=finite_rise
    )
    if kept is None:
        return
    ni, nj, there, lh = kept
    rg, eg, lg = st.reached_grid[k], st.ends_grid[k], st.lowest_grid[k]
    assert rg is not None
    assert eg is not None
    flat = ni.astype(np.int64) * int(st.nys[k]) + nj.astype(np.int64)
    order = np.argsort(flat, kind="stable")
    flat_s, ni_s, nj_s, there_s, lh_s = flat[order], ni[order], nj[order], there[order], lh[order]

    new_fi: list[int] = []
    new_fj: list[int] = []
    idx, n_ok = 0, len(flat_s)
    while idx < n_ok:
        j_end = idx + 1
        while j_end < n_ok and flat_s[j_end] == flat_s[idx]:
            j_end += 1
        ci, cj, tz = int(ni_s[idx]), int(nj_s[idx]), float(there_s[idx])
        if j_end - idx > 1 and float(np.ptp(there_s[idx:j_end])) > 1e-5:
            st.ambig[k] = st.done[k] = True
            return
        bottom = float(np.minimum(lh_s[idx:j_end], tz).max()) if lg is not None else tz
        if math.isnan(float(rg[ci, cj])) or (lg is not None and bottom > float(lg[ci, cj])):
            rg[ci, cj] = tz
            if lg is not None:
                lg[ci, cj] = bottom
            ez = float(eg[ci, cj])
            if not math.isnan(ez):
                diff = abs(ez - tz)
                if abs(diff - STEP_HEIGHT) < _Z_BORDER_EPS:
                    st.ambig[k] = st.done[k] = True
                    return
                if diff <= STEP_HEIGHT:
                    st.passed[k] = st.done[k] = True
                    return
            new_fi.append(ci)
            new_fj.append(cj)
        idx = j_end

    if new_fi:
        st.front_i[k], st.front_j[k] = np.array(new_fi, np.int32), np.array(new_fj, np.int32)
    else:
        st.done[k] = True


def _run_subbatch_bfs(  # noqa: PLR0917
    mesh: _GpuBoxwalkMesh,
    active_tri: jax.Array,
    tri_starts: npt.NDArray[np.int32],
    tri_ends: npt.NDArray[np.int32],
    link_ids: list[int],
    sources: npt.NDArray[np.float64],
    targets: npt.NDArray[np.float64],
    lows: npt.NDArray[np.float64],
    highs: npt.NDArray[np.float64],
    origins: npt.NDArray[np.float64],
    *,
    most_fall: float,
    most_rise: float,
    interpret: bool,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Run batched wavefront BFS for one sub-batch of links. Returns `(passed, ambiguous)`."""
    n_sub = len(link_ids)
    finite_rise = math.isfinite(most_rise)
    reached_maps: list[dict[tuple[int, int], float]] = [{} for _ in range(n_sub)]
    ends_maps: list[dict[tuple[int, int], float]] = [{} for _ in range(n_sub)]
    ambig = np.zeros(n_sub, np.bool_)

    _eval_places_pass(
        mesh,
        active_tri,
        tri_starts,
        tri_ends,
        link_ids,
        sources,
        targets,
        origins,
        [(k, s) for k in range(n_sub) for s in (0, 1)],
        reached_maps,
        ends_maps,
        ambig,
        use_half=False,
        interpret=interpret,
    )
    retry = [
        (k, s)
        for k in range(n_sub)
        if not ambig[k]
        for s in (0, 1)
        if (s == 0 and not reached_maps[k]) or (s == 1 and not ends_maps[k])
    ]
    _eval_places_pass(
        mesh,
        active_tri,
        tri_starts,
        tri_ends,
        link_ids,
        sources,
        targets,
        origins,
        retry,
        reached_maps,
        ends_maps,
        ambig,
        use_half=True,
        interpret=interpret,
    )
    st = _init_subbatch_state(link_ids, lows, highs, origins, reached_maps, ends_maps, ambig, finite_rise=finite_rise)

    while (wave := _expand_frontier_wave(st, origins)) is not None:
        ql, qni, qnj, qx, qy, qf, qlow = wave
        res_f, res_a = _eval_stand_queries(
            mesh, active_tri, tri_starts, tri_ends, q_link=ql, q_x=qx, q_y=qy, q_feet=qf, interpret=interpret
        )
        for k in range(n_sub):
            if not st.done[k]:
                st.front_i[k] = np.zeros(0, np.int32)
                st.front_j[k] = np.zeros(0, np.int32)
        splits = np.flatnonzero(np.diff(ql)) + 1
        for s_idx, e_idx in zip(
            np.concatenate([[0], splits]).tolist(), np.concatenate([splits, [len(ql)]]).tolist(), strict=True
        ):
            k = int(ql[s_idx])
            if res_a[s_idx:e_idx].any():
                st.ambig[k] = st.done[k] = True
            else:
                _scatter_link_wave(
                    st,
                    k,
                    qni[s_idx:e_idx],
                    qnj[s_idx:e_idx],
                    res_f[s_idx:e_idx],
                    qf[s_idx:e_idx],
                    qlow[s_idx:e_idx],
                    most_fall=most_fall,
                    most_rise=most_rise,
                    finite_rise=finite_rise,
                )

    return st.passed, st.ambig


def box_walks_many_gpu(
    triangles: MeshTriangles | npt.NDArray[np.float64],
    sources: npt.NDArray[np.float64],
    targets: npt.NDArray[np.float64],
    *,
    most_fall: float = FATAL_DROP,
    most_rise: float = math.inf,
    tri_bounds: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
    interpret: bool = False,
) -> npt.NDArray[np.bool_]:
    """Batched GPU `box_walks` across `L` links `(sources[l], targets[l])` with exact CPU fallback on borderline
    cases."""
    from mapgen.sim.boxwalk import box_walks  # noqa: PLC0415 - avoids circular import

    n_links = len(sources)
    if n_links == 0:
        return np.zeros(0, np.bool_)

    src = np.asarray(sources, np.float64).reshape(n_links, 4, 3)
    dst = np.asarray(targets, np.float64).reshape(n_links, 4, 3)

    if isinstance(triangles, MeshTriangles):
        gpu_mesh = get_gpu_boxwalk_mesh(triangles, interpret=interpret)
        cpu_tri = triangles.tri
        cpu_bounds: tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = (triangles.lo, triangles.hi)
    else:
        cpu_tri = np.asarray(triangles, np.float64)
        lo_in = None if tri_bounds is None else tri_bounds[0]
        hi_in = None if tri_bounds is None else tri_bounds[1]
        gpu_mesh = build_gpu_boxwalk_mesh(cpu_tri, lo_in, hi_in, interpret=interpret)
        cpu_bounds = tri_bounds

    if gpu_mesh.count == 0:
        return np.zeros(n_links, np.bool_)

    both = np.concatenate([src, dst], axis=1)
    lows, highs = both.min(axis=1) - _DETOUR, both.max(axis=1) + _DETOUR
    origins = src.mean(axis=1)
    pad = np.array([HULL_HALF_WIDTH, HULL_HALF_WIDTH, STANCE_HEIGHTS[0]], np.float64)
    lo_bounds, hi_bounds = lows - pad[None, :], highs + pad[None, :]

    result = np.zeros(n_links, np.bool_)
    ambiguous_links: list[int] = []

    for link_ids, tri_starts, tri_ends, active_tri_d, overflow in _filter_links_gpu(
        gpu_mesh, lo_bounds, hi_bounds, interpret=interpret
    ):
        ambiguous_links.extend(overflow)
        if not link_ids:
            continue
        sub_passed, sub_ambig = _run_subbatch_bfs(
            gpu_mesh,
            active_tri_d,
            tri_starts,
            tri_ends,
            link_ids,
            src,
            dst,
            lows,
            highs,
            origins,
            most_fall=most_fall,
            most_rise=most_rise,
            interpret=interpret,
        )
        for k, lid in enumerate(link_ids):
            if sub_ambig[k]:
                ambiguous_links.append(lid)
            else:
                result[lid] = bool(sub_passed[k])

    for lid in ambiguous_links:
        result[lid] = box_walks(
            cpu_tri,
            src[lid],
            dst[lid],
            most_fall=most_fall,
            most_rise=most_rise,
            tri_bounds=cpu_bounds,
        )
    return result


__all__ = [
    "PALLAS_BOXWALK_BLOCK",
    "box_walks_many_gpu",
    "build_gpu_boxwalk_mesh",
    "get_gpu_boxwalk_mesh",
    "gpu_boxwalk_available",
]
