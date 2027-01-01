"""Batched GPU ray-triangle intersection using a stackless linear BVH in JAX float32.

Builds a compact, DFS-threaded bounding volume hierarchy (BVH) once per static collision mesh on the
host, transfers the flat ``float32``/``int32`` node and leaf arrays to the JAX device, and traces
large batches of visibility (any-hit) or closest-hit (first-hit) rays in memory-bounded chunks using
``jax.lax.while_loop`` and Moller-Trumbore triangle intersection.

Precision and memory guarantees:
- All device arrays are ``float32`` / ``int32`` (zero ``enable_x64`` requirement). Coordinates are
  recentered around the mesh bounding-box midpoint in ``float64`` on the host before casting to
  ``float32`` so Hammer-unit world coordinates retain sub-millimeter precision.
- BVH node AABBs are conservatively padded so ``float32`` slab tests never falsely cull a hit.
- Rays are processed in fixed-size power-of-two chunks (at most ``RAY_CHUNK`` rays per launch),
  keeping peak VRAM well under 512 MiB even for 300k-triangle BSP meshes.
- Auto-detected when a JAX accelerator is active (and ``MAPGEN_SIM_DEVICE != "cpu"``), overridable
  via ``MAPGEN_GPU_RAYTRACE`` (``auto``, ``1``/``on``/``true``, or ``0``/``off``/``false``).
"""

from __future__ import annotations

import functools
import importlib
import os
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from jax.experimental import pallas as pl

from mapgen.sim import jaxcache

jaxcache.configure()

# Environment variable controlling JAX BVH raytracing: "auto" (default), "1"/"on"/"true", or "0"/"off"/"false".
GPU_RAYTRACE_ENV: Final = "MAPGEN_GPU_RAYTRACE"
_SIM_DEVICE_ENV: Final = "MAPGEN_SIM_DEVICE"

# Triangles stored per BVH leaf (padded with degenerate zero-area triangles so leaf tests are branch-free).
LEAF_SIZE: Final = 4
# Maximum rays traced per compiled device call (bounds VRAM well below 512 MiB).
RAY_CHUNK: Final = 65_536
# Fixed chunk size for GPU `solid_faces` queries (1 compiled binary total with runtime `n_active`).
SOLID_RAY_CHUNK: Final = 65_536
# Minimum padded ray batch size so XLA compiles only a small set of static shapes.
MIN_RAY_BATCH: Final = 64
# Minimum padded BVH node and leaf counts (power-of-two padded on device so similar meshes share one XLA program).
MIN_BVH_NODES: Final = 64
MIN_BVH_LEAVES: Final = 64
# Rays processed per Pallas-Triton program for closest-hit BVH traversal (power of 2).
PALLAS_RAY_BLOCK: Final = 64
# Rays processed per Pallas-Triton program for inside-solid BVH traversal (1 warp = 32 lanes, zero cross-warp sync).
PALLAS_INSIDE_BLOCK: Final = 32
# Grid-metadata padding ladder for GPU-native grid-point generation in `inside_solid_faces_grids`.
_GRID_SPEC_LADDER: Final[tuple[int, ...]] = (16, 64, 256, 1024)
# Maximum number of `SOLID_RAY_CHUNK` chunks queued before host readback to pipeline launches cleanly.
_INSIDE_PIPELINE_CHUNKS: Final = 4
# Maximum number of `RAY_CHUNK` chunks queued before host readback in batched any-hit / pair visibility.
_ANY_HIT_PIPELINE_CHUNKS: Final = 4
# Pair wave size for GPU-native area-pair visibility (bounds host RAM and VRAM).
PAIR_CHUNK: Final = 65_536
# Borderline tolerances for flagging ambiguous float32 inside-solid queries for exact float64 CPU re-check.
_BARY_BORDER_EPS: Final = 2e-4
_T_BORDER_EPS: Final = 1e-3
_DET_BORDER_EPS: Final = 1e-7
_TOUCH_BORDER_EPS: Final = 1e-3
_FACE_TIE_EPS: Final = 1e-4
# Serializes JAX device uploads and kernel launches so worker threads never race on the accelerator.
JAX_DEVICE_LOCK: Final = threading.RLock()
_JAX_LOCK: Final = JAX_DEVICE_LOCK
# Auto-mode minimum batch size to amortize BVH build and device launch latency (large sight batches only).
AUTO_MIN_RAYS: Final = 32_768
# Segment endpoint inset matching `mapgen.geometry.collision._RAY_EPSILON`.
RAY_EPSILON: Final = 0.01
# Conservative AABB inflation in world units to prevent float32 slab false-misses.
_AABB_PAD: Final = 1e-3
# Barycentric edge tolerance for watertight triangle hits in float32.
_BARY_EPS: Final = 1e-5
# Minimum |determinant| to consider a ray non-parallel to a triangle.
_DET_EPS: Final = 1e-8
# Maximum inverse-direction magnitude replacing division by zero in slab tests.
_INV_DIR_MAX: Final = 1e12

_TRUTHY: Final = frozenset({"1", "true", "on", "yes"})
_FALSY: Final = frozenset({"0", "false", "off", "no"})


def gpu_raytrace_mode(environ: dict[str, str] | os._Environ[str] | None = None) -> str:
    """Return normalized mode: ``'on'``, ``'off'``, or ``'auto'``."""
    env = os.environ if environ is None else environ
    raw = env.get(GPU_RAYTRACE_ENV, "").strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in _TRUTHY:
        return "on"
    if raw in _FALSY:
        return "off"
    raise ValueError(f"{GPU_RAYTRACE_ENV} must be 'auto', '1'/'on'/'true', or '0'/'off'/'false', got {raw!r}")


def gpu_raytrace_enabled(
    *,
    ray_count: int | None = None,
    environ: dict[str, str] | os._Environ[str] | None = None,
) -> bool:
    """Whether batched JAX BVH raytracing should be used for a call of ``ray_count`` rays.

    In ``'on'`` mode returns ``True`` regardless of backend or batch size (useful for parity tests
    on CPU). In ``'off'`` mode always returns ``False``. In ``'auto'`` mode returns ``True`` when
    JAX has a non-CPU default backend, ``MAPGEN_SIM_DEVICE`` is not pinned to ``'cpu'``, and
    ``ray_count`` (when provided) is at least ``AUTO_MIN_RAYS``.
    """
    env = os.environ if environ is None else environ
    mode = gpu_raytrace_mode(env)
    if mode == "off":
        return False
    if mode == "on":
        return True
    if env.get(_SIM_DEVICE_ENV, "").strip().lower() == "cpu":
        return False
    if ray_count is not None and ray_count < AUTO_MIN_RAYS:
        return False
    return jax.default_backend() != "cpu"


@dataclass(frozen=True)
class LinearBVH:
    """Flat, DFS-threaded BVH arrays ready for device transfer and stackless traversal."""

    origin: npt.NDArray[np.float64]  # (3,) world midpoint subtracted before float32 cast
    bmin: npt.NDArray[np.float32]  # (N, 3) padded node lower bounds
    bmax: npt.NDArray[np.float32]  # (N, 3) padded node upper bounds
    miss_next: npt.NDArray[np.int32]  # (N,) next node index on miss or after leaf (-1 terminates)
    leaf_idx: npt.NDArray[np.int32]  # (N,) index into leaf arrays, or -1 for internal nodes
    leaf_v0: npt.NDArray[np.float32]  # (L, LEAF_SIZE, 3)
    leaf_e1: npt.NDArray[np.float32]  # (L, LEAF_SIZE, 3)
    leaf_e2: npt.NDArray[np.float32]  # (L, LEAF_SIZE, 3)
    leaf_faces: npt.NDArray[np.int32]  # (L, LEAF_SIZE) original face index, or -1 for padding


def _build_bvh_nodes_exact(
    tri_min: npt.NDArray[np.float32],
    tri_max: npt.NDArray[np.float32],
    centroids: npt.NDArray[np.float32],
) -> tuple[
    npt.NDArray[np.float32],
    npt.NDArray[np.float32],
    npt.NDArray[np.int32],
    npt.NDArray[np.int32],
    list[npt.NDArray[np.int32]],
]:
    """Build a DFS pre-order stackless BVH with exact subtree escape (``miss_next``) pointers."""
    num_tris = len(tri_min)
    order = np.arange(num_tris, dtype=np.int32)
    bmin_list: list[npt.NDArray[np.float32]] = []
    bmax_list: list[npt.NDArray[np.float32]] = []
    leaf_idx_list: list[int] = []
    leaf_tri_ids: list[npt.NDArray[np.int32]] = []
    # For each node, track its parent and whether it is a left child, plus right_child index of internal nodes.
    parent_list: list[int] = []
    is_left_list: list[bool] = []
    right_child_list: list[int] = []

    # Stack items: (start, end, parent_idx, is_left)
    stack: list[tuple[int, int, int, bool]] = [(0, num_tris, -1, False)]
    while stack:
        start, end, parent_idx, is_left = stack.pop()
        node_idx = len(bmin_list)
        if parent_idx >= 0 and not is_left:
            right_child_list[parent_idx] = node_idx
        sub = order[start:end]
        bmin_list.append(tri_min[sub].min(axis=0) - np.float32(_AABB_PAD))
        bmax_list.append(tri_max[sub].max(axis=0) + np.float32(_AABB_PAD))
        parent_list.append(parent_idx)
        is_left_list.append(is_left)
        right_child_list.append(-1)

        count = end - start
        if count <= LEAF_SIZE:
            leaf_idx_list.append(len(leaf_tri_ids))
            leaf_tri_ids.append(sub.copy())
            continue
        leaf_idx_list.append(-1)
        c_sub = centroids[sub]
        extent = c_sub.max(axis=0) - c_sub.min(axis=0)
        axis = int(np.argmax(extent))
        mid = count // 2
        if extent[axis] > 0.0:
            part = np.argpartition(c_sub[:, axis], mid)
            order[start:end] = sub[part]
        split = start + mid
        # Push right first, left second -> left is always allocated at `node_idx + 1`.
        stack.append((split, end, node_idx, False))
        stack.append((start, split, node_idx, True))

    # Compute exact DFS miss_next in pre-order (parents always precede children):
    # - root (node 0): miss_next = -1
    # - left child of p: miss_next = right_child[p]
    # - right child of p: miss_next = miss_next[p]
    num_nodes = len(bmin_list)
    miss_next = np.full(num_nodes, -1, dtype=np.int32)
    for idx in range(1, num_nodes):
        p = parent_list[idx]
        miss_next[idx] = right_child_list[p] if is_left_list[idx] else miss_next[p]

    return (
        np.asarray(bmin_list, dtype=np.float32),
        np.asarray(bmax_list, dtype=np.float32),
        miss_next,
        np.asarray(leaf_idx_list, dtype=np.int32),
        leaf_tri_ids,
    )


def build_bvh(vertices: npt.ArrayLike, faces: npt.ArrayLike, *, face_ids: npt.ArrayLike | None = None) -> LinearBVH:
    """Build a stackless float32 linear BVH from triangle mesh ``vertices`` (V, 3) and ``faces`` (F, 3).

    When ``face_ids`` (F,) is provided, leaf entries store those original face indices instead of ``0..F-1``.
    """
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris_idx = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(tris_idx) == 0:
        return LinearBVH(
            origin=np.zeros(3, dtype=np.float64),
            bmin=np.zeros((0, 3), dtype=np.float32),
            bmax=np.zeros((0, 3), dtype=np.float32),
            miss_next=np.zeros(0, dtype=np.int32),
            leaf_idx=np.zeros(0, dtype=np.int32),
            leaf_v0=np.zeros((0, LEAF_SIZE, 3), dtype=np.float32),
            leaf_e1=np.zeros((0, LEAF_SIZE, 3), dtype=np.float32),
            leaf_e2=np.zeros((0, LEAF_SIZE, 3), dtype=np.float32),
            leaf_faces=np.zeros((0, LEAF_SIZE), dtype=np.int32),
        )
    mapped_faces = None if face_ids is None else np.asarray(face_ids, dtype=np.int32).reshape(-1)
    tri_world = verts[tris_idx]  # (F, 3, 3) float64
    world_min = tri_world.min(axis=(0, 1))
    world_max = tri_world.max(axis=(0, 1))
    origin = 0.5 * (world_min + world_max)
    tri_local = (tri_world - origin[None, None, :]).astype(np.float32)
    tri_min = tri_local.min(axis=1)
    tri_max = tri_local.max(axis=1)
    centroids = tri_local.mean(axis=1)

    bmin, bmax, miss_next, leaf_idx, leaf_tri_ids = _build_bvh_nodes_exact(tri_min, tri_max, centroids)
    num_leaves = len(leaf_tri_ids)
    leaf_v0 = np.zeros((num_leaves, LEAF_SIZE, 3), dtype=np.float32)
    leaf_e1 = np.zeros((num_leaves, LEAF_SIZE, 3), dtype=np.float32)
    leaf_e2 = np.zeros((num_leaves, LEAF_SIZE, 3), dtype=np.float32)
    leaf_faces = np.full((num_leaves, LEAF_SIZE), -1, dtype=np.int32)
    for lid, sub in enumerate(leaf_tri_ids):
        k = len(sub)
        v0 = tri_local[sub, 0]
        leaf_v0[lid, :k] = v0
        leaf_e1[lid, :k] = tri_local[sub, 1] - v0
        leaf_e2[lid, :k] = tri_local[sub, 2] - v0
        leaf_faces[lid, :k] = sub if mapped_faces is None else mapped_faces[sub]
    return LinearBVH(
        origin=origin,
        bmin=bmin,
        bmax=bmax,
        miss_next=miss_next,
        leaf_idx=leaf_idx,
        leaf_v0=leaf_v0,
        leaf_e1=leaf_e1,
        leaf_e2=leaf_e2,
        leaf_faces=leaf_faces,
    )


def _safe_inv_dir(dirs: jax.Array) -> jax.Array:
    """Component-wise reciprocal of ray direction, clamped safely near zero to avoid NaN."""
    nonzero = jnp.abs(dirs) > jnp.float32(1.0 / _INV_DIR_MAX)
    safe = jnp.where(nonzero, dirs, jnp.float32(1.0))
    fallback = jnp.where(dirs >= jnp.float32(0.0), jnp.float32(_INV_DIR_MAX), jnp.float32(-_INV_DIR_MAX))
    return jnp.where(nonzero, jnp.float32(1.0) / safe, fallback)


def _xla_any_hit_leaf_test(
    leaf_data: tuple[jax.Array, jax.Array, jax.Array],
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
    *,
    test_leaf: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate any-hit Moller-Trumbore, clean interior hit, and borderline flags across ``LEAF_SIZE`` triangles."""
    v0, e1, e2 = leaf_data
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    bary_eps, det_eps = jnp.float32(_BARY_EPS), jnp.float32(_DET_EPS)
    neg_bary_b, pos_bary_b = jnp.float32(-_BARY_BORDER_EPS), jnp.float32(1.0 + _BARY_BORDER_EPS)
    bary_lo_b, bary_hi_b = jnp.float32(_BARY_BORDER_EPS), jnp.float32(1.0 - _BARY_BORDER_EPS)
    neg_t_b, pos_t_b = jnp.float32(-_T_BORDER_EPS), jnp.float32(_T_BORDER_EPS)
    det_b = jnp.float32(_DET_BORDER_EPS)

    pvec = jnp.cross(dirs[:, None, :], e2)
    det = jnp.sum(e1 * pvec, axis=-1)
    abs_det = jnp.abs(det)
    valid_det = abs_det > det_eps
    inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
    tvec = origins[:, None, :] - v0
    u = jnp.sum(tvec * pvec, axis=-1) * inv_det
    qvec = jnp.cross(tvec, e1)
    v = jnp.sum(dirs[:, None, :] * qvec, axis=-1) * inv_det
    t = jnp.sum(e2 * qvec, axis=-1) * inv_det
    uv = u + v
    tri_hit = (
        valid_det & (u >= -bary_eps) & (v >= -bary_eps) & (uv <= one + bary_eps) & (t >= zero) & (t < t_maxs[:, None])
    )
    clean_tri = (
        (abs_det > det_b)
        & (u > bary_lo_b)
        & (v > bary_lo_b)
        & (uv < bary_hi_b)
        & (t > pos_t_b)
        & (t < t_maxs[:, None] - pos_t_b)
    )
    wide_bary = (u >= neg_bary_b) & (v >= neg_bary_b) & (uv <= pos_bary_b)
    near_edge = (u <= bary_lo_b) | (v <= bary_lo_b) | (uv >= bary_hi_b)
    near_t0 = (t >= neg_t_b) & (t <= pos_t_b)
    near_tmax = jnp.abs(t - t_maxs[:, None]) <= pos_t_b
    near_det = (abs_det > zero) & (abs_det <= det_b)
    tri_border = near_det | (
        valid_det & wide_bary & (t >= neg_t_b) & (t <= t_maxs[:, None] + pos_t_b) & (near_edge | near_t0 | near_tmax)
    )
    return (
        test_leaf & jnp.any(tri_hit, axis=-1),
        test_leaf & jnp.any(clean_tri, axis=-1),
        test_leaf & jnp.any(tri_border, axis=-1),
    )


@jax.jit
def _trace_any_hit_kernel(  # noqa: PLR0917
    bmin: jax.Array,
    bmax: jax.Array,
    miss_next: jax.Array,
    leaf_idx: jax.Array,
    leaf_v0: jax.Array,
    leaf_e1: jax.Array,
    leaf_e2: jax.Array,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(hit, borderline)`` indicating whether each ray hits any triangle in ``[0, t_max)``."""
    num_rays = origins.shape[0]
    max_steps = jnp.int32(bmin.shape[0])
    inv_dirs = _safe_inv_dir(dirs)
    zero = jnp.float32(0.0)
    cull_t = t_maxs + jnp.float32(_T_BORDER_EPS)

    active_init = t_maxs > zero
    init_state = (
        jnp.where(active_init, jnp.int32(0), jnp.int32(-1)),
        jnp.zeros((num_rays,), dtype=jnp.bool_),
        jnp.zeros((num_rays,), dtype=jnp.bool_),
        jnp.zeros((num_rays,), dtype=jnp.bool_),
        jnp.int32(0),
    )

    def cond(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        node, _, clean_hit, _, step = state
        return jnp.any((node >= 0) & (~clean_hit)) & (step < max_steps)

    def body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        node, hit, clean_hit, border, step = state
        active = (node >= 0) & (~clean_hit)
        safe_node = jnp.maximum(node, jnp.int32(0))

        t0 = (bmin[safe_node] - origins) * inv_dirs
        t1 = (bmax[safe_node] - origins) * inv_dirs
        tmin = jnp.maximum(
            jnp.maximum(jnp.minimum(t0[:, 0], t1[:, 0]), jnp.minimum(t0[:, 1], t1[:, 1])),
            jnp.minimum(t0[:, 2], t1[:, 2]),
        )
        tmax = jnp.minimum(
            jnp.minimum(jnp.maximum(t0[:, 0], t1[:, 0]), jnp.maximum(t0[:, 1], t1[:, 1])),
            jnp.maximum(t0[:, 2], t1[:, 2]),
        )
        aabb_hit = active & (tmax >= jnp.maximum(tmin, zero)) & (tmin <= cull_t)

        lidx = leaf_idx[safe_node]
        is_leaf = lidx >= 0
        test_leaf = aabb_hit & is_leaf
        safe_lidx = jnp.maximum(lidx, jnp.int32(0))
        leaf_hit, leaf_clean, leaf_border = _xla_any_hit_leaf_test(
            (leaf_v0[safe_lidx], leaf_e1[safe_lidx], leaf_e2[safe_lidx]),
            origins,
            dirs,
            t_maxs,
            test_leaf=test_leaf,
        )
        next_node = jnp.where(
            (~active) | leaf_clean,
            jnp.int32(-1),
            jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node]),
        )
        return next_node, hit | leaf_hit, clean_hit | leaf_clean, border | leaf_border, step + jnp.int32(1)

    _, final_hit, final_clean, final_border, _ = jax.lax.while_loop(cond, body, init_state)
    is_borderline = (active_init & (~final_clean) & (final_border | final_hit)).astype(jnp.uint8)
    return final_hit, is_borderline


def _xla_first_hit_leaf_test(
    leaf_data: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
    *,
    test_leaf: jax.Array,
    best_state: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Evaluate closest-hit Moller-Trumbore and borderline flags across ``LEAF_SIZE`` triangles in pure JAX."""
    v0, e1, e2, f_ids = leaf_data
    best_t, best_face, border_t = best_state
    zero, one, big_t, big_t_hit = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(_BIG_T), jnp.float32(_BIG_T_HIT)
    bary_eps, det_eps = jnp.float32(_BARY_EPS), jnp.float32(_DET_EPS)
    neg_bary_b, pos_bary_b = jnp.float32(-_BARY_BORDER_EPS), jnp.float32(1.0 + _BARY_BORDER_EPS)
    bary_lo_b, bary_hi_b = jnp.float32(_BARY_BORDER_EPS), jnp.float32(1.0 - _BARY_BORDER_EPS)
    neg_t_b, pos_t_b = jnp.float32(-_T_BORDER_EPS), jnp.float32(_T_BORDER_EPS)

    pvec = jnp.cross(dirs[:, None, :], e2)
    det = jnp.sum(e1 * pvec, axis=-1)
    abs_det = jnp.abs(det)
    valid_det = abs_det > det_eps
    inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
    tvec = origins[:, None, :] - v0
    u = jnp.sum(tvec * pvec, axis=-1) * inv_det
    qvec = jnp.cross(tvec, e1)
    v = jnp.sum(dirs[:, None, :] * qvec, axis=-1) * inv_det
    t = jnp.sum(e2 * qvec, axis=-1) * inv_det
    uv = u + v
    base_hit = (
        test_leaf[:, None] & valid_det & (u >= -bary_eps) & (v >= -bary_eps) & (uv <= one + bary_eps) & (t >= zero)
    )
    cand_t = jnp.where(base_hit & (t < best_t[:, None]), t, big_t)
    min_slot = jnp.argmin(cand_t, axis=-1)
    min_t = jnp.take_along_axis(cand_t, min_slot[:, None], axis=-1)[:, 0]
    improved = min_t < best_t
    slot_face = jnp.take_along_axis(f_ids, min_slot[:, None], axis=-1)[:, 0]
    new_best_t = jnp.where(improved, min_t, best_t)
    new_best_face = jnp.where(improved, slot_face, best_face)

    wide_bary = (u >= neg_bary_b) & (v >= neg_bary_b) & (uv <= pos_bary_b)
    near_edge = (u <= bary_lo_b) | (v <= bary_lo_b) | (uv >= bary_hi_b)
    near_t0 = (t >= neg_t_b) & (t <= pos_t_b)
    near_tmax = (t_maxs[:, None] < big_t_hit) & (jnp.abs(t - t_maxs[:, None]) <= pos_t_b)
    near_det = (abs_det > zero) & (abs_det <= jnp.float32(_DET_BORDER_EPS))
    real_tri = test_leaf[:, None] & (f_ids >= jnp.int32(0))
    tri_border = real_tri & (near_det | (valid_det & wide_bary & (t >= neg_t_b) & (near_edge | near_t0 | near_tmax)))
    face_tie = (
        base_hit
        & (new_best_face[:, None] >= jnp.int32(0))
        & (f_ids != new_best_face[:, None])
        & (jnp.abs(t - new_best_t[:, None]) <= jnp.float32(_FACE_TIE_EPS))
    )
    cand_bt = jnp.where(tri_border | face_tie, jnp.where(near_det, zero, jnp.maximum(t, zero)), big_t)
    new_border_t = jnp.minimum(border_t, jnp.min(cand_bt, axis=-1))
    return new_best_t, new_best_face, new_border_t


@jax.jit
def _trace_first_hit_kernel(  # noqa: PLR0917
    bmin: jax.Array,
    bmax: jax.Array,
    miss_next: jax.Array,
    leaf_idx: jax.Array,
    leaf_v0: jax.Array,
    leaf_e1: jax.Array,
    leaf_e2: jax.Array,
    leaf_faces: jax.Array,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Return ``(face_idx, borderline)`` for the closest hit in ``[0, t_max)`` (``-1`` if none)."""
    num_rays = origins.shape[0]
    max_steps = jnp.int32(bmin.shape[0])
    inv_dirs = _safe_inv_dir(dirs)
    zero = jnp.float32(0.0)
    pos_t_b = jnp.float32(_T_BORDER_EPS)
    big_t = jnp.float32(_BIG_T)
    big_t_hit = jnp.float32(_BIG_T_HIT)

    active_init = t_maxs > zero
    init_state = (
        jnp.where(active_init, jnp.int32(0), jnp.int32(-1)),
        jnp.minimum(t_maxs, big_t),
        jnp.full((num_rays,), jnp.int32(-1), dtype=jnp.int32),
        jnp.full((num_rays,), big_t, dtype=jnp.float32),
        jnp.int32(0),
    )

    def cond(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        return jnp.any(state[0] >= 0) & (state[4] < max_steps)

    def body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        node, best_t, best_face, border_t, step = state
        active = node >= 0
        safe_node = jnp.maximum(node, jnp.int32(0))
        cull_t = jnp.minimum(best_t + pos_t_b, big_t)

        t0 = (bmin[safe_node] - origins) * inv_dirs
        t1 = (bmax[safe_node] - origins) * inv_dirs
        tmin = jnp.maximum(
            jnp.maximum(jnp.minimum(t0[:, 0], t1[:, 0]), jnp.minimum(t0[:, 1], t1[:, 1])),
            jnp.minimum(t0[:, 2], t1[:, 2]),
        )
        tmax = jnp.minimum(
            jnp.minimum(jnp.maximum(t0[:, 0], t1[:, 0]), jnp.maximum(t0[:, 1], t1[:, 1])),
            jnp.maximum(t0[:, 2], t1[:, 2]),
        )
        aabb_hit = active & (tmax >= jnp.maximum(tmin, zero)) & (tmin <= cull_t)

        lidx = leaf_idx[safe_node]
        is_leaf = lidx >= 0
        test_leaf = aabb_hit & is_leaf
        safe_lidx = jnp.maximum(lidx, jnp.int32(0))
        new_best_t, new_best_face, new_border_t = _xla_first_hit_leaf_test(
            (leaf_v0[safe_lidx], leaf_e1[safe_lidx], leaf_e2[safe_lidx], leaf_faces[safe_lidx]),
            origins,
            dirs,
            t_maxs,
            test_leaf=test_leaf,
            best_state=(best_t, best_face, border_t),
        )
        next_node = jnp.where(
            ~active,
            jnp.int32(-1),
            jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node]),
        )
        return next_node, new_best_t, new_best_face, new_border_t, step + jnp.int32(1)

    _, final_best_t, final_face, final_border_t, _ = jax.lax.while_loop(cond, body, init_state)
    is_borderline = (active_init & (final_border_t < big_t_hit) & (final_border_t <= final_best_t + pos_t_b)).astype(
        jnp.uint8
    )
    return final_face, is_borderline


def _pallas_triton_available() -> bool:
    """Return ``True`` only when running on a GPU backend and Pallas-Triton imports cleanly."""
    try:
        if jax.default_backend() != "gpu":
            return False
        importlib.import_module("jax.experimental.pallas.triton")
    except Exception:
        return False
    return True


def _any_lane_triton(mask: jax.Array) -> jax.Array:
    """Triton-safe reduction equivalent to ``jnp.any(mask)``."""
    return jnp.max(mask.astype(jnp.int32)) > jnp.int32(0)


def _pallas_slab_hit_face(
    bmin_ref: Any,
    bmax_ref: Any,
    safe_node: jax.Array,
    active: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_inv_dir: tuple[jax.Array, jax.Array, jax.Array],
    best_t: jax.Array,
    load_fn: Any,
) -> jax.Array:
    """Masked slab AABB intersection check for ``PALLAS_RAY_BLOCK`` rays."""
    ox, oy, oz = ray_orig
    idx, idy, idz = ray_inv_dir
    zero = jnp.float32(0.0)
    tx0 = (load_fn(bmin_ref.at[safe_node, 0], mask=active, other=zero) - ox) * idx
    tx1 = (load_fn(bmax_ref.at[safe_node, 0], mask=active, other=zero) - ox) * idx
    ty0 = (load_fn(bmin_ref.at[safe_node, 1], mask=active, other=zero) - oy) * idy
    ty1 = (load_fn(bmax_ref.at[safe_node, 1], mask=active, other=zero) - oy) * idy
    tz0 = (load_fn(bmin_ref.at[safe_node, 2], mask=active, other=zero) - oz) * idz
    tz1 = (load_fn(bmax_ref.at[safe_node, 2], mask=active, other=zero) - oz) * idz
    t_lo = jnp.maximum(jnp.maximum(jnp.minimum(tx0, tx1), jnp.minimum(ty0, ty1)), jnp.minimum(tz0, tz1))
    t_hi = jnp.minimum(jnp.minimum(jnp.maximum(tx0, tx1), jnp.maximum(ty0, ty1)), jnp.maximum(tz0, tz1))
    return active & (t_hi >= jnp.maximum(t_lo, zero)) & (t_lo <= best_t)


def _pallas_leaf_closest_face(
    leaf_refs: tuple[Any, Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    best_state: tuple[jax.Array, jax.Array, jax.Array],
    tmax: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Test ``LEAF_SIZE`` triangles per lane in registers and retain closest ``(t, face_id, border_t)``."""
    leaf_v0_ref, leaf_e1_ref, leaf_e2_ref, leaf_faces_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    neg_bary, pos_bary, det_eps = jnp.float32(-_BARY_EPS), jnp.float32(1.0 + _BARY_EPS), jnp.float32(_DET_EPS)
    neg_bary_b, pos_bary_b = jnp.float32(-_BARY_BORDER_EPS), jnp.float32(1.0 + _BARY_BORDER_EPS)
    bary_lo_b, bary_hi_b = jnp.float32(_BARY_BORDER_EPS), jnp.float32(1.0 - _BARY_BORDER_EPS)
    neg_t_b, pos_t_b = jnp.float32(-_T_BORDER_EPS), jnp.float32(_T_BORDER_EPS)
    det_b = jnp.float32(_DET_BORDER_EPS)
    face_tie_b = jnp.float32(_FACE_TIE_EPS)
    big_t_hit = jnp.float32(_BIG_T_HIT)
    cur_t, cur_face, cur_border_t = best_state
    finite_tmax = tmax < big_t_hit
    for k in range(LEAF_SIZE):
        v0x = load_fn(leaf_v0_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        v0y = load_fn(leaf_v0_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        v0z = load_fn(leaf_v0_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e1x = load_fn(leaf_e1_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e1y = load_fn(leaf_e1_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e1z = load_fn(leaf_e1_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e2x = load_fn(leaf_e2_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e2y = load_fn(leaf_e2_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e2z = load_fn(leaf_e2_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        f_id = load_fn(leaf_faces_ref.at[safe_lidx, k], mask=test_leaf, other=jnp.int32(-1))

        px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        abs_det = jnp.abs(det)
        valid_det = abs_det > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
        tx, ty, tz = ox - v0x, oy - v0y, oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
        uv = u + v
        base_hit = test_leaf & valid_det & (u >= neg_bary) & (v >= neg_bary) & (uv <= pos_bary) & (t >= zero)

        wide_bary = (u >= neg_bary_b) & (v >= neg_bary_b) & (uv <= pos_bary_b)
        near_edge = (u <= bary_lo_b) | (v <= bary_lo_b) | (uv >= bary_hi_b)
        near_t0 = (t >= neg_t_b) & (t <= pos_t_b)
        near_tmax = finite_tmax & (jnp.abs(t - tmax) <= pos_t_b)
        near_det = (abs_det > zero) & (abs_det <= det_b)
        real_tri = test_leaf & (f_id >= jnp.int32(0))
        tri_border = real_tri & (
            near_det | (valid_det & wide_bary & (t >= neg_t_b) & (near_edge | near_t0 | near_tmax))
        )
        face_tie = base_hit & (cur_face >= jnp.int32(0)) & (f_id != cur_face) & (jnp.abs(t - cur_t) <= face_tie_b)
        cand_bt = jnp.where(near_det, zero, jnp.maximum(t, zero))
        cur_border_t = jnp.where(tri_border | face_tie, jnp.minimum(cur_border_t, cand_bt), cur_border_t)

        tri_hit = base_hit & (t < cur_t)
        cur_t = jnp.where(tri_hit, t, cur_t)
        cur_face = jnp.where(tri_hit, f_id, cur_face)
    return cur_t, cur_face, cur_border_t


def _make_first_hit_face_pallas_kernel(num_rays: int, num_nodes: int) -> Any:
    """Build a fused Pallas-Triton closest-hit BVH kernel returning ``(face_idx, borderline)``."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        bmin_ref: Any,
        bmax_ref: Any,
        miss_next_ref: Any,
        leaf_idx_ref: Any,
        leaf_v0_ref: Any,
        leaf_e1_ref: Any,
        leaf_e2_ref: Any,
        leaf_faces_ref: Any,
        origins_ref: Any,
        dirs_ref: Any,
        inv_dirs_ref: Any,
        t_maxs_ref: Any,
        out_face_ref: Any,
        out_border_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        ray_idx = pid * jnp.int32(PALLAS_RAY_BLOCK) + jnp.arange(0, PALLAS_RAY_BLOCK, dtype=jnp.int32)
        in_bounds = ray_idx < jnp.int32(num_rays)
        safe_ray = jnp.minimum(ray_idx, jnp.int32(num_rays - 1))
        zero = jnp.float32(0.0)
        pos_t_b = jnp.float32(_T_BORDER_EPS)
        big_t = jnp.float32(_BIG_T)
        big_t_hit = jnp.float32(_BIG_T_HIT)
        tmax = load_fn(t_maxs_ref.at[safe_ray], mask=in_bounds, other=zero)
        active_init = in_bounds & (tmax > zero)
        init_best_t = jnp.minimum(tmax, big_t)

        ray_orig = (
            load_fn(origins_ref.at[safe_ray, 0], mask=active_init, other=zero),
            load_fn(origins_ref.at[safe_ray, 1], mask=active_init, other=zero),
            load_fn(origins_ref.at[safe_ray, 2], mask=active_init, other=zero),
        )
        ray_dir = (
            load_fn(dirs_ref.at[safe_ray, 0], mask=active_init, other=zero),
            load_fn(dirs_ref.at[safe_ray, 1], mask=active_init, other=zero),
            load_fn(dirs_ref.at[safe_ray, 2], mask=active_init, other=zero),
        )
        ray_inv = (
            load_fn(inv_dirs_ref.at[safe_ray, 0], mask=active_init, other=zero),
            load_fn(inv_dirs_ref.at[safe_ray, 1], mask=active_init, other=zero),
            load_fn(inv_dirs_ref.at[safe_ray, 2], mask=active_init, other=zero),
        )
        leaf_refs = (leaf_v0_ref, leaf_e1_ref, leaf_e2_ref, leaf_faces_ref)
        max_steps = jnp.int32(num_nodes)
        init_node = jnp.where(active_init, jnp.int32(0), jnp.int32(-1))
        init_face = jnp.full((PALLAS_RAY_BLOCK,), jnp.int32(-1), dtype=jnp.int32)
        init_border_t = jnp.full((PALLAS_RAY_BLOCK,), big_t, dtype=jnp.float32)

        def body(
            state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            node, best_t, best_face, border_t, step = state
            active = node >= jnp.int32(0)
            safe_node = jnp.maximum(node, jnp.int32(0))
            cull_t = jnp.minimum(best_t + pos_t_b, big_t)
            aabb_hit = _pallas_slab_hit_face(
                bmin_ref,
                bmax_ref,
                safe_node,
                active,
                ray_orig=ray_orig,
                ray_inv_dir=ray_inv,
                best_t=cull_t,
                load_fn=load_fn,
            )
            lidx = load_fn(leaf_idx_ref.at[safe_node], mask=active, other=jnp.int32(-1))
            mnext = load_fn(miss_next_ref.at[safe_node], mask=active, other=jnp.int32(-1))
            is_leaf = lidx >= jnp.int32(0)
            test_leaf = aabb_hit & is_leaf
            new_t, new_face, new_border_t = jax.lax.cond(
                _any_lane_triton(test_leaf),
                lambda: _pallas_leaf_closest_face(
                    leaf_refs,
                    jnp.maximum(lidx, jnp.int32(0)),
                    test_leaf,
                    (best_t, best_face, border_t),
                    tmax,
                    ray_orig=ray_orig,
                    ray_dir=ray_dir,
                    load_fn=load_fn,
                ),
                lambda: (best_t, best_face, border_t),
            )
            next_node = jnp.where(~active, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext))
            return next_node, new_t, new_face, new_border_t, step + jnp.int32(1)

        _, final_best_t, final_face, final_border_t, _ = jax.lax.while_loop(
            lambda st: _any_lane_triton(st[0] >= jnp.int32(0)) & (st[4] < max_steps),
            body,
            (init_node, init_best_t, init_face, init_border_t, jnp.int32(0)),
        )
        final_border = (active_init & (final_border_t < big_t_hit) & (final_border_t <= final_best_t + pos_t_b)).astype(
            jnp.uint8
        )
        store_fn(out_face_ref.at[safe_ray], final_face, mask=in_bounds)
        store_fn(out_border_ref.at[safe_ray], final_border, mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("interpret",))
def _trace_first_hit_pallas(  # noqa: PLR0917
    bmin: jax.Array,
    bmax: jax.Array,
    miss_next: jax.Array,
    leaf_idx: jax.Array,
    leaf_v0: jax.Array,
    leaf_e1: jax.Array,
    leaf_e2: jax.Array,
    leaf_faces: jax.Array,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Trace closest-hit face indices and borderline flags via a fused Pallas-Triton BVH kernel."""
    num_rays = int(origins.shape[0])
    num_nodes = int(bmin.shape[0])
    num_blocks = (num_rays + PALLAS_RAY_BLOCK - 1) // PALLAS_RAY_BLOCK
    inv_dirs = _safe_inv_dir(dirs)
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=2)
    )
    out_face, out_border = pl.pallas_call(
        _make_first_hit_face_pallas_kernel(num_rays, num_nodes),
        out_shape=(
            jax.ShapeDtypeStruct((num_rays,), jnp.int32),
            jax.ShapeDtypeStruct((num_rays,), jnp.uint8),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="gpu_raytrace_first_hit_face_pallas",
    )(bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, origins, dirs, inv_dirs, t_maxs)
    return out_face, out_border


def _pallas_leaf_any_hit(
    leaf_refs: tuple[Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    t_max: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Test ``LEAF_SIZE`` triangles per lane and return ``int32`` 1/0 masks ``(hit, clean_hit, borderline)``."""
    leaf_v0_ref, leaf_e1_ref, leaf_e2_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    neg_bary, pos_bary, det_eps = jnp.float32(-_BARY_EPS), jnp.float32(1.0 + _BARY_EPS), jnp.float32(_DET_EPS)
    neg_bary_b, pos_bary_b = jnp.float32(-_BARY_BORDER_EPS), jnp.float32(1.0 + _BARY_BORDER_EPS)
    bary_lo_b, bary_hi_b = jnp.float32(_BARY_BORDER_EPS), jnp.float32(1.0 - _BARY_BORDER_EPS)
    neg_t_b, pos_t_b = jnp.float32(-_T_BORDER_EPS), jnp.float32(_T_BORDER_EPS)
    det_b = jnp.float32(_DET_BORDER_EPS)
    hit = jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.bool_)
    clean_hit = jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.bool_)
    border = jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.bool_)
    for k in range(LEAF_SIZE):
        v0x = load_fn(leaf_v0_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        v0y = load_fn(leaf_v0_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        v0z = load_fn(leaf_v0_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e1x = load_fn(leaf_e1_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e1y = load_fn(leaf_e1_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e1z = load_fn(leaf_e1_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e2x = load_fn(leaf_e2_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e2y = load_fn(leaf_e2_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e2z = load_fn(leaf_e2_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)

        px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        abs_det = jnp.abs(det)
        valid_det = abs_det > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
        tx, ty, tz = ox - v0x, oy - v0y, oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
        uv = u + v
        tri_hit = (
            test_leaf & valid_det & (u >= neg_bary) & (v >= neg_bary) & (uv <= pos_bary) & (t >= zero) & (t < t_max)
        )
        tri_clean = (
            test_leaf
            & (abs_det > det_b)
            & (u > bary_lo_b)
            & (v > bary_lo_b)
            & (uv < bary_hi_b)
            & (t > pos_t_b)
            & (t < t_max - pos_t_b)
        )
        wide_bary = (u >= neg_bary_b) & (v >= neg_bary_b) & (uv <= pos_bary_b)
        near_edge = (u <= bary_lo_b) | (v <= bary_lo_b) | (uv >= bary_hi_b)
        near_t0 = (t >= neg_t_b) & (t <= pos_t_b)
        near_tmax = jnp.abs(t - t_max) <= pos_t_b
        near_det = (abs_det > zero) & (abs_det <= det_b)
        tri_border = test_leaf & (
            near_det
            | (valid_det & wide_bary & (t >= neg_t_b) & (t <= t_max + pos_t_b) & (near_edge | near_t0 | near_tmax))
        )
        hit = hit | tri_hit
        clean_hit = clean_hit | tri_clean
        border = border | tri_border
    return hit.astype(jnp.int32), clean_hit.astype(jnp.int32), border.astype(jnp.int32)


def _make_any_hit_pallas_kernel(num_rays: int, num_nodes: int) -> Any:
    """Build a fused Pallas-Triton any-hit BVH kernel returning ``(hit, borderline)`` with runtime ``n_active``."""
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store

    def kernel(  # noqa: PLR0917
        bmin_ref: Any,
        bmax_ref: Any,
        miss_next_ref: Any,
        leaf_idx_ref: Any,
        leaf_v0_ref: Any,
        leaf_e1_ref: Any,
        leaf_e2_ref: Any,
        origins_ref: Any,
        dirs_ref: Any,
        inv_dirs_ref: Any,
        t_maxs_ref: Any,
        n_active_ref: Any,
        out_hit_ref: Any,
        out_border_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        block_start = pid * jnp.int32(PALLAS_RAY_BLOCK)
        n_active = n_active_ref[0]
        ray_idx = block_start + jnp.arange(0, PALLAS_RAY_BLOCK, dtype=jnp.int32)
        in_bounds = ray_idx < n_active
        safe_ray = jnp.minimum(ray_idx, jnp.int32(num_rays - 1))

        def _run_block() -> tuple[jax.Array, jax.Array]:
            zero = jnp.float32(0.0)
            pos_t_b = jnp.float32(_T_BORDER_EPS)
            tmax = load_fn(t_maxs_ref.at[safe_ray], mask=in_bounds, other=zero)
            active_init = in_bounds & (tmax > zero)
            cull_t = tmax + pos_t_b
            ray_orig = (
                load_fn(origins_ref.at[safe_ray, 0], mask=active_init, other=zero),
                load_fn(origins_ref.at[safe_ray, 1], mask=active_init, other=zero),
                load_fn(origins_ref.at[safe_ray, 2], mask=active_init, other=zero),
            )
            ray_dir = (
                load_fn(dirs_ref.at[safe_ray, 0], mask=active_init, other=zero),
                load_fn(dirs_ref.at[safe_ray, 1], mask=active_init, other=zero),
                load_fn(dirs_ref.at[safe_ray, 2], mask=active_init, other=zero),
            )
            ray_inv = (
                load_fn(inv_dirs_ref.at[safe_ray, 0], mask=active_init, other=zero),
                load_fn(inv_dirs_ref.at[safe_ray, 1], mask=active_init, other=zero),
                load_fn(inv_dirs_ref.at[safe_ray, 2], mask=active_init, other=zero),
            )
            leaf_refs = (leaf_v0_ref, leaf_e1_ref, leaf_e2_ref)
            max_steps = jnp.int32(num_nodes)
            init_node = jnp.where(active_init, jnp.int32(0), jnp.int32(-1))
            zeros_i32 = jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.int32)

            def body(
                state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
                node, hit, clean_hit, border, step = state
                active = (node >= jnp.int32(0)) & (clean_hit == jnp.int32(0))
                safe_node = jnp.maximum(node, jnp.int32(0))
                aabb_hit = _pallas_slab_hit_face(
                    bmin_ref,
                    bmax_ref,
                    safe_node,
                    active,
                    ray_orig=ray_orig,
                    ray_inv_dir=ray_inv,
                    best_t=cull_t,
                    load_fn=load_fn,
                )
                lidx = load_fn(leaf_idx_ref.at[safe_node], mask=active, other=jnp.int32(-1))
                mnext = load_fn(miss_next_ref.at[safe_node], mask=active, other=jnp.int32(-1))
                is_leaf = lidx >= jnp.int32(0)
                test_leaf = aabb_hit & is_leaf
                leaf_hit, leaf_clean, leaf_border = jax.lax.cond(
                    _any_lane_triton(test_leaf),
                    lambda: _pallas_leaf_any_hit(
                        leaf_refs,
                        jnp.maximum(lidx, jnp.int32(0)),
                        test_leaf,
                        tmax,
                        ray_orig=ray_orig,
                        ray_dir=ray_dir,
                        load_fn=load_fn,
                    ),
                    lambda: (zeros_i32, zeros_i32, zeros_i32),
                )
                new_hit = jnp.where(leaf_hit > jnp.int32(0), jnp.int32(1), hit)
                new_clean = jnp.where(leaf_clean > jnp.int32(0), jnp.int32(1), clean_hit)
                new_border = jnp.where(leaf_border > jnp.int32(0), jnp.int32(1), border)
                next_node = jnp.where(
                    (~active) | (leaf_clean > jnp.int32(0)),
                    jnp.int32(-1),
                    jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext),
                )
                return next_node, new_hit, new_clean, new_border, step + jnp.int32(1)

            _, final_hit, final_clean, final_border_i, _ = jax.lax.while_loop(
                lambda st: _any_lane_triton((st[0] >= jnp.int32(0)) & (st[2] == jnp.int32(0))) & (st[4] < max_steps),
                body,
                (init_node, zeros_i32, zeros_i32, zeros_i32, jnp.int32(0)),
            )
            final_border = (
                active_init
                & (final_clean == jnp.int32(0))
                & ((final_border_i > jnp.int32(0)) | (final_hit > jnp.int32(0)))
            ).astype(jnp.uint8)
            return final_hit, final_border

        def _noop() -> tuple[jax.Array, jax.Array]:
            return (
                jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.int32),
                jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.uint8),
            )

        final_hit, final_border = jax.lax.cond(block_start < n_active, _run_block, _noop)
        store_fn(out_hit_ref.at[safe_ray], final_hit, mask=in_bounds)
        store_fn(out_border_ref.at[safe_ray], final_border, mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("interpret",))
def _trace_any_hit_pallas(  # noqa: PLR0917
    bmin: jax.Array,
    bmax: jax.Array,
    miss_next: jax.Array,
    leaf_idx: jax.Array,
    leaf_v0: jax.Array,
    leaf_e1: jax.Array,
    leaf_e2: jax.Array,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
    n_active: jax.Array,
    *,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Trace any-hit visibility rays and borderline flags via a fused Pallas-Triton BVH kernel."""
    num_rays = int(origins.shape[0])
    num_nodes = int(bmin.shape[0])
    num_blocks = (num_rays + PALLAS_RAY_BLOCK - 1) // PALLAS_RAY_BLOCK
    inv_dirs = _safe_inv_dir(dirs)
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=2)
    )
    out_hit, out_border = pl.pallas_call(
        _make_any_hit_pallas_kernel(num_rays, num_nodes),
        out_shape=(
            jax.ShapeDtypeStruct((num_rays,), jnp.int32),
            jax.ShapeDtypeStruct((num_rays,), jnp.uint8),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="gpu_raytrace_any_hit_pallas",
    )(bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, origins, dirs, inv_dirs, t_maxs, n_active)
    return out_hit > jnp.int32(0), out_border


# Large finite sentinel distance used in fused inside-solid BVH traversal (avoids inf arithmetic in Triton).
_BIG_T: Final = 1e30
_BIG_T_HIT: Final = 1e29


def _pallas_leaf_dual_hit(
    leaf_refs: tuple[Any, Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    best_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Test ``LEAF_SIZE`` triangles and track closest leaving, entering, and borderline ``t``.

    In Moller-Trumbore, ``det = dot(e1, cross(dir, e2)) = -dot(dir, cross(e1, e2)) = -dot(dir, normal)``.
    Thus ``dot(dir, normal) > 0`` (leaving a solid) corresponds to ``det < -_DET_EPS``, and
    ``dot(dir, normal) < 0`` (entering a solid) corresponds to ``det > _DET_EPS``.
    """
    leaf_v0_ref, leaf_e1_ref, leaf_e2_ref, leaf_faces_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    neg_bary, pos_bary = jnp.float32(-_BARY_EPS), jnp.float32(1.0 + _BARY_EPS)
    pos_det_eps, neg_det_eps = jnp.float32(_DET_EPS), jnp.float32(-_DET_EPS)
    neg_bary_b, pos_bary_b = jnp.float32(-_BARY_BORDER_EPS), jnp.float32(1.0 + _BARY_BORDER_EPS)
    bary_lo_b, bary_hi_b = jnp.float32(_BARY_BORDER_EPS), jnp.float32(1.0 - _BARY_BORDER_EPS)
    neg_t_b, pos_t_b = jnp.float32(-_T_BORDER_EPS), jnp.float32(_T_BORDER_EPS)
    det_b = jnp.float32(_DET_BORDER_EPS)
    face_tie_b = jnp.float32(_FACE_TIE_EPS)
    cur_out_t, cur_out_face, cur_into_t, cur_border_t = best_state
    for k in range(LEAF_SIZE):
        v0x = load_fn(leaf_v0_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        v0y = load_fn(leaf_v0_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        v0z = load_fn(leaf_v0_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e1x = load_fn(leaf_e1_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e1y = load_fn(leaf_e1_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e1z = load_fn(leaf_e1_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        e2x = load_fn(leaf_e2_ref.at[safe_lidx, k, 0], mask=test_leaf, other=zero)
        e2y = load_fn(leaf_e2_ref.at[safe_lidx, k, 1], mask=test_leaf, other=zero)
        e2z = load_fn(leaf_e2_ref.at[safe_lidx, k, 2], mask=test_leaf, other=zero)
        f_id = load_fn(leaf_faces_ref.at[safe_lidx, k], mask=test_leaf, other=jnp.int32(-1))

        px, py, pz = dy * e2z - dz * e2y, dz * e2x - dx * e2z, dx * e2y - dy * e2x
        det = e1x * px + e1y * py + e1z * pz
        is_out = det < neg_det_eps
        is_into = det > pos_det_eps
        valid_det = is_out | is_into
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
        tx, ty, tz = ox - v0x, oy - v0y, oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
        uv = u + v
        base_hit = test_leaf & valid_det & (u >= neg_bary) & (v >= neg_bary) & (uv <= pos_bary) & (t >= zero)

        wide_bary = (u >= neg_bary_b) & (v >= neg_bary_b) & (uv <= pos_bary_b)
        near_edge = (u <= bary_lo_b) | (v <= bary_lo_b) | (uv >= bary_hi_b)
        near_t0 = (t >= neg_t_b) & (t <= pos_t_b)
        near_det = jnp.abs(det) <= det_b
        real_tri = test_leaf & (f_id >= jnp.int32(0))
        tri_border = real_tri & (near_det | (valid_det & wide_bary & (t >= neg_t_b) & (near_edge | near_t0)))
        out_tie = base_hit & is_out & (f_id != cur_out_face) & (jnp.abs(t - cur_out_t) <= face_tie_b)
        cand_bt = jnp.where(near_det, zero, jnp.maximum(t, zero))
        cur_border_t = jnp.where(tri_border | out_tie, jnp.minimum(cur_border_t, cand_bt), cur_border_t)

        out_hit = base_hit & is_out & (t < cur_out_t)
        into_hit = base_hit & is_into & (t < cur_into_t)
        cur_out_t = jnp.where(out_hit, t, cur_out_t)
        cur_out_face = jnp.where(out_hit, f_id, cur_out_face)
        cur_into_t = jnp.where(into_hit, t, cur_into_t)
    return cur_out_t, cur_out_face, cur_into_t, cur_border_t


def _pallas_inside_one_dir(
    bvh_refs: tuple[Any, Any, Any, Any, Any, Any, Any, Any],
    pts_xyz: tuple[jax.Array, jax.Array, jax.Array],
    active: jax.Array,
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    ray_inv: tuple[jax.Array, jax.Array, jax.Array],
    *,
    num_nodes: int,
    touching: float,
    most_touching: int,
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Trace one inside-solid direction with up to ``most_touching`` touching-solid steps in Pallas-Triton."""
    bmin_ref, bmax_ref, miss_next_ref, leaf_idx_ref = bvh_refs[:4]
    leaf_refs = bvh_refs[4:]
    dx, dy, dz = ray_dir
    touch = jnp.float32(touching)
    two_touch = jnp.float32(2.0 * touching)
    touch_b = jnp.float32(_TOUCH_BORDER_EPS)
    big_t, big_t_hit = jnp.float32(_BIG_T), jnp.float32(_BIG_T_HIT)
    max_steps = jnp.int32(num_nodes)
    max_touch_i = jnp.int32(most_touching)

    def _touch_body(
        t_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        cx, cy, cz, still, saved_face, border, t_step = t_state
        init_node = jnp.where(still, jnp.int32(0), jnp.int32(-1))
        init_out_t = jnp.full((PALLAS_INSIDE_BLOCK,), big_t, dtype=jnp.float32)
        init_out_face = jnp.full((PALLAS_INSIDE_BLOCK,), jnp.int32(-1), dtype=jnp.int32)
        init_into_t = jnp.full((PALLAS_INSIDE_BLOCK,), big_t, dtype=jnp.float32)
        init_border_t = jnp.full((PALLAS_INSIDE_BLOCK,), big_t, dtype=jnp.float32)

        def _bvh_body(
            b_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            node, b_out_t, b_out_f, b_into_t, b_border_t, step = b_state
            b_act = node >= jnp.int32(0)
            safe_node = jnp.maximum(node, jnp.int32(0))
            cull_t = (
                jnp.minimum(
                    jnp.maximum(b_out_t, b_into_t),
                    jnp.minimum(b_out_t, b_into_t) + two_touch,
                )
                + touch_b
            )
            aabb_hit = _pallas_slab_hit_face(
                bmin_ref,
                bmax_ref,
                safe_node,
                b_act,
                ray_orig=(cx, cy, cz),
                ray_inv_dir=ray_inv,
                best_t=cull_t,
                load_fn=load_fn,
            )
            lidx = load_fn(leaf_idx_ref.at[safe_node], mask=b_act, other=jnp.int32(-1))
            mnext = load_fn(miss_next_ref.at[safe_node], mask=b_act, other=jnp.int32(-1))
            is_leaf = lidx >= jnp.int32(0)
            test_leaf = aabb_hit & is_leaf
            n_out_t, n_out_f, n_into_t, n_border_t = jax.lax.cond(
                _any_lane_triton(test_leaf),
                lambda: _pallas_leaf_dual_hit(
                    leaf_refs,
                    jnp.maximum(lidx, jnp.int32(0)),
                    test_leaf,
                    (b_out_t, b_out_f, b_into_t, b_border_t),
                    ray_orig=(cx, cy, cz),
                    ray_dir=ray_dir,
                    load_fn=load_fn,
                ),
                lambda: (b_out_t, b_out_f, b_into_t, b_border_t),
            )
            next_node = jnp.where(~b_act, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext))
            return next_node, n_out_t, n_out_f, n_into_t, n_border_t, step + jnp.int32(1)

        _, out_t, out_f, into_t, border_t, _ = jax.lax.while_loop(
            lambda st: _any_lane_triton(st[0] >= jnp.int32(0)) & (st[5] < max_steps),
            _bvh_body,
            (init_node, init_out_t, init_out_face, init_into_t, init_border_t, jnp.int32(0)),
        )
        out_hit = out_t < big_t_hit
        final_cull_t = jnp.minimum(jnp.maximum(out_t, into_t), jnp.minimum(out_t, into_t) + two_touch)
        hit_border = still & (border_t <= final_cull_t + touch_b)
        touch_border = still & out_hit & (jnp.abs(jnp.abs(out_t - into_t) - touch) <= touch_b)
        new_border = border | hit_border | touch_border
        touches = still & (~new_border) & out_hit & (out_t <= into_t + touch) & (into_t <= out_t + touch)
        inside = still & (~new_border) & out_hit & (out_t < into_t - touch)
        fresh = (inside | touches) & (saved_face < jnp.int32(0))
        new_saved = jnp.where(fresh, out_f, saved_face)
        new_saved = jnp.where(still & (~new_border) & (~inside) & (~touches), jnp.int32(-1), new_saved)
        step_dist = out_t + two_touch
        return (
            jnp.where(touches, cx + step_dist * dx, cx),
            jnp.where(touches, cy + step_dist * dy, cy),
            jnp.where(touches, cz + step_dist * dz, cz),
            touches,
            new_saved,
            new_border,
            t_step + jnp.int32(1),
        )

    px0, py0, pz0 = pts_xyz
    init_saved = jnp.full((PALLAS_INSIDE_BLOCK,), jnp.int32(-1), dtype=jnp.int32)
    init_border = jnp.zeros((PALLAS_INSIDE_BLOCK,), dtype=jnp.bool_)
    _, _, _, rem_still, dir_face, dir_border, _ = jax.lax.while_loop(
        lambda st: _any_lane_triton(st[3]) & (st[6] < max_touch_i),
        _touch_body,
        (px0, py0, pz0, active, init_saved, init_border, jnp.int32(0)),
    )
    return jnp.where(rem_still, jnp.int32(-1), dir_face), dir_border | rem_still


def _make_inside_solid_pallas_kernel(num_rays: int, num_nodes: int, touching: float, most_touching: int) -> Any:
    """Build a fused Pallas-Triton kernel evaluating 2-direction inside-solid with touching-solid stepping.

    Uses a runtime ``n_active`` scalar and 1-warp (32-lane) blocks so inactive program blocks exit
    immediately with zero BVH reads and zero cross-warp sync barriers, allowing a single fixed
    ``SOLID_RAY_CHUNK`` compiled binary with zero retracing.
    """
    triton_mod = importlib.import_module("jax.experimental.pallas.triton")
    load_fn = triton_mod.load
    store_fn = triton_mod.store
    touch_f = float(touching)

    def kernel(  # noqa: PLR0917
        bmin_ref: Any,
        bmax_ref: Any,
        miss_next_ref: Any,
        leaf_idx_ref: Any,
        leaf_v0_ref: Any,
        leaf_e1_ref: Any,
        leaf_e2_ref: Any,
        leaf_faces_ref: Any,
        points_ref: Any,
        n_active_ref: Any,
        dirs_ref: Any,
        inv_dirs_ref: Any,
        out_face_ref: Any,
        out_border_ref: Any,
    ) -> None:
        pid = pl.program_id(0)
        block_start = pid * jnp.int32(PALLAS_INSIDE_BLOCK)
        n_active = n_active_ref[0]
        ray_idx = block_start + jnp.arange(0, PALLAS_INSIDE_BLOCK, dtype=jnp.int32)
        in_bounds = ray_idx < n_active
        safe_ray = jnp.minimum(ray_idx, jnp.int32(num_rays - 1))
        bvh_refs = (
            bmin_ref,
            bmax_ref,
            miss_next_ref,
            leaf_idx_ref,
            leaf_v0_ref,
            leaf_e1_ref,
            leaf_e2_ref,
            leaf_faces_ref,
        )

        def _run_block() -> tuple[jax.Array, jax.Array]:
            zero = jnp.float32(0.0)
            touch = jnp.float32(touch_f)
            px0 = load_fn(points_ref.at[safe_ray, 0], mask=in_bounds, other=zero)
            py0 = load_fn(points_ref.at[safe_ray, 1], mask=in_bounds, other=zero)
            pz0 = load_fn(points_ref.at[safe_ray, 2], mask=in_bounds, other=zero)
            active = (
                in_bounds
                & (px0 >= bmin_ref[0, 0] - touch)
                & (px0 <= bmax_ref[0, 0] + touch)
                & (py0 >= bmin_ref[0, 1] - touch)
                & (py0 <= bmax_ref[0, 1] + touch)
                & (pz0 >= bmin_ref[0, 2] - touch)
                & (pz0 <= bmax_ref[0, 2] + touch)
            )
            d0_face, d0_border = _pallas_inside_one_dir(
                bvh_refs,
                (px0, py0, pz0),
                active,
                (dirs_ref[0, 0], dirs_ref[0, 1], dirs_ref[0, 2]),
                (inv_dirs_ref[0, 0], inv_dirs_ref[0, 1], inv_dirs_ref[0, 2]),
                num_nodes=num_nodes,
                touching=touch_f,
                most_touching=most_touching,
                load_fn=load_fn,
            )
            active1 = active & (~d0_border) & (d0_face >= jnp.int32(0))
            d1_face, d1_border = _pallas_inside_one_dir(
                bvh_refs,
                (px0, py0, pz0),
                active1,
                (dirs_ref[1, 0], dirs_ref[1, 1], dirs_ref[1, 2]),
                (inv_dirs_ref[1, 0], inv_dirs_ref[1, 1], inv_dirs_ref[1, 2]),
                num_nodes=num_nodes,
                touching=touch_f,
                most_touching=most_touching,
                load_fn=load_fn,
            )
            final_face = jnp.where(active1 & (d1_face < jnp.int32(0)), jnp.int32(-1), d0_face)
            final_border = (d0_border | d1_border).astype(jnp.uint8)
            return final_face, final_border

        def _noop() -> tuple[jax.Array, jax.Array]:
            return (
                jnp.full((PALLAS_INSIDE_BLOCK,), jnp.int32(-1), dtype=jnp.int32),
                jnp.zeros((PALLAS_INSIDE_BLOCK,), dtype=jnp.uint8),
            )

        final_face, final_border = jax.lax.cond(block_start < n_active, _run_block, _noop)
        store_fn(out_face_ref.at[safe_ray], final_face, mask=in_bounds)
        store_fn(out_border_ref.at[safe_ray], final_border, mask=in_bounds)

    return kernel


@functools.partial(jax.jit, static_argnames=("touching", "most_touching", "interpret"))
def _trace_inside_solid_pallas(  # noqa: PLR0917
    bmin: jax.Array,
    bmax: jax.Array,
    miss_next: jax.Array,
    leaf_idx: jax.Array,
    leaf_v0: jax.Array,
    leaf_e1: jax.Array,
    leaf_e2: jax.Array,
    leaf_faces: jax.Array,
    points: jax.Array,
    n_active: jax.Array,
    dirs: jax.Array,
    *,
    touching: float,
    most_touching: int,
    interpret: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Trace fused 2-direction inside-solid faces and borderline flags via Pallas-Triton with fixed chunk shape."""
    num_rays = int(points.shape[0])
    num_nodes = int(bmin.shape[0])
    num_blocks = (num_rays + PALLAS_INSIDE_BLOCK - 1) // PALLAS_INSIDE_BLOCK
    inv_dirs = _safe_inv_dir(dirs)
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=1)
    )
    out_face, out_border = pl.pallas_call(
        _make_inside_solid_pallas_kernel(num_rays, num_nodes, touching, most_touching),
        out_shape=(
            jax.ShapeDtypeStruct((num_rays,), jnp.int32),
            jax.ShapeDtypeStruct((num_rays,), jnp.uint8),
        ),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="gpu_raytrace_inside_solid_pallas",
    )(bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, points, n_active, dirs, inv_dirs)
    return out_face, out_border


def _xla_dual_leaf_test(
    leaf_data: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    orig: jax.Array,
    d: jax.Array,
    test_leaf: jax.Array,
    best_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Evaluate Moller-Trumbore leaving/entering/borderline hits across ``LEAF_SIZE`` triangles in pure JAX."""
    v0, e1, e2, f_ids = leaf_data
    b_out_t, b_out_f, b_into_t, b_border_t = best_state
    zero, one, big_t = jnp.float32(0.0), jnp.float32(1.0), jnp.float32(_BIG_T)
    neg_bary, pos_bary = jnp.float32(-_BARY_EPS), jnp.float32(1.0 + _BARY_EPS)
    neg_bary_b, pos_bary_b = jnp.float32(-_BARY_BORDER_EPS), jnp.float32(1.0 + _BARY_BORDER_EPS)
    bary_lo_b, bary_hi_b = jnp.float32(_BARY_BORDER_EPS), jnp.float32(1.0 - _BARY_BORDER_EPS)
    neg_t_b, pos_t_b = jnp.float32(-_T_BORDER_EPS), jnp.float32(_T_BORDER_EPS)

    pvec = jnp.cross(d[None, None, :], e2)
    det = jnp.sum(e1 * pvec, axis=-1)
    is_out, is_into = det < jnp.float32(-_DET_EPS), det > jnp.float32(_DET_EPS)
    valid_det = is_out | is_into
    inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
    tvec = orig[:, None, :] - v0
    u = jnp.sum(tvec * pvec, axis=-1) * inv_det
    qvec = jnp.cross(tvec, e1)
    v = jnp.sum(d[None, None, :] * qvec, axis=-1) * inv_det
    t = jnp.sum(e2 * qvec, axis=-1) * inv_det
    uv = u + v
    base_hit = test_leaf[:, None] & valid_det & (u >= neg_bary) & (v >= neg_bary) & (uv <= pos_bary) & (t >= zero)

    wide_bary = (u >= neg_bary_b) & (v >= neg_bary_b) & (uv <= pos_bary_b)
    near_edge = (u <= bary_lo_b) | (v <= bary_lo_b) | (uv >= bary_hi_b)
    near_t0 = (t >= neg_t_b) & (t <= pos_t_b)
    near_det = jnp.abs(det) <= jnp.float32(_DET_BORDER_EPS)
    real_tri = test_leaf[:, None] & (f_ids >= jnp.int32(0))
    tri_border = real_tri & (near_det | (valid_det & wide_bary & (t >= neg_t_b) & (near_edge | near_t0)))

    cand_out = jnp.where(base_hit & is_out, t, big_t)
    out_slot = jnp.argmin(cand_out, axis=-1)
    min_out_t = jnp.take_along_axis(cand_out, out_slot[:, None], axis=-1)[:, 0]
    out_imp = min_out_t < b_out_t
    slot_face = jnp.take_along_axis(f_ids, out_slot[:, None], axis=-1)[:, 0]
    n_out_t = jnp.where(out_imp, min_out_t, b_out_t)
    n_out_f = jnp.where(out_imp, slot_face, b_out_f)
    out_tie = (
        base_hit & is_out & (f_ids != n_out_f[:, None]) & (jnp.abs(t - n_out_t[:, None]) <= jnp.float32(_FACE_TIE_EPS))
    )
    cand_bt = jnp.where(tri_border | out_tie, jnp.where(near_det, zero, jnp.maximum(t, zero)), big_t)
    n_border_t = jnp.minimum(b_border_t, jnp.min(cand_bt, axis=-1))
    n_into_t = jnp.minimum(jnp.min(jnp.where(base_hit & is_into, t, big_t), axis=-1), b_into_t)
    return n_out_t, n_out_f, n_into_t, n_border_t


def _xla_dual_bvh_step(
    bvh: tuple[jax.Array, ...],
    orig: jax.Array,
    d: jax.Array,
    inv_d: jax.Array,
    b_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    two_touch: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One stackless BVH iteration tracking closest leaving, entering, and borderline hits in pure JAX."""
    bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces = bvh
    node, b_out_t, b_out_f, b_into_t, b_border_t, step = b_state
    zero = jnp.float32(0.0)
    b_act = node >= jnp.int32(0)
    safe_node = jnp.maximum(node, jnp.int32(0))
    cull_t = jnp.minimum(jnp.maximum(b_out_t, b_into_t), jnp.minimum(b_out_t, b_into_t) + two_touch) + jnp.float32(
        _TOUCH_BORDER_EPS
    )
    t0 = (bmin[safe_node] - orig) * inv_d[None, :]
    t1 = (bmax[safe_node] - orig) * inv_d[None, :]
    tmin = jnp.maximum(
        jnp.maximum(jnp.minimum(t0[:, 0], t1[:, 0]), jnp.minimum(t0[:, 1], t1[:, 1])),
        jnp.minimum(t0[:, 2], t1[:, 2]),
    )
    tmax = jnp.minimum(
        jnp.minimum(jnp.maximum(t0[:, 0], t1[:, 0]), jnp.maximum(t0[:, 1], t1[:, 1])),
        jnp.maximum(t0[:, 2], t1[:, 2]),
    )
    aabb_hit = b_act & (tmax >= jnp.maximum(tmin, zero)) & (tmin <= cull_t)
    lidx = leaf_idx[safe_node]
    is_leaf = lidx >= jnp.int32(0)
    test_leaf = aabb_hit & is_leaf
    safe_lidx = jnp.maximum(lidx, jnp.int32(0))
    n_out_t, n_out_f, n_into_t, n_border_t = _xla_dual_leaf_test(
        (leaf_v0[safe_lidx], leaf_e1[safe_lidx], leaf_e2[safe_lidx], leaf_faces[safe_lidx]),
        orig,
        d,
        test_leaf,
        (b_out_t, b_out_f, b_into_t, b_border_t),
    )
    next_node = jnp.where(
        ~b_act, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node])
    )
    return next_node, n_out_t, n_out_f, n_into_t, n_border_t, step + jnp.int32(1)


def _xla_inside_one_dir(
    bvh: tuple[jax.Array, ...],
    points: jax.Array,
    active: jax.Array,
    d: jax.Array,
    inv_d: jax.Array,
    *,
    touching: float,
    most_touching: int,
) -> tuple[jax.Array, jax.Array]:
    """Trace one inside-solid direction with up to ``most_touching`` steps in pure JAX."""
    num_rays = points.shape[0]
    max_steps = jnp.int32(bvh[0].shape[0])
    touch, two_touch = jnp.float32(touching), jnp.float32(2.0 * touching)
    touch_b = jnp.float32(_TOUCH_BORDER_EPS)
    big_t, big_t_hit = jnp.float32(_BIG_T), jnp.float32(_BIG_T_HIT)
    max_touch_i = jnp.int32(most_touching)

    def _touch_body(
        t_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        orig, still, saved_face, border, t_step = t_state
        init_b = (
            jnp.where(still, jnp.int32(0), jnp.int32(-1)),
            jnp.full((num_rays,), big_t, dtype=jnp.float32),
            jnp.full((num_rays,), jnp.int32(-1), dtype=jnp.int32),
            jnp.full((num_rays,), big_t, dtype=jnp.float32),
            jnp.full((num_rays,), big_t, dtype=jnp.float32),
            jnp.int32(0),
        )
        _, out_t, out_f, into_t, border_t, _ = jax.lax.while_loop(
            lambda st: jnp.any(st[0] >= jnp.int32(0)) & (st[5] < max_steps),
            lambda st: _xla_dual_bvh_step(bvh, orig, d, inv_d, st, two_touch=two_touch),
            init_b,
        )
        out_hit = out_t < big_t_hit
        final_cull_t = jnp.minimum(jnp.maximum(out_t, into_t), jnp.minimum(out_t, into_t) + two_touch)
        hit_border = still & (border_t <= final_cull_t + touch_b)
        touch_border = still & out_hit & (jnp.abs(jnp.abs(out_t - into_t) - touch) <= touch_b)
        new_border = border | hit_border | touch_border
        touches = still & (~new_border) & out_hit & (out_t <= into_t + touch) & (into_t <= out_t + touch)
        inside = still & (~new_border) & out_hit & (out_t < into_t - touch)
        fresh = (inside | touches) & (saved_face < jnp.int32(0))
        new_saved = jnp.where(fresh, out_f, saved_face)
        new_saved = jnp.where(still & (~new_border) & (~inside) & (~touches), jnp.int32(-1), new_saved)
        new_orig = jnp.where(touches[:, None], orig + (out_t + two_touch)[:, None] * d[None, :], orig)
        return new_orig, touches, new_saved, new_border, t_step + jnp.int32(1)

    init_saved = jnp.full((num_rays,), jnp.int32(-1), dtype=jnp.int32)
    init_border = jnp.zeros((num_rays,), dtype=jnp.bool_)
    _, rem_still, dir_face, dir_border, _ = jax.lax.while_loop(
        lambda st: jnp.any(st[1]) & (st[4] < max_touch_i),
        _touch_body,
        (points, active, init_saved, init_border, jnp.int32(0)),
    )
    return jnp.where(rem_still, jnp.int32(-1), dir_face), dir_border | rem_still


@functools.partial(jax.jit, static_argnames=("touching", "most_touching"))
def _trace_inside_solid_xla(  # noqa: PLR0917
    bmin: jax.Array,
    bmax: jax.Array,
    miss_next: jax.Array,
    leaf_idx: jax.Array,
    leaf_v0: jax.Array,
    leaf_e1: jax.Array,
    leaf_e2: jax.Array,
    leaf_faces: jax.Array,
    points: jax.Array,
    n_active: jax.Array,
    dirs: jax.Array,
    *,
    touching: float,
    most_touching: int,
) -> tuple[jax.Array, jax.Array]:
    """Pure-JAX XLA fallback for fused 2-direction inside-solid BVH traversal with borderline flags."""
    bvh = (bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces)
    inv_dirs = _safe_inv_dir(dirs)
    touch = jnp.float32(touching)
    in_bounds = jnp.arange(points.shape[0], dtype=jnp.int32) < n_active[0]
    active = in_bounds & jnp.all((points >= bmin[0] - touch) & (points <= bmax[0] + touch), axis=-1)
    d0, b0 = _xla_inside_one_dir(
        bvh, points, active, dirs[0], inv_dirs[0], touching=touching, most_touching=most_touching
    )
    active1 = active & (~b0) & (d0 >= jnp.int32(0))
    d1, b1 = _xla_inside_one_dir(
        bvh, points, active1, dirs[1], inv_dirs[1], touching=touching, most_touching=most_touching
    )
    final_face = jnp.where(active1 & (d1 < jnp.int32(0)), jnp.int32(-1), d0)
    return final_face, (b0 | b1).astype(jnp.uint8)


@functools.partial(jax.jit, static_argnames=("chunk_size",))
def _generate_grid_points_gpu(  # noqa: PLR0917
    grid_ox: jax.Array,
    grid_oy: jax.Array,
    grid_z: jax.Array,
    grid_cell: jax.Array,
    grid_ny: jax.Array,
    grid_start: jax.Array,
    grid_end: jax.Array,
    chunk_start: jax.Array,
    n_active: jax.Array,
    *,
    chunk_size: int,
) -> jax.Array:
    """Generate BVH-local float32 query points for a batch of 2D grids directly in VRAM."""
    local_i = jnp.arange(chunk_size, dtype=jnp.int32)
    global_i = chunk_start + local_i
    valid = local_i < n_active
    g = jnp.searchsorted(grid_end, global_i, side="right")
    g = jnp.minimum(g, jnp.int32(grid_end.shape[0] - 1))
    off = jnp.where(valid, global_i - grid_start[g], jnp.int32(0))
    ny = jnp.maximum(grid_ny[g], jnp.int32(1))
    ix = off // ny
    iy = off - ix * ny
    cell = grid_cell[g]
    px = grid_ox[g] + ix.astype(jnp.float32) * cell
    py = grid_oy[g] + iy.astype(jnp.float32) * cell
    pz = grid_z[g]
    return jnp.stack([px, py, pz], axis=-1)


def _pack_grid_wave(
    specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
    wave_ids: Sequence[int],
    bvh_orig: npt.NDArray[np.float64],
) -> tuple[tuple[npt.NDArray[Any], ...], list[int], int]:
    """Pack a wave of grid metadata into ladder-padded float32/int32 host arrays."""
    m = len(wave_ids)
    b_pad = _select_grid_spec_cap(m)
    ox_arr = np.zeros(b_pad, dtype=np.float32)
    oy_arr = np.zeros(b_pad, dtype=np.float32)
    z_arr = np.zeros(b_pad, dtype=np.float32)
    cell_arr = np.zeros(b_pad, dtype=np.float32)
    ny_arr = np.ones(b_pad, dtype=np.int32)
    start_arr = np.zeros(b_pad, dtype=np.int32)
    end_arr = np.zeros(b_pad, dtype=np.int32)
    cursor = 0
    counts: list[int] = []
    for pos, idx in enumerate(wave_ids):
        origin, nx, ny, cell, top = specs[idx]
        cnt = nx * ny
        ox_arr[pos] = np.float32(float(origin[0]) - float(bvh_orig[0]))
        oy_arr[pos] = np.float32(float(origin[1]) - float(bvh_orig[1]))
        z_arr[pos] = np.float32(float(top) - float(bvh_orig[2]))
        cell_arr[pos] = np.float32(cell)
        ny_arr[pos] = np.int32(ny)
        start_arr[pos] = np.int32(cursor)
        cursor += cnt
        end_arr[pos] = np.int32(cursor)
        counts.append(cnt)
    if b_pad > m:
        end_arr[m:] = np.int32(cursor)
    return (ox_arr, oy_arr, z_arr, cell_arr, ny_arr, start_arr, end_arr), counts, cursor


def _active_grid_indices(
    specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
    bvh_lo: npt.NDArray[np.float64],
    bvh_hi: npt.NDArray[np.float64],
    touching: float,
) -> list[int]:
    """Return indices of non-empty grids whose 3D AABB overlaps the BVH root AABB."""
    active_idx: list[int] = []
    for idx, (origin, nx, ny, cell, top) in enumerate(specs):
        if nx <= 0 or ny <= 0:
            continue
        gx0, gy0 = float(origin[0]), float(origin[1])
        gx1, gy1 = gx0 + (nx - 1) * cell, gy0 + (ny - 1) * cell
        if (
            gx1 >= bvh_lo[0] - touching
            and gx0 <= bvh_hi[0] + touching
            and gy1 >= bvh_lo[1] - touching
            and gy0 <= bvh_hi[1] + touching
            and top >= bvh_lo[2] - touching
            and top <= bvh_hi[2] + touching
        ):
            active_idx.append(idx)
    return active_idx


def _select_grid_spec_cap(count: int) -> int:
    """Round grid count up to a fixed ladder bucket so `_generate_grid_points_gpu` compiles at most 4 shapes."""
    for cap in _GRID_SPEC_LADDER:
        if count <= cap:
            return cap
    return _GRID_SPEC_LADDER[-1]


def _next_pow2(count: int, minimum: int) -> int:
    """Round ``count`` up to the next power of two, at least ``minimum``."""
    return max(minimum, 1 << max(count - 1, 0).bit_length())


def _padded_batch_size(count: int) -> int:
    """Round ``count`` up to the next power of two, at least ``MIN_RAY_BATCH``."""
    return _next_pow2(count, MIN_RAY_BATCH)


def _ray_batch_size(count: int, chunk_size: int, *, fixed_chunk: bool | None = None) -> int:
    """Padded ray batch size passed to compiled XLA kernels.

    On an accelerator, always pads to the power-of-two ceiling of ``chunk_size`` (``RAY_CHUNK`` by
    default) so tail chunks and shrinking iterative batches never trigger XLA recompilation. On CPU,
    pads ``count`` to the next power of two (at least ``MIN_RAY_BATCH``) so tiny batches stay fast.
    """
    use_fixed = (jax.default_backend() != "cpu") if fixed_chunk is None else fixed_chunk
    return _padded_batch_size(chunk_size) if use_fixed else _padded_batch_size(count)


@functools.partial(jax.jit, static_argnames=("ray_epsilon",))
def _generate_pair_center_rays_gpu(
    points_local: jax.Array,
    src_idx: jax.Array,
    dst_idx: jax.Array,
    n_active: jax.Array,
    *,
    ray_epsilon: float,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Generate center-to-center (sample 0 -> sample 0) BVH-local rays for area pairs directly in VRAM."""
    num_rays = src_idx.shape[0]
    p0 = points_local[src_idx, 0]
    p1 = points_local[dst_idx, 0]
    delta = p1 - p0
    length = jnp.linalg.norm(delta, axis=-1)
    active = jnp.arange(num_rays, dtype=jnp.int32) < n_active[0]
    two_eps = jnp.float32(2.0 * ray_epsilon)
    valid = active & (length > two_eps)
    len_border = active & (jnp.abs(length - two_eps) <= jnp.float32(_T_BORDER_EPS))
    safe_len = jnp.where(valid, length, jnp.float32(1.0))
    fallback_dir = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    dirs = jnp.where(valid[:, None], delta / safe_len[:, None], fallback_dir)
    origins = p0 + dirs * jnp.float32(ray_epsilon)
    t_maxs = jnp.where(valid, length - two_eps, jnp.float32(0.0))
    return origins, dirs, t_maxs, len_border


@jax.jit
def _reduce_center_hits_gpu(
    hit: jax.Array,
    border: jax.Array,
    len_border: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Combine center-ray any-hit and borderline masks on GPU into ``(def_clear, is_border)``."""
    is_border = (border != jnp.uint8(0)) | len_border
    def_clear = (~hit) & (~is_border)
    return def_clear, is_border


@functools.partial(jax.jit, static_argnames=("ray_epsilon", "chunk_rays"))
def _generate_pair_sample_rays_gpu(  # noqa: PLR0917
    points_local: jax.Array,
    src_idx: jax.Array,
    dst_idx: jax.Array,
    s_idx: jax.Array,
    d_idx: jax.Array,
    n_pairs: jax.Array,
    *,
    ray_epsilon: float,
    chunk_rays: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Generate remaining sample-pair BVH-local rays for area pairs directly in VRAM, padded to ``chunk_rays``."""
    pairs_cap = src_idx.shape[0]
    p0 = points_local[src_idx[:, None], s_idx[None, :]]
    p1 = points_local[dst_idx[:, None], d_idx[None, :]]
    delta = p1 - p0
    length = jnp.linalg.norm(delta, axis=-1)
    pair_active = jnp.arange(pairs_cap, dtype=jnp.int32)[:, None] < n_pairs[0]
    two_eps = jnp.float32(2.0 * ray_epsilon)
    valid = pair_active & (length > two_eps)
    len_border = pair_active & (jnp.abs(length - two_eps) <= jnp.float32(_T_BORDER_EPS))
    safe_len = jnp.where(valid, length, jnp.float32(1.0))
    fallback_dir = jnp.array([1.0, 0.0, 0.0], dtype=jnp.float32)
    dirs = jnp.where(valid[..., None], delta / safe_len[..., None], fallback_dir)
    origins = p0 + dirs * jnp.float32(ray_epsilon)
    t_maxs = jnp.where(valid, length - two_eps, jnp.float32(0.0))

    n_used = pairs_cap * int(s_idx.shape[0])
    origins_flat = origins.reshape(n_used, 3)
    dirs_flat = dirs.reshape(n_used, 3)
    t_maxs_flat = t_maxs.reshape(n_used)
    len_border_flat = len_border.reshape(n_used)
    pad_n = chunk_rays - n_used
    if pad_n > 0:
        origins_flat = jnp.pad(origins_flat, ((0, pad_n), (0, 0)))
        dirs_flat = jnp.pad(dirs_flat, ((0, pad_n), (0, 0)), constant_values=jnp.float32(1.0))
        t_maxs_flat = jnp.pad(t_maxs_flat, (0, pad_n), constant_values=jnp.float32(0.0))
        len_border_flat = jnp.pad(len_border_flat, (0, pad_n), constant_values=False)
    return origins_flat, dirs_flat, t_maxs_flat, len_border_flat


@functools.partial(jax.jit, static_argnames=("pairs_cap", "rays_per_pair"))
def _reduce_pair_hits_gpu(
    hit: jax.Array,
    border: jax.Array,
    len_border: jax.Array,
    *,
    pairs_cap: int,
    rays_per_pair: int,
) -> tuple[jax.Array, jax.Array]:
    """Reduce per-ray any-hit and borderline flags to per-pair ``(def_clear, any_border)`` on GPU."""
    n_used = pairs_cap * rays_per_pair
    h = hit[:n_used].reshape(pairs_cap, rays_per_pair)
    b = ((border[:n_used] != jnp.uint8(0)) | len_border[:n_used]).reshape(pairs_cap, rays_per_pair)
    def_clear = jnp.any((~h) & (~b), axis=1)
    any_border = jnp.any(b, axis=1)
    return def_clear, any_border


class JaxRayIntersector:
    """Device-resident BVH ray-triangle intersector for batched visibility and closest-hit queries."""

    def __init__(self, vertices: npt.ArrayLike, faces: npt.ArrayLike, *, face_ids: npt.ArrayLike | None = None) -> None:
        self._bvh = build_bvh(vertices, faces, face_ids=face_ids)
        self._empty = len(self._bvh.bmin) == 0
        self._device_arrays: tuple[jax.Array, ...] | None = None
        self._dirs_cache: dict[bytes, jax.Array] = {}

    def _device_dirs(self, dirs_f32: npt.NDArray[np.float32]) -> jax.Array:
        key = dirs_f32.tobytes()
        cached = self._dirs_cache.get(key)
        if cached is None:
            cached = jax.device_put(dirs_f32)
            self._dirs_cache[key] = cached
        return cached

    @property
    def bvh(self) -> LinearBVH:
        """The host-side linear BVH representation."""
        return self._bvh

    def _arrays(self) -> tuple[jax.Array, ...]:
        if self._device_arrays is None:
            b = self._bvh
            pad_nodes = _next_pow2(len(b.bmin), MIN_BVH_NODES) - len(b.bmin)
            pad_leaves = _next_pow2(len(b.leaf_v0), MIN_BVH_LEAVES) - len(b.leaf_v0)
            bmin = np.pad(b.bmin, ((0, pad_nodes), (0, 0))) if pad_nodes else b.bmin
            bmax = np.pad(b.bmax, ((0, pad_nodes), (0, 0))) if pad_nodes else b.bmax
            miss_next = np.pad(b.miss_next, (0, pad_nodes), constant_values=-1) if pad_nodes else b.miss_next
            leaf_idx = np.pad(b.leaf_idx, (0, pad_nodes), constant_values=-1) if pad_nodes else b.leaf_idx
            leaf_v0 = np.pad(b.leaf_v0, ((0, pad_leaves), (0, 0), (0, 0))) if pad_leaves else b.leaf_v0
            leaf_e1 = np.pad(b.leaf_e1, ((0, pad_leaves), (0, 0), (0, 0))) if pad_leaves else b.leaf_e1
            leaf_e2 = np.pad(b.leaf_e2, ((0, pad_leaves), (0, 0), (0, 0))) if pad_leaves else b.leaf_e2
            leaf_faces = (
                np.pad(b.leaf_faces, ((0, pad_leaves), (0, 0)), constant_values=-1) if pad_leaves else b.leaf_faces
            )
            self._device_arrays = tuple(
                jax.device_put(arr) for arr in (bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces)
            )
        return self._device_arrays

    @overload
    def visible_many(
        self,
        segments: npt.ArrayLike,
        *,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: Literal[False] = False,
    ) -> npt.NDArray[np.bool_]: ...

    @overload
    def visible_many(
        self,
        segments: npt.ArrayLike,
        *,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: Literal[True],
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]: ...

    def visible_many(
        self,
        segments: npt.ArrayLike,
        *,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: bool = False,
    ) -> npt.NDArray[np.bool_] | tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """For N segments ``(N, 2, 3)``, return whether each segment is clear of the mesh.

        When ``return_borderline`` is True, also returns a boolean mask of segments near float32
        triangle-edge, endpoint, or near-parallel tolerances that should be re-verified on CPU.
        """
        pairs = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
        count = len(pairs)
        result = np.ones(count, dtype=np.bool_)
        border = np.zeros(count, dtype=np.bool_)
        if self._empty or count == 0:
            return (result, border) if return_borderline else result
        starts, ends = pairs[:, 0], pairs[:, 1]
        deltas = ends - starts
        lengths = np.linalg.norm(deltas, axis=1)
        two_eps = 2.0 * RAY_EPSILON
        if return_borderline:
            border |= np.abs(lengths - two_eps) <= _T_BORDER_EPS
        cast = lengths > two_eps
        if not cast.any():
            return (result, border) if return_borderline else result
        rays = np.flatnonzero(cast)
        dirs_f64 = deltas[rays] / lengths[rays, None]
        origins_local = (starts[rays] + dirs_f64 * RAY_EPSILON - self._bvh.origin[None, :]).astype(np.float32)
        dirs_f32 = dirs_f64.astype(np.float32)
        t_maxs_f32 = (lengths[rays] - two_eps).astype(np.float32)

        dispatch_pallas = (
            ((not bool(jax.config.jax_disable_jit)) and _pallas_triton_available())
            if use_pallas is None
            else use_pallas
        )
        step = max(1, int(chunk_size))
        hits, ray_border = self._trace_any_hit_chunks(
            origins_local,
            dirs_f32,
            t_maxs_f32,
            step=step,
            dispatch_pallas=dispatch_pallas,
            interpret=interpret,
            return_borderline=return_borderline,
        )
        result[rays[hits]] = False
        if return_borderline:
            border[rays] |= ray_border
            return result, border
        return result

    def _trace_any_hit_chunks(
        self,
        origins_local: npt.NDArray[np.float32],
        dirs_f32: npt.NDArray[np.float32],
        t_maxs_f32: npt.NDArray[np.float32],
        *,
        step: int,
        dispatch_pallas: bool,
        interpret: bool,
        return_borderline: bool,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """Stream prepared any-hit ray chunks to the accelerator with pipelined host readback."""
        num_rays = len(origins_local)
        hits = np.zeros(num_rays, dtype=np.bool_)
        ray_border = np.zeros(num_rays, dtype=np.bool_)
        with _JAX_LOCK:
            bvh7 = self._arrays()[:7]
            pending: list[tuple[slice, int, jax.Array, jax.Array]] = []

            def _drain() -> None:
                for p_slice, p_n, out_h, out_b in pending:
                    hits[p_slice] = np.asarray(out_h)[:p_n]
                    if return_borderline:
                        ray_border[p_slice] = np.asarray(out_b)[:p_n] != 0
                pending.clear()

            for first in range(0, num_rays, step):
                n = min(step, num_rays - first)
                size = _ray_batch_size(n, step)
                part = slice(first, first + n)
                pad_n = size - n
                o_pad = np.pad(origins_local[part], ((0, pad_n), (0, 0))) if pad_n else origins_local[part]
                d_pad = np.pad(dirs_f32[part], ((0, pad_n), (0, 0)), constant_values=1.0) if pad_n else dirs_f32[part]
                t_pad = np.pad(t_maxs_f32[part], (0, pad_n), constant_values=0.0) if pad_n else t_maxs_f32[part]
                if dispatch_pallas:
                    o_dev, d_dev, t_dev, n_dev = jax.device_put((o_pad, d_pad, t_pad, np.array([n], dtype=np.int32)))
                    out_h, out_b = _trace_any_hit_pallas(*bvh7, o_dev, d_dev, t_dev, n_dev, interpret=interpret)
                else:
                    o_dev, d_dev, t_dev = jax.device_put((o_pad, d_pad, t_pad))
                    out_h, out_b = _trace_any_hit_kernel(*bvh7, o_dev, d_dev, t_dev)
                pending.append((part, n, out_h, out_b))
                if len(pending) >= _ANY_HIT_PIPELINE_CHUNKS:
                    _drain()
            _drain()
        return hits, ray_border

    def pair_visible_many(
        self,
        points: npt.ArrayLike,
        src_idx: npt.ArrayLike,
        dst_idx: npt.ArrayLike,
        *,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
    ) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
        """Evaluate area-pair visibility with GPU ray generation, center-ray early-out, and per-pair reduction.

        ``points`` has shape ``(A, S, 3)`` (world coordinates of ``S`` sample points per area, with sample 0
        being the center). ``src_idx`` and ``dst_idx`` have shape ``(P,)``. Returns ``(visible, borderline)``:
        ``visible`` is True for pairs guaranteed clear by GPU, and ``borderline`` is True for undecided pairs
        that encountered at least one float32-borderline ray and must be re-verified on CPU Embree.
        """
        pts = np.asarray(points, dtype=np.float64)
        src = np.asarray(src_idx, dtype=np.int32).reshape(-1)
        dst = np.asarray(dst_idx, dtype=np.int32).reshape(-1)
        num_pairs = len(src)
        if num_pairs == 0:
            return np.zeros(0, dtype=np.bool_), np.zeros(0, dtype=np.bool_)
        if self._empty:
            return np.ones(num_pairs, dtype=np.bool_), np.zeros(num_pairs, dtype=np.bool_)

        samples = int(pts.shape[1])
        pts_local = (pts - self._bvh.origin[None, None, :]).astype(np.float32)
        dispatch_pallas = (
            ((not bool(jax.config.jax_disable_jit)) and _pallas_triton_available())
            if use_pallas is None
            else use_pallas
        )
        step = max(1, int(chunk_size))
        visible = np.zeros(num_pairs, dtype=np.bool_)
        stage1_border = np.zeros(num_pairs, dtype=np.bool_)
        borderline = np.zeros(num_pairs, dtype=np.bool_)

        with _JAX_LOCK:
            bvh7 = self._arrays()[:7]
            pts_dev = jax.device_put(pts_local)
            # Stage 1: center-to-center (sample 0 -> sample 0), 1 ray per pair.
            self._pair_center_pass(
                bvh7,
                pts_dev,
                src,
                dst,
                step=step,
                dispatch_pallas=dispatch_pallas,
                interpret=interpret,
                visible=visible,
                stage1_border=stage1_border,
            )
            if samples <= 1:
                borderline = (~visible) & stage1_border
                return visible, borderline
            rem_idx = np.flatnonzero(~visible)
            if len(rem_idx) == 0:
                return visible, borderline
            # Stage 2: remaining S*S - 1 sample pairs for pairs not already proven clear.
            self._pair_samples_pass(
                bvh7,
                pts_dev,
                src[rem_idx],
                dst[rem_idx],
                rem_idx=rem_idx,
                samples=samples,
                step=step,
                dispatch_pallas=dispatch_pallas,
                interpret=interpret,
                visible=visible,
                stage1_border=stage1_border,
                borderline=borderline,
            )
        return visible, borderline

    def _pair_center_pass(
        self,
        bvh7: tuple[jax.Array, ...],
        pts_dev: jax.Array,
        src: npt.NDArray[np.int32],
        dst: npt.NDArray[np.int32],
        *,
        step: int,
        dispatch_pallas: bool,
        interpret: bool,
        visible: npt.NDArray[np.bool_],
        stage1_border: npt.NDArray[np.bool_],
    ) -> None:
        """Trace center-to-center rays on GPU in pipelined chunks."""
        num_pairs = len(src)
        pending: list[tuple[slice, int, jax.Array, jax.Array]] = []

        def _drain() -> None:
            for p_slice, p_n, clear_d, bord_d in pending:
                visible[p_slice] = np.asarray(clear_d)[:p_n]
                stage1_border[p_slice] = np.asarray(bord_d)[:p_n]
            pending.clear()

        for first in range(0, num_pairs, step):
            n = min(step, num_pairs - first)
            size = _ray_batch_size(n, step)
            part = slice(first, first + n)
            pad_n = size - n
            s_pad = np.pad(src[part], (0, pad_n)) if pad_n else src[part]
            d_pad = np.pad(dst[part], (0, pad_n)) if pad_n else dst[part]
            s_dev, d_dev, n_dev = jax.device_put((s_pad, d_pad, np.array([n], dtype=np.int32)))
            o_dev, dir_dev, t_dev, len_b = _generate_pair_center_rays_gpu(
                pts_dev, s_dev, d_dev, n_dev, ray_epsilon=RAY_EPSILON
            )
            if dispatch_pallas:
                hit_d, bord_d = _trace_any_hit_pallas(*bvh7, o_dev, dir_dev, t_dev, n_dev, interpret=interpret)
            else:
                hit_d, bord_d = _trace_any_hit_kernel(*bvh7, o_dev, dir_dev, t_dev)
            clear_d, is_b_d = _reduce_center_hits_gpu(hit_d, bord_d, len_b)
            pending.append((part, n, clear_d, is_b_d))
            if len(pending) >= _ANY_HIT_PIPELINE_CHUNKS:
                _drain()
        _drain()

    def _pair_samples_pass(
        self,
        bvh7: tuple[jax.Array, ...],
        pts_dev: jax.Array,
        rem_src: npt.NDArray[np.int32],
        rem_dst: npt.NDArray[np.int32],
        *,
        rem_idx: npt.NDArray[np.intp],
        samples: int,
        step: int,
        dispatch_pallas: bool,
        interpret: bool,
        visible: npt.NDArray[np.bool_],
        stage1_border: npt.NDArray[np.bool_],
        borderline: npt.NDArray[np.bool_],
    ) -> None:
        """Trace the remaining ``samples**2 - 1`` sample rays for undecided pairs with GPU reduction."""
        sample_pairs = [(si, di) for si in range(samples) for di in range(samples) if not (si == 0 and di == 0)]
        rays_per_pair = len(sample_pairs)
        s_idx_dev, d_idx_dev = jax.device_put(
            (
                np.array([p[0] for p in sample_pairs], dtype=np.int32),
                np.array([p[1] for p in sample_pairs], dtype=np.int32),
            )
        )
        pairs_per_chunk = max(1, step // rays_per_pair)
        on_gpu = jax.default_backend() != "cpu"
        num_rem = len(rem_src)
        pending: list[tuple[npt.NDArray[np.intp], int, jax.Array, jax.Array]] = []

        def _drain() -> None:
            for r_ids, p_n, clear_d, bord_d in pending:
                clr = np.asarray(clear_d)[:p_n]
                any_b = np.asarray(bord_d)[:p_n]
                visible[r_ids] = clr
                borderline[r_ids] = (~clr) & (any_b | stage1_border[r_ids])
            pending.clear()

        for first in range(0, num_rem, pairs_per_chunk):
            n = min(pairs_per_chunk, num_rem - first)
            pairs_cap = pairs_per_chunk if on_gpu else min(pairs_per_chunk, _next_pow2(n, 1))
            chunk_rays = _ray_batch_size(pairs_cap * rays_per_pair, max(step, pairs_cap * rays_per_pair))
            part = slice(first, first + n)
            pad_p = pairs_cap - n
            s_pad = np.pad(rem_src[part], (0, pad_p)) if pad_p else rem_src[part]
            d_pad = np.pad(rem_dst[part], (0, pad_p)) if pad_p else rem_dst[part]
            s_dev, d_dev, np_dev, nr_dev = jax.device_put(
                (
                    s_pad,
                    d_pad,
                    np.array([n], dtype=np.int32),
                    np.array([n * rays_per_pair], dtype=np.int32),
                )
            )
            o_dev, dir_dev, t_dev, len_b = _generate_pair_sample_rays_gpu(
                pts_dev,
                s_dev,
                d_dev,
                s_idx_dev,
                d_idx_dev,
                np_dev,
                ray_epsilon=RAY_EPSILON,
                chunk_rays=chunk_rays,
            )
            if dispatch_pallas:
                hit_d, bord_d = _trace_any_hit_pallas(*bvh7, o_dev, dir_dev, t_dev, nr_dev, interpret=interpret)
            else:
                hit_d, bord_d = _trace_any_hit_kernel(*bvh7, o_dev, dir_dev, t_dev)
            clear_d, any_b_d = _reduce_pair_hits_gpu(
                hit_d, bord_d, len_b, pairs_cap=pairs_cap, rays_per_pair=rays_per_pair
            )
            pending.append((rem_idx[part], n, clear_d, any_b_d))
            if len(pending) >= _ANY_HIT_PIPELINE_CHUNKS:
                _drain()
        _drain()

    @overload
    def intersects_first(
        self,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_dist: float = 1e30,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: Literal[False] = False,
    ) -> npt.NDArray[np.int64]: ...

    @overload
    def intersects_first(
        self,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_dist: float = 1e30,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: Literal[True],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]: ...

    def intersects_first(
        self,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_dist: float = 1e30,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: bool = False,
    ) -> npt.NDArray[np.int64] | tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """For N rays ``(origins, directions)``, return the first hit face index or ``-1``.

        When ``return_borderline`` is True, also returns a boolean mask of rays near float32
        triangle-edge, origin, or tie tolerances that should be re-verified on CPU.
        """
        orig = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
        dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        count = len(orig)
        result = np.full(count, -1, dtype=np.int64)
        border = np.zeros(count, dtype=np.bool_)
        if self._empty or count == 0:
            return (result, border) if return_borderline else result
        norms = np.linalg.norm(dirs, axis=1)
        valid = norms > 0.0
        if not valid.any():
            return (result, border) if return_borderline else result
        rays = np.flatnonzero(valid)
        origins_local = (orig[rays] - self._bvh.origin[None, :]).astype(np.float32)
        dirs_f32 = (dirs[rays] / norms[rays, None]).astype(np.float32)
        t_max_f32 = np.full(len(rays), np.float32(max_dist), dtype=np.float32)

        dispatch_pallas = (
            ((not bool(jax.config.jax_disable_jit)) and _pallas_triton_available())
            if use_pallas is None
            else use_pallas
        )
        step = max(1, int(chunk_size))
        found = np.full(len(rays), -1, dtype=np.int64)
        found_border = np.zeros(len(rays), dtype=np.bool_)
        with _JAX_LOCK:
            bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces = self._arrays()
            for first in range(0, len(rays), step):
                n = min(step, len(rays) - first)
                size = _ray_batch_size(n, step)
                part = slice(first, first + n)
                pad_n = size - n
                o_pad = np.pad(origins_local[part], ((0, pad_n), (0, 0)))
                d_pad = np.pad(dirs_f32[part], ((0, pad_n), (0, 0)), constant_values=1.0)
                t_pad = np.pad(t_max_f32[part], (0, pad_n), constant_values=0.0)
                o_dev, d_dev, t_dev = jax.device_put((o_pad, d_pad, t_pad))
                if dispatch_pallas:
                    out_f, out_b = _trace_first_hit_pallas(
                        bmin,
                        bmax,
                        miss_next,
                        leaf_idx,
                        leaf_v0,
                        leaf_e1,
                        leaf_e2,
                        leaf_faces,
                        o_dev,
                        d_dev,
                        t_dev,
                        interpret=interpret,
                    )
                else:
                    out_f, out_b = _trace_first_hit_kernel(
                        bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, o_dev, d_dev, t_dev
                    )
                found[part] = np.asarray(out_f)[:n].astype(np.int64)
                if return_borderline:
                    found_border[part] = np.asarray(out_b)[:n] != 0
        result[rays] = found
        if return_borderline:
            border[rays] = found_border
            return result, border
        return result

    @overload
    def inside_solid_faces(
        self,
        points: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
        chunk_size: int = SOLID_RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: Literal[False] = False,
    ) -> npt.NDArray[np.int64]: ...

    @overload
    def inside_solid_faces(
        self,
        points: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
        chunk_size: int = SOLID_RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: Literal[True],
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]: ...

    def inside_solid_faces(
        self,
        points: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
        chunk_size: int = SOLID_RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
        return_borderline: bool = False,
    ) -> npt.NDArray[np.int64] | tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """For N points ``(N, 3)``, return the face index through which direction 0 leaves the solid, or ``-1``.

        Evaluates both directions and up to ``most_touching`` touching-solid steps inside a single fused
        BVH traversal, streaming in one fixed chunk size with a runtime ``n_active`` count so GPU
        compilation happens at most once per BVH bucket. When ``return_borderline`` is True, also returns
        a boolean mask of rays near float32 tolerances that should be re-verified on CPU.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        count = len(pts)
        result = np.full(count, -1, dtype=np.int64)
        border = np.zeros(count, dtype=np.bool_)
        if self._empty or count == 0:
            return (result, border) if return_borderline else result
        dirs_arr = np.asarray(directions, dtype=np.float64).reshape(2, 3)
        dirs_f32 = (dirs_arr / np.linalg.norm(dirs_arr, axis=1, keepdims=True)).astype(np.float32)
        pts_local = (pts - self._bvh.origin[None, :]).astype(np.float32)

        dispatch_pallas = (
            ((not bool(jax.config.jax_disable_jit)) and _pallas_triton_available())
            if use_pallas is None
            else use_pallas
        )
        step = max(1, int(chunk_size))
        with _JAX_LOCK:
            bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces = self._arrays()
            dirs_dev = self._device_dirs(dirs_f32)
            pending: list[tuple[slice, int, jax.Array, jax.Array]] = []

            def _drain() -> None:
                for p_slice, p_n, out_f, out_b in pending:
                    result[p_slice] = np.asarray(out_f)[:p_n].astype(np.int64)
                    if return_borderline:
                        border[p_slice] = np.asarray(out_b)[:p_n] != 0
                pending.clear()

            for first in range(0, count, step):
                n = min(step, count - first)
                size = _ray_batch_size(n, step)
                part = slice(first, first + n)
                pad_n = size - n
                p_pad = np.pad(pts_local[part], ((0, pad_n), (0, 0))) if pad_n else pts_local[part]
                p_dev, n_dev = jax.device_put((p_pad, np.array([n], dtype=np.int32)))
                if dispatch_pallas:
                    out_f, out_b = _trace_inside_solid_pallas(
                        bmin,
                        bmax,
                        miss_next,
                        leaf_idx,
                        leaf_v0,
                        leaf_e1,
                        leaf_e2,
                        leaf_faces,
                        p_dev,
                        n_dev,
                        dirs_dev,
                        touching=touching,
                        most_touching=most_touching,
                        interpret=interpret,
                    )
                else:
                    out_f, out_b = _trace_inside_solid_xla(
                        bmin,
                        bmax,
                        miss_next,
                        leaf_idx,
                        leaf_v0,
                        leaf_e1,
                        leaf_e2,
                        leaf_faces,
                        p_dev,
                        n_dev,
                        dirs_dev,
                        touching=touching,
                        most_touching=most_touching,
                    )
                pending.append((part, n, out_f, out_b))
                if len(pending) >= _INSIDE_PIPELINE_CHUNKS:
                    _drain()
            _drain()
        return (result, border) if return_borderline else result

    def inside_solid_faces_grids(
        self,
        specs: Sequence[tuple[npt.NDArray[np.float32], int, int, float, float]],
        directions: npt.ArrayLike,
        *,
        touching: float = 0.01,
        most_touching: int = 16,
        chunk_size: int = SOLID_RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
    ) -> tuple[list[npt.NDArray[np.int64]], list[npt.NDArray[np.int64]]]:
        """Evaluate ``inside_solid_faces`` across 2D grid specs with GPU-native point generation.

        Avoids CPU ``divmod``/``column_stack``/``numpy._all`` point materialization and host-to-device
        coordinate uploads. Returns ``(faces_per_grid, borderline_indices_per_grid)``.
        """
        out_faces: list[npt.NDArray[np.int64]] = [np.full(nx * ny, -1, dtype=np.int64) for _, nx, ny, _, _ in specs]
        empty_idx = np.zeros(0, dtype=np.int64)
        out_border: list[npt.NDArray[np.int64]] = [empty_idx for _ in specs]
        if self._empty or not specs:
            return out_faces, out_border

        bvh_orig = self._bvh.origin
        bvh_lo = bvh_orig + self._bvh.bmin[0].astype(np.float64)
        bvh_hi = bvh_orig + self._bvh.bmax[0].astype(np.float64)
        active_idx = _active_grid_indices(specs, bvh_lo, bvh_hi, touching)
        if not active_idx:
            return out_faces, out_border

        dirs_arr = np.asarray(directions, dtype=np.float64).reshape(2, 3)
        dirs_f32 = (dirs_arr / np.linalg.norm(dirs_arr, axis=1, keepdims=True)).astype(np.float32)
        dispatch_pallas = (
            ((not bool(jax.config.jax_disable_jit)) and _pallas_triton_available())
            if use_pallas is None
            else use_pallas
        )
        step = max(1, int(chunk_size))
        max_grids_per_wave = _GRID_SPEC_LADDER[-1]

        with _JAX_LOCK:
            bvh = self._arrays()
            dirs_dev = self._device_dirs(dirs_f32)
            for wave_start in range(0, len(active_idx), max_grids_per_wave):
                wave_ids = active_idx[wave_start : wave_start + max_grids_per_wave]
                host_meta, counts, total_pts = _pack_grid_wave(specs, wave_ids, bvh_orig)
                grid_devs = jax.device_put(host_meta)
                wave_faces, wave_border = self._trace_grid_wave(
                    bvh,
                    grid_devs,
                    dirs_dev,
                    total_pts=total_pts,
                    step=step,
                    touching=touching,
                    most_touching=most_touching,
                    dispatch_pallas=dispatch_pallas,
                    interpret=interpret,
                )
                cuts = np.cumsum(counts)[:-1]
                for idx, f_part, b_part in zip(
                    wave_ids, np.split(wave_faces, cuts), np.split(wave_border, cuts), strict=True
                ):
                    out_faces[idx] = f_part
                    if b_part.any():
                        out_border[idx] = np.flatnonzero(b_part)
        return out_faces, out_border

    def _trace_grid_wave(
        self,
        bvh: tuple[jax.Array, ...],
        grid_devs: tuple[jax.Array, ...],
        dirs_dev: jax.Array,
        *,
        total_pts: int,
        step: int,
        touching: float,
        most_touching: int,
        dispatch_pallas: bool,
        interpret: bool,
    ) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.bool_]]:
        """Trace one wave of GPU-generated grid points with pipelined chunk readbacks."""
        bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces = bvh
        wave_faces = np.full(total_pts, -1, dtype=np.int64)
        wave_border = np.zeros(total_pts, dtype=np.bool_)
        pending: list[tuple[slice, int, jax.Array, jax.Array]] = []

        def _drain() -> None:
            for p_slice, p_n, out_f, out_b in pending:
                wave_faces[p_slice] = np.asarray(out_f)[:p_n].astype(np.int64)
                wave_border[p_slice] = np.asarray(out_b)[:p_n] != 0
            pending.clear()

        for first in range(0, total_pts, step):
            n = min(step, total_pts - first)
            size = _ray_batch_size(n, step)
            c_dev, n_dev = jax.device_put((np.int32(first), np.array([n], dtype=np.int32)))
            p_dev = _generate_grid_points_gpu(*grid_devs, c_dev, n_dev[0], chunk_size=size)
            if dispatch_pallas:
                out_f, out_b = _trace_inside_solid_pallas(
                    bmin,
                    bmax,
                    miss_next,
                    leaf_idx,
                    leaf_v0,
                    leaf_e1,
                    leaf_e2,
                    leaf_faces,
                    p_dev,
                    n_dev,
                    dirs_dev,
                    touching=touching,
                    most_touching=most_touching,
                    interpret=interpret,
                )
            else:
                out_f, out_b = _trace_inside_solid_xla(
                    bmin,
                    bmax,
                    miss_next,
                    leaf_idx,
                    leaf_v0,
                    leaf_e1,
                    leaf_e2,
                    leaf_faces,
                    p_dev,
                    n_dev,
                    dirs_dev,
                    touching=touching,
                    most_touching=most_touching,
                )
            pending.append((slice(first, first + n), n, out_f, out_b))
            if len(pending) >= _INSIDE_PIPELINE_CHUNKS:
                _drain()
        _drain()
        return wave_faces, wave_border


__all__ = [
    "AUTO_MIN_RAYS",
    "GPU_RAYTRACE_ENV",
    "JAX_DEVICE_LOCK",
    "LEAF_SIZE",
    "MIN_BVH_LEAVES",
    "MIN_BVH_NODES",
    "MIN_RAY_BATCH",
    "PAIR_CHUNK",
    "PALLAS_INSIDE_BLOCK",
    "RAY_CHUNK",
    "RAY_EPSILON",
    "SOLID_RAY_CHUNK",
    "JaxRayIntersector",
    "LinearBVH",
    "build_bvh",
    "gpu_raytrace_enabled",
    "gpu_raytrace_mode",
]
