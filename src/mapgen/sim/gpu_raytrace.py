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
from dataclasses import dataclass
from typing import Any, Final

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
# Serializes JAX device uploads and kernel launches so worker threads never race on the accelerator.
JAX_DEVICE_LOCK: Final = threading.RLock()
_JAX_LOCK: Final = JAX_DEVICE_LOCK
# Auto-mode minimum batch size to amortize BVH build and device launch latency (large sight batches only).
AUTO_MIN_RAYS: Final = 32_768
# Segment endpoint inset matching `mapgen.geometry.collision._RAY_EPSILON`.
RAY_EPSILON: Final = 1e-3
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
) -> jax.Array:
    """Return boolean array ``(R,)`` indicating whether each ray hits any triangle in ``[0, t_max)``."""
    num_rays = origins.shape[0]
    max_steps = jnp.int32(bmin.shape[0])
    inv_dirs = _safe_inv_dir(dirs)
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    bary_eps = jnp.float32(_BARY_EPS)
    det_eps = jnp.float32(_DET_EPS)

    init_node = jnp.where(t_maxs > zero, jnp.int32(0), jnp.int32(-1))
    init_hit = jnp.zeros((num_rays,), dtype=jnp.bool_)
    init_step = jnp.int32(0)

    def cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        node, hit, step = state
        return jnp.any((node >= 0) & (~hit)) & (step < max_steps)

    def body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        node, hit, step = state
        active = (node >= 0) & (~hit)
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
        aabb_hit = active & (tmax >= jnp.maximum(tmin, zero)) & (tmin <= t_maxs)

        lidx = leaf_idx[safe_node]
        is_leaf = lidx >= 0
        test_leaf = aabb_hit & is_leaf
        safe_lidx = jnp.maximum(lidx, jnp.int32(0))

        v0 = leaf_v0[safe_lidx]
        e1 = leaf_e1[safe_lidx]
        e2 = leaf_e2[safe_lidx]
        pvec = jnp.cross(dirs[:, None, :], e2)
        det = jnp.sum(e1 * pvec, axis=-1)
        valid_det = jnp.abs(det) > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
        tvec = origins[:, None, :] - v0
        u = jnp.sum(tvec * pvec, axis=-1) * inv_det
        qvec = jnp.cross(tvec, e1)
        v = jnp.sum(dirs[:, None, :] * qvec, axis=-1) * inv_det
        t = jnp.sum(e2 * qvec, axis=-1) * inv_det
        tri_hit = (
            valid_det
            & (u >= -bary_eps)
            & (v >= -bary_eps)
            & (u + v <= one + bary_eps)
            & (t >= zero)
            & (t < t_maxs[:, None])
        )
        leaf_hit = test_leaf & jnp.any(tri_hit, axis=-1)

        new_hit = hit | leaf_hit
        next_node = jnp.where(
            (~active) | leaf_hit,
            jnp.int32(-1),
            jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node]),
        )
        return next_node, new_hit, step + jnp.int32(1)

    _, final_hit, _ = jax.lax.while_loop(cond, body, (init_node, init_hit, init_step))
    return final_hit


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
) -> jax.Array:
    """Return int32 face index ``(R,)`` of the closest hit in ``[0, t_max)``, or ``-1`` if none."""
    num_rays = origins.shape[0]
    max_steps = jnp.int32(bmin.shape[0])
    inv_dirs = _safe_inv_dir(dirs)
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    bary_eps = jnp.float32(_BARY_EPS)
    det_eps = jnp.float32(_DET_EPS)
    inf_f = jnp.float32(jnp.inf)

    init_node = jnp.where(t_maxs > zero, jnp.int32(0), jnp.int32(-1))
    init_best_t = t_maxs
    init_best_face = jnp.full((num_rays,), jnp.int32(-1), dtype=jnp.int32)
    init_step = jnp.int32(0)

    def cond(state: tuple[jax.Array, jax.Array, jax.Array, jax.Array]) -> jax.Array:
        node, _, _, step = state
        return jnp.any(node >= 0) & (step < max_steps)

    def body(
        state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        node, best_t, best_face, step = state
        active = node >= 0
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
        aabb_hit = active & (tmax >= jnp.maximum(tmin, zero)) & (tmin <= best_t)

        lidx = leaf_idx[safe_node]
        is_leaf = lidx >= 0
        test_leaf = aabb_hit & is_leaf
        safe_lidx = jnp.maximum(lidx, jnp.int32(0))

        v0 = leaf_v0[safe_lidx]
        e1 = leaf_e1[safe_lidx]
        e2 = leaf_e2[safe_lidx]
        pvec = jnp.cross(dirs[:, None, :], e2)
        det = jnp.sum(e1 * pvec, axis=-1)
        valid_det = jnp.abs(det) > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
        tvec = origins[:, None, :] - v0
        u = jnp.sum(tvec * pvec, axis=-1) * inv_det
        qvec = jnp.cross(tvec, e1)
        v = jnp.sum(dirs[:, None, :] * qvec, axis=-1) * inv_det
        t = jnp.sum(e2 * qvec, axis=-1) * inv_det
        tri_hit = (
            test_leaf[:, None]
            & valid_det
            & (u >= -bary_eps)
            & (v >= -bary_eps)
            & (u + v <= one + bary_eps)
            & (t >= zero)
            & (t < best_t[:, None])
        )
        cand_t = jnp.where(tri_hit, t, inf_f)
        min_slot = jnp.argmin(cand_t, axis=-1)
        min_t = jnp.take_along_axis(cand_t, min_slot[:, None], axis=-1)[:, 0]
        improved = min_t < best_t
        slot_face = jnp.take_along_axis(leaf_faces[safe_lidx], min_slot[:, None], axis=-1)[:, 0]
        new_best_t = jnp.where(improved, min_t, best_t)
        new_best_face = jnp.where(improved, slot_face, best_face)
        next_node = jnp.where(
            ~active,
            jnp.int32(-1),
            jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node]),
        )
        return next_node, new_best_t, new_best_face, step + jnp.int32(1)

    _, _, final_face, _ = jax.lax.while_loop(cond, body, (init_node, init_best_t, init_best_face, init_step))
    return final_face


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
    best_t: jax.Array,
    best_face: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array]:
    """Test ``LEAF_SIZE`` triangles per lane in registers and retain closest ``(t, face_id)``."""
    leaf_v0_ref, leaf_e1_ref, leaf_e2_ref, leaf_faces_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    neg_bary, pos_bary, det_eps = jnp.float32(-_BARY_EPS), jnp.float32(1.0 + _BARY_EPS), jnp.float32(_DET_EPS)
    cur_t, cur_face = best_t, best_face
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
        valid_det = jnp.abs(det) > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
        tx, ty, tz = ox - v0x, oy - v0y, oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
        tri_hit = (
            test_leaf & valid_det & (u >= neg_bary) & (v >= neg_bary) & (u + v <= pos_bary) & (t >= zero) & (t < cur_t)
        )
        cur_t = jnp.where(tri_hit, t, cur_t)
        cur_face = jnp.where(tri_hit, f_id, cur_face)
    return cur_t, cur_face


def _make_first_hit_face_pallas_kernel(num_rays: int, num_nodes: int) -> Any:
    """Build a fused Pallas-Triton closest-hit BVH kernel returning the closest face index or ``-1``."""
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
    ) -> None:
        pid = pl.program_id(0)
        ray_idx = pid * jnp.int32(PALLAS_RAY_BLOCK) + jnp.arange(0, PALLAS_RAY_BLOCK, dtype=jnp.int32)
        in_bounds = ray_idx < jnp.int32(num_rays)
        safe_ray = jnp.minimum(ray_idx, jnp.int32(num_rays - 1))
        zero = jnp.float32(0.0)
        tmax = load_fn(t_maxs_ref.at[safe_ray], mask=in_bounds, other=zero)
        active_init = in_bounds & (tmax > zero)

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

        def body(
            state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
            node, best_t, best_face, step = state
            active = node >= jnp.int32(0)
            safe_node = jnp.maximum(node, jnp.int32(0))
            aabb_hit = _pallas_slab_hit_face(
                bmin_ref,
                bmax_ref,
                safe_node,
                active,
                ray_orig=ray_orig,
                ray_inv_dir=ray_inv,
                best_t=best_t,
                load_fn=load_fn,
            )
            lidx = load_fn(leaf_idx_ref.at[safe_node], mask=active, other=jnp.int32(-1))
            mnext = load_fn(miss_next_ref.at[safe_node], mask=active, other=jnp.int32(-1))
            is_leaf = lidx >= jnp.int32(0)
            test_leaf = aabb_hit & is_leaf
            new_t, new_face = jax.lax.cond(
                _any_lane_triton(test_leaf),
                lambda: _pallas_leaf_closest_face(
                    leaf_refs,
                    jnp.maximum(lidx, jnp.int32(0)),
                    test_leaf,
                    best_t,
                    best_face,
                    ray_orig=ray_orig,
                    ray_dir=ray_dir,
                    load_fn=load_fn,
                ),
                lambda: (best_t, best_face),
            )
            next_node = jnp.where(~active, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext))
            return next_node, new_t, new_face, step + jnp.int32(1)

        _, _, final_face, _ = jax.lax.while_loop(
            lambda st: _any_lane_triton(st[0] >= jnp.int32(0)) & (st[3] < max_steps),
            body,
            (init_node, tmax, init_face, jnp.int32(0)),
        )
        store_fn(out_face_ref.at[safe_ray], final_face, mask=in_bounds)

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
) -> jax.Array:
    """Trace closest-hit face indices via a fused Pallas-Triton BVH kernel."""
    num_rays = int(origins.shape[0])
    num_nodes = int(bmin.shape[0])
    num_blocks = (num_rays + PALLAS_RAY_BLOCK - 1) // PALLAS_RAY_BLOCK
    inv_dirs = _safe_inv_dir(dirs)
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=2)
    )
    out: jax.Array = pl.pallas_call(
        _make_first_hit_face_pallas_kernel(num_rays, num_nodes),
        out_shape=jax.ShapeDtypeStruct((num_rays,), jnp.int32),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="gpu_raytrace_first_hit_face_pallas",
    )(bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, origins, dirs, inv_dirs, t_maxs)
    return out


def _pallas_leaf_any_hit(
    leaf_refs: tuple[Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    t_max: jax.Array,
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> jax.Array:
    """Test ``LEAF_SIZE`` triangles per lane in registers and return ``int32`` 1/0 mask of any hit in ``[0, t_max)``."""
    leaf_v0_ref, leaf_e1_ref, leaf_e2_ref = leaf_refs
    ox, oy, oz = ray_orig
    dx, dy, dz = ray_dir
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    neg_bary, pos_bary, det_eps = jnp.float32(-_BARY_EPS), jnp.float32(1.0 + _BARY_EPS), jnp.float32(_DET_EPS)
    hit = jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.bool_)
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
        valid_det = jnp.abs(det) > det_eps
        inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
        tx, ty, tz = ox - v0x, oy - v0y, oz - v0z
        u = (tx * px + ty * py + tz * pz) * inv_det
        qx, qy, qz = ty * e1z - tz * e1y, tz * e1x - tx * e1z, tx * e1y - ty * e1x
        v = (dx * qx + dy * qy + dz * qz) * inv_det
        t = (e2x * qx + e2y * qy + e2z * qz) * inv_det
        tri_hit = (
            test_leaf & valid_det & (u >= neg_bary) & (v >= neg_bary) & (u + v <= pos_bary) & (t >= zero) & (t < t_max)
        )
        hit = hit | tri_hit
    return hit.astype(jnp.int32)


def _make_any_hit_pallas_kernel(num_rays: int, num_nodes: int) -> Any:
    """Build a fused Pallas-Triton any-hit BVH kernel with runtime ``n_active`` for fixed-chunk tracing."""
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
    ) -> None:
        pid = pl.program_id(0)
        block_start = pid * jnp.int32(PALLAS_RAY_BLOCK)
        n_active = n_active_ref[0]
        ray_idx = block_start + jnp.arange(0, PALLAS_RAY_BLOCK, dtype=jnp.int32)
        in_bounds = ray_idx < n_active
        safe_ray = jnp.minimum(ray_idx, jnp.int32(num_rays - 1))

        def _run_block() -> jax.Array:
            zero = jnp.float32(0.0)
            tmax = load_fn(t_maxs_ref.at[safe_ray], mask=in_bounds, other=zero)
            active_init = in_bounds & (tmax > zero)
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
            init_hit = jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.int32)

            def body(
                state: tuple[jax.Array, jax.Array, jax.Array],
            ) -> tuple[jax.Array, jax.Array, jax.Array]:
                node, hit, step = state
                active = (node >= jnp.int32(0)) & (hit == jnp.int32(0))
                safe_node = jnp.maximum(node, jnp.int32(0))
                aabb_hit = _pallas_slab_hit_face(
                    bmin_ref,
                    bmax_ref,
                    safe_node,
                    active,
                    ray_orig=ray_orig,
                    ray_inv_dir=ray_inv,
                    best_t=tmax,
                    load_fn=load_fn,
                )
                lidx = load_fn(leaf_idx_ref.at[safe_node], mask=active, other=jnp.int32(-1))
                mnext = load_fn(miss_next_ref.at[safe_node], mask=active, other=jnp.int32(-1))
                is_leaf = lidx >= jnp.int32(0)
                test_leaf = aabb_hit & is_leaf
                leaf_hit = jax.lax.cond(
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
                    lambda: jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.int32),
                )
                new_hit = jnp.where(leaf_hit > jnp.int32(0), jnp.int32(1), hit)
                next_node = jnp.where(
                    (~active) | (leaf_hit > jnp.int32(0)),
                    jnp.int32(-1),
                    jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext),
                )
                return next_node, new_hit, step + jnp.int32(1)

            _, final_hit, _ = jax.lax.while_loop(
                lambda st: _any_lane_triton(st[0] >= jnp.int32(0)) & (st[2] < max_steps),
                body,
                (init_node, init_hit, jnp.int32(0)),
            )
            return final_hit

        def _noop() -> jax.Array:
            return jnp.zeros((PALLAS_RAY_BLOCK,), dtype=jnp.int32)

        final_hit = jax.lax.cond(block_start < n_active, _run_block, _noop)
        store_fn(out_hit_ref.at[safe_ray], final_hit, mask=in_bounds)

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
) -> jax.Array:
    """Trace any-hit visibility rays via a fused Pallas-Triton BVH kernel with fixed chunk shape."""
    num_rays = int(origins.shape[0])
    num_nodes = int(bmin.shape[0])
    num_blocks = (num_rays + PALLAS_RAY_BLOCK - 1) // PALLAS_RAY_BLOCK
    inv_dirs = _safe_inv_dir(dirs)
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=2)
    )
    out: jax.Array = pl.pallas_call(
        _make_any_hit_pallas_kernel(num_rays, num_nodes),
        out_shape=jax.ShapeDtypeStruct((num_rays,), jnp.int32),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="gpu_raytrace_any_hit_pallas",
    )(bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, origins, dirs, inv_dirs, t_maxs, n_active)
    return out > jnp.int32(0)


# Large finite sentinel distance used in fused inside-solid BVH traversal (avoids inf arithmetic in Triton).
_BIG_T: Final = 1e30
_BIG_T_HIT: Final = 1e29


def _pallas_leaf_dual_hit(
    leaf_refs: tuple[Any, Any, Any, Any],
    safe_lidx: jax.Array,
    test_leaf: jax.Array,
    best_state: tuple[jax.Array, jax.Array, jax.Array],
    *,
    ray_orig: tuple[jax.Array, jax.Array, jax.Array],
    ray_dir: tuple[jax.Array, jax.Array, jax.Array],
    load_fn: Any,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Test ``LEAF_SIZE`` triangles and track closest leaving (``det < 0``) and entering (``det > 0``) hits.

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
    cur_out_t, cur_out_face, cur_into_t = best_state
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
        base_hit = test_leaf & valid_det & (u >= neg_bary) & (v >= neg_bary) & (u + v <= pos_bary) & (t >= zero)
        out_hit = base_hit & is_out & (t < cur_out_t)
        into_hit = base_hit & is_into & (t < cur_into_t)
        cur_out_t = jnp.where(out_hit, t, cur_out_t)
        cur_out_face = jnp.where(out_hit, f_id, cur_out_face)
        cur_into_t = jnp.where(into_hit, t, cur_into_t)
    return cur_out_t, cur_out_face, cur_into_t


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
) -> jax.Array:
    """Trace one inside-solid direction with up to ``most_touching`` touching-solid steps in Pallas-Triton."""
    bmin_ref, bmax_ref, miss_next_ref, leaf_idx_ref = bvh_refs[:4]
    leaf_refs = bvh_refs[4:]
    dx, dy, dz = ray_dir
    touch = jnp.float32(touching)
    two_touch = jnp.float32(2.0 * touching)
    big_t, big_t_hit = jnp.float32(_BIG_T), jnp.float32(_BIG_T_HIT)
    max_steps = jnp.int32(num_nodes)
    max_touch_i = jnp.int32(most_touching)

    def _touch_body(
        t_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
        cx, cy, cz, still, saved_face, t_step = t_state
        init_node = jnp.where(still, jnp.int32(0), jnp.int32(-1))
        init_out_t = jnp.full((PALLAS_RAY_BLOCK,), big_t, dtype=jnp.float32)
        init_out_face = jnp.full((PALLAS_RAY_BLOCK,), jnp.int32(-1), dtype=jnp.int32)
        init_into_t = jnp.full((PALLAS_RAY_BLOCK,), big_t, dtype=jnp.float32)

        def _bvh_body(
            b_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
        ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
            node, b_out_t, b_out_f, b_into_t, step = b_state
            b_act = node >= jnp.int32(0)
            safe_node = jnp.maximum(node, jnp.int32(0))
            cull_t = jnp.minimum(
                jnp.maximum(b_out_t, b_into_t),
                jnp.minimum(b_out_t, b_into_t) + two_touch,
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
            n_out_t, n_out_f, n_into_t = jax.lax.cond(
                _any_lane_triton(test_leaf),
                lambda: _pallas_leaf_dual_hit(
                    leaf_refs,
                    jnp.maximum(lidx, jnp.int32(0)),
                    test_leaf,
                    (b_out_t, b_out_f, b_into_t),
                    ray_orig=(cx, cy, cz),
                    ray_dir=ray_dir,
                    load_fn=load_fn,
                ),
                lambda: (b_out_t, b_out_f, b_into_t),
            )
            next_node = jnp.where(~b_act, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), mnext))
            return next_node, n_out_t, n_out_f, n_into_t, step + jnp.int32(1)

        _, out_t, out_f, into_t, _ = jax.lax.while_loop(
            lambda st: _any_lane_triton(st[0] >= jnp.int32(0)) & (st[4] < max_steps),
            _bvh_body,
            (init_node, init_out_t, init_out_face, init_into_t, jnp.int32(0)),
        )
        out_hit = out_t < big_t_hit
        touches = still & out_hit & (out_t <= into_t + touch) & (into_t <= out_t + touch)
        inside = still & out_hit & (out_t < into_t - touch)
        fresh = (inside | touches) & (saved_face < jnp.int32(0))
        new_saved = jnp.where(fresh, out_f, saved_face)
        new_saved = jnp.where(still & (~inside) & (~touches), jnp.int32(-1), new_saved)
        step_dist = out_t + two_touch
        return (
            jnp.where(touches, cx + step_dist * dx, cx),
            jnp.where(touches, cy + step_dist * dy, cy),
            jnp.where(touches, cz + step_dist * dz, cz),
            touches,
            new_saved,
            t_step + jnp.int32(1),
        )

    px0, py0, pz0 = pts_xyz
    init_saved = jnp.full((PALLAS_RAY_BLOCK,), jnp.int32(-1), dtype=jnp.int32)
    _, _, _, rem_still, dir_face, _ = jax.lax.while_loop(
        lambda st: _any_lane_triton(st[3]) & (st[5] < max_touch_i),
        _touch_body,
        (px0, py0, pz0, active, init_saved, jnp.int32(0)),
    )
    return jnp.where(rem_still, jnp.int32(-1), dir_face)


def _make_inside_solid_pallas_kernel(num_rays: int, num_nodes: int, touching: float, most_touching: int) -> Any:
    """Build a fused Pallas-Triton kernel evaluating 2-direction inside-solid with touching-solid stepping.

    Uses a runtime ``n_active`` scalar so inactive program blocks exit immediately with zero BVH reads,
    allowing a single fixed ``SOLID_RAY_CHUNK`` compiled binary with zero retracing.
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
    ) -> None:
        pid = pl.program_id(0)
        block_start = pid * jnp.int32(PALLAS_RAY_BLOCK)
        n_active = n_active_ref[0]
        ray_idx = block_start + jnp.arange(0, PALLAS_RAY_BLOCK, dtype=jnp.int32)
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

        def _run_block() -> jax.Array:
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
            d0_face = _pallas_inside_one_dir(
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
            active1 = active & (d0_face >= jnp.int32(0))
            d1_face = _pallas_inside_one_dir(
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
            return jnp.where(active1 & (d1_face < jnp.int32(0)), jnp.int32(-1), d0_face)

        def _noop() -> jax.Array:
            return jnp.full((PALLAS_RAY_BLOCK,), jnp.int32(-1), dtype=jnp.int32)

        final_face = jax.lax.cond(block_start < n_active, _run_block, _noop)
        store_fn(out_face_ref.at[safe_ray], final_face, mask=in_bounds)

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
) -> jax.Array:
    """Trace fused 2-direction inside-solid faces via Pallas-Triton with fixed chunk shape."""
    num_rays = int(points.shape[0])
    num_nodes = int(bmin.shape[0])
    num_blocks = (num_rays + PALLAS_RAY_BLOCK - 1) // PALLAS_RAY_BLOCK
    inv_dirs = _safe_inv_dir(dirs)
    compiler_params = (
        None
        if interpret or not _pallas_triton_available()
        else importlib.import_module("jax.experimental.pallas.triton").CompilerParams(num_warps=2)
    )
    out: jax.Array = pl.pallas_call(
        _make_inside_solid_pallas_kernel(num_rays, num_nodes, touching, most_touching),
        out_shape=jax.ShapeDtypeStruct((num_rays,), jnp.int32),
        grid=(num_blocks,),
        interpret=interpret,
        compiler_params=compiler_params,
        name="gpu_raytrace_inside_solid_pallas",
    )(bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, points, n_active, dirs, inv_dirs)
    return out


def _xla_dual_bvh_step(
    bvh: tuple[jax.Array, ...],
    orig: jax.Array,
    d: jax.Array,
    inv_d: jax.Array,
    b_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array],
    *,
    two_touch: jax.Array,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, jax.Array]:
    """One stackless BVH iteration tracking closest leaving and entering hits in pure JAX."""
    bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces = bvh
    node, b_out_t, b_out_f, b_into_t, step = b_state
    zero, one = jnp.float32(0.0), jnp.float32(1.0)
    neg_bary, pos_bary = jnp.float32(-_BARY_EPS), jnp.float32(1.0 + _BARY_EPS)
    pos_det_eps, neg_det_eps = jnp.float32(_DET_EPS), jnp.float32(-_DET_EPS)
    big_t = jnp.float32(_BIG_T)

    b_act = node >= jnp.int32(0)
    safe_node = jnp.maximum(node, jnp.int32(0))
    cull_t = jnp.minimum(jnp.maximum(b_out_t, b_into_t), jnp.minimum(b_out_t, b_into_t) + two_touch)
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

    v0, e1, e2 = leaf_v0[safe_lidx], leaf_e1[safe_lidx], leaf_e2[safe_lidx]
    pvec = jnp.cross(d[None, None, :], e2)
    det = jnp.sum(e1 * pvec, axis=-1)
    is_out, is_into = det < neg_det_eps, det > pos_det_eps
    valid_det = is_out | is_into
    inv_det = jnp.where(valid_det, one / jnp.where(valid_det, det, one), zero)
    tvec = orig[:, None, :] - v0
    u = jnp.sum(tvec * pvec, axis=-1) * inv_det
    qvec = jnp.cross(tvec, e1)
    v = jnp.sum(d[None, None, :] * qvec, axis=-1) * inv_det
    t = jnp.sum(e2 * qvec, axis=-1) * inv_det
    base_hit = test_leaf[:, None] & valid_det & (u >= neg_bary) & (v >= neg_bary) & (u + v <= pos_bary) & (t >= zero)

    cand_out = jnp.where(base_hit & is_out, t, big_t)
    out_slot = jnp.argmin(cand_out, axis=-1)
    min_out_t = jnp.take_along_axis(cand_out, out_slot[:, None], axis=-1)[:, 0]
    out_imp = min_out_t < b_out_t
    slot_face = jnp.take_along_axis(leaf_faces[safe_lidx], out_slot[:, None], axis=-1)[:, 0]
    n_out_t = jnp.where(out_imp, min_out_t, b_out_t)
    n_out_f = jnp.where(out_imp, slot_face, b_out_f)
    n_into_t = jnp.minimum(jnp.min(jnp.where(base_hit & is_into, t, big_t), axis=-1), b_into_t)
    next_node = jnp.where(
        ~b_act, jnp.int32(-1), jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node])
    )
    return next_node, n_out_t, n_out_f, n_into_t, step + jnp.int32(1)


def _xla_inside_one_dir(
    bvh: tuple[jax.Array, ...],
    points: jax.Array,
    active: jax.Array,
    d: jax.Array,
    inv_d: jax.Array,
    *,
    touching: float,
    most_touching: int,
) -> jax.Array:
    """Trace one inside-solid direction with up to ``most_touching`` steps in pure JAX."""
    num_rays = points.shape[0]
    max_steps = jnp.int32(bvh[0].shape[0])
    touch, two_touch = jnp.float32(touching), jnp.float32(2.0 * touching)
    big_t, big_t_hit = jnp.float32(_BIG_T), jnp.float32(_BIG_T_HIT)
    max_touch_i = jnp.int32(most_touching)

    def _touch_body(
        t_state: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
        orig, still, saved_face, t_step = t_state
        init_b = (
            jnp.where(still, jnp.int32(0), jnp.int32(-1)),
            jnp.full((num_rays,), big_t, dtype=jnp.float32),
            jnp.full((num_rays,), jnp.int32(-1), dtype=jnp.int32),
            jnp.full((num_rays,), big_t, dtype=jnp.float32),
            jnp.int32(0),
        )
        _, out_t, out_f, into_t, _ = jax.lax.while_loop(
            lambda st: jnp.any(st[0] >= jnp.int32(0)) & (st[4] < max_steps),
            lambda st: _xla_dual_bvh_step(bvh, orig, d, inv_d, st, two_touch=two_touch),
            init_b,
        )
        out_hit = out_t < big_t_hit
        touches = still & out_hit & (out_t <= into_t + touch) & (into_t <= out_t + touch)
        inside = still & out_hit & (out_t < into_t - touch)
        fresh = (inside | touches) & (saved_face < jnp.int32(0))
        new_saved = jnp.where(fresh, out_f, saved_face)
        new_saved = jnp.where(still & (~inside) & (~touches), jnp.int32(-1), new_saved)
        new_orig = jnp.where(touches[:, None], orig + (out_t + two_touch)[:, None] * d[None, :], orig)
        return new_orig, touches, new_saved, t_step + jnp.int32(1)

    init_saved = jnp.full((num_rays,), jnp.int32(-1), dtype=jnp.int32)
    _, rem_still, dir_face, _ = jax.lax.while_loop(
        lambda st: jnp.any(st[1]) & (st[3] < max_touch_i),
        _touch_body,
        (points, active, init_saved, jnp.int32(0)),
    )
    return jnp.where(rem_still, jnp.int32(-1), dir_face)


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
) -> jax.Array:
    """Pure-JAX XLA fallback for fused 2-direction inside-solid BVH traversal."""
    bvh = (bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces)
    inv_dirs = _safe_inv_dir(dirs)
    touch = jnp.float32(touching)
    in_bounds = jnp.arange(points.shape[0], dtype=jnp.int32) < n_active[0]
    active = in_bounds & jnp.all((points >= bmin[0] - touch) & (points <= bmax[0] + touch), axis=-1)
    d0 = _xla_inside_one_dir(bvh, points, active, dirs[0], inv_dirs[0], touching=touching, most_touching=most_touching)
    active1 = active & (d0 >= jnp.int32(0))
    d1 = _xla_inside_one_dir(bvh, points, active1, dirs[1], inv_dirs[1], touching=touching, most_touching=most_touching)
    return jnp.where(active1 & (d1 < jnp.int32(0)), jnp.int32(-1), d0)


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


class JaxRayIntersector:
    """Device-resident BVH ray-triangle intersector for batched visibility and closest-hit queries."""

    def __init__(self, vertices: npt.ArrayLike, faces: npt.ArrayLike, *, face_ids: npt.ArrayLike | None = None) -> None:
        self._bvh = build_bvh(vertices, faces, face_ids=face_ids)
        self._empty = len(self._bvh.bmin) == 0
        self._device_arrays: tuple[jax.Array, ...] | None = None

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

    def visible_many(
        self,
        segments: npt.ArrayLike,
        *,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
    ) -> npt.NDArray[np.bool_]:
        """For N segments ``(N, 2, 3)``, return whether each segment is clear of the mesh."""
        pairs = np.asarray(segments, dtype=np.float64).reshape(-1, 2, 3)
        count = len(pairs)
        result = np.ones(count, dtype=np.bool_)
        if self._empty or count == 0:
            return result
        starts, ends = pairs[:, 0], pairs[:, 1]
        deltas = ends - starts
        lengths = np.linalg.norm(deltas, axis=1)
        cast = lengths > 2.0 * RAY_EPSILON
        if not cast.any():
            return result
        rays = np.flatnonzero(cast)
        dirs_f64 = deltas[rays] / lengths[rays, None]
        origins_local = (starts[rays] + dirs_f64 * RAY_EPSILON - self._bvh.origin[None, :]).astype(np.float32)
        dirs_f32 = dirs_f64.astype(np.float32)
        t_maxs_f32 = (lengths[rays] - 2.0 * RAY_EPSILON).astype(np.float32)

        dispatch_pallas = (
            ((not bool(jax.config.jax_disable_jit)) and _pallas_triton_available())
            if use_pallas is None
            else use_pallas
        )
        step = max(1, int(chunk_size))
        hits = np.zeros(len(rays), dtype=np.bool_)
        with _JAX_LOCK:
            bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, _ = self._arrays()
            for first in range(0, len(rays), step):
                n = min(step, len(rays) - first)
                size = _ray_batch_size(n, step)
                part = slice(first, first + n)
                pad_n = size - n
                o_pad = np.pad(origins_local[part], ((0, pad_n), (0, 0))) if pad_n else origins_local[part]
                d_pad = np.pad(dirs_f32[part], ((0, pad_n), (0, 0)), constant_values=1.0) if pad_n else dirs_f32[part]
                t_pad = np.pad(t_maxs_f32[part], (0, pad_n), constant_values=0.0) if pad_n else t_maxs_f32[part]
                if dispatch_pallas:
                    o_dev, d_dev, t_dev, n_dev = jax.device_put((o_pad, d_pad, t_pad, np.array([n], dtype=np.int32)))
                    out = _trace_any_hit_pallas(
                        bmin,
                        bmax,
                        miss_next,
                        leaf_idx,
                        leaf_v0,
                        leaf_e1,
                        leaf_e2,
                        o_dev,
                        d_dev,
                        t_dev,
                        n_dev,
                        interpret=interpret,
                    )
                else:
                    o_dev, d_dev, t_dev = jax.device_put((o_pad, d_pad, t_pad))
                    out = _trace_any_hit_kernel(
                        bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, o_dev, d_dev, t_dev
                    )
                hits[part] = np.asarray(out)[:n]
        result[rays[hits]] = False
        return result

    def intersects_first(
        self,
        origins: npt.ArrayLike,
        directions: npt.ArrayLike,
        *,
        max_dist: float = 1e30,
        chunk_size: int = RAY_CHUNK,
        use_pallas: bool | None = None,
        interpret: bool = False,
    ) -> npt.NDArray[np.int64]:
        """For N rays ``(origins, directions)``, return the first hit face index or ``-1``."""
        orig = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
        dirs = np.asarray(directions, dtype=np.float64).reshape(-1, 3)
        count = len(orig)
        result = np.full(count, -1, dtype=np.int64)
        if self._empty or count == 0:
            return result
        norms = np.linalg.norm(dirs, axis=1)
        valid = norms > 0.0
        if not valid.any():
            return result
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
                    out = _trace_first_hit_pallas(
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
                    out = _trace_first_hit_kernel(
                        bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, o_dev, d_dev, t_dev
                    )
                found[part] = np.asarray(out)[:n].astype(np.int64)
        result[rays] = found
        return result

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
    ) -> npt.NDArray[np.int64]:
        """For N points ``(N, 3)``, return the face index through which direction 0 leaves the solid, or ``-1``.

        Evaluates both directions and up to ``most_touching`` touching-solid steps inside a single fused
        BVH traversal, streaming in one fixed chunk size with a runtime ``n_active`` count so GPU
        compilation happens at most once per BVH bucket.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        count = len(pts)
        result = np.full(count, -1, dtype=np.int64)
        if self._empty or count == 0:
            return result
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
            dirs_dev = jax.device_put(dirs_f32)
            for first in range(0, count, step):
                n = min(step, count - first)
                size = _ray_batch_size(n, step)
                part = slice(first, first + n)
                pad_n = size - n
                p_pad = np.pad(pts_local[part], ((0, pad_n), (0, 0))) if pad_n else pts_local[part]
                p_dev, n_dev = jax.device_put((p_pad, np.array([n], dtype=np.int32)))
                if dispatch_pallas:
                    out = _trace_inside_solid_pallas(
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
                    out = _trace_inside_solid_xla(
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
                result[part] = np.asarray(out)[:n].astype(np.int64)
        return result


__all__ = [
    "AUTO_MIN_RAYS",
    "GPU_RAYTRACE_ENV",
    "JAX_DEVICE_LOCK",
    "LEAF_SIZE",
    "MIN_BVH_LEAVES",
    "MIN_BVH_NODES",
    "MIN_RAY_BATCH",
    "RAY_CHUNK",
    "RAY_EPSILON",
    "SOLID_RAY_CHUNK",
    "JaxRayIntersector",
    "LinearBVH",
    "build_bvh",
    "gpu_raytrace_enabled",
    "gpu_raytrace_mode",
]
