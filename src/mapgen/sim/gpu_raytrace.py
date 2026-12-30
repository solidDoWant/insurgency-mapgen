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

import os
import threading
from dataclasses import dataclass
from typing import Final

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

from mapgen.sim import jaxcache

jaxcache.configure()

# Environment variable controlling JAX BVH raytracing: "auto" (default), "1"/"on"/"true", or "0"/"off"/"false".
GPU_RAYTRACE_ENV: Final = "MAPGEN_GPU_RAYTRACE"
_SIM_DEVICE_ENV: Final = "MAPGEN_SIM_DEVICE"

# Triangles stored per BVH leaf (padded with degenerate zero-area triangles so leaf tests are branch-free).
LEAF_SIZE: Final = 4
# Maximum rays traced per compiled device call (bounds VRAM well below 512 MiB).
RAY_CHUNK: Final = 65_536
# Minimum padded ray batch size so XLA compiles only a small set of static shapes.
MIN_RAY_BATCH: Final = 64
# Minimum padded BVH node and leaf counts (power-of-two padded on device so similar meshes share one XLA program).
MIN_BVH_NODES: Final = 64
MIN_BVH_LEAVES: Final = 64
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


def build_bvh(vertices: npt.ArrayLike, faces: npt.ArrayLike) -> LinearBVH:
    """Build a stackless float32 linear BVH from triangle mesh ``vertices`` (V, 3) and ``faces`` (F, 3)."""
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
        leaf_faces[lid, :k] = sub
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

    def __init__(self, vertices: npt.ArrayLike, faces: npt.ArrayLike) -> None:
        self._bvh = build_bvh(vertices, faces)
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

    def visible_many(self, segments: npt.ArrayLike, *, chunk_size: int = RAY_CHUNK) -> npt.NDArray[np.bool_]:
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

        step = max(1, int(chunk_size))
        hits = np.zeros(len(rays), dtype=np.bool_)
        with _JAX_LOCK:
            bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, _ = self._arrays()
            for first in range(0, len(rays), step):
                n = min(step, len(rays) - first)
                size = _ray_batch_size(n, step)
                part = slice(first, first + n)
                pad_n = size - n
                o_pad = np.pad(origins_local[part], ((0, pad_n), (0, 0)))
                d_pad = np.pad(dirs_f32[part], ((0, pad_n), (0, 0)), constant_values=1.0)
                t_pad = np.pad(t_maxs_f32[part], (0, pad_n), constant_values=0.0)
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
                out = _trace_first_hit_kernel(
                    bmin, bmax, miss_next, leaf_idx, leaf_v0, leaf_e1, leaf_e2, leaf_faces, o_dev, d_dev, t_dev
                )
                found[part] = np.asarray(out)[:n].astype(np.int64)
        result[rays] = found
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
    "JaxRayIntersector",
    "LinearBVH",
    "build_bvh",
    "gpu_raytrace_enabled",
    "gpu_raytrace_mode",
]
