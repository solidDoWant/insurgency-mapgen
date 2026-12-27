"""Pure-JAX stackless linear BVH for exact 3D eye-to-eye segment occlusion.

Builds a compact, DFS-threaded bounding volume hierarchy (BVH) once on the host from
a map's sight-blocking triangle mesh and traces batched 3D line segments inside
``jax.lax.while_loop`` with Moller-Trumbore triangle intersection, immediate skip for
masked-out pairs, and immediate early exit on first hit.

All device leaves are strictly ``float32`` / ``int32`` with zero 64-bit arithmetic,
zero host callbacks, and zero nested ``jax.jit`` calls. This module performs no JAX
array allocation at import time.
"""

from __future__ import annotations

from typing import Final, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt

# Triangles stored per BVH leaf (padded with degenerate zero-area triangles for branchless tests).
LEAF_SIZE: Final[int] = 4
# Segment endpoint inset matching mapgen.geometry.collision._RAY_EPSILON.
RAY_EPSILON: Final[float] = 1e-3
# Conservative AABB inflation in world units so float32 slab tests never falsely cull a hit.
_AABB_PAD: Final[float] = 1e-3
# Barycentric edge tolerance for watertight triangle hits in float32.
_BARY_EPS: Final[float] = 1e-5
# Minimum |determinant| to consider a ray non-parallel to a triangle.
_DET_EPS: Final[float] = 1e-8
# Maximum inverse-direction magnitude replacing division by zero in slab tests.
_INV_DIR_MAX: Final[float] = 1e12


class SightBVH(NamedTuple):
    """Compact flat stackless BVH for pure-JAX 3D segment-mesh occlusion queries.

    Every leaf uses strictly 32-bit dtypes (``float32`` or ``int32``) so the tree
    can live directly inside :class:`~mapgen.sim.core.state.SimStaticTables` and
    serialize cleanly through :mod:`mapgen.sim.core.map_cache`.
    """

    origin: jax.Array  # float32[3]  recentering offset subtracted from world endpoints
    bmin: jax.Array  # float32[N, 3]  node AABB lower bounds (recentered)
    bmax: jax.Array  # float32[N, 3]  node AABB upper bounds (recentered)
    miss_next: jax.Array  # int32[N]  DFS escape pointer on miss or after leaf (-1 terminates)
    leaf_idx: jax.Array  # int32[N]  index into leaf_* arrays, or -1 for internal nodes
    leaf_v0: jax.Array  # float32[L, LEAF_SIZE, 3]  triangle v0 (recentered)
    leaf_e1: jax.Array  # float32[L, LEAF_SIZE, 3]  triangle v1 - v0
    leaf_e2: jax.Array  # float32[L, LEAF_SIZE, 3]  triangle v2 - v0


def _build_bvh_nodes(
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
    parent_list: list[int] = []
    is_left_list: list[bool] = []
    right_child_list: list[int] = []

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
        # Push right first, left second so the left child is always at node_idx + 1.
        stack.append((split, end, node_idx, False))
        stack.append((start, split, node_idx, True))

    num_nodes = len(bmin_list)
    miss_next = np.full(num_nodes, -1, dtype=np.int32)
    for idx in range(1, num_nodes):
        parent = parent_list[idx]
        miss_next[idx] = right_child_list[parent] if is_left_list[idx] else miss_next[parent]

    return (
        np.asarray(bmin_list, dtype=np.float32),
        np.asarray(bmax_list, dtype=np.float32),
        miss_next,
        np.asarray(leaf_idx_list, dtype=np.int32),
        leaf_tri_ids,
    )


def build_sight_bvh(vertices: npt.ArrayLike, faces: npt.ArrayLike) -> SightBVH:
    """Build a recentered ``float32``/``int32`` :class:`SightBVH` from ``vertices`` (V, 3) and ``faces`` (F, 3)."""
    verts = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    tris_idx = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    if len(tris_idx) == 0:
        return SightBVH(
            origin=jnp.zeros((3,), dtype=jnp.float32),
            bmin=jnp.zeros((0, 3), dtype=jnp.float32),
            bmax=jnp.zeros((0, 3), dtype=jnp.float32),
            miss_next=jnp.zeros((0,), dtype=jnp.int32),
            leaf_idx=jnp.zeros((0,), dtype=jnp.int32),
            leaf_v0=jnp.zeros((0, LEAF_SIZE, 3), dtype=jnp.float32),
            leaf_e1=jnp.zeros((0, LEAF_SIZE, 3), dtype=jnp.float32),
            leaf_e2=jnp.zeros((0, LEAF_SIZE, 3), dtype=jnp.float32),
        )

    tri_world = verts[tris_idx]  # (F, 3, 3) float64
    world_min = tri_world.min(axis=(0, 1))
    world_max = tri_world.max(axis=(0, 1))
    origin_f32 = (0.5 * (world_min + world_max)).astype(np.float32)
    tri_local = (tri_world - origin_f32.astype(np.float64)[None, None, :]).astype(np.float32)
    tri_min = tri_local.min(axis=1)
    tri_max = tri_local.max(axis=1)
    centroids = tri_local.mean(axis=1)

    bmin, bmax, miss_next, leaf_idx, leaf_tri_ids = _build_bvh_nodes(tri_min, tri_max, centroids)
    num_leaves = len(leaf_tri_ids)
    leaf_v0 = np.zeros((num_leaves, LEAF_SIZE, 3), dtype=np.float32)
    leaf_e1 = np.zeros((num_leaves, LEAF_SIZE, 3), dtype=np.float32)
    leaf_e2 = np.zeros((num_leaves, LEAF_SIZE, 3), dtype=np.float32)
    for lid, sub in enumerate(leaf_tri_ids):
        k = len(sub)
        v0 = tri_local[sub, 0]
        leaf_v0[lid, :k] = v0
        leaf_e1[lid, :k] = tri_local[sub, 1] - v0
        leaf_e2[lid, :k] = tri_local[sub, 2] - v0

    return SightBVH(
        origin=jnp.asarray(origin_f32, dtype=jnp.float32),
        bmin=jnp.asarray(bmin, dtype=jnp.float32),
        bmax=jnp.asarray(bmax, dtype=jnp.float32),
        miss_next=jnp.asarray(miss_next, dtype=jnp.int32),
        leaf_idx=jnp.asarray(leaf_idx, dtype=jnp.int32),
        leaf_v0=jnp.asarray(leaf_v0, dtype=jnp.float32),
        leaf_e1=jnp.asarray(leaf_e1, dtype=jnp.float32),
        leaf_e2=jnp.asarray(leaf_e2, dtype=jnp.float32),
    )


def _safe_inv_dir(dirs: jax.Array) -> jax.Array:
    """Component-wise reciprocal of ray direction, clamped safely near zero to avoid NaN."""
    nonzero = jnp.abs(dirs) > jnp.float32(1.0 / _INV_DIR_MAX)
    safe = jnp.where(nonzero, dirs, jnp.float32(1.0))
    fallback = jnp.where(dirs >= jnp.float32(0.0), jnp.float32(_INV_DIR_MAX), jnp.float32(-_INV_DIR_MAX))
    return jnp.where(nonzero, jnp.float32(1.0) / safe, fallback)


def _slab_intersects(
    bmin_node: jax.Array,
    bmax_node: jax.Array,
    origins: jax.Array,
    inv_dirs: jax.Array,
    t_maxs: jax.Array,
) -> jax.Array:
    """Slab AABB-ray overlap check on ``[0, t_maxs]``."""
    t0 = (bmin_node - origins) * inv_dirs
    t1 = (bmax_node - origins) * inv_dirs
    tmin = jnp.maximum(
        jnp.maximum(jnp.minimum(t0[:, 0], t1[:, 0]), jnp.minimum(t0[:, 1], t1[:, 1])),
        jnp.minimum(t0[:, 2], t1[:, 2]),
    )
    tmax = jnp.minimum(
        jnp.minimum(jnp.maximum(t0[:, 0], t1[:, 0]), jnp.maximum(t0[:, 1], t1[:, 1])),
        jnp.maximum(t0[:, 2], t1[:, 2]),
    )
    return (tmax >= jnp.maximum(tmin, jnp.float32(0.0))) & (tmin <= t_maxs)


def _leaf_triangles_hit(
    v0: jax.Array,
    e1: jax.Array,
    e2: jax.Array,
    *,
    origins: jax.Array,
    dirs: jax.Array,
    t_maxs: jax.Array,
) -> jax.Array:
    """Moller-Trumbore intersection test across ``LEAF_SIZE`` triangles per ray."""
    zero = jnp.float32(0.0)
    one = jnp.float32(1.0)
    bary_eps = jnp.float32(_BARY_EPS)
    det_eps = jnp.float32(_DET_EPS)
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
    return jnp.any(tri_hit, axis=-1)


def bvh_segments_blocked(
    bvh: SightBVH,
    p0: jax.Array,
    p1: jax.Array,
    *,
    active_mask: jax.Array | None = None,
) -> jax.Array:
    """Return ``bool[...]`` marking segments ``p0 -> p1`` blocked by any triangle in ``bvh``.

    Pure JAX with ``jax.lax.while_loop``, strictly ``float32``/``int32``, zero host callbacks,
    and zero inner ``jax.jit``. Segments with ``active_mask == False`` (or degenerate length
    ``<= 2 * RAY_EPSILON``) start terminated at node ``-1`` and perform zero traversal work.
    """
    lead_shape = p0.shape[:-1]
    if int(bvh.bmin.shape[0]) == 0 or int(np.prod(lead_shape, initial=1)) == 0:
        return jnp.zeros(lead_shape, dtype=jnp.bool_)

    p0_flat = jnp.reshape(p0.astype(jnp.float32), (-1, 3))
    p1_flat = jnp.reshape(p1.astype(jnp.float32), (-1, 3))
    num_rays = int(p0_flat.shape[0])

    delta = p1_flat - p0_flat
    length = jnp.linalg.norm(delta, axis=-1)
    eps2 = jnp.float32(2.0 * RAY_EPSILON)
    has_len = length > eps2
    safe_len = jnp.where(has_len, length, jnp.float32(1.0))
    dirs = delta / safe_len[:, None]
    origins = (p0_flat - bvh.origin.astype(jnp.float32)[None, :]) + dirs * jnp.float32(RAY_EPSILON)
    t_maxs = jnp.maximum(length - eps2, jnp.float32(0.0))
    run_mask = has_len & jnp.reshape(active_mask.astype(jnp.bool_), (num_rays,)) if active_mask is not None else has_len

    bmin = bvh.bmin.astype(jnp.float32)
    bmax = bvh.bmax.astype(jnp.float32)
    miss_next = bvh.miss_next.astype(jnp.int32)
    leaf_idx = bvh.leaf_idx.astype(jnp.int32)
    leaf_v0 = bvh.leaf_v0.astype(jnp.float32)
    leaf_e1 = bvh.leaf_e1.astype(jnp.float32)
    leaf_e2 = bvh.leaf_e2.astype(jnp.float32)
    max_steps = jnp.int32(bmin.shape[0])
    inv_dirs = _safe_inv_dir(dirs)

    init_node = jnp.where(run_mask, jnp.int32(0), jnp.int32(-1))
    init_hit = jnp.zeros((num_rays,), dtype=jnp.bool_)
    init_step = jnp.int32(0)

    def cond(state: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
        node, hit, step = state
        return jnp.any((node >= jnp.int32(0)) & (~hit)) & (step < max_steps)

    def body(state: tuple[jax.Array, jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array, jax.Array]:
        node, hit, step = state
        active = (node >= jnp.int32(0)) & (~hit)
        safe_node = jnp.maximum(node, jnp.int32(0))
        aabb_hit = active & _slab_intersects(bmin[safe_node], bmax[safe_node], origins, inv_dirs, t_maxs)

        lidx = leaf_idx[safe_node]
        is_leaf = lidx >= jnp.int32(0)
        safe_lidx = jnp.maximum(lidx, jnp.int32(0))
        leaf_hit = (
            aabb_hit
            & is_leaf
            & _leaf_triangles_hit(
                leaf_v0[safe_lidx],
                leaf_e1[safe_lidx],
                leaf_e2[safe_lidx],
                origins=origins,
                dirs=dirs,
                t_maxs=t_maxs,
            )
        )
        new_hit = hit | leaf_hit
        next_node = jnp.where(
            (~active) | leaf_hit,
            jnp.int32(-1),
            jnp.where(aabb_hit & (~is_leaf), node + jnp.int32(1), miss_next[safe_node]),
        )
        return next_node, new_hit, step + jnp.int32(1)

    _, final_hit, _ = jax.lax.while_loop(cond, body, (init_node, init_hit, init_step))
    return jnp.reshape(final_hit, lead_shape).astype(jnp.bool_)


__all__ = [
    "LEAF_SIZE",
    "RAY_EPSILON",
    "SightBVH",
    "build_sight_bvh",
    "bvh_segments_blocked",
]
